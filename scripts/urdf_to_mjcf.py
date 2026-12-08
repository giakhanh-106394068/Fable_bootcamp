"""Generate assets/robots/<robot>/robot.xml from the manufacturer's URDF in
assets/robots/<robot>/description/. The URDF and meshes stay unmodified; this script is the only
place where simulation-only choices (joint damping, flange frame, actuators) are added.

    python scripts/urdf_to_mjcf.py ur3e

Also writes assets/robots/<robot>/metadata.yaml (source, revision, variant, licence, joint order, frames,
conversion parameters, file hashes).

Visual meshes: STL is used directly; COLLADA (.dae) is converted to one OBJ per material (MuJoCo
cannot read .dae). Collision meshes become MuJoCo mesh geoms (convex hulls for contacts).
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Spec:
    urdf: str                        # so với thư mục asset của robot
    source: str                      # dòng nguồn gốc ghi vào header MJCF
    repo: str                        # URL repo gốc
    revision: str                    # commit đầy đủ của repo gốc
    variant: str                     # biến thể robot mà URDF mô tả
    license: str
    base_frame: str                  # hệ thế giới là gì, ghi vào metadata.yaml
    package_prefix: str              # tiền tố package://... của URI mesh
    mesh_root: str                   # thư mục local thay cho package_prefix
    root_link: str
    flange_parent: str               # link mang flange của tool
    flange_pos: list[float]          # frame flange trong flange_parent, m; +z hướng ra khỏi flange
    flange_rpy: list[float]
    joint_damping: float = 0.0       # thiết lập mô phỏng, không có trong URDF
    joint_armature: float = 0.0
    joint_frictionloss: float = 0.0
    continuous_range: float = 2 * np.pi  # khớp tay MuJoCo phải có giới hạn; robot thật có thể quay tự do
    mount_quat: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])  # gốc URDF trong hệ thế giới, wxyz
    # rỗng: mọi khớp revolute/continuous của URDF được điều khiển. Không rỗng: đúng các khớp này (cả khi URDF ghi
    # fixed nhưng còn trục và giới hạn) thành khớp có actuator, mọi khớp khác bị khoá ở góc 0 của URDF
    drive_joints: list[str] = field(default_factory=list)
    # cặp link không liền kề mà vỏ lồi (convex hull) luôn chồng nhau theo cấu tạo; cặp liền kề đã tự bỏ qua
    contact_excludes: list[tuple[str, str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


SPECS = {
    "ur3e": Spec(
        urdf="description/ur3e.urdf",
        source="UniversalRobots/Universal_Robots_ROS2_Description @0eb1a861 (BSD-3-Clause), "
               "xacro ur.urdf.xacro ur_type:=ur3e name:=ur3e",
        repo="https://github.com/UniversalRobots/Universal_Robots_ROS2_Description",
        revision="0eb1a861f7772fceb38510d90fa2f98ec668070c",
        variant="ur3e (xacro ur.urdf.xacro ur_type:=ur3e name:=ur3e)",
        license="BSD-3-Clause",
        base_frame="UR controller base frame (URDF link 'base'; the ROS base_link is rotated 180 deg about z)",
        package_prefix="package://ur_description/meshes/ur3e/",
        mesh_root="description/meshes/",
        root_link="base_link",
        flange_parent="wrist_3_link",
        # URDF tool0 = wrist_3_link * flange(rpy 0,-pi/2,-pi/2) * tool0(rpy pi/2,0,pi/2); tính ở dưới
        flange_pos=[0.0, 0.0, 0.0], flange_rpy=[],
        joint_damping=8.0, joint_armature=0.05, joint_frictionloss=0.1,
        # world = hệ "base" của controller UR (hệ DH, dùng trên pendant/RTDE) = base_link của URDF xoay pi
        mount_quat=[0.0, 0.0, 0.0, 1.0],
        notes=["wrist_3_joint is continuous on the real UR3e; limited to +-2pi here",
               "world frame = UR controller base frame (URDF link 'base'); base_link is rotated 180 deg about z"],
    ),
}


def rpy_to_quat(rpy) -> np.ndarray:
    r, p, y = (float(v) for v in rpy)
    cr, sr, cp, sp, cy, sy = np.cos(r / 2), np.sin(r / 2), np.cos(p / 2), np.sin(p / 2), np.cos(y / 2), np.sin(y / 2)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


def quat_mul(a, b) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def origin(el) -> tuple[np.ndarray, np.ndarray]:
    o = el.find("origin") if el is not None else None
    if o is None and el is not None:
        o = el.find("origins")  # chịu lỗi gõ của upstream; nội dung vẫn là origin
    if o is None:
        return np.zeros(3), np.array([1.0, 0, 0, 0])
    xyz = np.array([float(v) for v in o.get("xyz", "0 0 0").split()])
    return xyz, rpy_to_quat(o.get("rpy", "0 0 0").split())


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def fmt(v) -> str:
    return " ".join(f"{float(x):.10g}" for x in v)


def _strip_ns(root: ET.Element) -> None:
    for el in root.iter():
        el.tag = el.tag.split("}", 1)[-1]


def dae_to_objs(dae: Path, out_dir: Path, stem: str) -> list[tuple[str, list[float]]]:
    """One OBJ per material (node transforms applied). Returns [(obj file name, rgba)]."""
    root = ET.parse(dae).getroot()
    _strip_ns(root)
    unit = float(root.find("asset/unit").get("meter", "1")) if root.find("asset/unit") is not None else 1.0
    effects = {}
    for eff in root.iter("effect"):
        c = eff.find(".//diffuse/color")
        effects[eff.get("id")] = [float(v) for v in c.text.split()] if c is not None else [0.7, 0.7, 0.7, 1.0]
    materials = {m.get("id"): effects.get(m.find("instance_effect").get("url")[1:], [0.7, 0.7, 0.7, 1])
                 for m in root.iter("material")}
    geoms = {g.get("id"): g for g in root.iter("geometry")}
    parts: dict[str, list[np.ndarray]] = {}

    def visit(node: ET.Element, parent: np.ndarray) -> None:
        mat = parent
        m = node.find("matrix")
        if m is not None:
            mat = parent @ np.array([float(v) for v in m.text.split()]).reshape(4, 4)
        for inst in node.findall("instance_geometry"):
            binds = {b.get("symbol"): b.get("target")[1:] for b in inst.iter("instance_material")}
            g = geoms[inst.get("url")[1:]]
            mesh = g.find("mesh")
            sources = {s.get("id"): np.array([float(v) for v in s.find("float_array").text.split()])
                       for s in mesh.findall("source")}
            verts_el = mesh.find("vertices")
            pos_src = verts_el.find("input[@semantic='POSITION']").get("source")[1:]
            pos = sources[pos_src].reshape(-1, 3)
            pos = (np.c_[pos, np.ones(len(pos))] @ mat.T)[:, :3] * unit
            for prim in list(mesh.findall("polylist")) + list(mesh.findall("triangles")):
                inputs = prim.findall("input")
                stride = max(int(i.get("offset")) for i in inputs) + 1
                voff = next(int(i.get("offset")) for i in inputs if i.get("semantic") == "VERTEX")
                idx = np.array(prim.find("p").text.split(), dtype=np.int64).reshape(-1, stride)[:, voff]
                counts = (np.array(prim.find("vcount").text.split(), dtype=np.int64) if prim.tag == "polylist"
                          else np.full(int(prim.get("count")), 3))
                tris, k = [], 0
                for c in counts:  # tam giác hoá dạng quạt
                    poly = idx[k:k + c]
                    tris += [[poly[0], poly[j], poly[j + 1]] for j in range(1, c - 1)]
                    k += c
                material = binds.get(prim.get("material"), prim.get("material"))
                parts.setdefault(material, []).append(pos[np.array(tris)].reshape(-1, 3))
        for child in node.findall("node"):
            visit(child, mat)

    for scene in root.iter("visual_scene"):
        for node in scene.findall("node"):
            visit(node, np.eye(4))
    out = []
    for i, (material, chunks) in enumerate(sorted(parts.items())):
        v = np.concatenate(chunks)
        name = f"{stem}_{i}.obj"
        with open(out_dir / name, "w") as f:
            f.write(f"# {dae.name} material {material}\n")
            f.write("".join(f"v {x:.7g} {y:.7g} {z:.7g}\n" for x, y, z in v))
            f.write("".join(f"f {3 * t + 1} {3 * t + 2} {3 * t + 3}\n" for t in range(len(v) // 3)))
        out.append((name, materials.get(material, [0.7, 0.7, 0.7, 1.0])))
    return out


def convert(robot: str) -> Path:
    spec = SPECS[robot]
    rdir = ROOT / "assets" / "robots" / robot
    urdf = ET.parse(rdir / spec.urdf).getroot()
    links = {l.get("name"): l for l in urdf.findall("link")}
    children: dict[str, list[ET.Element]] = {}
    for j in urdf.findall("joint"):
        children.setdefault(j.find("parent").get("link"), []).append(j)
    obj_dir = rdir / spec.mesh_root / "visual_obj"

    assets: list[str] = []
    mesh_names: dict[str, str] = {}

    def mesh_asset(uri: str, kind: str) -> str:
        if not uri.startswith(spec.package_prefix):
            raise ValueError(f"unexpected mesh URI {uri}")
        rel = spec.mesh_root + uri[len(spec.package_prefix):]
        if rel not in mesh_names:
            name = f"{kind}_{Path(rel).stem}"
            mesh_names[rel] = name
            assets.append(f'    <mesh name="{name}" file="{rel}"/>')
        return mesh_names[rel]

    def geoms(link: ET.Element, ind: str) -> list[str]:
        out = []
        for v in link.findall("visual"):
            pos, quat = origin(v)
            uri = v.find("geometry/mesh").get("filename")
            if uri.endswith(".dae"):
                rel = spec.mesh_root + uri[len(spec.package_prefix):]
                obj_dir.mkdir(parents=True, exist_ok=True)  # chỉ mesh COLLADA cần thư mục OBJ chuyển đổi
                for obj, rgba in dae_to_objs(rdir / rel, obj_dir, Path(rel).stem):
                    objrel = f"{spec.mesh_root}visual_obj/{obj}"
                    name = f"visual_{Path(obj).stem}"
                    assets.append(f'    <mesh name="{name}" file="{objrel}"/>')
                    out.append(f'{ind}<geom class="visual" mesh="{name}" pos="{fmt(pos)}" quat="{fmt(quat)}" '
                               f'rgba="{fmt(rgba)}"/>')
            else:
                c = v.find("material/color")
                rgba = c.get("rgba") if c is not None else "0.85 0.85 0.85 1"
                out.append(f'{ind}<geom class="visual" mesh="{mesh_asset(uri, "visual")}" pos="{fmt(pos)}" '
                           f'quat="{fmt(quat)}" rgba="{rgba}"/>')
        for c in link.findall("collision"):
            pos, quat = origin(c)
            uri = c.find("geometry/mesh").get("filename")
            out.append(f'{ind}<geom class="collision" mesh="{mesh_asset(uri, "collision")}" pos="{fmt(pos)}" '
                       f'quat="{fmt(quat)}"/>')
        return out

    def inertial(link: ET.Element, ind: str) -> list[str]:
        i = link.find("inertial")
        if i is None:
            return []
        pos, quat = origin(i)
        t = {k: float(v) for k, v in i.find("inertia").attrib.items()}
        inertia = np.array([[t["ixx"], t["ixy"], t["ixz"]], [t["ixy"], t["iyy"], t["iyz"]],
                            [t["ixz"], t["iyz"], t["izz"]]])
        rot = quat_to_mat(quat)
        inertia = rot @ inertia @ rot.T  # quán tính URDF cho trong frame inertial đã xoay
        full = [inertia[0, 0], inertia[1, 1], inertia[2, 2], inertia[0, 1], inertia[0, 2], inertia[1, 2]]
        return [f'{ind}<inertial pos="{fmt(pos)}" mass="{i.find("mass").get("value")}" fullinertia="{fmt(full)}"/>']

    actuators: list[str] = []
    excludes: list[str] = []
    joint_order: list[str] = []

    def body(link_name: str, joint: ET.Element | None, depth: int) -> list[str]:
        ind = "  " * depth
        link = links[link_name]
        pos, quat = origin(joint) if joint is not None else (np.zeros(3), np.array([1.0, 0, 0, 0]))
        lines = [f'{ind}<body name="{link_name}" pos="{fmt(pos)}" quat="{fmt(quat)}" gravcomp="1">']
        lines += inertial(link, ind + "  ")
        kind = None if joint is None else joint.get("type")
        if joint is not None and spec.drive_joints:
            kind = "revolute" if joint.get("name") in spec.drive_joints else "fixed"
        if kind in ("revolute", "continuous"):
            axis = joint.find("axis").get("xyz") if joint.find("axis") is not None else "1 0 0"
            lim = joint.find("limit")
            if kind == "continuous":
                lo, hi = -spec.continuous_range, spec.continuous_range
            else:
                lo, hi = float(lim.get("lower")), float(lim.get("upper"))
            name = joint.get("name")
            lines.append(f'{ind}  <joint name="{name}" axis="{axis}" range="{lo:.10g} {hi:.10g}"/>')
            # actuator là vật thể mô phỏng, đặt tên J1..Jn theo thứ tự chuỗi (khớp giữ tên của hãng)
            act = f"J{len(actuators) + 1}"
            actuators.append(f'    <position name="{act}" joint="{name}" ctrlrange="{lo:.10g} {hi:.10g}"/>')
            joint_order.append(name)
            # link kề nhau luôn chạm; MuJoCo bỏ qua bộ lọc này khi link cha gắn cứng vào world
            excludes.append(f'    <exclude body1="{joint.find("parent").get("link")}" body2="{link_name}"/>')
        elif kind is not None and kind != "fixed":
            raise ValueError(f"joint type {kind} not supported")
        lines += geoms(link, ind + "  ")
        for j in children.get(link_name, []):
            lines += body(j.find("child").get("link"), j, depth + 1)
        if link_name == spec.flange_parent:
            fpos, fquat = flange
            lines.append(f'{ind}  <!-- tool flange (gripper mount): +z points out of the flange -->')
            lines.append(f'{ind}  <body name="flange" pos="{fmt(fpos)}" quat="{fmt(fquat)}" gravcomp="1"/>')
        lines.append(f"{ind}</body>")
        return lines

    def flange_frame() -> tuple[np.ndarray, np.ndarray]:
        if spec.flange_rpy:
            return np.asarray(spec.flange_pos, float), rpy_to_quat(spec.flange_rpy)
        # ghép chuỗi cố định flange_parent -> ... -> tool0 của URDF
        pos, quat = np.zeros(3), np.array([1.0, 0, 0, 0])
        name = spec.flange_parent
        while True:
            nxt = [j for j in children.get(name, []) if j.get("type") == "fixed"
                   and j.find("child").get("link") in ("flange", "tool0")]
            if not nxt:
                break
            jp, jq = origin(nxt[0])
            pos = pos + quat_to_mat(quat) @ jp
            quat = quat_mul(quat, jq)
            name = nxt[0].find("child").get("link")
        if name != "tool0":
            raise ValueError("no flange -> tool0 chain in the URDF; set flange_rpy explicitly")
        return pos, quat

    flange = flange_frame()
    # các link frame tool của URDF được thay bằng body flange
    for parent, js in children.items():
        children[parent] = [j for j in js if j.find("child").get("link") not in ("flange", "tool0", "ft_frame")]
    tree = body(spec.root_link, None, 3)
    for a, b in spec.contact_excludes:
        if a not in links or b not in links:
            raise ValueError(f"contact exclude ({a}, {b}) names a link that is not in the URDF")
        excludes.append(f'    <exclude body1="{a}" body2="{b}"/>')
    if spec.drive_joints and joint_order != spec.drive_joints:
        raise ValueError(f"drive_joints {spec.drive_joints} do not form one chain in that order: got {joint_order}")
    notes = "".join(f"\n  Note: {n}." for n in spec.notes)
    xml = f"""<!--
  GENERATED by scripts/urdf_to_mjcf.py from {spec.urdf}; do not edit by hand.
  Source: {spec.source}.
  Added for simulation: position actuators (gains/torque limits from configs/robots/{robot}.yaml),
  gravcomp (emulates the controller's gravity compensation), joint damping {spec.joint_damping},
  armature {spec.joint_armature}, frictionloss {spec.joint_frictionloss}, body "flange", adjacent-link
  contact excludes.{notes}
-->
<mujoco model="{robot}">
  <compiler angle="radian" autolimits="true"/>
  <default>
    <default class="{robot}">
      <joint damping="{spec.joint_damping}" armature="{spec.joint_armature}" frictionloss="{spec.joint_frictionloss}"/>
      <default class="visual">
        <geom type="mesh" contype="0" conaffinity="0" group="2" density="0"/>
      </default>
      <default class="collision">
        <geom type="mesh" group="3" rgba="0.2 0.6 0.2 0.3" density="0"/>
      </default>
    </default>
  </default>

  <asset>
{chr(10).join(dict.fromkeys(assets))}
  </asset>

  <worldbody>
    <body name="{robot}_mount" quat="{fmt(spec.mount_quat)}" childclass="{robot}">
{chr(10).join(tree)}
    </body>
  </worldbody>

  <contact>
{chr(10).join(excludes)}
  </contact>

  <actuator>
{chr(10).join(actuators)}
  </actuator>
</mujoco>
"""
    out = rdir / "robot.xml"
    out.write_text(re.sub(r"\n{3,}", "\n\n", xml))
    write_metadata(robot, spec, rdir, joint_order)
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_metadata(robot: str, spec: Spec, rdir: Path, joint_order: list[str]) -> None:
    """Provenance and conversion record next to the model; tests compare it with the files and profile."""
    meta = {
        "robot": robot,
        "variant": spec.variant,
        "source": {"repo": spec.repo, "revision": spec.revision, "urdf": spec.urdf},
        "license": spec.license,
        "joint_order": joint_order,
        "actuator_order": [f"J{i + 1}" for i in range(len(joint_order))],
        "base_frame": spec.base_frame,
        "flange_frame": f"body 'flange' on {spec.flange_parent}, +z out of the flange",
        "conversion": {
            "script": "scripts/urdf_to_mjcf.py",
            "mount_quat_wxyz": [float(v) for v in spec.mount_quat],
            "flange_parent": spec.flange_parent,
            "flange": ("URDF tool0 chain (identity relative to " + spec.flange_parent + ")" if not spec.flange_rpy
                       else {"pos_m": [float(v) for v in spec.flange_pos],
                             "rpy_rad": [float(v) for v in spec.flange_rpy]}),
            "joint_damping": spec.joint_damping,
            "joint_armature": spec.joint_armature,
            "joint_frictionloss": spec.joint_frictionloss,
            "continuous_joint_range_rad": float(spec.continuous_range),
            **({"drive_joints": spec.drive_joints} if spec.drive_joints else {}),
            **({"contact_excludes": [list(p) for p in spec.contact_excludes]} if spec.contact_excludes else {}),
            "notes": spec.notes,
        },
        "urdf_sha256": sha256(rdir / spec.urdf),
        "robot_xml_sha256": sha256(rdir / "robot.xml"),
    }
    header = "# GENERATED by scripts/urdf_to_mjcf.py; do not edit by hand.\n"
    (rdir / "metadata.yaml").write_text(header + yaml.safe_dump(meta, sort_keys=False, allow_unicode=True))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("robot", choices=sorted(SPECS))
    args = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT / "src"))
    out = convert(args.robot)
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(out))
    print(f"wrote {out.relative_to(ROOT)}: {m.nbody} bodies, {m.njnt} joints, {m.ngeom} geoms, {m.nmesh} meshes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
