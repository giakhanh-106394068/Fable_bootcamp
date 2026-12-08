"""Builds the run's MuJoCo model from profiles: tabletop scene + robot arm + gripper on the flange
+ TCP site + configured cameras + task objects. Nothing robot-specific is hard-coded here."""
from __future__ import annotations

import mujoco
import numpy as np

from fable_robot.config import CameraProfile, RunConfig, TableProfile, WorkspaceProfile, depth_fovy_deg, resolve_path
from fable_robot.kinematics.transforms import (OPTICAL_FLIP, compose, invert, look_at_xyaxes, mat_to_quat, quat_to_mat,
                                             xyzw_to_wxyz)
from fable_robot.simulation.randomizer import COLORS, table_layout

TCP_SITE = "tcp"
OBSTACLE_RGBA = [0.6, 0.64, 0.7, 1.0]  # xám của vật cản không khai báo màu
# bầu trời, sàn ô vuông (material groundplane) và đèn của mọi cảnh, kể cả cảnh xem model tests/check_robot_model.py
ASSETS_XML = """  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.35 0.45 0.6" rgb2="0 0 0" width="512" height="512"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.25 0.27 0.30"
             rgb2="0.20 0.22 0.25" markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5"/>
  </asset>"""
LIGHTS_XML = """    <light pos="0 0 2.5" dir="0 0 -1" directional="true"/>
    <light pos="-1 1 2" dir="0.4 -0.4 -1" diffuse="0.3 0.3 0.3"/>"""


def depth_name(key: str) -> str:
    return f"{key}_depth"


def place_zone_name(color: str) -> str:
    """Geom name of the drop zone of ``color``."""
    return f"place_zone_{color}"


def _fmt(values) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)


def front_camera_pose(c: CameraProfile, ws: WorkspaceProfile, with_place_area: bool = False):
    """World camera position and look-at point framing the workspace, the robot base (origin) and, when the
    scene has drop zones, the place area."""
    xs, ys = [0.0, *ws.x], [0.0, *ws.y]
    if with_place_area:
        xs, ys = xs + list(ws.place_x), ys + list(ws.place_y)
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2, ws.surface_height_m + c.target_height_m])
    half_diag = 0.5 * np.hypot(x1 - x0, y1 - y0)
    dist = c.distance_scale * half_diag / np.tan(np.deg2rad(c.fovy_deg) / 2)
    az, el = np.deg2rad(c.azimuth_deg), np.deg2rad(c.elevation_deg)
    pos = centre + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    return pos, centre


def scene_xml(cfg: RunConfig, objects_xml: str) -> str:
    ph, sim, cam = cfg.scene.physics, cfg.simulator, cfg.camera
    world_cams = []
    for key, c in cam.cameras.items():
        if c.mount == "world":
            pos, look = front_camera_pose(c, cfg.robot.workspace, with_place_area=bool(cfg.scene.place_zones))
            xy = _fmt(look_at_xyaxes(pos, look))
            world_cams.append(f'    <camera name="{key}" pos="{_fmt(pos)}" xyaxes="{xy}" fovy="{c.fovy_deg}"/>')
            if c.depth is not None:
                world_cams.append(f'    <camera name="{depth_name(key)}" pos="{_fmt(pos)}" xyaxes="{xy}" '
                                  f'fovy="{depth_fovy_deg(c)}"/>')
    z = cfg.robot.workspace.surface_height_m
    support = _support_xml(cfg, z)
    return f"""<mujoco model="{cfg.robot.name}_{cfg.gripper.name}_{cfg.scene.name}">
  <compiler angle="radian"/>
  <option timestep="{ph.timestep_s}" integrator="{ph.integrator}" cone="{ph.cone}" impratio="{ph.impratio}"/>
  <visual>
    <global offwidth="{sim.offscreen_width}" offheight="{sim.offscreen_height}"/>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
  </visual>
{ASSETS_XML}
  <worldbody>
{LIGHTS_XML}
{support}
{chr(10).join(world_cams)}
{objects_xml}
  </worldbody>
</mujoco>
"""


def table_xml(t: TableProfile, z: float) -> list[str]:
    """Floor plane, table top (geom "surface", top face at `z`) and four legs, as MJCF geom lines."""
    half = np.asarray(t.size_m) / 2
    cx, cy = t.center_m
    floor_z = z - t.height_m
    lines = [f'    <geom name="floor" type="plane" pos="0 0 {floor_z}" size="0 0 0.05" material="groundplane"/>',
             f'    <geom name="surface" type="box" pos="{cx} {cy} {z - t.thickness_m / 2}" '
             f'size="{half[0]} {half[1]} {t.thickness_m / 2}" rgba="{_fmt(t.rgba)}"/>']
    leg_h = (t.height_m - t.thickness_m) / 2
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        lx, ly = cx + sx * (half[0] - t.leg_size_m), cy + sy * (half[1] - t.leg_size_m)
        lines.append(f'    <geom name="table_leg_{i}" type="box" pos="{lx} {ly} {z - t.thickness_m - leg_h}" '
                     f'size="{t.leg_size_m / 2} {t.leg_size_m / 2} {leg_h}" rgba="{_fmt(t.rgba)}"/>')
    return lines


def _support_xml(cfg: RunConfig, z: float) -> str:
    """The support surface: an infinite plane at `z`, or a table whose top is at `z` (a table-mounted robot stands
    on it, a floor-standing one in front of it) with the floor below, the obstacles and divider wall, plus the
    drop zones (visual only: pads, no collision)."""
    sc, ws = cfg.scene, cfg.robot.workspace
    t = sc.table
    if t is None:
        lines = [f'    <geom name="surface" type="plane" pos="0 0 {z}" size="0 0 0.05" material="groundplane"/>']
    else:
        lines = table_xml(t, z)
    layout = table_layout(sc, ws)
    for ob in layout.obstacles:
        rgba = OBSTACLE_RGBA if ob.rgba is None else ob.rgba
        lines.append(f'    <geom name="obstacle_{ob.name}" type="{ob.type}" pos="{_fmt(ob.position_m)}" '
                     f'quat="{_fmt(ob.quat_wxyz)}" size="{_fmt(np.asarray(ob.size_m) / 2)}" rgba="{_fmt(rgba)}"/>')
    for color, centre, size in layout.zones:
        rgba = list(COLORS[color][:3]) + [0.55]
        lines.append(f'    <geom name="{place_zone_name(color)}" type="box" pos="{centre[0]} {centre[1]} {z + 0.0005}" '
                     f'size="{size[0] / 2} {size[1] / 2} 0.0005" rgba="{_fmt(rgba)}" contype="0" conaffinity="0"/>')
    return "\n".join(lines)


def _apply_gains(spec: mujoco.MjSpec, cfg: RunConfig) -> None:
    g = cfg.robot.gains
    for name, kp, f in zip(cfg.robot.actuator_names, g.kp, g.force_limit):
        act = spec.actuator(name)
        if act is None:
            raise ValueError(f"robot {cfg.robot.name}: actuator {name!r} not in {cfg.robot.model_path}")
        if g.damping_ratio > 0:
            act.set_to_position(kp=kp, dampratio=g.damping_ratio)
        else:
            act.set_to_position(kp=kp)
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.forcerange = [-f, f]


def _bar(body, name: str, start, end, width: float, thickness: float, **kw) -> None:
    """Box from ``start`` to ``end`` (body frame); its width lies along the body x axis as far as possible."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    if np.linalg.norm(end - start) < 1e-4:  # camera trên trục tool hoặc ở tấm: không có gì để nối
        return
    z = (end - start) / np.linalg.norm(end - start)
    x = np.array([1.0, 0.0, 0.0]) - z[0] * z  # x của body trực giao với thanh
    x /= np.linalg.norm(x)
    rot = np.column_stack([x, np.cross(z, x), z])
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=(start + end) / 2, quat=mat_to_quat(rot),
                  size=[width / 2, thickness / 2, np.linalg.norm(end - start) / 2], **kw)


def _add_bracket(spec: mujoco.MjSpec, flange, b, back: np.ndarray, housing_body: str) -> None:
    """Plate on the flange face (z in [0, t]) + tab along the plate to below the housing + arm up to the
    housing's back point; all on the flange body (rigid with the gripper)."""
    t = b.plate_thickness_m
    corner = np.array([back[0], back[1], t / 2])
    kw = dict(density=b.density_kg_m3, rgba=b.rgba)
    flange.add_geom(name="bracket_plate", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, t / 2],
                    size=[b.plate_radius_m, t / 2, 0], **kw)
    _bar(flange, "bracket_tab", [0, 0, t / 2], corner + [0, np.sign(back[1]) * b.arm_thickness_m / 2, 0],
         b.arm_width_m, t, **kw)
    _bar(flange, "bracket_arm", corner, back, b.arm_width_m, b.arm_thickness_m, **kw)
    spec.add_exclude(bodyname1=flange.name, bodyname2=housing_body)  # bắt bu lông với nhau


def _norm_quat(q) -> np.ndarray:
    q = np.asarray(q, float)
    return q / np.linalg.norm(q)


def resolve_tool_poses(cfg: RunConfig, root_pos, root_quat) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Gripper root, TCP and tool-camera poses in the flange frame (pos, wxyz quat; cameras in MuJoCo axes).

    Defaults come from the profiles (bracket plate + gripper mount + vendor root offset, TCP in the gripper
    profile, camera relative to the default TCP); each `J6_frames` entry replaces only its own item."""
    g, fr = cfg.gripper, cfg.J6_frames
    plate = next((c.bracket.plate_thickness_m for c in cfg.camera.cameras.values() if c.bracket is not None), 0.0)
    mount = compose([0.0, 0.0, plate], [1.0, 0.0, 0.0, 0.0], g.mount_pos, g.mount_quat)
    gripper = compose(*mount, root_pos, root_quat)
    tcp = compose(*gripper, g.tcp_pos, g.tcp_quat)
    poses = {"gripper": gripper, "tcp": tcp}
    for key, c in cfg.camera.cameras.items():
        if c.mount == "tool":
            poses[key] = compose(*tcp, c.pos, c.quat)  # pose trong profile cho trong hệ TCP mặc định

    def replace(name: str, t, q, optical: bool = False) -> None:
        pos, quat = poses[name]
        if t:
            pos = np.asarray(t, float)
        if q:
            quat = _norm_quat(xyzw_to_wxyz(q))
            if optical:
                quat = mat_to_quat(quat_to_mat(quat) @ OPTICAL_FLIP)
        poses[name] = (pos, quat)

    replace("gripper", fr.t_gripper2J6, fr.q_gripper2J6)
    replace("tcp", fr.t_TCP2J6, fr.q_TCP2J6)
    if fr.t_cam2J6 or fr.q_cam2J6:
        replace("eih", fr.t_cam2J6, fr.q_cam2J6, optical=True)
    return poses


def build_model(cfg: RunConfig, objects_xml: str) -> tuple[mujoco.MjModel, str]:
    """Return the compiled model and its full MJCF (saved with each run for reproducibility)."""
    r, g = cfg.robot, cfg.gripper
    spec = mujoco.MjSpec.from_string(scene_xml(cfg, objects_xml))
    robot = mujoco.MjSpec.from_file(str(resolve_path(r.model_path)))
    spec.attach(robot, frame=spec.worldbody.add_frame(), prefix="")

    flange = spec.body(r.flange_body)
    if flange is None:
        raise ValueError(f"robot {r.name}: flange_body {r.flange_body!r} not in {r.model_path}")
    if g.model_path is None:  # tool là link cuối của tay (bàn tay cứng): TCP và camera gắn thẳng trên flange
        root = flange
        poses = resolve_tool_poses(cfg, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
    else:
        gripper = mujoco.MjSpec.from_file(str(resolve_path(g.model_path)))
        mount = flange.add_frame()
        spec.attach(gripper, frame=mount, prefix=g.prefix)
        root = spec.body(g.root_body)
        if root is None:
            raise ValueError(f"gripper {g.name}: root_body {g.root_body!r} not in {g.model_path}")
        poses = resolve_tool_poses(cfg, root.pos, root.quat)
        # đặt frame attach để body gốc gripper nằm đúng pose của nó trong hệ flange
        mount.pos, mount.quat = compose(*poses["gripper"], *invert(root.pos, root.quat))
        # gripper chạm flange (và link mang nó) theo thiết kế
        for body in {r.flange_body, flange.parent.name}:
            if body:
                spec.add_exclude(bodyname1=body, bodyname2=g.root_body)
    to_root = invert(*poses["gripper"])  # hệ flange -> hệ body gốc gripper

    tcp_pos, tcp_quat = compose(*to_root, *poses["tcp"])
    root.add_site(name=TCP_SITE, pos=tcp_pos, quat=tcp_quat, size=[0.006, 0.006, 0.006], rgba=[1, 0.5, 0, 1], group=3)
    for key, c in cfg.camera.cameras.items():
        if c.mount == "tool":
            pos, quat = compose(*to_root, *poses[key])
            root.add_camera(name=key, pos=pos, quat=quat, fovy=c.fovy_deg)
            if c.depth is not None:
                root.add_camera(name=depth_name(key), pos=pos, quat=quat, fovy=depth_fovy_deg(c))
            if c.housing is not None:  # gắn cứng vào gripper; va chạm như phần còn lại của tool
                h = c.housing
                hpos, hquat = compose(pos, quat, h.pos, h.quat)
                prefix = h.prefix or f"{key}_"
                spec.attach(mujoco.MjSpec.from_file(str(resolve_path(h.model_path))),
                            frame=root.add_frame(pos=hpos, quat=hquat), prefix=prefix)
                if c.bracket is not None:
                    back = compose(*compose(*poses["gripper"], hpos, hquat), h.back_point, [1, 0, 0, 0])[0]
                    _add_bracket(spec, flange, c.bracket, back, prefix + h.root_body)
    # payload của tool được bù như payload cấu hình trên controller thật
    # (MJCF tool của hãng như Menagerie không đặt gravcomp; MJCF của tay thì có)
    for body in [root, *root.find_all(mujoco.mjtObj.mjOBJ_BODY)]:
        body.gravcomp = 1.0
    _apply_gains(spec, cfg)
    model = spec.compile()
    return model, spec.to_xml()
