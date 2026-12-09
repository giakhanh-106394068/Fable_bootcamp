"""Convert raw robot observations (RGB/RGB-D images + joint states) into normalized numeric features for ML training
and rule-based control on the Arduino UNO Q.

Pure stdlib + numpy only (no fable_robot or MuJoCo), matching edge/README.md rules.
"""
from __future__ import annotations

import math

import numpy as np

from edge.perception import CameraModel, classify, components, detect_blocks

UR3E_DOF = 6
UR3E_JOINT_LIMITS_DEG: tuple[tuple[float, float], ...] = (
    (-360.0, 360.0),
    (-360.0, 360.0),
    (-180.0, 180.0),
    (-360.0, 360.0),
    (-360.0, 360.0),
    (-360.0, 360.0),
)
UR3E_JOINT_LIMITS_RAD = np.deg2rad(np.asarray(UR3E_JOINT_LIMITS_DEG, dtype=np.float64))
UR3E_VEL_LIMITS_RAD_S = np.asarray(
    [math.pi, math.pi, math.pi, 2.0 * math.pi, 2.0 * math.pi, 2.0 * math.pi],
    dtype=np.float64,
)
DEFAULT_COLORS = ["red", "green", "blue"]


def _finite_array(values, length: int, name: str) -> np.ndarray:
    if not isinstance(values, (list, tuple, np.ndarray)) or len(values) != length:
        raise ValueError(f"{name} must be a list of {length} finite numbers")
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise ValueError(f"{name} must contain numbers only")
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite numbers")
    return arr


def validate_robot_state(robot: dict, dof: int = UR3E_DOF) -> dict:
    """Validate and normalize a robot telemetry dictionary."""
    if not isinstance(robot, dict):
        raise ValueError("meta.robot must be a JSON object")
    q_rad = _finite_array(robot.get("q_rad"), dof, "robot.q_rad")
    dq_raw = robot.get("dq_rad_s")
    dq_rad_s = np.zeros(dof, dtype=np.float64) if dq_raw is None else _finite_array(dq_raw, dof, "robot.dq_rad_s")

    gripper_raw = robot.get("gripper", 0.0)
    if isinstance(gripper_raw, bool) or not isinstance(gripper_raw, (int, float, np.integer, np.floating)):
        raise ValueError("robot.gripper must be a finite number in [0, 1]")
    gripper = float(gripper_raw)
    if not np.isfinite(gripper) or not (0.0 <= gripper <= 1.0):
        raise ValueError("robot.gripper must be in [0, 1]")

    tcp_raw = robot.get("tcp_pose")
    if tcp_raw is None:
        tcp_pos_m = np.zeros(3, dtype=np.float64)
        tcp_quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    elif isinstance(tcp_raw, (list, tuple, np.ndarray)) and len(tcp_raw) == 7:
        tcp = _finite_array(tcp_raw, 7, "robot.tcp_pose")
        tcp_pos_m, tcp_quat_wxyz = tcp[:3], tcp[3:]
    elif isinstance(tcp_raw, (list, tuple, np.ndarray)) and len(tcp_raw) == 3:
        tcp_pos_m = _finite_array(tcp_raw, 3, "robot.tcp_pose")
        tcp_quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    else:
        raise ValueError("robot.tcp_pose must have length 3 [x,y,z] or 7 [x,y,z,qw,qx,qy,qz]")

    return {
        "q_rad": q_rad,
        "dq_rad_s": dq_rad_s,
        "gripper": gripper,
        "tcp_pos_m": tcp_pos_m,
        "tcp_quat_wxyz": tcp_quat_wxyz,
    }


def featurize_robot(robot_state: dict) -> tuple[dict, list[str], list[float]]:
    """Convert joint angles, velocities, gripper and TCP pose into normalized numeric training features."""
    q = robot_state["q_rad"]
    dq = robot_state["dq_rad_s"]
    lo, hi = UR3E_JOINT_LIMITS_RAD[:, 0], UR3E_JOINT_LIMITS_RAD[:, 1]
    span = hi - lo
    q_norm = np.clip(2.0 * (q - lo) / span - 1.0, -1.0, 1.0)
    q_sin = np.sin(q)
    q_cos = np.cos(q)
    dq_norm = np.clip(dq / UR3E_VEL_LIMITS_RAD_S, -1.0, 1.0)
    gripper = float(robot_state["gripper"])
    tcp_pos = robot_state["tcp_pos_m"]
    tcp_quat = robot_state["tcp_quat_wxyz"]

    names: list[str] = []
    values: list[float] = []
    for prefix, vec in (("q_norm", q_norm), ("q_sin", q_sin), ("q_cos", q_cos), ("dq_norm", dq_norm)):
        for i, val in enumerate(vec):
            names.append(f"{prefix}_{i}")
            values.append(float(val))
    names.append("gripper")
    values.append(gripper)
    for axis, val in zip(("x", "y", "z"), tcp_pos):
        names.append(f"tcp_{axis}_m")
        values.append(float(val))

    summary = {
        "q_rad": [float(v) for v in q],
        "q_deg": [float(v) for v in np.degrees(q)],
        "q_norm": [float(v) for v in q_norm],
        "q_sin": [float(v) for v in q_sin],
        "q_cos": [float(v) for v in q_cos],
        "dq_rad_s": [float(v) for v in dq],
        "dq_norm": [float(v) for v in dq_norm],
        "gripper": gripper,
        "tcp_pos_m": [float(v) for v in tcp_pos],
        "tcp_quat_wxyz": [float(v) for v in tcp_quat],
    }
    return summary, names, values


def detect_rgb_objects(rgb: np.ndarray, colors: list[str], *, min_pixels: int = 25) -> dict[str, dict]:
    """2D color-blob detection on an RGB image (works without depth or camera extrinsics)."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"rgb must have shape (H, W, 3), got {rgb.shape}")
    h, w, _ = rgb.shape
    total_pixels = float(h * w)
    labels = classify(rgb, colors)
    out: dict[str, dict] = {}
    for idx, color in enumerate(colors):
        mask = labels == idx
        blobs = [b for b in components(mask) if len(b) >= min_pixels]
        if not blobs:
            out[color] = {
                "detected": False,
                "blob_count": 0,
                "pixels": 0,
                "area_ratio": 0.0,
                "cx_norm": 0.0,
                "cy_norm": 0.0,
                "w_norm": 0.0,
                "h_norm": 0.0,
            }
            continue
        largest = max(blobs, key=len)
        rows, cols = largest[:, 0], largest[:, 1]
        r_min, r_max = int(rows.min()), int(rows.max())
        c_min, c_max = int(cols.min()), int(cols.max())
        out[color] = {
            "detected": True,
            "blob_count": len(blobs),
            "pixels": int(len(largest)),
            "area_ratio": float(len(largest) / total_pixels),
            "cx_norm": float((cols.mean() + 0.5) / w),
            "cy_norm": float((rows.mean() + 0.5) / h),
            "w_norm": float((c_max - c_min + 1) / w),
            "h_norm": float((r_max - r_min + 1) / h),
        }
    return out


def featurize_vision(
    rgb: np.ndarray,
    colors: list[str],
    *,
    depth: np.ndarray | None = None,
    camera: dict | None = None,
    scene: dict | None = None,
    min_pixels: int = 25,
) -> tuple[dict, list[str], list[float]]:
    """Extract numeric visual features from RGB (always) and 3D world poses when depth + calibration are supplied."""
    objects_2d = detect_rgb_objects(rgb, colors, min_pixels=min_pixels)
    mean_rgb = rgb.mean(axis=(0, 1)) / 255.0

    objects_world: list[dict] = []
    world_by_color: dict[str, dict] = {}
    mode = "rgb_only"
    if (
        depth is not None
        and isinstance(camera, dict)
        and isinstance(scene, dict)
        and "world_T_cam" in camera
        and "block_size_m" in scene
        and "surface_z_m" in scene
    ):
        mode = "rgbd"
        cam_model = CameraModel(
            float(camera["fx"]),
            float(camera["fy"]),
            float(camera["cx"]),
            float(camera["cy"]),
            float(camera["depth_unit_m"]),
            np.asarray(camera["world_T_cam"], dtype=np.float64),
        )
        detections = detect_blocks(
            rgb,
            depth,
            cam_model,
            colors=colors,
            block_size_m=scene["block_size_m"],
            surface_z_m=float(scene["surface_z_m"]),
            min_pixels=max(min_pixels, 30),
        )
        for d in detections:
            entry = {
                "color": d.color,
                "position_m": [float(v) for v in d.position_m],
                "yaw_rad": float(d.yaw_rad),
                "pixels": int(d.pixels),
                "top_pixels": int(d.top_pixels),
                "extent_m": [float(v) for v in d.extent_m],
                "color_share": float(d.color_share),
            }
            objects_world.append(entry)
            if d.color not in world_by_color:
                world_by_color[d.color] = entry

    names: list[str] = ["img_mean_r", "img_mean_g", "img_mean_b"]
    values: list[float] = [float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])]
    for color in colors:
        d2 = objects_2d[color]
        names.extend([
            f"obj_{color}_detected",
            f"obj_{color}_area_ratio",
            f"obj_{color}_cx_norm",
            f"obj_{color}_cy_norm",
            f"obj_{color}_w_norm",
            f"obj_{color}_h_norm",
        ])
        values.extend([
            1.0 if d2["detected"] else 0.0,
            float(d2["area_ratio"]),
            float(d2["cx_norm"]),
            float(d2["cy_norm"]),
            float(d2["w_norm"]),
            float(d2["h_norm"]),
        ])
        w_obj = world_by_color.get(color)
        names.extend([
            f"obj_{color}_world_detected",
            f"obj_{color}_world_x_m",
            f"obj_{color}_world_y_m",
            f"obj_{color}_world_z_m",
            f"obj_{color}_world_yaw_rad",
        ])
        if w_obj is not None:
            values.extend([1.0, *w_obj["position_m"], w_obj["yaw_rad"]])
        else:
            values.extend([0.0, 0.0, 0.0, 0.0, 0.0])

    vision = {
        "mode": mode,
        "image_shape": list(rgb.shape),
        "mean_rgb_norm": [float(v) for v in mean_rgb],
        "objects_2d": objects_2d,
        "objects_world": objects_world,
    }
    return vision, names, values


def parse_target(meta: dict, dof: int = UR3E_DOF) -> dict | None:
    """Validate optional supervision target (next joint/gripper action or label) for training."""
    target = meta.get("target")
    if target is None:
        return None
    if not isinstance(target, dict):
        raise ValueError("meta.target must be a JSON object")
    out: dict = {}
    if "action" in target and target["action"] is not None:
        act = _finite_array(target["action"], dof + 1, "target.action")
        out["action"] = [float(v) for v in act]
    if "label" in target and target["label"] is not None:
        out["label"] = str(target["label"])
    if "target_color" in target and target["target_color"] is not None:
        out["target_color"] = str(target["target_color"])
    if "target_zone" in target and target["target_zone"] is not None:
        out["target_zone"] = str(target["target_zone"])
    return out or None


def build_training_sample(rgb: np.ndarray, meta: dict, depth: np.ndarray | None = None) -> dict:
    """Convert one robot observation (RGB[/D] + joint state) into a structured numeric sample."""
    robot_state = validate_robot_state(meta["robot"])
    scene = meta.get("scene") if isinstance(meta.get("scene"), dict) else {}
    colors = list(scene.get("colors") or DEFAULT_COLORS)
    camera = meta.get("camera") if isinstance(meta.get("camera"), dict) else None

    robot_summary, r_names, r_vals = featurize_robot(robot_state)
    vision_summary, v_names, v_vals = featurize_vision(
        rgb,
        colors,
        depth=depth,
        camera=camera,
        scene=scene,
    )
    target = parse_target(meta)

    return {
        "api_version": str(meta.get("api_version", "0")),
        "request_id": meta.get("request_id"),
        "episode_id": str(meta.get("episode_id") or "default"),
        "step": int(meta.get("step") or 0),
        "timestamp_s": float(meta.get("timestamp_s") or 0.0),
        "colors": colors,
        "feature_names": r_names + v_names,
        "feature_vector": r_vals + v_vals,
        "robot": robot_summary,
        "vision": vision_summary,
        "target": target,
    }
