"""Rule-based object recognition & robot control response for the Arduino UNO Q edge service.

Takes the numeric features produced by ``edge/features.py`` and outputs deterministic robot control commands
(visual-servoing joint deltas, clamped joint targets, gripper command, 3D pre-grasp target when depth is present,
and a compact MCU signal for Arduino App Lab / STM32). Pure stdlib + numpy.
"""
from __future__ import annotations

import re

import numpy as np

from edge.features import UR3E_JOINT_LIMITS_RAD

ALIGN_TOL_NORM = 0.05
GRASP_AREA_THRESHOLD = 0.08
KP_PAN_RAD = 0.25
KP_TILT_RAD = 0.20
MAX_STEP_RAD = 0.08
DEFAULT_PREGRASP_OFFSET_M = 0.10


def parse_instruction_keywords(
    instruction: str | None,
    colors: list[str],
    zones: list[str] | None = None,
) -> tuple[str | None, str | None]:
    """Extract (target_color, target_zone) from a simple English command using scene vocabulary."""
    if not isinstance(instruction, str) or not instruction.strip():
        return None, None
    text = instruction.lower()
    color_map = {c.lower(): c for c in colors}
    zone_map = {z.lower(): z for z in (zones or ())}

    found_zone = None
    search_text = text
    if zone_map:
        zone_match = re.search(r"\b(?:in|to|into|onto)\s+(?:the\s+)?([a-z0-9_]+)\s+zone\b", text)
        if zone_match and zone_match.group(1) in zone_map:
            found_zone = zone_map[zone_match.group(1)]
            # Remove the matched zone phrase so its colour word is not mistaken for the target block.
            search_text = text[:zone_match.start()] + " " + text[zone_match.end():]

    found_color = None
    block_match = re.search(r"\b([a-z0-9_]+)\s+block\b", search_text)
    if block_match and block_match.group(1) in color_map:
        found_color = color_map[block_match.group(1)]
    else:
        earliest: tuple[int, str] | None = None
        for c_low, c_orig in color_map.items():
            m = re.search(rf"\b{re.escape(c_low)}\b", search_text)
            if m and (earliest is None or m.start() < earliest[0]):
                earliest = (m.start(), c_orig)
        if earliest is not None:
            found_color = earliest[1]

    if found_zone is None and zone_map:
        for z_low, z_orig in zone_map.items():
            if z_orig != found_color and re.search(rf"\b{re.escape(z_low)}\b", text):
                found_zone = z_orig
                break
    return found_color, found_zone


def decide_rule_based(sample: dict, meta: dict | None = None) -> dict:
    """Compute a deterministic rule-based object recognition + robot control response from a featurized sample."""
    meta = meta if isinstance(meta, dict) else {}
    scene = meta.get("scene") if isinstance(meta.get("scene"), dict) else {}
    colors = list(sample.get("colors") or scene.get("colors") or [])
    zones = list(scene.get("zones") or colors)

    target_meta = meta.get("target") if isinstance(meta.get("target"), dict) else {}
    target_color = meta.get("target_color") or target_meta.get("target_color")
    target_zone = meta.get("target_zone") or target_meta.get("target_zone")
    if target_color is None or target_zone is None:
        inst_color, inst_zone = parse_instruction_keywords(meta.get("instruction"), colors, zones)
        target_color = target_color or inst_color
        target_zone = target_zone or inst_zone

    objects_2d = sample["vision"]["objects_2d"]
    objects_world = sample["vision"]["objects_world"]

    detected_colors = [c for c, info in objects_2d.items() if info["detected"]]
    if target_color is None and detected_colors:
        target_color = max(detected_colors, key=lambda c: objects_2d[c]["area_ratio"])

    q_rad = np.asarray(sample["robot"]["q_rad"], dtype=np.float64)
    delta = np.zeros_like(q_rad)

    obj_2d = objects_2d.get(target_color) if target_color else None
    obj_world = next((o for o in objects_world if o["color"] == target_color), None) if target_color else None

    if obj_2d is None or not obj_2d["detected"]:
        status = "no_target_detected"
        dx_norm, dy_norm = 0.0, 0.0
        aligned = False
        gripper_cmd = 0.0
        target_object = None
    else:
        dx_norm = float(obj_2d["cx_norm"] - 0.5)
        dy_norm = float(obj_2d["cy_norm"] - 0.5)
        aligned = abs(dx_norm) <= ALIGN_TOL_NORM and abs(dy_norm) <= ALIGN_TOL_NORM
        if not aligned:
            delta[0] = float(np.clip(-KP_PAN_RAD * dx_norm, -MAX_STEP_RAD, MAX_STEP_RAD))
            delta[1] = float(np.clip(KP_TILT_RAD * dy_norm, -MAX_STEP_RAD, MAX_STEP_RAD))
            status = "tracking"
            gripper_cmd = 0.0
        elif obj_2d["area_ratio"] >= GRASP_AREA_THRESHOLD:
            status = "ready_to_grasp"
            gripper_cmd = 1.0
        else:
            status = "aligned"
            gripper_cmd = 0.0

        target_object = {
            "color": target_color,
            "cx_norm": float(obj_2d["cx_norm"]),
            "cy_norm": float(obj_2d["cy_norm"]),
            "area_ratio": float(obj_2d["area_ratio"]),
            "pixels": int(obj_2d["pixels"]),
            "world_pose_m": obj_world["position_m"] if obj_world else None,
            "world_yaw_rad": obj_world["yaw_rad"] if obj_world else None,
        }

    q_target = np.clip(q_rad + delta, UR3E_JOINT_LIMITS_RAD[:, 0], UR3E_JOINT_LIMITS_RAD[:, 1])

    cartesian_target = None
    if obj_world is not None:
        pos = obj_world["position_m"]
        offset = float(meta.get("pregrasp_offset_m", DEFAULT_PREGRASP_OFFSET_M))
        cartesian_target = {
            "frame": "world",
            "pregrasp_pos_m": [float(pos[0]), float(pos[1]), float(pos[2] + offset)],
            "grasp_pos_m": [float(v) for v in pos],
            "yaw_rad": float(obj_world["yaw_rad"]),
        }

    plan_steps = (
        [{"color": target_color, "zone": target_zone}]
        if target_color and target_zone and target_color in colors and target_zone in zones
        else []
    )

    return {
        "policy": "rule_based_v1",
        "status": status,
        "detected_colors": detected_colors,
        "target_color": target_color,
        "target_zone": target_zone,
        "target_object": target_object,
        "visual_servo_error": {
            "dx_norm": dx_norm,
            "dy_norm": dy_norm,
            "aligned": aligned,
            "tolerance_norm": ALIGN_TOL_NORM,
        },
        "joint_delta_rad": [float(v) for v in delta],
        "q_target_rad": [float(v) for v in q_target],
        "gripper_cmd": float(gripper_cmd),
        "cartesian_target": cartesian_target,
        "plan_steps": plan_steps,
        "mcu_signal": {
            "state": status,
            "led_color": target_color if target_object is not None else "none",
            "aligned": aligned,
            "gripper_pwm": int(round(gripper_cmd * 255)),
            "servo_dx_pct": int(round(dx_norm * 100)),
            "servo_dy_pct": int(round(dy_norm * 100)),
        },
    }
