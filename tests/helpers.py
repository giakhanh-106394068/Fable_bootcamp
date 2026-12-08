"""Shared test helpers: one pick-and-place expert episode and the measured tool poses in the J6 flange frame."""
from __future__ import annotations

import mujoco
import numpy as np

from fable_robot.kinematics.transforms import OPTICAL_FLIP, wxyz_to_xyzw
from fable_robot.policies.pick_place_expert import STAGES, PickPlaceExpertPolicy
from fable_robot.runtime.inference import run_episode
from fable_robot.runtime.runner import make_loop
from fable_robot.types import Pose


def run_pick_place(env, seed: int, command: dict | None = None, on_step=None) -> dict:
    """One episode of the multistage expert through the shared loop (validator, controller)."""
    cfg = env.cfg
    policy, queue, safety = make_loop(cfg, env, PickPlaceExpertPolicy(cfg, env))
    # mỗi động tác bị giới hạn bởi max_episode_steps của task; cả episode là tổng các động tác
    r = run_episode(env, queue, safety, seed, command=command, stop_on_rejection=True, on_step=on_step,
                    max_steps=len(STAGES) * env.task.max_episode_steps)
    goal = r.task
    return {"instruction": goal["instruction"], "block": goal["target_color"], "zone": goal["drop_zone"],
            "target_index": int(goal["target_object"].split("_")[1]), "lift_m": policy.plan_info.get("lift_m"),
            "routes": policy.routes, "termination": r.termination, "error": r.error,
            "collision_steps": r.collision_steps, "rejected_actions": r.rejected_actions, "steps": r.steps,
            **r.final, "success": r.success}


def body_pose(env, name: str) -> Pose:
    b = env.sim.id_of(mujoco.mjtObj.mjOBJ_BODY, name)
    return Pose.from_matrix(env.sim.data.xpos[b].copy(), env.sim.data.xmat[b].reshape(3, 3).copy())


def j6_frame_values(env) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Measured gripper, TCP and tool-camera poses in the J6 flange frame, in the config.yaml format:
    (translation [m], quaternion [qx, qy, qz, qw]); the camera in the optical frame (x right, y down, z forward)."""
    d, cfg = env.sim.data, env.cfg
    flange = body_pose(env, cfg.robot.flange_body)

    def rel(pos, rot) -> tuple[np.ndarray, np.ndarray]:
        return flange.rot.T @ (pos - flange.pos), wxyz_to_xyzw(Pose.from_matrix(np.zeros(3), flange.rot.T @ rot).quat)

    gripper = body_pose(env, cfg.gripper.root_body)
    tcp = env.robot.tcp_pose()
    out = {"gripper2J6": rel(gripper.pos, gripper.rot), "TCP2J6": rel(tcp.pos, tcp.rot)}
    if "eih" in cfg.camera.cameras:
        cam = env.sim.id_of(mujoco.mjtObj.mjOBJ_CAMERA, "eih")
        out["cam2J6"] = rel(d.cam_xpos[cam], d.cam_xmat[cam].reshape(3, 3) @ OPTICAL_FLIP)
    return out
