"""Generic MuJoCo arm adapter: works for any robot profile."""
from __future__ import annotations

import mujoco
import numpy as np

from fable_robot.config import RobotProfile
from fable_robot.robots.base import Robot
from fable_robot.simulation.scene import TCP_SITE
from fable_robot.types import Pose, RobotState


def check_position_actuators(sim, act_ids, joint_ids, owner: str) -> None:
    m = sim.model
    for a, j in zip(act_ids, joint_ids):
        if m.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT or m.actuator_trnid[a, 0] != j:
            raise ValueError(f"{owner}: actuator {m.actuator(a).name!r} does not drive joint {m.joint(j).name!r}")
        if m.actuator_biastype[a] != mujoco.mjtBias.mjBIAS_AFFINE:
            raise ValueError(f"{owner}: actuator {m.actuator(a).name!r} must be a position actuator")


class MuJoCoRobot(Robot):
    def __init__(self, profile: RobotProfile, sim, gripper):
        self.profile, self.sim, self.gripper = profile, sim, gripper
        self.name, self.dof = profile.name, profile.dof
        m = sim.model
        self.joint_ids, self.qpos_adr, self.dof_adr = sim.joint_addresses(profile.joint_names)
        self.act_ids = np.array([sim.id_of(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in profile.actuator_names])
        check_position_actuators(sim, self.act_ids, self.joint_ids, f"robot {self.name}")
        if not np.all(m.jnt_limited[self.joint_ids]):
            raise ValueError(f"robot {self.name}: all arm joints must declare a range in the MJCF")
        self.model_limits = m.jnt_range[self.joint_ids].copy()
        self._limits = self.model_limits.copy()
        if profile.joint_limits_deg is not None:
            soft = np.deg2rad(np.asarray(profile.joint_limits_deg, dtype=np.float64))
            # giới hạn mềm chỉ được thu hẹp tầm cơ khí của model
            lo, hi = self.model_limits[:, 0], self.model_limits[:, 1]
            if np.any(soft[:, 0] < lo - 1e-3) or np.any(soft[:, 1] > hi + 1e-3):  # URDF làm tròn tới 1e-4 rad
                raise ValueError(f"robot {self.name}: joint_limits_deg must lie inside the MJCF joint ranges "
                                 f"{np.rad2deg(self.model_limits).round(1).tolist()}")
            self._limits = np.clip(soft, self.model_limits[:, :1], self.model_limits[:, 1:])  # hấp thụ sai số làm tròn độ -> rad
        self.home = np.asarray(profile.home_position, dtype=np.float64)
        if np.any(self.home < self._limits[:, 0]) or np.any(self.home > self._limits[:, 1]):
            raise ValueError(f"robot {self.name}: home_position is outside the joint limits")
        self.max_velocity = np.asarray(profile.limits.velocity_rad_s)
        self.max_acceleration = np.asarray(profile.limits.acceleration_rad_s2)
        self.limit_margin = profile.limits.joint_limit_margin_rad
        self.tcp_site_id = sim.id_of(mujoco.mjtObj.mjOBJ_SITE, TCP_SITE)
        self.base_body_id = sim.id_of(mujoco.mjtObj.mjOBJ_BODY, profile.base_body)
        self.flange_body_id = sim.id_of(mujoco.mjtObj.mjOBJ_BODY, profile.flange_body)
        bodies = sim.subtree_bodies(profile.base_body)  # tay + gripper
        self.geom_ids = np.flatnonzero(np.isin(m.geom_bodyid, list(bodies)))
        self._connected = False

    def connect(self) -> None:
        self._connected = True

    def close(self) -> None:
        self._connected = False

    def joint_limits(self) -> np.ndarray:
        return self._limits.copy()

    def tcp_pose(self) -> Pose:
        d = self.sim.data
        return Pose.from_matrix(d.site_xpos[self.tcp_site_id], d.site_xmat[self.tcp_site_id].reshape(3, 3))

    def flange_pose(self) -> Pose:
        # world frame = hệ base DH của bộ điều khiển (như pendant báo); base_link ROS của UR3e lệch 180° quanh z
        d = self.sim.data
        return Pose.from_matrix(d.xpos[self.flange_body_id], d.xmat[self.flange_body_id].reshape(3, 3))

    def read_state(self) -> RobotState:
        d = self.sim.data
        return RobotState(d.qpos[self.qpos_adr].copy(), d.qvel[self.dof_adr].copy(), self.gripper.read(),
                          self.tcp_pose(), self.sim.time())

    def send_joint_reference(self, q: np.ndarray) -> None:
        q = np.asarray(q, dtype=np.float64)
        if q.shape != (self.dof,) or not np.all(np.isfinite(q)):
            raise ValueError(f"robot {self.name}: reference must be finite with shape ({self.dof},), got {q.shape}")
        self.sim.data.ctrl[self.act_ids] = q

    def stop(self) -> None:
        self.sim.data.ctrl[self.act_ids] = self.sim.data.qpos[self.qpos_adr]

    def status(self) -> dict:
        return {"adapter": "mujoco", "connected": self._connected, "faults": [],
                "capabilities": {"joint_position_reference": True, "dof": self.dof}}

    def describe(self) -> str:
        s = self.read_state()
        lines = [f"robot={self.name} dof={self.dof} gripper={self.gripper.profile.name}"]
        for n, (lo, hi), q in zip(self.profile.joint_names, self._limits, s.q):
            lines.append(f"  {n:<20s} q={np.rad2deg(q):+8.2f} deg  limits=[{np.rad2deg(lo):+8.2f}, "
                         f"{np.rad2deg(hi):+8.2f}] deg")
        lines.append(f"  tcp pos={np.round(s.tcp.pos, 4).tolist()} m  approach={np.round(s.tcp.rot[:, 2], 3).tolist()}")
        lines.append(f"  gripper={s.gripper:.3f} (0=open, 1=closed)")
        return "\n".join(lines)
