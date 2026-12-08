"""Gripper adapter with a normalized convention: command/state 0 = open, 1 = closed."""
from __future__ import annotations

import mujoco
import numpy as np

from fable_robot.config import GripperProfile


class MuJoCoGripper:
    def __init__(self, profile: GripperProfile, sim):
        self.profile, self.sim = profile, sim
        joint_ids, self.qpos_adr, _ = sim.joint_addresses(profile.joints)
        self.act_ids = np.array([sim.id_of(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in profile.actuators])
        m = sim.model
        for a in self.act_ids:  # actuator khớp hoặc gân (gripper cơ cấu thanh), luôn kiểu vị trí
            on_joint = m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and m.actuator_trnid[a, 0] in joint_ids
            if not (on_joint or m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_TENDON):
                raise ValueError(f"gripper {profile.name}: actuator {m.actuator(a).name!r} "
                                 f"drives none of {profile.joints}")
            if m.actuator_biastype[a] != mujoco.mjtBias.mjBIAS_AFFINE:
                raise ValueError(f"gripper {profile.name}: actuator {m.actuator(a).name!r} must be position-like")
        self.open_ctrl, self.closed_ctrl = profile.open_ctrl, profile.closed_ctrl
        self.open_pos = profile.open_ctrl if profile.open_position is None else profile.open_position
        self.closed_pos = profile.closed_ctrl if profile.closed_position is None else profile.closed_position

    def to_ctrl(self, command: float) -> float:
        return self.open_ctrl + command * (self.closed_ctrl - self.open_ctrl)

    def command(self, value: float) -> None:
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"gripper {self.profile.name}: command {value} outside [0, 1]")
        self.sim.data.ctrl[self.act_ids] = self.to_ctrl(value)

    def commanded(self) -> float:
        """Normalized command currently applied to the actuators (0 = open, 1 = closed)."""
        ctrl = float(np.mean(self.sim.data.ctrl[self.act_ids]))
        return float(np.clip((ctrl - self.open_ctrl) / (self.closed_ctrl - self.open_ctrl), 0.0, 1.0))

    def read(self) -> float:
        q = float(np.mean(self.sim.data.qpos[self.qpos_adr]))
        return float(np.clip((q - self.open_pos) / (self.closed_pos - self.open_pos), 0.0, 1.0))

    def set_state(self, value: float) -> None:
        """Simulation reset only: place the listed joints and the reference at ``value`` (other
        linkage joints are left to the model's equality constraints)."""
        self.sim.data.qpos[self.qpos_adr] = self.open_pos + value * (self.closed_pos - self.open_pos)
        self.sim.data.ctrl[self.act_ids] = self.to_ctrl(value)


class RigidTool:
    """Tool without actuators (a rigid hand): it cannot close, so its command and state stay 0 (open)."""

    def __init__(self, profile: GripperProfile, sim):
        self.profile, self.sim = profile, sim
        self.act_ids = np.zeros(0, dtype=int)

    def _check(self, value: float) -> None:
        if value != 0.0:
            raise ValueError(f"gripper {self.profile.name} is a rigid tool: it cannot close (command {value})")

    def to_ctrl(self, command: float) -> float:
        self._check(command)
        return 0.0

    def command(self, value: float) -> None:
        self._check(value)

    def commanded(self) -> float:
        return 0.0

    def read(self) -> float:
        return 0.0

    def set_state(self, value: float) -> None:
        self._check(value)


def create_gripper(profile: GripperProfile, sim):
    """Actuated gripper, or a rigid tool when the profile lists no actuators."""
    return MuJoCoGripper(profile, sim) if profile.actuators else RigidTool(profile, sim)
