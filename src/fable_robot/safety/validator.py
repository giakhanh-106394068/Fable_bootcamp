"""Independent action validation, separate from the policy and planner. Unsafe or stale actions are
rejected, never clipped: the robot holds its last accepted reference and the caller decides
whether to stop the episode."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from fable_robot.config import SafetyProfile
from fable_robot.planning.trajectory import interpolate


@dataclass
class Verdict:
    ok: bool
    reason: str = ""


class SafetyValidator:
    def __init__(self, robot, kinematics, collision, safety: SafetyProfile, rate_hz: float,
                 *, min_clearance_m: float | None = None):
        self.robot, self.kin, self.collision, self.cfg = robot, kinematics, collision, safety
        lim = robot.joint_limits()
        self.lo, self.hi = lim[:, 0] + robot.limit_margin, lim[:, 1] - robot.limit_margin
        self.dt = 1.0 / rate_hz
        self.vmax, self.amax = robot.max_velocity, robot.max_acceleration
        self.min_clearance_m = min_clearance_m
        self.surface_z = robot.profile.workspace.surface_height_m  # sàn TCP tính từ mặt làm việc
        self.gripper_max = 1.0 if robot.gripper.profile.actuators else 0.0  # tool cứng chỉ nhận lệnh 0 (mở)
        self._defaults = (safety, collision, min_clearance_m)
        self.stats: Counter = Counter()
        self.last: np.ndarray | None = None
        self.last_vel = np.zeros(robot.dof)

    def reset(self, gripper: float | None = None) -> None:
        """Start from the measured state and the run's default checks; call at every episode start. ``gripper``
        replaces the measured opening as the held command (holding a block must not loosen the grasp)."""
        self.cfg, self.collision, self.min_clearance_m = self._defaults
        s = self.robot.read_state()
        self.last = np.concatenate([s.q, [s.gripper if gripper is None else gripper]])
        self.last_vel = np.zeros(self.robot.dof)
        self.stats.clear()

    def configure(self, safety: SafetyProfile, collision, min_clearance_m: float | None) -> None:
        """Switch the checks for one task stage; the last accepted reference and velocity are kept."""
        self.cfg, self.collision, self.min_clearance_m = safety, collision, min_clearance_m

    def hold_action(self) -> np.ndarray:
        return self.last.astype(np.float32)

    def register_hold(self) -> None:
        """The last accepted reference is being held: commanded velocity is now zero."""
        self.last_vel = np.zeros(self.robot.dof)

    def resync(self) -> None:
        """Continue from the measured joints after a stop; checks, statistics and the gripper command are kept."""
        if self.last is None:
            raise RuntimeError("SafetyValidator.reset() must be called first")
        # giữ lệnh gripper cuối: lấy độ mở đo được sẽ nới tay kẹp đang giữ phôi
        self.last = np.concatenate([self.robot.read_state().q, self.last[-1:]])
        self.last_vel = np.zeros(self.robot.dof)

    def check(self, action: np.ndarray, scheduled_time: float | None = None) -> Verdict:
        """Validate ``action`` as the successor of the last accepted reference; accept it if safe.
        ``scheduled_time`` (s) is when the action was meant to start; late actions are stale."""
        if self.last is None:
            raise RuntimeError("SafetyValidator.reset() must be called first")
        a = np.asarray(action, dtype=np.float64)
        v = self._check(a, scheduled_time)
        if v.ok:
            self.last_vel = (a[:-1] - self.last[:-1]) / self.dt
            self.last = a.copy()
            self.stats["accepted"] += 1
        else:
            self.stats[f"rejected_{v.reason}"] += 1
        return v

    def _check(self, a: np.ndarray, scheduled_time: float | None) -> Verdict:
        c, dof = self.cfg, self.robot.dof
        if a.shape != (dof + 1,) or not np.all(np.isfinite(a)):
            return Verdict(False, "invalid_shape_or_nonfinite")
        state = self.robot.read_state()
        if scheduled_time is not None and scheduled_time < state.timestamp - c.stale_tolerance_s:
            return Verdict(False, "stale")
        q, g = a[:dof], a[dof]
        if not 0.0 <= g <= self.gripper_max:
            return Verdict(False, "gripper_out_of_range")
        if c.joint_limit_check and (np.any(q < self.lo) or np.any(q > self.hi)):
            return Verdict(False, "joint_limit")
        if c.tracking_check and np.abs(state.q - self.last[:dof]).max() > c.max_tracking_error_rad:
            return Verdict(False, "tracking_error")
        vel = (q - self.last[:dof]) / self.dt
        if c.velocity_limit_check and np.any(np.abs(vel) > self.vmax):
            return Verdict(False, "velocity_limit")
        if c.acceleration_limit_check and np.any(np.abs(vel - self.last_vel) / self.dt > self.amax):
            return Verdict(False, "acceleration_limit")
        if c.min_tcp_height_check and self.kin.forward(q).pos[2] < self.surface_z + c.min_tcp_height_m:
            return Verdict(False, "tcp_below_min_height")
        if c.collision_check:
            # đoạn từ reference cuối, không chỉ điểm cuối
            if self.collision.path_collision(interpolate(self.last[:dof], q, c.interpolation_step_rad)).in_collision:
                return Verdict(False, "collision")
            if self.min_clearance_m is not None:
                measured_path = interpolate(state.q, q, c.interpolation_step_rad)
                if (self.collision.clearance() < self.min_clearance_m or
                        any(self.collision.checked_clearance(p) < self.min_clearance_m for p in measured_path)):
                    return Verdict(False, "clearance")
        return Verdict(True)
