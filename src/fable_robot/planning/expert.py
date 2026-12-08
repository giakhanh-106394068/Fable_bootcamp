"""Expert planner: valid IK candidates -> direct joint path, else a raised via point -> collision
and clearance validation -> minimum-jerk timing within the scaled velocity/acceleration limits."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from fable_robot.config import PlannerProfile
from fable_robot.planning.trajectory import timed_segment
from fable_robot.types import Pose, Trajectory


@dataclass
class Plan:
    trajectory: Trajectory | None
    success: bool
    info: dict = field(default_factory=dict)  # thất bại: lý do; thành công: tuyến, thời gian, khoảng cách


class ExpertPlanner:
    def __init__(self, robot, kinematics, collision, profile: PlannerProfile, rate_hz: float):
        self.robot, self.kin, self.collision, self.p = robot, kinematics, collision, profile
        self.rate = float(rate_hz)
        self.vmax = robot.max_velocity * profile.speed_scale
        self.amax = robot.max_acceleration * profile.speed_scale

    def _segment(self, q0, q1) -> np.ndarray:
        return timed_segment(q0, q1, self.vmax, self.amax, self.rate, self.p.min_segment_duration_s)

    def _path_ok(self, path: np.ndarray) -> bool:
        return not self.collision.path_collision(path).in_collision

    def _fail(self, reason: str, t0: float, **info) -> Plan:
        return Plan(None, False, {"reason": reason, "planning_time_s": time.perf_counter() - t0, **info})

    def plan_to_pose(self, q_start: np.ndarray, target: Pose, rng: np.random.Generator, *,
                     gripper: float = 0.0) -> Plan:
        t0 = time.perf_counter()
        goals = [g for g in self.kin.inverse_all(target, q_start, rng) if not self.collision.check(g.q).in_collision]
        if not goals:
            return self._fail("no_collision_free_ik", t0)

        path = route = goal = None
        for g in goals:
            p = self._segment(q_start, g.q)
            if self._path_ok(p):
                path, route, goal = p, "direct", g
                break
        if path is None:
            via_pose = Pose(target.pos + np.array([0.0, 0.0, self.p.via_height_m]), target.quat, target.frame)
            for v in self.kin.inverse_all(via_pose, q_start, rng):
                for g in goals:
                    p = np.vstack([self._segment(q_start, v.q), self._segment(v.q, g.q)])
                    if self._path_ok(p):
                        path, route, goal = p, "via", g
                        break
                if path is not None:
                    break
        if path is None:
            return self._fail("path_in_collision", t0, ik_candidates=len(goals))

        clearance = min(self.collision.clearance(q) for q in path[:: self.p.clearance_stride])
        if clearance < self.p.min_clearance_m:
            return self._fail("insufficient_clearance", t0, min_clearance_m=clearance)
        if self.p.hold_steps:
            path = np.vstack([path, np.repeat(goal.q[None], self.p.hold_steps, axis=0)])
        info = {
            "route": route,
            "planning_time_s": time.perf_counter() - t0,
            "ik_candidates": len(goals),
            "joint_travel_rad": float(np.abs(np.diff(np.vstack([q_start, path]), axis=0)).sum()),
            "min_clearance_m": clearance,
        }
        return Plan(Trajectory(path, np.full(len(path), gripper), 1.0 / self.rate), True, info)
