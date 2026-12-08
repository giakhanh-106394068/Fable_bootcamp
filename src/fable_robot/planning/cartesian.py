"""Shared Cartesian expert: search to the pre-grasp pose, lift to continuous IK and validate timed references."""
from __future__ import annotations

import copy
import logging
from collections.abc import Iterator
from dataclasses import dataclass, replace
from time import perf_counter

import mujoco
import numpy as np

from fable_robot.config import PlannerProfile
from fable_robot.planning.bidirectional_rrt import birrt
from fable_robot.planning.cartesian_astar import astar
from fable_robot.planning.expert import Plan
from fable_robot.planning.obstacle_map import ObstacleMap, RouteError, Solid, check_deadline, shortcut
from fable_robot.planning.trajectory import interpolate, timed_polyline
from fable_robot.types import Pose, Trajectory

log = logging.getLogger("fable_robot.planning")


def _pose_between(a: Pose, b: Pose, fraction: float) -> Pose:
    """Linear XYZ and shortest-arc quaternion interpolation, world frame."""
    dot = float(a.quat @ b.quat)
    angle = np.arccos(min(abs(dot), 1.0))
    end = b.quat if dot >= 0 else -b.quat
    if angle < 1e-6:
        quat = (1 - fraction) * a.quat + fraction * end
    else:
        quat = (np.sin((1 - fraction) * angle) * a.quat + np.sin(fraction * angle) * end) / np.sin(angle)
    return Pose(a.pos + fraction * (b.pos - a.pos), quat)


class MotionError(RouteError):
    def __init__(self, reason: str, position: np.ndarray):
        super().__init__(reason)
        self.position = position


@dataclass
class Leg:
    start: Pose
    end: Pose
    world: ObstacleMap


class _Motion:
    """IK and validation state for one plan request. All geometry queries use scratch data."""

    def __init__(self, planner: CartesianExpertPlanner, rng: np.random.Generator, deadline: float):
        self.planner, self.cfg, self.kin = planner, planner.cfg, planner.kin
        self.rng, self.deadline = rng, deadline
        self.ik_calls = 0
        self.ori_cos = np.cos(self.kin.p.orientation_tolerance_rad)  # cho phép gấp đôi dung sai góc của solver

    def check_edge(self, q0: np.ndarray, q1: np.ndarray, leg: Leg) -> tuple[float, float]:
        qs = interpolate(q0, q1, self.cfg.joint_step_rad)
        clearance, deviation = np.inf, 0.0
        previous = self.kin.forward(q0).pos
        for i, q in enumerate(qs, 1):
            check_deadline(self.deadline)
            pose = self.kin.forward(q)
            want = _pose_between(leg.start, leg.end, i / len(qs))
            error = float(np.linalg.norm(pose.pos - want.pos))
            if error > self.cfg.path_tolerance_m or abs(pose.quat @ want.quat) < self.ori_cos:
                raise MotionError("tcp_path_deviation", want.pos)
            if pose.pos[2] < self.planner.min_height or not leg.world.segment_free(previous, pose.pos):
                raise MotionError("tcp_path_blocked", want.pos)
            d = self.planner.collision.checked_clearance(q)
            if d < self.planner.profile.min_clearance_m:
                raise MotionError("body_collision_or_clearance", want.pos)
            previous = pose.pos
            clearance, deviation = min(clearance, d), max(deviation, error)
        return clearance, deviation

    def _solutions(self, previous: np.ndarray, leg: Leg) -> Iterator[np.ndarray]:
        seen = []
        reason = "no_continuous_ik"
        for seed in self.kin.seeds(previous, self.rng):
            check_deadline(self.deadline)
            self.ik_calls += 1
            result = self.kin.inverse(leg.end, seed)
            if not result.success or any(np.max(np.abs(q - result.q)) < self.kin.p.duplicate_tolerance_rad for q in seen):
                continue
            seen.append(result.q)
            try:
                self.check_edge(previous, result.q, leg)
            except MotionError as e:
                reason = str(e)
                continue
            yield result.q
        raise MotionError(reason, leg.end.pos)

    def _lift(self, q_start: np.ndarray, steps: list[Leg]) -> list[np.ndarray]:
        joints = [q_start]
        alternatives: list[Iterator[np.ndarray]] = []
        backtracks = 0
        deepest = -1
        failure = None
        while len(joints) <= len(steps):
            index = len(joints) - 1
            if index == len(alternatives):
                alternatives.append(self._solutions(joints[-1], steps[index]))
            try:
                joints.append(next(alternatives[index]))
            except MotionError as e:
                if index > deepest:
                    deepest, failure = index, e
                if index == 0 or backtracks >= 2:
                    raise failure
                alternatives.pop()
                joints.pop()
                backtracks += 1
        return joints

    def trajectory(self, q_start: np.ndarray, legs: list[Leg]) -> tuple[np.ndarray, list[ObstacleMap], float, float]:
        """Check dense Cartesian IK knots, then independently check the actual controller-rate trajectory."""
        steps: list[Leg] = []
        ends = [0]
        for leg in legs:
            angle = 2 * np.arccos(min(abs(leg.start.quat @ leg.end.quat), 1.0))
            length = np.linalg.norm(leg.end.pos - leg.start.pos)
            count = max(1, int(np.ceil(max(length / self.cfg.interpolation_m, angle / 0.10))))
            previous = leg.start
            for k in range(1, count + 1):
                check_deadline(self.deadline)
                pose = _pose_between(leg.start, leg.end, k / count)
                steps.append(Leg(previous, pose, leg.world))
                previous = pose
            ends.append(len(steps))
        knots = np.array(self._lift(q_start, steps))
        p = self.planner
        refs = [q_start]
        regions = []
        minimum = p.collision.checked_clearance(q_start)
        deviation = 0.
        for i, leg in enumerate(legs):
            timed = timed_polyline(knots[ends[i]:ends[i + 1] + 1], p.vmax, p.amax, p.rate,
                                   p.profile.min_segment_duration_s, p.max_steps - p.profile.hold_steps - len(refs) + 1)
            if timed is None:
                raise MotionError("trajectory_exceeds_episode", leg.end.pos)
            positions, fractions = timed
            previous = leg.start
            for q, s in zip(positions, fractions, strict=True):
                pose = _pose_between(leg.start, leg.end, s)
                d, error = self.check_edge(refs[-1], q, Leg(previous, pose, leg.world))
                minimum, deviation = min(minimum, d), max(deviation, error)
                refs.append(q)
                regions.append(leg.world)
                previous = pose
        if p.profile.hold_steps:
            refs.extend([refs[-1]] * p.profile.hold_steps)
            regions.extend([regions[-1]] * p.profile.hold_steps)
        # Controller nhận action float32: kiểm tra đúng lệnh nó sẽ nhận,
        # gồm gia tốc đầu từ trạng thái nghỉ và giảm tốc cuối để giữ.
        commands = np.asarray(refs[1:], dtype=np.float32)
        if np.any((commands < self.kin.lo) | (commands > self.kin.hi)):
            raise MotionError("reference_joint_limit", legs[-1].end.pos)
        velocity = np.diff(np.vstack([q_start, commands]), axis=0) * p.rate
        stop = np.zeros((1, len(q_start)))
        acceleration = np.diff(np.vstack([stop, velocity, stop]), axis=0) * p.rate
        if np.any(np.abs(velocity) > p.vmax) or np.any(np.abs(acceleration) > p.amax):
            raise MotionError("reference_rate_limit", legs[-1].end.pos)
        return commands, regions, minimum, deviation

    def preview(self, refs: np.ndarray, regions: list[ObstacleMap], gripper: float) -> tuple[float, float]:
        """Replay the actual float32 commands on private physics data, including the final hold."""
        p = self.planner
        robot, m = p.robot, p.robot.sim.model
        data = copy.copy(robot.sim.data)
        data.ctrl[robot.gripper.act_ids] = robot.gripper.to_ctrl(gripper)
        steps = round(1 / (p.rate * m.opt.timestep))
        minimum, tracking = np.inf, 0.
        previous = data.site_xpos[robot.tcp_site_id].copy()
        for q, region in zip(refs.astype(np.float32), regions, strict=True):
            check_deadline(self.deadline)
            data.ctrl[robot.act_ids] = q
            ref_pos = self.kin.forward(q).pos
            for _ in range(steps):
                mujoco.mj_step(m, data)
                pos = data.site_xpos[robot.tcp_site_id]
                if (p.collision.forbidden_contacts(data) or pos[2] < p.min_height
                        or not region.segment_free(previous, pos)):
                    raise MotionError("execution_path_blocked", pos.copy())
                d = p.collision.clearance_in(data)
                if d < p.profile.min_clearance_m:
                    raise MotionError("execution_clearance", pos.copy())
                joints = data.qpos[robot.qpos_adr]
                if not np.all((self.kin.lo <= joints) & (joints <= self.kin.hi)):
                    raise MotionError("execution_joint_limit", pos.copy())
                minimum = min(minimum, d)
                previous = pos.copy()
            tracking = max(tracking, float(np.linalg.norm(ref_pos - previous)))
            if np.max(np.abs(q - data.qpos[robot.qpos_adr])) > p.max_tracking_error:
                raise MotionError("execution_tracking_error", previous)
        mujoco.mj_forward(m, data)
        pos = data.site_xpos[robot.tcp_site_id]
        final_clearance = p.collision.clearance_in(data)
        if (p.collision.forbidden_contacts(data) or final_clearance < p.profile.min_clearance_m
                or pos[2] < p.min_height or not regions[-1].segment_free(previous, pos)):
            raise MotionError("execution_path_blocked", pos.copy())
        minimum = min(minimum, final_clearance)
        return minimum, tracking


class CartesianExpertPlanner:
    def __init__(self, robot, kin, collision, profile: PlannerProfile, rate: float, max_steps: int,
                 min_height: float, max_tracking_error: float, target_geom_id: int | None):
        self.robot, self.kin, self.collision = robot, kin, collision
        self.profile, self.cfg, self.rate = profile, profile.cartesian, rate
        self.max_steps, self.min_height, self.target_geom_id = max_steps, min_height, target_geom_id
        self.max_tracking_error = max_tracking_error
        self.vmax, self.amax = robot.max_velocity * profile.speed_scale, robot.max_acceleration * profile.speed_scale

    def snapshot(self) -> ObstacleMap:
        m, d = self.robot.sim.model, self.robot.sim.data
        solids = tuple(Solid.from_geom(m, d, g) for g in self.collision.environment_geoms)
        return ObstacleMap(solids, np.array(self.cfg.lower_m), np.array(self.cfg.upper_m), self.cfg.inflation_m)

    def _legs(self, start: Pose, target: Pose, route: np.ndarray, world: ObstacleMap,
              retreat: ObstacleMap, approach: ObstacleMap) -> list[Leg]:
        legs = []
        previous = start
        waypoints = [(route[0], start.quat, retreat)]
        # Tư thế quan sát nghiêng có thể không có IK từ trên xuống ở cùng XYZ: xoay dọc đoạn đi tới P1,
        # rồi giữ hướng của task trong suốt đoạn tiếp cận cuối.
        if start.rot[:, 2] @ target.rot[:, 2] < 0.9999:
            lengths = np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))
            for p, length in zip(route[1:], lengths, strict=True):
                s = length / lengths[-1] if lengths[-1] > 1e-10 else 1.
                waypoints.append((p, _pose_between(start, target, s).quat, world))
        else:
            waypoints.extend((p, target.quat, world) for p in route[1:])
        waypoints.append((target.pos, target.quat, approach))
        for xyz, quat, region in waypoints:
            if np.linalg.norm(xyz - previous.pos) < 1e-10 and abs(quat @ previous.quat) > 1 - 1e-12:
                continue
            end = Pose(xyz, quat)
            legs.append(Leg(previous, end, region))
            previous = end
        return legs or [Leg(start, target, world)]

    def plan_to_pose(self, q_start: np.ndarray, target: Pose, rng: np.random.Generator, *,
                     gripper: float = 0., straight: bool = False, trace: dict | None = None) -> Plan:
        """``trace`` (optional) receives the search data of the successful candidate (RRT trees or A* expansions)."""
        t0 = perf_counter()
        motion = _Motion(self, rng, t0 + self.cfg.timeout_s)
        info = {"route": self.profile.algorithm, "search_time_s": 0., "attempts": 0}
        try:
            if (q_start.shape != self.kin.lo.shape or not np.isfinite(q_start).all()
                    or np.any(q_start < self.kin.lo) or np.any(q_start > self.kin.hi)):
                raise RouteError("start_joint_limits")
            if not np.allclose(q_start, self.robot.read_state().q, atol=1e-6, rtol=0):
                raise RouteError("start_differs_from_measured_joints")
            if (target.frame != "world" or target.pos.shape != (3,) or target.quat.shape != (4,)
                    or not np.all(np.isfinite(target.pos)) or not np.isclose(np.linalg.norm(target.quat), 1.0)):
                raise RouteError("invalid_target_pose")
            tool = self.robot.gripper
            if not 0 <= gripper <= 1 or not np.allclose(self.robot.sim.data.ctrl[tool.act_ids], tool.to_ctrl(gripper)):
                raise RouteError("cartesian_reaching_requires_fixed_gripper")
            if self.collision.checked_clearance(q_start) < self.profile.min_clearance_m:
                raise RouteError("start_body_collision_or_clearance")
            world = self.snapshot()
            start = self.kin.forward(q_start)
            entry = world.approach(start.pos, -start.rot[:, 2], self.cfg.interpolation_m, None, motion.deadline)
            if entry is None or start.pos[2] < self.min_height:
                raise RouteError("invalid_start_or_retreat")
            allowed = set() if self.target_geom_id is None else {self.target_geom_id}
            exit_ = world.approach(target.pos, -target.rot[:, 2], self.cfg.interpolation_m, allowed, motion.deadline)
            if exit_ is None or target.pos[2] < self.min_height:
                raise RouteError("invalid_goal_or_approach")
            route, legs, path, clearance, deviation = self._search_motion(start, target, q_start, entry, exit_,
                                                                         world, motion, gripper, info, straight,
                                                                         trace)
            trajectory = Trajectory(path, np.full(len(path), gripper), 1 / self.rate)
            info.update(waypoints=len(route), p1_m=exit_[0].tolist(), cartesian_waypoints_m=route.tolist(),
                        cartesian_length_m=float(sum(np.linalg.norm(leg.end.pos - leg.start.pos) for leg in legs)),
                        joint_travel_rad=float(np.abs(np.diff(np.vstack([q_start, path]), axis=0)).sum()),
                        min_clearance_m=clearance, max_tcp_deviation_m=deviation)
        except RouteError as e:
            info["reason"] = str(e)
            trajectory = None
        info.update(planning_time_s=perf_counter() - t0, ik_calls=motion.ik_calls)
        return Plan(trajectory, trajectory is not None, info)

    def _search_motion(self, start, target, q_start, entry, exit_, world, motion, gripper, info, straight,
                       trace=None):
        avoid = []
        last_reason = "no_cartesian_path"
        # lý do hỏng của từng phương án theo thứ tự thử: lý do cuối một mình có thể che nguyên nhân chính
        tried = info.setdefault("candidate_reasons", [])
        for attempt in range(1 if straight else self.cfg.attempts):
            check_deadline(motion.deadline)
            info["attempts"] += 1
            # Đường tool khả thi đôi khi cần nâng lên trước khi qua vật chắn: giữ các đoạn nối này
            # khi rút gọn đường và kiểm tra như mọi đoạn Cartesian khác.
            a, b = entry[0].copy(), exit_[0].copy()
            guide = world
            if attempt % 2:
                height = min(world.upper[2], min(a[2], b[2]) + self.profile.via_height_m)
                for point in (a, b):
                    if point[2] < height:
                        point[2] = height
                        if attempt >= 3:  # tư thế cao, xa có thể cần kéo tay về phía đế
                            radius = np.linalg.norm(point[:2])
                            point[:2] *= 1 - min(0.3, self.profile.via_height_m / max(radius, 1e-6))
                if not (world.segment_free(entry[0], a) and world.segment_free(b, exit_[0])):
                    a, b = entry[0], exit_[0]
            if attempt >= 2:
                room = min(float(world.clearance(a)), float(world.clearance(b)))
                extra = max(0., min((attempt // 2) * self.cfg.resolution_m, room / 2))
                guide = replace(world, margin=world.margin + extra)
            begin = perf_counter()
            search = None if trace is None else {}
            try:
                if straight:
                    if not guide.segment_free(a, b):
                        raise RouteError("straight_approach_blocked")
                    raw = np.array([a, b])
                elif self.profile.algorithm == "cartesian_astar":
                    raw = astar(a, b, guide, self.cfg, motion.deadline, avoid, trace=search)
                else:
                    raw = birrt(a, b, guide, self.cfg, motion.deadline, motion.rng, trace=search)
            except RouteError as e:
                last_reason = str(e)
                tried.append(last_reason)
                if last_reason == "planning_timeout":
                    raise
                continue
            finally:
                info["search_time_s"] += perf_counter() - begin
            short = shortcut(raw, guide, motion.deadline)
            for route in ([short, raw] if len(short) < len(raw) else [raw]):
                if not np.array_equal(entry[0], a):
                    route = np.vstack([entry[0], route])
                if not np.array_equal(exit_[0], b):
                    route = np.vstack([route, exit_[0]])
                legs = self._legs(start, target, route, world, entry[1], exit_[1])
                try:
                    path, regions, clearance, deviation = motion.trajectory(q_start, legs)
                    measured, tracking = motion.preview(path, regions, gripper)
                    info.update(preview_clearance_m=measured, preview_tcp_tracking_error_m=tracking,
                                raw_waypoints_m=raw.tolist())  # đường tìm kiếm trước khi rút gọn, để so sánh
                    check_deadline(motion.deadline)
                    if trace is not None and search:
                        trace.update(search)
                    return route, legs, path, clearance, deviation
                except MotionError as e:
                    last_reason = str(e)
                    tried.append(last_reason)
                    avoid.append(e.position)
                    log.debug("candidate %d (%d points): %s near %s", attempt + 1, len(route), e, e.position.round(3))
        raise RouteError(last_reason)
