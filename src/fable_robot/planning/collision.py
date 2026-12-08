"""Collision and clearance queries for hypothetical robot configurations (private MjData)."""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np


@dataclass
class CollisionResult:
    in_collision: bool
    contacts: list[tuple[str, str]] = field(default_factory=list)


class CollisionChecker:
    """Robot+tool vs environment and self-collision. Every contact involving the robot is
    forbidden in V1 (reaching); grasp contacts will need an explicit allow-list."""

    def __init__(self, robot, *, self_collision: bool = True, clearance_cutoff: float = 0.2):
        self.robot = robot
        self.model = robot.sim.model
        self.data = mujoco.MjData(self.model)
        self.self_collision = self_collision
        self.cutoff = clearance_cutoff
        m = self.model
        collidable = (m.geom_contype | m.geom_conaffinity) != 0
        # body gắn cứng vào world cùng đế chạm mặt lắp theo thiết kế: chỉ tính link chuyển động
        fixed = m.body_weldid[robot.base_body_id]
        robot_geoms = set(int(g) for g in robot.geom_ids if m.body_weldid[m.geom_bodyid[g]] != fixed)
        self.robot_geoms = robot_geoms
        self._base_geoms = set(int(g) for g in robot.geom_ids) - robot_geoms
        self._robot_coll = [g for g in robot_geoms if collidable[g]]
        self.environment_geoms = tuple(g for g in range(m.ngeom)
                                       if collidable[g] and g not in robot_geoms and g not in self._base_geoms)
        self.distance_pairs = [(a, b) for a in self._robot_coll for b in self.environment_geoms]
        # ngón kẹp chuyển động chạm nhau khi đóng lúc không có vật là bình thường; ngón vẫn không được chạm thứ khác
        root = robot.sim.id_of(mujoco.mjtObj.mjOBJ_BODY, robot.gripper.profile.root_body)
        fingers = robot.sim.subtree_bodies(robot.gripper.profile.root_body)
        self._finger_geoms = {g for g in robot_geoms
                              if m.geom_bodyid[g] in fingers and m.body_weldid[m.geom_bodyid[g]] != m.body_weldid[root]}

    def _set(self, q: np.ndarray, live_data) -> None:
        self.data.qpos[:] = live_data.qpos
        self.data.qpos[self.robot.qpos_adr] = q
        mujoco.mj_forward(self.model, self.data)

    def forbidden_contacts(self, data) -> list[tuple[str, str]]:
        """Forbidden contacts in ``data`` (live or scratch)."""
        hits = []
        for c in data.contact[: data.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            if c.dist <= 0 and self.forbidden_pair(g1, g2):
                hits.append((self.model.geom(g1).name or f"geom{g1}", self.model.geom(g2).name or f"geom{g2}"))
        return hits

    def forbidden_pair(self, g1: int, g2: int) -> bool:
        if g1 in self._finger_geoms and g2 in self._finger_geoms:
            return False
        r1, r2 = g1 in self.robot_geoms, g2 in self.robot_geoms
        return (r1 or r2) and (not (r1 and r2) or self.self_collision)

    def check(self, q: np.ndarray) -> CollisionResult:
        self._set(q, self.robot.sim.data)
        hits = self.forbidden_contacts(self.data)
        return CollisionResult(bool(hits), hits)

    def path_collision(self, path: np.ndarray) -> CollisionResult:
        for q in path:
            r = self.check(q)
            if r.in_collision:
                return r
        return CollisionResult(False)

    def clearance(self, q: np.ndarray | None = None) -> float:
        """Minimum robot-to-environment distance (m), capped at ``clearance_cutoff``.
        ``q=None`` measures the live state."""
        if q is None:
            data = self.robot.sim.data
        else:
            self._set(q, self.robot.sim.data)
            data = self.data
        return self.clearance_in(data)

    def checked_clearance(self, q: np.ndarray) -> float:
        """Full-body environment clearance; a forbidden contact (including self-contact) returns -inf."""
        self._set(q, self.robot.sim.data)
        return -np.inf if self.forbidden_contacts(self.data) else self.clearance_in(self.data)

    def distance_to(self, geom_id: int) -> float:
        """Minimum live distance (m) from the robot's collision geometry to one geom, capped at ``clearance_cutoff``."""
        fromto = np.zeros(6)
        data = self.robot.sim.data
        return float(min(mujoco.mj_geomDistance(self.model, data, g, geom_id, self.cutoff, fromto)
                         for g in self._robot_coll))

    def closest_pair(self, data: mujoco.MjData) -> str:
        """Names of the closest pair among the clearance pairs in ``data`` (geom, else its body), for messages."""
        fromto = np.zeros(6)
        _, g1, g2 = min((mujoco.mj_geomDistance(self.model, data, a, b, self.cutoff, fromto), a, b)
                        for a, b in self.distance_pairs)
        m = self.model
        return " - ".join(m.geom(g).name or m.body(m.geom_bodyid[g]).name for g in (g1, g2))

    def clearance_in(self, data: mujoco.MjData) -> float:
        best = self.cutoff
        fromto = np.zeros(6)
        for g1, g2 in self.distance_pairs:
            best = min(best, mujoco.mj_geomDistance(self.model, data, g1, g2, self.cutoff, fromto))
        return float(best)
