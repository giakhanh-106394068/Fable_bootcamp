"""Alternating bidirectional RRT in continuous world XYZ. Every added edge is checked against S2."""
from __future__ import annotations

import numpy as np

from fable_robot.config import CartesianProfile
from fable_robot.planning.obstacle_map import ObstacleMap, RouteError, check_deadline


class _Tree:
    def __init__(self, root: np.ndarray):
        self.points = [root]
        self.parents = [-1]

    def nearest(self, point: np.ndarray) -> int:
        delta = np.asarray(self.points) - point
        return int(np.argmin((delta * delta).sum(axis=1)))

    def edges(self) -> np.ndarray:
        """Parent-child segments (n, 2, 3) of the grown tree."""
        pairs = [(self.points[p], self.points[i]) for i, p in enumerate(self.parents) if p >= 0]
        return np.array(pairs, dtype=float).reshape(-1, 2, 3)

    def branch(self, node: int) -> list[np.ndarray]:
        points = []
        while node >= 0:
            points.append(self.points[node])
            node = self.parents[node]
        return points  # từ đầu mút về gốc


def birrt(start: np.ndarray, goal: np.ndarray, world: ObstacleMap, cfg: CartesianProfile,
          deadline: float, rng: np.random.Generator, trace: dict | None = None) -> np.ndarray:
    """``trace`` receives the two grown trees (``rrt_trees``: start tree, goal tree) for display."""
    if not world.segment_free(start, start) or not world.segment_free(goal, goal):
        raise RouteError("blocked_cartesian_endpoint")
    trees = [_Tree(start), _Tree(goal)]
    try:
        return _grow(trees, start, goal, world, cfg, deadline, rng)
    finally:
        if trace is not None:  # chỉ để hiển thị: không đổi kết quả hay số lần gọi rng
            trace["rrt_trees"] = [tree.edges() for tree in trees]


def _grow(trees: list[_Tree], start: np.ndarray, goal: np.ndarray, world: ObstacleMap, cfg: CartesianProfile,
          deadline: float, rng: np.random.Generator) -> np.ndarray:
    lo = np.maximum(world.lower, np.minimum(start, goal) - cfg.rrt_step_m)
    hi = np.minimum(world.upper, np.maximum(start, goal) + cfg.rrt_step_m)
    for i in range(cfg.rrt_iterations):
        check_deadline(deadline)
        active, other = trees[i % 2], trees[1 - i % 2]
        u = rng.random()
        if u < cfg.goal_bias:
            sample = other.points[0]
        elif u < cfg.goal_bias + cfg.local_bias:
            sample = rng.uniform(lo, hi)
        else:
            sample = rng.uniform(world.lower, world.upper)
        parent = active.nearest(sample)
        near = active.points[parent]
        delta = sample - near
        length = np.linalg.norm(delta)
        if length < 1e-10:
            continue
        point = near + delta * min(1.0, cfg.rrt_step_m / length)
        if not world.segment_free(near, point):
            continue
        active.points.append(point)
        active.parents.append(parent)
        node = other.nearest(point)
        if np.linalg.norm(point - other.points[node]) <= cfg.rrt_connect_m and world.segment_free(point, other.points[node]):
            left, right = active.branch(len(active.points) - 1), other.branch(node)
            if i % 2:
                left, right = right, left
            return np.array(left[::-1] + right)
    raise RouteError("rrt_iteration_budget")
