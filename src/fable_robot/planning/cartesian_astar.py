"""26-connected A* in world XYZ, with conservative voxel occupancy and corner checks."""
from __future__ import annotations

import heapq
from itertools import combinations, product

import numpy as np

from fable_robot.config import CartesianProfile
from fable_robot.planning.obstacle_map import ObstacleMap, RouteError, check_deadline

_DIRECTIONS = [d for d in product((-1, 0, 1), repeat=3) if any(d)]


def _grid(world: ObstacleMap, resolution: float, avoid: list[np.ndarray], deadline: float):
    shape = np.floor((world.upper - world.lower) / resolution + 1e-9).astype(int)
    free = np.zeros(shape + 2, dtype=bool)  # một vòng halo bị chặn để tra cứu lân cận
    weights = np.ones_like(free, dtype=float)
    axes = [world.lower[i] + (np.arange(n) + 0.5) * resolution for i, n in enumerate(shape)]
    radius = np.sqrt(3) * resolution / 2
    for ix, x in enumerate(axes[0]):
        check_deadline(deadline)
        points = np.stack(np.broadcast_arrays(x, axes[1][:, None], axes[2][None, :]), axis=-1)
        free[ix + 1, 1:-1, 1:-1] = world.clearance(points) > radius
        # Khi thử lại, ưu tiên tuyến khác gần chuyển tiếp IK đã hỏng; các nhánh IK khác vẫn có thể dùng nó.
        for p in avoid:
            delta = (points - p) / (3 * resolution)
            weights[ix + 1, 1:-1, 1:-1] += 8 * np.exp(-0.5 * (delta * delta).sum(axis=-1))
    return free, weights.ravel()


def _anchors(point: np.ndarray, free: np.ndarray, world: ObstacleMap, h: float) -> dict[int, float]:
    """Connect the physical endpoint to visible free centres in its 3x3x3 neighbourhood."""
    cell = np.floor((point - world.lower) / h).astype(int)
    anchors = {}
    for offset in [(0, 0, 0), *_DIRECTIONS]:
        index = cell + offset + 1
        if np.any(index < 1) or np.any(index >= np.array(free.shape) - 1) or not free[tuple(index)]:
            continue
        center = world.lower + (index - 0.5) * h
        if world.segment_free(point, center):
            anchors[int(np.ravel_multi_index(index, free.shape))] = float(np.linalg.norm(point - center))
    return anchors


def astar(start: np.ndarray, goal: np.ndarray, world: ObstacleMap, cfg: CartesianProfile,
          deadline: float, avoid: list[np.ndarray], trace: dict | None = None) -> np.ndarray:
    """``trace`` receives the centres of the expanded voxels (``astar_expanded``) for display."""
    h = cfg.resolution_m
    free, weights = _grid(world, h, avoid, deadline)
    costs = _anchors(start, free, world, h)
    ends = _anchors(goal, free, world, h)
    if not costs or not ends:
        raise RouteError("no_free_endpoint_voxel")
    strides = np.array([free.shape[1] * free.shape[2], free.shape[2], 1])
    moves = []
    for direction in _DIRECTIONS:
        steps = [int(s) for s in strides * direction if s]
        # Đường chéo chạm mọi ô mặt/cạnh do các bước thành phần bao phủ (supercover).
        touched = [sum(group) for k in range(1, len(steps) + 1) for group in combinations(steps, k)]
        moves.append((sum(steps), h * np.sqrt(len(steps)), touched))
    flat = free.ravel()

    def center(node: int) -> np.ndarray:
        return world.lower + (np.array(np.unravel_index(node, free.shape)) - 0.5) * h

    parent: dict[int, int] = {}
    expanded: list[int] = []  # mọi nút lấy ra khỏi hàng đợi, chỉ để hiển thị
    try:
        queue = [(g + np.linalg.norm(center(n) - goal), g, n) for n, g in costs.items()]
        heapq.heapify(queue)
        while queue:
            check_deadline(deadline)
            _, g, node = heapq.heappop(queue)
            if g > costs[node]:
                continue
            if node in ends:
                path = [center(node)]
                while node in parent:
                    node = parent[node]
                    path.append(center(node))
                return np.vstack([start, *reversed(path), goal])
            if len(expanded) >= cfg.max_expansions:
                raise RouteError("astar_expansion_budget")
            expanded.append(node)
            for offset, dist, touched in moves:
                nxt = node + offset
                if not all(flat[node + step] for step in touched):
                    continue
                cost = g + dist * weights[nxt]
                if cost < costs.get(nxt, np.inf):
                    costs[nxt], parent[nxt] = cost, node
                    heapq.heappush(queue, (cost + np.linalg.norm(center(nxt) - goal), cost, nxt))
        raise RouteError("no_cartesian_path")
    finally:
        if trace is not None:
            trace["astar_expanded"] = np.array([center(n) for n in expanded], dtype=float).reshape(-1, 3)
