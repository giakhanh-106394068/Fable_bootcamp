"""World-frame obstacle volumes (S1) and TCP planning clearance (S2), snapshotted per plan."""
from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter

import mujoco
import numpy as np

from fable_robot.config import ConfigError


class RouteError(RuntimeError):
    """A candidate or search failed within the planning contract."""


def check_deadline(deadline: float) -> None:
    if perf_counter() >= deadline:
        raise RouteError("planning_timeout")


@dataclass(frozen=True)
class Solid:
    geom_id: int
    kind: str
    center: np.ndarray
    rotation: np.ndarray
    size: np.ndarray  # quy ước MuJoCo: nửa độ dài cho hộp, bán kính[/nửa chiều cao] cho cầu/trụ

    def from_geom(model: mujoco.MjModel, data: mujoco.MjData, geom_id: int) -> Solid:  # gọi qua lớp: Solid.from_geom
        kind = mujoco.mjtGeom(model.geom_type[geom_id]).name.removeprefix("mjGEOM_").lower()
        if kind not in ("box", "sphere", "cylinder", "plane"):
            raise ConfigError(f"Cartesian obstacle map: unsupported {kind} geometry {model.geom(geom_id).name!r}")
        return Solid(geom_id, kind, data.geom_xpos[geom_id].copy(), data.geom_xmat[geom_id].reshape(3, 3).copy(),
                   model.geom_size[geom_id].copy())

    def distance(self, points: np.ndarray) -> np.ndarray:
        """Signed Euclidean distance in m, including the interior. Accepts (..., 3)."""
        local = (points - self.center) @ self.rotation
        if self.kind == "plane":
            return local[..., 2]
        if self.kind == "sphere":
            return np.linalg.norm(local, axis=-1) - self.size[0]
        if self.kind == "cylinder":
            radial = np.linalg.norm(local[..., :2], axis=-1) - self.size[0]
            axial = np.abs(local[..., 2]) - self.size[1]
            delta = np.stack((radial, axial), axis=-1)
        else:
            delta = np.abs(local) - self.size
        return np.linalg.norm(np.maximum(delta, 0), axis=-1) + np.minimum(delta.max(axis=-1), 0)


@dataclass(frozen=True)
class ObstacleMap:
    solids: tuple[Solid, ...]
    lower: np.ndarray
    upper: np.ndarray
    margin: float
    exempt: frozenset[int] = frozenset()  # tiếp cận/rút lui cục bộ có thể qua lớp S2 này; S1 vẫn áp dụng

    def in_bounds(self, point: np.ndarray) -> bool:
        return bool(np.all((self.lower <= point) & (point <= self.upper)))

    def clearance(self, points: np.ndarray) -> np.ndarray:
        """Signed distance to S2 (or to S1 for a permitted local approach)."""
        best = np.full(points.shape[:-1], np.inf)
        for solid in self.solids:
            margin = 0.0 if solid.geom_id in self.exempt else self.margin
            best = np.minimum(best, solid.distance(points) - margin)
        return best

    def segment_free(self, start: np.ndarray, end: np.ndarray) -> bool:
        if not (self.in_bounds(start) and self.in_bounds(end)):
            return False
        # Khoảng cách có dấu là 1-Lipschitz: điểm giữa có khoảng cách > nửa độ dài đoạn
        # đảm bảo cả đoạn. Chia nhỏ đoạn chưa xác định, loại trường hợp sượt qua.
        mid = ((start + end) * 0.5)[None, :]
        half = (end - start) * 0.5
        length = float(np.linalg.norm(half))
        for _ in range(16):
            dist = self.clearance(mid)
            if np.any(dist <= 0):
                return False
            undecided = mid[dist <= length]
            if not len(undecided):
                return True
            if length <= 0.00025:
                return False
            half = half * 0.5
            length *= 0.5
            mid = np.concatenate((undecided - half, undecided + half))
        return False

    def approach(self, endpoint: np.ndarray, outward: np.ndarray, step: float,
                 allowed: set[int] | None, deadline: float) -> tuple[np.ndarray, ObstacleMap] | None:
        """Find P1 (or the retreat exit), reachable along a straight ray from the physical endpoint."""
        if not self.in_bounds(endpoint):
            return None
        near = [s for s in self.solids if s.distance(endpoint) <= self.margin]
        if not near:
            return endpoint, self
        ids = frozenset(s.geom_id for s in near)
        if allowed is not None and not ids <= allowed:
            return None
        local = replace(self, exempt=ids)
        previous = np.array([s.distance(endpoint) for s in near])
        if np.any(previous <= 0):
            return None
        count = int(np.ceil(np.linalg.norm(self.upper - self.lower) / step))
        for k in range(1, count + 1):
            check_deadline(deadline)
            p = endpoint + k * step * outward
            if not self.in_bounds(p):
                break
            distances = np.array([s.distance(p) for s in near])
            if np.any(distances < previous - 1e-10):
                break
            if distances.min() > self.margin and local.segment_free(endpoint, p):
                return p, local
            previous = distances
        return None


def shortcut(path: np.ndarray, world: ObstacleMap, deadline: float) -> np.ndarray:
    """Keep the farthest visible waypoint from each retained waypoint."""
    kept = [0]
    while kept[-1] < len(path) - 1:
        i = kept[-1]
        j = len(path) - 1
        while j > i + 1 and not world.segment_free(path[i], path[j]):
            check_deadline(deadline)
            j -= 1
        kept.append(j)
    return path[kept]
