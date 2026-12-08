"""Scene layout and randomization: object placements inside a rectangular region of the support surface,
drop zones laid out in the robot's place area, and the optional divider wall between the spawn region and the zones."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from fable_robot.config import DIVIDER, DividerProfile, ObstacleProfile, SceneProfile, WorkspaceProfile

COLORS = {
    "red": (0.85, 0.15, 0.15, 1), "green": (0.15, 0.7, 0.2, 1), "blue": (0.15, 0.35, 0.85, 1),
    "yellow": (0.9, 0.8, 0.1, 1), "orange": (0.95, 0.5, 0.1, 1), "purple": (0.55, 0.2, 0.7, 1),
    "black": (0.06, 0.06, 0.06, 1),
}


def place_zone_layout(colors: list[str], size: list[float], place_x: list[float],
                      place_y: list[float]) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """(colour, centre xy, size xy) of one drop zone per colour, evenly spaced along the longer side of the
    place area (robot base frame, m)."""
    if not colors:
        return []
    unknown = [c for c in colors if c not in COLORS]
    if unknown:
        raise ValueError(f"drop zones: unknown colours {unknown}; available {list(COLORS)}")
    size = np.asarray(size, float)
    centres = _row(len(colors), size, place_x, place_y, f"drop zones: {len(colors)} zones")
    return [(color, centre, size) for color, centre in zip(colors, centres, strict=True)]


def _row(n: int, size: np.ndarray, place_x: list[float], place_y: list[float], what: str) -> list[np.ndarray]:
    """Centres of ``n`` rectangles of ``size`` [x, y] evenly spaced along the longer side of the place area."""
    lo, hi = np.array([place_x[0], place_y[0]]), np.array([place_x[1], place_y[1]])
    axis = int(np.argmax(hi - lo))  # 0 = dọc x, 1 = dọc y
    pitch = (hi[axis] - lo[axis]) / n
    if pitch < size[axis] or (hi - lo)[1 - axis] < size[1 - axis]:
        raise ValueError(f"{what} of {size.tolist()} m do not fit the place area x={place_x} y={place_y}")
    centres = []
    for i in range(n):
        centre = (lo + hi) / 2
        centre[axis] = lo[axis] + (i + 0.5) * pitch
        centres.append(centre)
    return centres




def spawn_region(x: list[float], y: list[float], margin: float) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.array([x[0], y[0]]) + margin, np.array([x[1], y[1]]) - margin
    if np.any(lo >= hi):
        raise ValueError("scene: spawn_margin_m leaves no spawn region inside the robot workspace")
    return lo, hi


def divider_wall(divider: DividerProfile, lo: np.ndarray, hi: np.ndarray, zones: list,
                 surface_z: float) -> tuple[ObstacleProfile, np.ndarray, np.ndarray]:
    """The divider box between the spawn region [lo, hi] and the drop zones, and the spawn region shrunk so block
    centres keep `clearance_m` from the wall (robot base frame, m)."""
    centres = np.array([c for _, c, _ in zones])
    half = np.array([s for _, _, s in zones]) / 2
    z_lo, z_hi = (centres - half).min(axis=0), (centres + half).max(axis=0)
    sides = [(a, s) for a in (0, 1) for s in (1, -1) if (z_lo[a] > hi[a] if s > 0 else z_hi[a] < lo[a])]
    if len(sides) != 1:
        raise ValueError("divider: the drop zones must lie beside the spawn region along exactly one of x, y")
    (a, s), b = sides[0], 1 - sides[0][0]
    if divider.clearance_m <= half[:, a].max():
        raise ValueError("divider: clearance_m must exceed half a drop zone, or the wall cuts into a zone")
    # mặt phía ô thả cách tâm ô gần nhất clearance_m; mặt phía khối dày thêm thickness_m về phía vùng sinh
    place_face = (centres[:, a].min() if s > 0 else centres[:, a].max()) - s * divider.clearance_m
    spawn_face = place_face - s * divider.thickness_m
    lo, hi = lo.copy(), hi.copy()
    if s > 0:
        hi[a] = min(hi[a], spawn_face - divider.clearance_m)
    else:
        lo[a] = max(lo[a], spawn_face + divider.clearance_m)
    if lo[a] >= hi[a]:
        raise ValueError(f"divider: clearance_m {divider.clearance_m:g} m leaves no spawn region beside the wall")
    ends = min(lo[b], z_lo[b]) - divider.overhang_m, max(hi[b], z_hi[b]) + divider.overhang_m
    centre, size = np.zeros(3), np.zeros(3)
    centre[a], centre[b], centre[2] = (place_face + spawn_face) / 2, sum(ends) / 2, surface_z + divider.height_m / 2
    size[a], size[b], size[2] = divider.thickness_m, ends[1] - ends[0], divider.height_m
    return ObstacleProfile(DIVIDER, "box", centre.tolist(), size.tolist()), lo, hi


@dataclass
class TableLayout:
    """Where blocks spawn, where they go and what stands in the way, for one robot's work regions (base frame, m)."""
    spawn_lo: np.ndarray
    spawn_hi: np.ndarray
    zones: list[tuple[str, np.ndarray, np.ndarray]]
    divider: ObstacleProfile | None
    obstacles: list[ObstacleProfile]  # của scene, thêm tường ngăn nếu có


def table_layout(scene: SceneProfile, ws: WorkspaceProfile) -> TableLayout:
    lo, hi = spawn_region(ws.x, ws.y, scene.spawn_margin_m)
    zones = place_zone_layout(scene.place_zones, scene.place_zone_size_m, ws.place_x, ws.place_y)
    wall = None
    if scene.divider is not None:
        wall, lo, hi = divider_wall(scene.divider, lo, hi, zones, ws.surface_height_m)
    return TableLayout(lo, hi, zones, wall, [*scene.obstacles, *([wall] if wall else [])])


def sample_placements(rng: np.random.Generator, lo: np.ndarray, hi: np.ndarray, n: int,
                      min_spacing: float, random_yaw: bool, attempts: int = 1000, *,
                      allowed: Callable[[np.ndarray], bool] | None = None,
                      rounds: int = 20) -> list[tuple[np.ndarray, float]]:
    """``n`` (xy, yaw) placements at least ``min_spacing`` apart; a round of ``attempts`` draws that cannot fit
    them all starts again from no objects."""
    # Vùng hẹp (bàn có tường ngăn): các khối đầu có thể chiếm chỗ của khối cuối. Vòng đầu giống hệt cách lấy mẫu cũ,
    # nên seed đã xếp được trước đây vẫn cho đúng bố trí cũ.
    for _ in range(rounds):
        pts: list[np.ndarray] = []
        for _ in range(attempts):
            p = rng.uniform(lo, hi)
            if (allowed is None or allowed(p)) and all(np.linalg.norm(p - q) >= min_spacing for q in pts):
                pts.append(p)
                if len(pts) == n:
                    return [(p, float(rng.uniform(-np.pi, np.pi)) if random_yaw else 0.0) for p in pts]
    raise RuntimeError("scene: cannot place the objects; enlarge the region or reduce num_distractors/spacing")
