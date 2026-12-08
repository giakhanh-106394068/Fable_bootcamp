"""Overlays drawn into the web viewer's MuJoCo scene (frames, paths, points, inflated obstacles) and JPEG encoding.
Overlays only exist in the viewer image: they are never rendered by the robot's cameras."""
from __future__ import annotations

import io

import mujoco
import numpy as np

AXIS_LENGTH_M, AXIS_RADIUS_M = 0.15, 0.004  # đủ dài để trục nhô ra khỏi gripper gắn trên flange
PATH_RADIUS_M, POINT_RADIUS_M = 0.003, 0.009
MAX_SEGMENTS = 160  # mỗi đường vẽ tối đa ngần này đoạn để không vượt số geom của scene
MAX_SEARCH_GEOMS = 3000  # cây RRT / ô A*: Renderer có 10000 geom, model và các đường khác dùng phần còn lại
TREE_RADIUS_M, SEARCH_POINT_RADIUS_M = 0.002, 0.004
RRT_START_RGBA, RRT_GOAL_RGBA = (0.35, 1.0, 0.45, 0.55), (1.0, 0.45, 0.85, 0.55)
ASTAR_RGBA = (0.4, 0.65, 1.0, 0.4)


def encode_jpeg(image: np.ndarray, quality: int) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _next_geom(scene: mujoco.MjvScene, kind: int, rgba) -> mujoco.MjvGeom | None:
    if scene.ngeom >= scene.maxgeom:
        return None
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, kind, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.asarray(rgba, np.float32))
    scene.ngeom += 1
    return geom


def add_axes(scene: mujoco.MjvScene, pos: np.ndarray, rot: np.ndarray, alpha: float) -> None:
    """Draw the x (red), y (green) and z (blue) axes of a frame."""
    pos = np.asarray(pos, float)
    for i in range(3):
        rgba = [0.0, 0.0, 0.0, alpha]
        rgba[i] = 1.0
        geom = _next_geom(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, rgba)
        if geom is None:
            return
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, AXIS_RADIUS_M, pos, pos + AXIS_LENGTH_M * rot[:, i])


def add_polyline(scene: mujoco.MjvScene, points, rgba, radius: float = PATH_RADIUS_M) -> None:
    """Draw a path through ``points`` (n, 3), subsampled to at most MAX_SEGMENTS segments."""
    points = np.asarray(points, float)
    if len(points) < 2:
        return
    keep = np.unique(np.r_[np.linspace(0, len(points) - 1, min(len(points), MAX_SEGMENTS + 1)).astype(int)])
    for a, b in zip(points[keep[:-1]], points[keep[1:]], strict=True):
        if np.linalg.norm(b - a) < 1e-6:
            continue
        geom = _next_geom(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, rgba)
        if geom is None:
            return
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, a, b)


def add_points(scene: mujoco.MjvScene, points, rgba, radius: float = POINT_RADIUS_M) -> None:
    for p in np.asarray(points, float).reshape(-1, 3):
        geom = _next_geom(scene, mujoco.mjtGeom.mjGEOM_SPHERE, rgba)
        if geom is None:
            return
        geom.size[:] = radius
        geom.pos[:] = p


def _spread(n: int, limit: int) -> np.ndarray:
    """At most ``limit`` evenly spread indices of ``n`` items."""
    return np.unique(np.linspace(0, n - 1, min(n, limit)).astype(int)) if n else np.zeros(0, dtype=int)


def add_segments(scene: mujoco.MjvScene, segments, rgba, radius: float = TREE_RADIUS_M,
                 limit: int = MAX_SEARCH_GEOMS) -> None:
    """Separate segments (n, 2, 3), evenly subsampled to at most ``limit``."""
    segments = np.asarray(segments, float).reshape(-1, 2, 3)
    for a, b in segments[_spread(len(segments), limit)]:
        if np.linalg.norm(b - a) < 1e-6:
            continue
        geom = _next_geom(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, rgba)
        if geom is None:
            return
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, a, b)


def draw_search(scene: mujoco.MjvScene, searches: list[dict]) -> None:
    """RRT trees (from the start: green, from the goal: pink) and A* expanded voxel centres (blue) of a plan."""
    share = MAX_SEARCH_GEOMS // max(1, len(searches))  # chuỗi gắp-thả có hai lần tìm kiếm: chia đều số geom
    for search in searches:
        for edges, rgba in zip(search.get("rrt_trees", []), (RRT_START_RGBA, RRT_GOAL_RGBA)):
            add_segments(scene, edges, rgba, limit=share // 4)
            nodes = np.asarray(edges, float).reshape(-1, 2, 3)[:, 1]  # mỗi cạnh kết thúc ở một nút mới
            add_points(scene, nodes[_spread(len(nodes), share // 4)], rgba, radius=SEARCH_POINT_RADIUS_M)
        expanded = np.asarray(search.get("astar_expanded", np.zeros((0, 3))), float).reshape(-1, 3)
        add_points(scene, expanded[_spread(len(expanded), share)], ASTAR_RGBA, radius=SEARCH_POINT_RADIUS_M)


def add_solids(scene: mujoco.MjvScene, solids, margin: float, rgba) -> None:
    """Obstacle volumes grown by ``margin`` (the S2 shell of the Cartesian planners); planes are skipped."""
    shapes = {"box": mujoco.mjtGeom.mjGEOM_BOX, "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
              "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER}
    for solid in solids:
        if solid.kind not in shapes:
            continue
        geom = _next_geom(scene, shapes[solid.kind], rgba)
        if geom is None:
            return
        size = np.zeros(3)
        size[:len(solid.size)] = np.asarray(solid.size, float) + margin
        geom.size[:] = size
        geom.pos[:] = solid.center
        geom.mat[:] = solid.rotation

