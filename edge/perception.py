"""Block localisation from one aligned RGB-D frame (ARCHITECTURE.md, mục 7): back-project depth to the world frame,
keep points standing above the table, split them into connected blobs, name each blob by its colour and estimate
its centre and yaw. numpy only, so the same code runs on the board and in pytest on the PC against simulator truth.

Frames: camera = OpenCV optical (x right, y down, z forward), world = UR controller base; metres, radians.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

# Hue (độ) của màu khối trong ảnh render. Đỏ/xanh lá/xanh dương đo trên 60 cảnh eih (đỏ 0-6, xanh lá 115-130,
# xanh dương 200-224); cam/vàng/tím tính từ RGBA của randomizer, chưa đo. Camera thật cần đo lại.
# "black" nhận theo độ sáng, không theo hue.
HUES = {"red": 0.0, "orange": 27.0, "yellow": 53.0, "green": 125.0, "blue": 210.0, "purple": 283.0}
MIN_SATURATION = 0.35
MAX_HUE_DIFF = 25.0  # độ; màu bàn (hue ~29°) không bị tính là đỏ (0°)
MAX_BLACK_VALUE = 0.15
YAW_STEP_RAD = np.deg2rad(1.0)
TRIM_PERCENT = 2.0


@dataclass
class CameraModel:
    fx: float
    fy: float
    cx: float
    cy: float
    depth_unit_m: float          # giá trị một đơn vị depth uint16
    world_T_cam: np.ndarray      # (4, 4) pose của hệ quang học camera depth trong hệ world, lúc chụp


@dataclass
class Detection:
    color: str                   # màu thắng phiếu; "unknown" khi không màu nào chiếm đa số
    position_m: np.ndarray       # (3,) tâm khối trong hệ world (z = mặt trên đo được - nửa chiều cao)
    yaw_rad: float               # hướng cạnh ngắn (trục x của khối) quanh z world, trong [-pi/2, pi/2)
    pixels: int                  # số pixel của blob
    top_pixels: int              # số pixel thuộc mặt trên, dùng để tính tâm và yaw
    extent_m: np.ndarray         # (2,) cạnh [ngắn, dài] đo được của mặt trên
    color_share: float           # tỉ lệ pixel của blob mang màu thắng phiếu
    pixel_uv: np.ndarray         # (2,) tâm các pixel mặt trên trong ảnh (cột, hàng), pixel; chỗ đánh số cho VLM


def world_points(depth: np.ndarray, camera: CameraModel) -> tuple[np.ndarray, np.ndarray]:
    """(H, W, 3) world points and (H, W) validity of an aligned depth image (0 = no return)."""
    h, w = depth.shape
    z = depth.astype(np.float64) * camera.depth_unit_m
    # tâm pixel ở (cột + 0,5, hàng + 0,5): điểm chính cx = W/2 nằm giữa ảnh
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    cam = np.stack([(u - camera.cx) * z / camera.fx, (v - camera.cy) * z / camera.fy, z], axis=-1)
    T = np.asarray(camera.world_T_cam, dtype=np.float64)
    return cam @ T[:3, :3].T + T[:3, 3], z > 0


def hsv(rgb: np.ndarray) -> np.ndarray:
    """(..., 3) hue in degrees [0, 360), saturation and value in [0, 1] of uint8 RGB."""
    c = rgb.astype(np.float64) / 255.0
    mx, mn = c.max(axis=-1), c.min(axis=-1)
    delta = mx - mn
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    safe = np.where(delta > 0, delta, 1.0)
    hue = np.select([mx == r, mx == g], [((g - b) / safe) % 6, (b - r) / safe + 2], (r - g) / safe + 4) * 60.0
    hue = np.where(delta > 0, hue, 0.0)
    return np.stack([hue, np.where(mx > 0, delta / np.where(mx > 0, mx, 1.0), 0.0), mx], axis=-1)


def classify(rgb: np.ndarray, colors: list[str]) -> np.ndarray:
    """Per-pixel colour index into ``colors`` (nearest hue among the scene's colours, within MAX_HUE_DIFF), -1 when
    none fits."""
    pix = hsv(rgb)
    out = np.full(pix.shape[:-1], -1, dtype=int)
    hued = [(i, HUES[c]) for i, c in enumerate(colors) if c in HUES]
    if hued:
        diff = np.stack([np.abs((pix[..., 0] - hue + 180.0) % 360.0 - 180.0) for _, hue in hued], axis=-1)
        nearest = np.asarray([i for i, _ in hued])[diff.argmin(axis=-1)]
        coloured = ((pix[..., 1] >= MIN_SATURATION) & (pix[..., 2] > MAX_BLACK_VALUE)
                    & (diff.min(axis=-1) <= MAX_HUE_DIFF))
        out = np.where(coloured, nearest, out)
    if "black" in colors:
        out = np.where(pix[..., 2] <= MAX_BLACK_VALUE, colors.index("black"), out)
    return out


def components(mask: np.ndarray) -> list[np.ndarray]:
    """8-connected blobs of ``mask`` as (n, 2) arrays of (row, col); only the mask pixels are visited."""
    seen = np.zeros_like(mask, dtype=bool)
    h, w = mask.shape
    blobs = []
    for r0, c0 in zip(*np.nonzero(mask), strict=True):
        if seen[r0, c0]:
            continue
        seen[r0, c0] = True
        todo, blob = deque([(r0, c0)]), []
        while todo:
            r, c = todo.popleft()
            blob.append((r, c))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < h and 0 <= cc < w and mask[rr, cc] and not seen[rr, cc]:
                        seen[rr, cc] = True
                        todo.append((rr, cc))
        blobs.append(np.asarray(blob))
    return blobs


def footprint(xy: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Centre, yaw of the short side and [short, long] extents of a rectangle seen as noisy points (minimum trimmed
    area over 1° steps)."""
    origin = xy.mean(axis=0)
    d = xy - origin
    best = None
    for a in np.arange(0.0, np.pi / 2, YAW_STEP_RAD):
        axes = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        p = d @ axes.T
        # cắt TRIM % hai đầu: điểm nhiễu depth ở biên không làm phình hình chữ nhật
        lo, hi = np.percentile(p, TRIM_PERCENT, axis=0), np.percentile(p, 100 - TRIM_PERCENT, axis=0)
        ext = hi - lo
        if best is None or ext[0] * ext[1] < best[0]:
            best = (ext[0] * ext[1], a, ext, axes.T @ ((lo + hi) / 2))
    _, a, ext, mid = best
    yaw = a if ext[0] <= ext[1] else a + np.pi / 2  # trục có cạnh ngắn hơn là trục x của khối
    yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2     # khối đối xứng qua 180°
    # tâm hình chữ nhật, không phải trung bình điểm: mặt bên phía camera dồn điểm về một cạnh
    return origin + mid, float(yaw), np.sort(ext)


def detect_blocks(rgb: np.ndarray, depth: np.ndarray, camera: CameraModel, *, colors: list[str],
                  block_size_m: list[float], surface_z_m: float, min_pixels: int = 30,
                  top_tolerance_m: float = 0.004) -> list[Detection]:
    """Blocks of ``block_size_m`` [x, y, z] standing on the table at ``surface_z_m``, largest blob first.

    Points between 8 mm above the table and 20 mm above the block top belong to objects: the flat drop zones and the
    table fall below the band, the gripper fingers near the wrist camera above it."""
    if rgb.shape[:2] != depth.shape or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"rgb {rgb.shape} and depth {depth.shape} must be aligned (H, W, 3) and (H, W)")
    height = float(block_size_m[2])
    points, valid = world_points(depth, camera)
    rel = points[..., 2] - surface_z_m
    mask = valid & (rel > 0.008) & (rel < height + 0.02)
    labels = classify(rgb, colors)
    found = []
    for blob in components(mask):
        if len(blob) < min_pixels:
            continue
        rows, cols = blob[:, 0], blob[:, 1]
        votes = np.bincount(labels[rows, cols] + 1, minlength=len(colors) + 1)[1:]
        share = votes.max() / len(blob) if votes.size else 0.0
        color = colors[int(votes.argmax())] if share > 0.5 else "unknown"
        pts = points[rows, cols]
        # dải hẹp quanh mặt trên: ít điểm mặt bên lẫn vào (tâm, yaw ổn hơn); quá hẹp thì mất điểm khi depth nhiễu
        on_top = np.abs(pts[:, 2] - surface_z_m - height) < top_tolerance_m
        top = pts[on_top]
        if len(top) < min_pixels:  # chỉ thấy mặt bên (bị che): không đủ để định vị
            continue
        xy, yaw, extent = footprint(top[:, :2])
        centre = np.r_[xy, np.median(top[:, 2]) - height / 2]
        uv = np.array([cols[on_top].mean(), rows[on_top].mean()]) + 0.5  # tâm pixel ở (cột + 0,5, hàng + 0,5)
        found.append(Detection(color, centre, yaw, len(blob), len(top), extent, float(share), uv))
    return sorted(found, key=lambda d: -d.pixels)
