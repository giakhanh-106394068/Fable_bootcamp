"""Image the edge VLM sees (ARCHITECTURE.md mục 8, prompt v6): the wrist frame turned by quarter turns so that the
robot base is at the bottom, with the number perception gave each block drawn on its top face (set-of-mark prompting).

numpy only: digits come from the bitmap below, not from a font, so the board (Debian's Pillow) and the PC draw
pixel-identical images, the same ones the benchmark and any training data use.
"""
from __future__ import annotations

import numpy as np

# chữ số 5 x 7 điểm, phóng DIGIT_SCALE lần; "#" là nét
DIGITS = {
    "0": (".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."),
    "1": ("..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."),
    "2": (".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"),
    "3": ("####.", "....#", "....#", ".###.", "....#", "....#", "####."),
    "4": ("...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."),
    "5": ("#####", "#....", "####.", "....#", "....#", "#...#", ".###."),
    "6": (".###.", "#....", "#....", "####.", "#...#", "#...#", ".###."),
    "7": ("#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."),
    "8": (".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."),
    "9": (".###.", "#...#", "#...#", ".####", "....#", "....#", ".###."),
}
DIGIT_SCALE = 2
MARK_RADIUS_PX = 9.0   # đĩa trắng viền đen; chữ số 10 x 14 px nằm gọn bên trong
WHITE, BLACK = (255, 255, 255), (0, 0, 0)


def upright_turns(world_T_cam: np.ndarray, surface_z_m: float) -> int:
    """Counter-clockwise quarter turns (``np.rot90``) that put the direction away from the robot base, at the point
    the optical axis meets the table, at the top of the image. World frame = robot base."""
    T = np.asarray(world_T_cam, dtype=np.float64)
    position, axis = T[:3, 3], T[:3, 2]
    if axis[2] > -1e-6:
        raise ValueError("the camera does not look down at the table")
    look = position + axis * (surface_z_m - position[2]) / axis[2]
    away = np.r_[look[:2], 0.0]
    if np.linalg.norm(away) < 1e-6:
        raise ValueError("the camera looks at the robot base: no direction away from it")
    # hướng đó trong ảnh: cột sang phải (trục x quang học), hàng xuống dưới (trục y)
    direction = np.array([away @ T[:3, 0], away @ T[:3, 1]])
    return max(range(4), key=lambda k: -turn_vector(direction, k)[1])


def turn_vector(v: np.ndarray, turns: int) -> np.ndarray:
    """Image vector (right, down) after ``turns`` counter-clockwise quarter turns of the image."""
    a, b = float(v[0]), float(v[1])
    for _ in range(turns % 4):
        a, b = b, -a
    return np.array([a, b])


def turn_point(uv: np.ndarray, turns: int, width: int, height: int) -> np.ndarray:
    """Pixel position (column, row; continuous, top-left corner = 0) after ``turns`` counter-clockwise quarter turns
    of a ``width`` x ``height`` image, the same turn as ``np.rot90(image, turns)``."""
    u, v, w, h = float(uv[0]), float(uv[1]), width, height
    for _ in range(turns % 4):
        u, v, w, h = v, w - u, h, w
    return np.array([u, v])


def _paint(image: np.ndarray, mask: np.ndarray, top: int, left: int, color: tuple[int, int, int]) -> None:
    """Colour the pixels of ``mask`` placed with its top-left corner at (top, left), clipped to the image."""
    h, w = image.shape[:2]
    r0, c0 = max(top, 0), max(left, 0)
    r1, c1 = min(top + mask.shape[0], h), min(left + mask.shape[1], w)
    if r0 < r1 and c0 < c1:
        image[r0:r1, c0:c1][mask[r0 - top:r1 - top, c0 - left:c1 - left]] = color


def draw_mark(image: np.ndarray, number: int, centre: np.ndarray) -> None:
    """White disc with a black rim and ``number`` in black, centred at ``centre`` (column, row), in place."""
    cx, cy = float(centre[0]), float(centre[1])
    r = MARK_RADIUS_PX
    top, left = int(np.floor(cy - r)), int(np.floor(cx - r))
    size = int(np.ceil(2 * r)) + 2
    rows, cols = np.mgrid[top:top + size, left:left + size] + 0.5
    d = np.hypot(cols - cx, rows - cy)
    _paint(image, d <= r, top, left, BLACK)
    _paint(image, d <= r - 1.0, top, left, WHITE)
    text = str(number)
    glyphs = np.hstack([np.pad(np.array([[c == "#" for c in row] for row in DIGITS[ch]]), ((0, 0), (0, 1)))
                        for ch in text])[:, :-1]
    glyphs = np.kron(glyphs, np.ones((DIGIT_SCALE, DIGIT_SCALE), dtype=bool)).astype(bool)
    gh, gw = glyphs.shape
    _paint(image, glyphs, int(round(cy - gh / 2)), int(round(cx - gw / 2)), BLACK)


def vlm_image(rgb: np.ndarray, marks: list[tuple[int, np.ndarray]], turns: int) -> np.ndarray:
    """``rgb`` (H, W, 3) uint8 turned by ``turns`` quarter turns, with each (number, pixel centre in the unturned
    image) drawn as a mark."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"expected an (H, W, 3) uint8 image, got {rgb.shape} {rgb.dtype}")
    h, w = rgb.shape[:2]
    out = np.ascontiguousarray(np.rot90(rgb, turns))
    for number, uv in marks:
        if not 0 <= number or not all(ch in DIGITS for ch in str(number)):
            raise ValueError(f"mark {number!r} is not a non-negative integer")
        draw_mark(out, number, turn_point(np.asarray(uv, dtype=float), turns, w, h))
    return out
