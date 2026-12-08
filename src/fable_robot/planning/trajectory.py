"""Joint-space time parameterization: minimum-jerk segments sized to velocity/acceleration limits."""
from __future__ import annotations

import numpy as np

# min-jerk: vận tốc đỉnh = 1,875 * dq / T, gia tốc đỉnh = 5,7735 * dq / T^2
_MJ_VEL, _MJ_ACC = 1.875, 5.7735


def min_jerk(q0: np.ndarray, q1: np.ndarray, n: int) -> np.ndarray:
    """``n`` samples of a min-jerk segment, excluding q0 and ending exactly at q1."""
    tau = np.arange(1, n + 1) / n
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    return q0 + s[:, None] * (q1 - q0)


def segment_duration(q0: np.ndarray, q1: np.ndarray, vmax: np.ndarray, amax: np.ndarray, min_s: float) -> float:
    dq = np.abs(np.asarray(q1) - np.asarray(q0))
    return max(min_s, float((_MJ_VEL * dq / vmax).max()), float(np.sqrt(_MJ_ACC * dq / amax).max()))


def timed_segment(q0, q1, vmax, amax, rate_hz: float, min_s: float) -> np.ndarray:
    n = max(1, int(np.ceil(segment_duration(q0, q1, vmax, amax, min_s) * rate_hz)))
    return min_jerk(np.asarray(q0, float), np.asarray(q1, float), n)


def timed_polyline(knots: np.ndarray, vmax: np.ndarray, amax: np.ndarray, rate_hz: float,
                   min_s: float, max_steps: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Time one Cartesian leg through its IK knots; stop at leg boundaries, not at every IK sample.

    Returns joint references and their fractions along the leg, excluding the start.
    """
    moves = np.abs(np.diff(knots, axis=0))
    travel = moves.sum(axis=0)
    duration = segment_duration(np.zeros_like(travel), travel, vmax, amax, min_s)
    n = max(1, int(np.ceil(duration * rate_hz)))
    fractions = np.linspace(0., 1., len(knots))
    arc = np.r_[0., np.cumsum((moves / vmax).max(axis=1))]
    arc = arc / arc[-1] if arc[-1] > 0 else fractions
    while n <= max_steps:
        t = np.arange(1, n + 1) / n
        distance = t**3 * (10 + t * (-15 + 6 * t))
        s = np.interp(distance, arc, fractions)
        refs = np.column_stack([np.interp(s, fractions, joint) for joint in knots.T])
        vel = np.diff(np.vstack([knots[0], refs]), axis=0) * rate_hz
        zero = np.zeros_like(travel)
        acc = np.diff(np.vstack([zero, vel, zero]), axis=0) * rate_hz
        acc[[0, -1]] *= 2  # chừa một nửa gia tốc biên cho đoạn kề
        factor = max(float((np.abs(vel) / vmax).max()), float(np.sqrt((np.abs(acc) / amax).max())))
        if factor <= 1.0:
            return refs, s
        n = max(n + 1, int(np.ceil(n * factor)))
    return None


def interpolate(q0: np.ndarray, q1: np.ndarray, max_step: float) -> np.ndarray:
    """Points from q0 (exclusive) to q1 (inclusive) spaced at most ``max_step`` per joint."""
    n = max(1, int(np.ceil(np.abs(np.asarray(q1) - np.asarray(q0)).max() / max_step)))
    return q0 + (np.arange(1, n + 1) / n)[:, None] * (q1 - q0)



def stop_along(last: np.ndarray, refs: np.ndarray, amax: np.ndarray, rate_hz: float) -> np.ndarray:
    """References that bring a motion running ``last`` -> ``refs[0]`` -> ``refs[1]`` ... to rest on the same path,
    slowing at a constant rate along the path's joint-space length; no joint exceeds ``amax`` (rad/s^2) on a straight
    path (the caller keeps a margin for curvature). A rest shorter than the braking distance is returned unchanged:
    the motion already stops at its end."""
    path = np.vstack([last, refs])
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    speed = (length[1] - length[0]) * rate_hz               # tốc độ dọc đường lúc bắt đầu dừng, rad/s
    decel = float(np.min(amax))                              # thành phần mỗi khớp <= tổng dọc đường
    if speed ** 2 / (2 * decel) >= length[-1]:
        return np.asarray(refs, float).copy()  # đường còn lại ngắn hơn quãng hãm: nó tự dừng ở cuối, êm hơn
    n = max(2, int(np.ceil(speed / decel * rate_hz)))
    t = np.arange(1, n + 1) / rate_hz
    done = np.minimum(speed * t - 0.5 * speed / (n / rate_hz) * t ** 2, length[-1])
    k = np.clip(np.searchsorted(length, done, side="right") - 1, 0, len(path) - 2)
    frac = (done - length[k]) / np.maximum(length[k + 1] - length[k], 1e-12)
    return path[k] + (path[k + 1] - path[k]) * np.clip(frac, 0.0, 1.0)[:, None]
