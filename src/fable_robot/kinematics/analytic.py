"""Closed-form IK of the UR-type 6R arm (UR3e, FR5): standard DH with alpha = [pi/2, 0, 0, pi/2, -pi/2, 0],
a1 = a4 = a5 = a6 = 0 and d2 = d3 = 0. A flange pose has up to eight solutions: shoulder (q1), wrist (q5) and
elbow (q3) each take one of two values."""
from __future__ import annotations

import mujoco
import numpy as np

from fable_robot.config import ConfigError, DHProfile
from fable_robot.kinematics.transforms import rotation_error
from fable_robot.types import Pose

SINGULAR_SIN = 1e-9  # |sin q5| dưới mức này: trục khớp 4 và 6 thẳng hàng, q6 không xác định
# bảng DH lệch model tới ~0.2 mm: ở biên tầm với (tay duỗi thẳng, cổ tay thẳng) cos tính ra vượt 1 chút; kẹp về ±1
# thay vì bỏ nhánh, bước tinh chỉnh trên model quyết định nghiệm có thật hay không
BOUNDARY_SLACK = 1e-2
LIMIT_SLACK_RAD = 1e-3  # điểm xuất phát ngoài giới hạn khớp trong mức này vẫn được tinh chỉnh (bị kẹp vào trong)


def dh_transform(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    """Standard DH link transform Rz(theta) Tz(d) Tx(a) Rx(alpha) (m, rad)."""
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st],
                     [0.0, sa, ca, d], [0.0, 0.0, 0.0, 1.0]])


def dh_forward(q, dh: DHProfile) -> np.ndarray:
    """Flange pose (4x4) in the DH base frame."""
    t = np.eye(4)
    for args in zip(q, dh.d, dh.a, dh.alpha):
        t = t @ dh_transform(*args)
    return t


def _rigid_inverse(t: np.ndarray) -> np.ndarray:
    """Inverse of a rigid 4x4 transform (cheaper than a general matrix inverse)."""
    out = np.eye(4)
    out[:3, :3] = t[:3, :3].T
    out[:3, 3] = -t[:3, :3].T @ t[:3, 3]
    return out


def ur_type_solutions(flange: np.ndarray, dh: DHProfile, q_near: np.ndarray) -> list[np.ndarray]:
    """Joint solutions (rad, each in (-pi, pi]) of the flange pose (4x4, DH base frame): exact inside the reach,
    clamped approximations within ``BOUNDARY_SLACK`` of its edge; ``q_near`` sets q6 at the wrist singularity."""
    d1, d4, d5, d6 = dh.d[0], dh.d[3], dh.d[4], dh.d[5]
    a2, a3 = dh.a[1], dh.a[2]
    rot, p = flange[:3, :3], flange[:3, 3]
    n, s, z = rot[:, 0], rot[:, 1], rot[:, 2]
    p5 = p - d6 * z  # gốc hệ 5; thành phần của nó dọc trục khớp 2-4 (z1) luôn bằng d4
    rho = float(np.hypot(p5[0], p5[1]))
    if rho == 0.0 or abs(d4) / rho > 1.0 + BOUNDARY_SLACK:
        return []
    phi, offset = float(np.arctan2(p5[1], p5[0])), float(np.arcsin(np.clip(d4 / rho, -1.0, 1.0)))
    solutions = []
    for q1 in (phi + offset, phi + np.pi - offset):  # vai: hai phía
        z1 = np.array([np.sin(q1), -np.cos(q1), 0.0])
        c5 = (p @ z1 - d4) / d6  # trục flange so với z1 cho cos q5
        if abs(c5) > 1.0 + BOUNDARY_SLACK:
            continue
        for q5 in (np.arccos(np.clip(c5, -1.0, 1.0)), -np.arccos(np.clip(c5, -1.0, 1.0))):  # cổ tay lật / không
            s5 = np.sin(q5)
            q6 = q_near[5] if abs(s5) < SINGULAR_SIN else np.arctan2(-(s @ z1) / s5, (n @ z1) / s5)
            t14 = (_rigid_inverse(dh_transform(q1, d1, 0.0, dh.alpha[0])) @ flange
                   @ _rigid_inverse(dh_transform(q5, d5, 0.0, dh.alpha[4]) @ dh_transform(q6, d6, 0.0, dh.alpha[5])))
            # khớp 2-3 là tay phẳng hai khâu trong hệ 1: gốc hệ 3 = gốc hệ 4 lùi d4 dọc z1
            x, y = t14[0, 3], t14[1, 3]
            c3 = (x * x + y * y - a2 * a2 - a3 * a3) / (2.0 * a2 * a3)
            if abs(c3) > 1.0 + BOUNDARY_SLACK:
                continue
            for q3 in (np.arccos(np.clip(c3, -1.0, 1.0)), -np.arccos(np.clip(c3, -1.0, 1.0))):  # khuỷu trên / dưới
                q2 = np.arctan2(y, x) - np.arctan2(a3 * np.sin(q3), a2 + a3 * np.cos(q3))
                q4 = np.arctan2(t14[1, 0], t14[0, 0]) - q2 - q3  # q2 + q3 + q4 = góc quay quanh z1 của hệ 4
                q = np.array([q1, q2, q3, q4, q5, q6])
                solutions.append(np.arctan2(np.sin(q), np.cos(q)))
    return solutions


def nearest_equivalent(q: np.ndarray, reference: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray | None:
    """Per joint, the angle q + 2*pi*k inside [lo, hi] closest to ``reference``; None if a joint has none."""
    k = np.round((reference - q) / (2.0 * np.pi))
    options = q + 2.0 * np.pi * (k + np.array([[-1.0], [0.0], [1.0]]))  # (3, khớp): ba góc tương đương gần nhất
    distance = np.where((options >= lo) & (options <= hi), np.abs(options - reference), np.inf)
    best = distance.argmin(axis=0)
    if np.isinf(distance[best, np.arange(q.size)]).any():
        return None
    return options[best, np.arange(q.size)]


def _homogeneous(pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = rot, pos
    return m


class AnalyticIK:
    """Closed-form candidates for a world-frame TCP target. The DH base and flange-to-TCP transforms are measured
    on the simulation model; a DH table that disagrees with the model is refused."""

    def __init__(self, robot, dh: DHProfile, lo: np.ndarray, hi: np.ndarray, check_m: float = 1e-3):
        self.dh, self.lo, self.hi = dh, lo, hi
        model = robot.sim.model
        data = mujoco.MjData(model)
        flange, sid = model.body(robot.profile.flange_body).id, robot.tcp_site_id

        def frames(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            data.qpos[robot.qpos_adr] = q
            mujoco.mj_kinematics(model, data)
            return (_homogeneous(data.xpos[flange], data.xmat[flange].reshape(3, 3)),
                    _homogeneous(data.site_xpos[sid], data.site_xmat[sid].reshape(3, 3)))

        world_flange, world_tcp = frames(robot.home)
        self.tcp_T_flange = np.linalg.inv(world_tcp) @ world_flange
        world_base = world_flange @ np.linalg.inv(dh_forward(robot.home, dh))
        self.base_T_world, self.world_T_base = np.linalg.inv(world_base), world_base
        # bảng DH công bố có thể lệch URDF cỡ 0.1 mm (FR5); sai dấu hay sai số liệu thì lệch hàng cm
        q = np.clip(robot.home + np.linspace(0.4, -0.3, robot.dof), lo, hi)
        world_flange, _ = frames(q)
        dh_flange = world_base @ dh_forward(q, dh)
        dp = float(np.linalg.norm(dh_flange[:3, 3] - world_flange[:3, 3]))
        dr = float(np.linalg.norm(rotation_error(dh_flange[:3, :3], world_flange[:3, :3])))
        if dp > check_m or dr > 10 * check_m:
            raise ConfigError(f"robot {robot.name}: dh parameters differ from {robot.profile.model_path} by "
                              f"{dp:.2e} m / {dr:.2e} rad at q={np.round(q, 3).tolist()}")

    def candidates(self, target: Pose, reference: np.ndarray) -> tuple[list[np.ndarray], str]:
        """Joint solutions inside the limits, each joint wrapped nearest to ``reference``, and the reason when
        there is none ("unreachable" or "joint_limits")."""
        flange = self.base_T_world @ _homogeneous(target.pos, target.rot) @ self.tcp_T_flange
        raw = ur_type_solutions(flange, self.dh, reference)
        inside = [np.clip(w, self.lo, self.hi) for q in raw if (w := nearest_equivalent(
            q, reference, self.lo - LIMIT_SLACK_RAD, self.hi + LIMIT_SLACK_RAD)) is not None]
        return inside, "" if inside else ("joint_limits" if raw else "unreachable")
