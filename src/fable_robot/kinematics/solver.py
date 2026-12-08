"""FK, Jacobian and multi-seed damped-least-squares IK. FK and Jacobian come from the simulation model (MuJoCo, on
a private MjData); solving never writes to the live simulation."""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from fable_robot.config import KinematicsProfile
from fable_robot.kinematics.transforms import rotation_error
from fable_robot.types import Pose

# sàn của giảm chấn: giữ JJ^T + λI khả nghịch đúng tại điểm kỳ dị khi sai số đã cỡ 1e-10 (λ = |e|^2 ~ 1e-20)
MIN_DAMPING = 1e-12
# nghiệm IK nằm trong giới hạn của validator thêm đoạn này: action đi qua hàng đợi ở float32 (làm tròn ~2,4e-7 rad
# ở 3 rad), nghiệm bị cắt đúng ở giới hạn sẽ bị từ chối sau khi làm tròn
FLOAT32_GUARD_RAD = 1e-6

@dataclass
class IKResult:
    q: np.ndarray
    success: bool
    position_error_m: float
    orientation_error_rad: float
    reason: str = ""                 # "", "not_converged"


class MuJoCoChain:
    """TCP pose and Jacobian from the simulation model on a private MjData; other bodies (objects) are copied
    from the live state for context."""

    def __init__(self, robot):
        self.robot, self.model = robot, robot.sim.model
        self.data = mujoco.MjData(self.model)
        self._jacp, self._jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))

    def pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """TCP position (m) and rotation in the world frame at ``q``; ``jacobian`` then refers to this ``q``."""
        self.data.qpos[:] = self.robot.sim.data.qpos
        self.data.qpos[self.robot.qpos_adr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        sid = self.robot.tcp_site_id
        return self.data.site_xpos[sid].copy(), self.data.site_xmat[sid].reshape(3, 3).copy()

    def jacobian(self) -> np.ndarray:
        """(6, dof) TCP Jacobian at the last ``pose`` configuration: linear rows then angular, world frame."""
        mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.robot.tcp_site_id)
        cols = self.robot.dof_adr
        return np.vstack([self._jacp[:, cols], self._jacr[:, cols]])


class Kinematics:
    def __init__(self, robot, profile: KinematicsProfile):
        self.robot, self.p = robot, profile
        self.chain = MuJoCoChain(robot)  # backend và ik đã được config.validate kiểm tra
        lim = robot.joint_limits()
        guard = robot.limit_margin + FLOAT32_GUARD_RAD
        self.lo, self.hi = lim[:, 0] + guard, lim[:, 1] - guard
        self.analytic = None
        if profile.ik == "analytic":
            from fable_robot.kinematics.analytic import AnalyticIK

            self.analytic = AnalyticIK(robot, robot.profile.dh, self.lo, self.hi)

    def forward(self, q: np.ndarray) -> Pose:
        """TCP pose (world frame) at joint configuration ``q``."""
        return Pose.from_matrix(*self.chain.pose(np.asarray(q, dtype=np.float64)))

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """(6, dof) TCP Jacobian: rows linear (m/rad) then angular (rad/rad), world frame."""
        self.chain.pose(np.asarray(q, dtype=np.float64))
        return self.chain.jacobian()

    def inverse(self, target: Pose, seed: np.ndarray) -> IKResult:
        """Solution within the joint limits (minus margin): with ik analytic the refined closed-form solution
        nearest to ``seed``, otherwise a single DLS solve from ``seed``."""
        if self.analytic is None:
            return self._refine(target, seed)
        found, reason = self._analytic(target, seed, first_only=True)
        if found:
            return found[0]
        q = np.clip(np.asarray(seed, dtype=np.float64), self.lo, self.hi)
        pos, rot = self.chain.pose(q)
        return IKResult(q, False, float(np.linalg.norm(target.pos - pos)),
                        float(np.linalg.norm(rotation_error(rot, target.rot))), reason)

    def _analytic(self, target: Pose, seed: np.ndarray, first_only: bool = False) -> tuple[list[IKResult], str]:
        """Closed-form solutions refined on the chain (the DH table differs from the model by up to ~0.2 mm),
        distinct and nearest to ``seed`` first (only the nearest that refines with ``first_only``), and the
        reason when there is none."""
        seed = np.asarray(seed, dtype=np.float64)
        candidates, reason = self.analytic.candidates(target, seed)
        # tinh chỉnh nhánh gần seed trước: inverse dừng ở nhánh đầu tiên hội tụ thay vì tinh chỉnh cả 8
        candidates.sort(key=lambda c: float(np.abs(c - seed).sum()))
        found: list[IKResult] = []
        for c in candidates:
            r = self._refine(target, c)
            if r.success and all(np.abs(r.q - f.q).max() > self.p.duplicate_tolerance_rad for f in found):
                found.append(r)
                if first_only:
                    break
        if candidates and not found:
            reason = "not_converged"
        return sorted(found, key=lambda r: float(np.abs(r.q - seed).sum())), reason

    def _refine(self, target: Pose, seed: np.ndarray) -> IKResult:
        """Single DLS solve from ``seed`` within the joint limits (minus margin)."""
        p = self.p
        q = np.clip(np.asarray(seed, dtype=np.float64), self.lo, self.hi)
        target_rot = target.rot
        pe = re = np.inf
        for _ in range(p.max_iterations):
            pos, rot = self.chain.pose(q)
            dp = target.pos - pos
            dr = rotation_error(rot, target_rot)
            pe, re = float(np.linalg.norm(dp)), float(np.linalg.norm(dr))
            if pe < p.position_tolerance_m and re < p.orientation_tolerance_rad:
                return IKResult(q, True, pe, re)
            err = np.concatenate([dp, dr])
            # giảm chấn kiểu Levenberg-Marquardt: đủ lớn khi còn xa, về ~0 gần nghiệm để hội tụ tới ngưỡng 1e-10 m
            damping = min(p.damping, max(float(err @ err), MIN_DAMPING))
            jac = self.chain.jacobian()
            dq = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(6), err)
            # khớp đã ở giới hạn mà bước đẩy ra ngoài: bỏ cột của nó, giải lại bằng các khớp còn lại; không thì
            # phép cắt bỏ phần bước đó và DLS đứng yên cạnh nghiệm (A2: cổ tay ±30°, ±45°)
            stuck = ((q <= self.lo) & (dq < 0)) | ((q >= self.hi) & (dq > 0))
            if stuck.any() and not stuck.all():
                jac = jac * ~stuck
                dq = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(6), err)
            dq *= min(1.0, p.max_step_rad / max(np.abs(dq).max(), 1e-12))  # bước bị chặn để ổn định
            q = np.clip(q + dq, self.lo, self.hi)
        return IKResult(q, False, pe, re, "not_converged")

    def seeds(self, seed: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
        p, home = self.p, self.robot.home
        seeds = [np.asarray(seed, dtype=np.float64), home]
        seeds += [np.clip(home + rng.normal(0.0, p.seed_std_rad, self.robot.dof), self.lo, self.hi)
                  for _ in range(p.random_seeds)]
        return seeds

    def inverse_all(self, target: Pose, seed: np.ndarray, rng: np.random.Generator) -> list[IKResult]:
        """Distinct successful solutions nearest ``seed`` first: every closed-form branch (ik analytic, ``rng``
        unused) or DLS solves from ``seed``, home and random restarts."""
        if self.analytic is not None:
            return self._analytic(target, seed)[0]
        seeds = self.seeds(seed, rng)
        found: list[IKResult] = []
        for s in seeds:
            r = self._refine(target, s)
            if r.success and all(np.abs(r.q - f.q).max() > self.p.duplicate_tolerance_rad for f in found):
                found.append(r)
        return sorted(found, key=lambda r: float(np.abs(r.q - seeds[0]).sum()))
