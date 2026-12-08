"""Privileged expert: plans once from the task's true goal and serves the validated trajectory
as action chunks. It is the demonstration source and classical baseline, not a VLA."""
from __future__ import annotations

import numpy as np

from fable_robot.policies.base import Policy
from fable_robot.types import Observation


class PlanningError(RuntimeError):
    def __init__(self, info: dict):
        super().__init__(f"expert planning failed: {info.get('reason')}")
        self.info = info


class ExpertPolicy(Policy):
    def __init__(self, cfg, env):
        self.env = env
        self.target = env.task  # đích có đặc quyền; vlm_planner thay bằng ước lượng từ camera
        self.chunk_size = cfg.policy.chunk_size
        self.actions: np.ndarray | None = None
        self.plan_info: dict = {}
        self.start_step = 0

    def reset(self) -> None:
        self.actions = None

    def predict_action_chunk(self, obs: Observation) -> np.ndarray:
        env = self.env
        if self.actions is None:
            plan = env.planner.plan_to_pose(env.robot.read_state().q, self.target.target_tcp_pose(), env.rng)
            self.plan_info = plan.info
            if not plan.success:
                raise PlanningError(plan.info)
            self.actions, self.start_step = plan.trajectory.actions, env.step_count
        t = min(env.step_count - self.start_step, len(self.actions) - 1)
        chunk = self.actions[t: t + self.chunk_size]
        if len(chunk) < self.chunk_size:  # quá cuối: giữ nguyên đích
            chunk = np.vstack([chunk, np.repeat(chunk[-1:], self.chunk_size - len(chunk), axis=0)])
        return chunk
