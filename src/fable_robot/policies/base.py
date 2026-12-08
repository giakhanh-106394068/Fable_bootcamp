"""Policy contract. Policies return absolute action chunks and never touch a robot adapter."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from fable_robot.config import SafetyProfile
from fable_robot.types import Observation


class EpisodeAborted(RuntimeError):
    """Raised by a policy to end the episode without success (operator discard/quit, failed expert check)."""

    def __init__(self, termination: str, reason: str = ""):
        super().__init__(f"{termination}: {reason}" if reason else termination)
        self.termination, self.reason = termination, reason


@dataclass
class StageContext:
    """Checks for the actions of one task stage, e.g. task-defined grasp contact near the table."""
    name: str
    safety: SafetyProfile
    collision: object                    # CollisionChecker cho cả validator lẫn đếm va chạm vật lý
    min_clearance_m: float | None
    # gọi sau mỗi bước vật lý; trả về lý do khi vi phạm (va chạm lạ, phôi tuột) để dừng episode
    physics_check: Callable[[], str | None] | None = None


class Policy:
    plan_info: dict | None = None  # policy có kịch bản lập kế hoạch: thông tin episode, lưu kèm kết quả

    def reset(self) -> None:
        """Called at every episode boundary."""

    def predict_action_chunk(self, obs: Observation) -> np.ndarray:
        """(n, action_dim) absolute actions [q1..qn, gripper], 1 <= n <= chunk_size."""
        raise NotImplementedError

    def stage_context(self) -> StageContext | None:
        """Checks for the actions of the latest chunk; None keeps the run's defaults."""
        return None

    def finished(self) -> bool:
        """False while a scripted policy still has stages to execute; success is only counted after."""
        return True

    def close(self) -> None:
        """Release devices the policy opened (input readers); called once when the run ends."""
