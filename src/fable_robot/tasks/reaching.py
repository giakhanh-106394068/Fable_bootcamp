"""Reach a top-down pre-grasp pose above the block named in the instruction."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fable_robot.config import SceneProfile, WorkspaceProfile, build_dataclass
from fable_robot.tasks.blocks import BlockTask, BlockTaskParams


@dataclass
class ReachingParams(BlockTaskParams):
    position_tolerance_m: float
    orientation_tolerance_deg: float
    settle_velocity_rad_s: float


class ReachingTask(BlockTask):
    name = "reaching"

    def __init__(self, params: dict, scene: SceneProfile, workspace: WorkspaceProfile):
        profile = build_dataclass(ReachingParams, params, "tasks/reaching")
        super().__init__(profile, scene, workspace)
        self.ori_tol = np.deg2rad(profile.orientation_tolerance_deg)

    def goal_position_m(self) -> np.ndarray:
        return self.target_tcp_pose().pos.copy()

    def success_criteria(self) -> list[str]:
        p = self.p
        return [f"TCP ở phía trên khối được nêu {p.pregrasp_offset_m * 1000:.0f} mm, sai lệch không quá "
                f"{p.position_tolerance_m * 1000:.0f} mm",
                f"trục tiếp cận lệch phương thẳng đứng không quá {p.orientation_tolerance_deg:g} độ",
                f"các khớp chậm hơn {p.settle_velocity_rad_s:g} rad/s trong {p.success_hold_steps} bước điều khiển"]

    def evaluate(self) -> dict:
        state = self.robot.read_state()
        pos_err = float(np.linalg.norm(state.tcp.pos - self.goal_position_m()))
        tilt = float(np.arccos(np.clip(-state.tcp.rot[2, 2], -1.0, 1.0)))
        settled = float(np.abs(state.dq).max()) < self.p.settle_velocity_rad_s
        return {"success": bool(pos_err < self.p.position_tolerance_m and tilt < self.ori_tol and settled),
                "position_error_m": pos_err, "orientation_error_rad": tilt, "settled": settled}
