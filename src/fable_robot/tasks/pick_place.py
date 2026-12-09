"""Pick the named block and release it fully inside the named drop zone."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fable_robot.config import ConfigError, SceneProfile, WorkspaceProfile, build_dataclass
from fable_robot.planning.grasp_collision import GraspCollisionChecker
from fable_robot.tasks.blocks import BlockTask, BlockTaskParams

# Sàn TCP khi kẹp (tính từ mặt bàn): TCP được xuống tới mặt bàn + 15 mm (khối 35 mm kẹp ở nửa trên có TCP ~26 mm);
# va chạm của ngón với bàn vẫn do bộ kiểm tra va chạm chặn.
GRASP_FLOOR_M = 0.015


@dataclass
class PickPlaceParams(BlockTaskParams):
    min_lift_m: float
    support_tolerance_m: float
    settle_linear_m_s: float
    settle_angular_rad_s: float


class PickPlaceTask(BlockTask):
    name = "pick_place"

    def __init__(self, params: dict, scene: SceneProfile, workspace: WorkspaceProfile):
        profile = build_dataclass(PickPlaceParams, params, "tasks/pick_place")
        super().__init__(profile, scene, workspace)
        if not self.zones:
            raise ConfigError(f"pick_place requires drop zones in scene {scene.name!r}")
        thresholds = [profile.min_lift_m, profile.support_tolerance_m,
                      profile.settle_linear_m_s, profile.settle_angular_rad_s]
        if not all(np.isfinite(v) and v > 0 for v in thresholds):
            raise ConfigError("pick_place: lift, support and settling thresholds must be finite and positive")

    def reset(self, rng: np.random.Generator, *, instruction: str | None = None,
              color: str | None = None, drop_zone: str | None = None, layout: list[dict] | None = None,
              target: int | None = None) -> None:
        super().reset(rng, instruction=instruction, color=color, drop_zone=drop_zone, layout=layout, target=target)
        _, self.zone_center, self.zone_size = self.zones[self.scene.place_zones.index(self.command.drop_zone)]
        self.grasp = GraspCollisionChecker(self.robot, self.target_geom_id)
        self.initial_z = float(self.object_pose().pos[2])
        self.grasp_start_z: float | None = None
        self.max_grasp_lift_m = 0.

    def goal_position_m(self) -> np.ndarray:
        """Desired centre of the resting object in world coordinates."""
        if self.command is None:
            raise RuntimeError("pick_place: reset before reading the drop zone")
        return np.r_[self.zone_center, self.surface_z + self.size[2] / 2]

    def success_criteria(self) -> list[str]:
        p, zone = self.p, np.asarray(self.scene.place_zone_size_m) * 1000
        return [f"cả hai má kẹp giữ khối được nêu và nhấc nó lên ít nhất {p.min_lift_m * 1000:.0f} mm",
                f"khối nằm trọn trong ô thả {zone[0]:.0f} x {zone[1]:.0f} mm được nêu, trên mặt bàn "
                f"(sai lệch không quá {p.support_tolerance_m * 1000:.0f} mm)",
                "gripper đã nhả khối (má kẹp không còn chạm)",
                f"khối đứng yên (dưới {p.settle_linear_m_s:g} m/s và {p.settle_angular_rad_s:g} rad/s) "
                f"trong {p.success_hold_steps} bước điều khiển"]

    def after_step(self) -> None:
        data = self.sim.data
        if not self.grasp.grasped(data):
            self.grasp_start_z = None
            return
        z = float(data.qpos[self.grasp.adr + 2])
        if self.grasp_start_z is None:
            self.grasp_start_z = max(self.initial_z, z)
        self.max_grasp_lift_m = max(self.max_grasp_lift_m, z - self.grasp_start_z)

    def contact_rules(self):
        return self.grasp, GRASP_FLOOR_M

    def track_contacts(self) -> None:
        # Cả hai má chạm khối đích: kiểm tra giả định mang khối theo transform kẹp đo ở bước này, khối vẫn được
        # chạm mặt bàn. Nhả ra: khối lại là vật tĩnh, chỉ má kẹp được chạm.
        if self.grasp.grasped(self.sim.data):
            self.grasp.set_carry(supported=True)
        elif self.grasp.offset is not None:
            self.grasp.release()

    def evaluate(self) -> dict:
        obj = self.object_pose()
        goal = self.goal_position_m()
        delta = obj.pos - goal
        half = np.abs(obj.rot) @ self.half_size  # hộp bao của vật ở hướng hiện tại
        inside = bool(np.all(np.abs(delta[:2]) + half[:2] <= self.zone_size / 2))
        contacts = self.grasp.target_contacts(self.sim.data)
        bottom_error = abs(obj.pos[2] - half[2] - self.surface_z)
        on_table = self.grasp.surface in contacts and bottom_error < self.p.support_tolerance_m
        released = self.grasp.pads.isdisjoint(contacts)
        start = self._vadr[self.command.target_index]
        velocity = self.sim.data.qvel[start:start + 6]
        settled = (np.linalg.norm(velocity[:3]) < self.p.settle_linear_m_s
                   and np.linalg.norm(velocity[3:]) < self.p.settle_angular_rad_s)
        lifted = self.max_grasp_lift_m >= self.p.min_lift_m
        return {"success": bool(lifted and inside and on_table and released and settled),
                "lifted": lifted, "max_grasp_lift_m": self.max_grasp_lift_m, "inside": inside,
                "on_table": bool(on_table), "released": released, "settled": bool(settled),
                "position_error_m": float(np.linalg.norm(delta)), "error_xy_m": float(np.linalg.norm(delta[:2])),
                "orientation_error_rad": float(np.arccos(np.clip(obj.rot[2, 2], -1., 1.)))}
