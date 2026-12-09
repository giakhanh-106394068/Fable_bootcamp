"""Task contract: scene objects, randomized reset, instruction, privileged goal and success."""
from __future__ import annotations

import numpy as np

from fable_robot.types import Pose


class Task:
    name: str
    target_geom_id: int | None = None  # chỉ lớp S2 của vật này được phép cho tiếp cận cuối

    def objects_xml(self) -> str:
        """MJCF bodies (children of <worldbody>) for the task objects."""
        raise NotImplementedError

    def bind(self, sim, robot) -> None:
        raise NotImplementedError

    def reset(self, rng: np.random.Generator, *, instruction: str | None = None,
              color: str | None = None, drop_zone: str | None = None, layout: list[dict] | None = None,
              target: int | None = None) -> None:
        """New episode; ``layout`` (one {color, x_m, y_m, yaw_rad} per block, base frame) replaces the random
        placement drawn from ``rng``; ``target`` selects the block by index."""
        raise NotImplementedError

    def instruction(self) -> str:
        raise NotImplementedError

    def describe(self) -> dict:
        """Describe the current instruction, target and goal."""
        raise NotImplementedError

    def target_tcp_pose(self) -> Pose:
        """Privileged TCP approach pose for the selected object."""
        raise NotImplementedError

    def goal_position_m(self) -> np.ndarray:
        """Final world position of the TCP (reaching) or object centre (pick/place)."""
        raise NotImplementedError

    def marked_goal_m(self) -> np.ndarray | None:
        """Where the target object should end up now, for the web viewer's marker; None when there is no such place."""
        return None

    def success_criteria(self) -> list[str]:
        """Success conditions in plain Vietnamese words, for the operator page."""
        raise NotImplementedError

    def after_step(self) -> None:
        """Update any task history from the latest physical control step."""

    def contact_rules(self):
        """(collision checker, minimum TCP height in m) with the task's allowed object contact, for policies that
        bring no stage rules (learned policies); None keeps the scene rules. Valid after ``reset``."""
        return None

    def track_contacts(self) -> None:
        """Update ``contact_rules`` from the measured contacts before each action is validated."""

    def reachability_targets(self) -> list[list[Pose]]:
        """For each extreme of the spawn region, equivalent goal poses (one must be reachable)."""
        raise NotImplementedError

    def evaluate(self) -> dict:
        """Current metrics; must include ``success`` (bool)."""
        raise NotImplementedError

    def object_pose(self) -> Pose | None:
        return None
