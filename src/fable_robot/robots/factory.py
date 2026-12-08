"""Select the one robot adapter of a run. Vendor SDK adapters (M9) import their SDK lazily here."""
from __future__ import annotations

from fable_robot.config import ConfigError, RunConfig
from fable_robot.robots.base import Robot


def create_robot(cfg: RunConfig, sim, gripper) -> Robot:
    if cfg.execution == "simulation":
        from fable_robot.robots.mujoco_robot import MuJoCoRobot

        return MuJoCoRobot(cfg.robot, sim, gripper)
    raise ConfigError(f"execution {cfg.execution!r}: no adapter is implemented or authorized")
