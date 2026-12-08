"""Task selection by profile name; heavy modules are imported only for the selected task."""
from __future__ import annotations

from fable_robot.config import ConfigError, RunConfig

PLANNED = ("obstacle_avoidance",)


def create_task(cfg: RunConfig):
    name = cfg.task.name
    if name == "reaching":
        from fable_robot.tasks.reaching import ReachingTask

        return ReachingTask(cfg.task.params, cfg.scene, cfg.robot.workspace)
    if name == "pick_place":
        if not cfg.gripper.actuators:
            raise ConfigError(f"task pick_place grasps blocks, but gripper {cfg.gripper.name} is a rigid tool "
                              "without actuators")
        from fable_robot.tasks.pick_place import PickPlaceTask

        return PickPlaceTask(cfg.task.params, cfg.scene, cfg.robot.workspace)
    if name in PLANNED:
        raise NotImplementedError(f"task {name!r} is not implemented yet (AGENT.md milestone M7)")
    raise NotImplementedError(f"task {name!r} has no implementation")
