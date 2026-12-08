"""Policy selection: the scripted experts (reaching: one planned move, pick_place: stage-wise plan)."""
from __future__ import annotations

from fable_robot.config import RunConfig


def create_policy(cfg: RunConfig, env):
    if cfg.policy.type != "expert":
        raise NotImplementedError(f"policy type {cfg.policy.type!r} is not implemented")
    if cfg.task.name == "pick_place":
        from fable_robot.policies.pick_place_expert import PickPlaceExpertPolicy

        return PickPlaceExpertPolicy(cfg, env)
    from fable_robot.policies.expert import ExpertPolicy

    return ExpertPolicy(cfg, env)
