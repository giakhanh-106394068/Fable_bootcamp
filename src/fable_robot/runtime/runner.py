"""One function per mode. Runners compose environment, policy, action queue and validator; none of
them branches on the robot name."""
from __future__ import annotations

import json
import logging
import time
from typing import Callable

import numpy as np

from fable_robot.config import RunConfig, dump_config, resolve_path
from fable_robot.policies import create_policy
from fable_robot.policies.expert import PlanningError
from fable_robot.runtime.action_queue import ActionQueue
from fable_robot.runtime.inference import EpisodeResult, run_episode
from fable_robot.runtime.metrics import summarize
from fable_robot.safety.validator import SafetyValidator
from fable_robot.simulation.environment import Environment

log = logging.getLogger("fable_robot")


class Run:
    """Run directory (resolved config + scene MJCF) and the components of one run."""

    def __init__(self, cfg: RunConfig, source: tuple | None = None):
        self.cfg, self.source = cfg, source
        self.dir = resolve_path(cfg.output_dir) / f"{time.strftime('%Y%m%d-%H%M%S')}_{cfg.robot.name}_{cfg.mode}"
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.yaml").write_text(dump_config(cfg))
        log.info("run dir %s", self.dir)

    def env(self, render: bool = True) -> Environment:
        env = Environment(self.cfg, render=render)
        (self.dir / "scene.xml").write_text(env.scene_mjcf)
        if not self.cfg.runtime.headless:
            env.sim.open_viewer()
        return env

    def write(self, name: str, data: dict | list) -> None:
        (self.dir / name).write_text(json.dumps(data, indent=2, default=float))


def make_loop(cfg: RunConfig, env: Environment, policy=None):
    """Policy (default: the configured one), action queue and validator; every action source uses all three."""
    policy = create_policy(cfg, env) if policy is None else policy
    queue = ActionQueue(policy, cfg.action_dim(), cfg.policy.chunk_size, cfg.policy.execution_horizon, env.dt)
    return policy, queue, make_safety(cfg, env)


def make_safety(cfg: RunConfig, env: Environment) -> SafetyValidator:
    """Action validator with the run's checks; Cartesian planners add their clearance minimum."""
    clearance = cfg.planner.min_clearance_m if cfg.planner.cartesian is not None else None
    return SafetyValidator(env.robot, env.kinematics, env.collision, cfg.safety, cfg.controller.frequency_hz,
                           min_clearance_m=clearance)


def _gripper_check(env: Environment) -> tuple[float, float]:
    hold = env.robot.read_state().q
    for _ in range(13):
        env.step(np.concatenate([hold, [1.0]]))
    closed = env.robot.read_state().gripper
    for _ in range(13):
        env.step(np.concatenate([hold, [0.0]]))
    return env.robot.read_state().gripper, closed


def run_simulation(run: Run) -> dict:
    """Model, joints, TCP, cameras and gripper check; with a viewer, holds home until it is closed."""
    from PIL import Image

    env = run.env()
    try:
        env.reset(run.cfg.seed)
        log.info("\n%s", env.robot.describe())
        frames = env.cameras.capture()
        for key, img in frames.images.items():
            Image.fromarray(img).save(run.dir / f"{key}.png")
        opened, closed = _gripper_check(env)
        report = {"robot": env.robot.status(), "cameras": env.cameras.describe(), "task": env.task.describe(),
                  "image_shapes": {k: list(v.shape) for k, v in frames.images.items()},
                  "gripper_open_closed": [opened, closed],
                  "tracking_error_rad": env.controller.tracking_error()}
        log.info("task %s: %s", env.task.name, env.task.instruction())
        log.info("cameras %s saved to %s; gripper open->closed %.3f->%.3f",
                 report["image_shapes"], run.dir, opened, closed)
        run.write("simulation_check.json", report)
        if not run.cfg.runtime.headless:
            hold = np.concatenate([env.robot.home, [0.0]])
            while env.step(hold):
                pass
        return report
    finally:
        env.close()


def _episodes(run: Run, seeds: list[int],
              on_result: Callable | None = None) -> tuple[list[EpisodeResult], list[float], int]:
    """Roll out the configured policy on ``seeds``; planning failures are counted, not raised."""
    env = run.env()
    results, failures = [], []
    policy = None
    try:
        policy, queue, safety = make_loop(run.cfg, env)
        for seed in seeds:
            try:
                r = run_episode(env, queue, safety, seed, max_steps=run.cfg.policy.max_episode_steps)
            except PlanningError as e:
                failures.append({"seed": seed, **e.info})
                log.info("seed %d: %s", seed, e)
                continue
            results.append(r)
            if policy.plan_info is not None:
                r.planning = policy.plan_info
            if on_result is not None:
                on_result(r, policy)
            log.info("seed %d: %s success=%s err=%.1fmm rejected=%d", seed, r.termination, r.success,
                     r.final["position_error_m"] * 1000, r.rejected_actions)
            if r.termination == "viewer_closed":
                break
        if failures:
            run.write("planning_failures.json", failures)
        return results, queue.latencies_s, len(failures)
    finally:
        if policy is not None:
            policy.close()
        env.close()


def run_expert(run: Run) -> dict:
    """Scripted expert episodes: endless with a viewer, `episodes` scenes headless."""
    n = run.cfg.episodes if run.cfg.runtime.headless else 1_000_000
    results, lat, pf = _episodes(run, [run.cfg.seed + i for i in range(n)])
    summary = summarize(results, lat, pf)
    run.write("summary.json", summary)
    return summary


def run_webui(run: Run) -> dict:
    """Serve the local web UI until it is interrupted; FastAPI is imported only for this mode."""
    from fable_robot.webui.app import serve

    return serve(run)


RUNNERS: dict[str, Callable[[Run], dict]] = {
    "simulation": run_simulation,
    "expert": run_expert,
    "webui": run_webui,
}


def run_mode(cfg: RunConfig, source: tuple | None = None) -> dict:
    """``source`` = (config path, overrides) the config was resolved from; the web UI rebuilds profiles from it."""
    return RUNNERS[cfg.mode](Run(cfg, source))
