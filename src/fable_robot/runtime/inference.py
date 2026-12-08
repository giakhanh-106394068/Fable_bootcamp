"""One synchronous closed-loop episode: observe -> policy chunk -> validate -> controller.
Shared by expert demos, collection (with a recorder), inference and evaluation."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from fable_robot.policies.base import EpisodeAborted, StageContext
from fable_robot.runtime.action_queue import ActionQueue
from fable_robot.safety.validator import SafetyValidator
from fable_robot.types import Observation


class ObservationError(ValueError):
    """The observation cannot be trusted; the policy must not run on it."""


def validate_observation(obs: Observation, cfg, sim_time: float, expect_images: bool = True) -> None:
    """Camera streams present, right shape/dtype and alive; state finite; observation not stale.
    ``expect_images`` is False only for environments built without cameras (tests with stub policies)."""
    cam = cfg.camera
    if expect_images and set(obs.images) != set(cam.cameras):
        raise ObservationError(f"camera keys {sorted(obs.images)} != configured {sorted(cam.cameras)}")
    for key, img in obs.images.items():
        if img.shape != (cam.height, cam.width, 3) or img.dtype != np.uint8:
            raise ObservationError(f"{key}: image {img.shape} {img.dtype}, expected {(cam.height, cam.width, 3)} uint8")
        if img.min() == img.max():  # cảnh render không bao giờ một màu phẳng: luồng hỏng hoặc trống
            raise ObservationError(f"{key}: constant image (stream lost?)")
    if obs.state.shape != (cfg.action_dim(),) or not np.all(np.isfinite(obs.state)):
        raise ObservationError(f"state {obs.state.shape} not finite or not ({cfg.action_dim()},)")
    if sim_time - obs.timestamp > cfg.safety.stale_tolerance_s:
        raise ObservationError(f"stale observation: {obs.timestamp:.4f} s, now {sim_time:.4f} s")


@dataclass
class EpisodeResult:
    seed: int
    success: bool
    # success | timeout | safety_stop | invalid_observation | viewer_closed | discarded | operator_quit | operator_stop
    # | expert_failed
    termination: str
    steps: int
    sim_time_s: float
    final: dict = field(default_factory=dict)
    task: dict = field(default_factory=dict)  # câu lệnh, khối đích, ô thả, đích (task.describe())
    collision_steps: int = 0
    rejected_actions: int = 0
    max_tracking_error_rad: float = 0.0
    min_clearance_m: float = float("inf")
    joint_travel_rad: float = 0.0
    tcp_path_m: float = 0.0
    safety_stats: dict = field(default_factory=dict)
    planning: dict = field(default_factory=dict)
    error: str = ""                     # lý do khi episode dừng không thành công


def run_episode(env, queue: ActionQueue, safety: SafetyValidator, seed: int, *,
                recorder=None, measure_clearance: bool = True, max_steps: int | None = None,
                command: dict | None = None, stop_on_rejection: bool = False,
                on_step: Callable[[], bool | None] | None = None) -> EpisodeResult:
    """``command`` (reset arguments: instruction/color/drop_zone/layout) selects the episode goal;
    ``stop_on_rejection`` ends the episode at the first rejected action (scripted demos must never contain holds);
    ``on_step`` runs after every control step and returning False ends the episode as ``operator_stop``."""
    task, policy = env.task, queue.policy
    max_steps = task.max_episode_steps if max_steps is None else max_steps
    max_reject = env.cfg.safety.max_consecutive_rejections
    env.reset(seed, **(command or {}))
    queue.reset()
    safety.reset()

    state = env.robot.read_state()
    res = EpisodeResult(seed, False, "timeout", 0, 0.0, task=task.describe())
    cached: list[Observation] = []
    held = consecutive_rejections = 0
    stage = None
    violations: list[str] = []
    # policy không mang luật theo giai đoạn (policy học): dùng luật tiếp xúc của task, cập nhật mỗi bước
    rules = task.contact_rules()
    task_stage = None if rules is None else StageContext(
        "task", replace(env.cfg.safety, min_tcp_height_m=rules[1]), rules[0], None)

    def observe() -> Observation:
        if not cached:
            obs = env.observe(render=True)
            validate_observation(obs, env.cfg, env.sim.time(), expect_images=env.cameras is not None)
            cached.append(obs)
        return cached[0]

    def check_physics() -> None:
        if not violations:
            reason = stage.physics_check()
            if reason:
                violations.append(f"{stage.name}: {reason}")

    def stop(termination: str, error: str = "") -> None:
        res.termination, res.error = termination, error
        queue.drop()
        env.robot.stop()

    while env.step_count < max_steps:
        cached.clear()
        try:
            if recorder is not None:
                obs = observe()  # state tại t, đo trước khi áp action của t
            action, scheduled = queue.next_action(observe)
        except ObservationError as e:  # không chạy policy hay ghi frame trên observation không tin cậy
            stop("invalid_observation", str(e))
            break
        except EpisodeAborted as e:  # người điều khiển kết thúc hoặc expert tự phát hiện lỗi; không tính thành công
            stop(e.termination, e.reason)
            break
        context = policy.stage_context() or task_stage
        if context is task_stage and task_stage is not None:
            task.track_contacts()  # trạng thái kẹp đo trước khi kiểm tra action của bước này
        if context is not stage and context is not None:
            # chunk mới thuộc giai đoạn khác: validator và đếm va chạm dùng quy tắc tiếp xúc của giai đoạn đó
            stage = context
            env.collision = stage.collision
            safety.configure(stage.safety, stage.collision, stage.min_clearance_m)
        verdict = safety.check(action, scheduled)
        if not verdict.ok:
            res.rejected_actions += 1
            if stop_on_rejection:
                stop("safety_stop", f"rejected action: {verdict.reason}")
                break
            queue.drop()
            safety.register_hold()
            consecutive_rejections += 1
            action = safety.hold_action()
            if consecutive_rejections >= max_reject:
                stop("safety_stop", f"{consecutive_rejections} consecutive rejections: {verdict.reason}")
                break
        else:
            consecutive_rejections = 0
        if recorder is not None:
            recorder.add(obs, action)
        physics = check_physics if stage is not None and stage.physics_check is not None else None
        if not env.step(action, on_substep=physics):
            res.termination = "viewer_closed"
            break
        if on_step is not None and on_step() is False:  # người điều khiển (web UI) dừng episode
            stop("operator_stop", "stopped by the operator")
            break
        if violations:
            stop("safety_stop", violations[0])
            break

        new = env.robot.read_state()
        res.joint_travel_rad += float(np.abs(new.q - state.q).sum())
        res.tcp_path_m += float(np.linalg.norm(new.tcp.pos - state.tcp.pos))
        res.max_tracking_error_rad = max(res.max_tracking_error_rad, env.controller.tracking_error())
        state = new
        if measure_clearance or safety.min_clearance_m is not None:
            clearance = env.collision.clearance()
            res.min_clearance_m = min(res.min_clearance_m, clearance)
            # so với ngưỡng của giai đoạn hiện tại, không phải giá trị nhỏ nhất từ đầu episode
            if safety.min_clearance_m is not None and clearance < safety.min_clearance_m:
                stop("safety_stop", "measured clearance below the planning minimum")
                break
        held = held + 1 if task.evaluate()["success"] else 0
        if held >= task.success_hold_steps and policy.finished():
            res.termination = "success"
            break

    res.final = task.evaluate()
    res.collision_steps = env.collision_events
    res.success = res.termination == "success" and res.collision_steps == 0
    res.steps, res.sim_time_s = env.step_count, env.sim.time()
    res.safety_stats = dict(safety.stats)
    return res
