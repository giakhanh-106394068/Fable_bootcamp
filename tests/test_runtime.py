import numpy as np
import pytest

from fable_robot.policies.base import Policy
from fable_robot.runtime.action_queue import ActionQueue
from fable_robot.runtime.inference import run_episode
from fable_robot.safety.validator import SafetyValidator
from fable_robot.types import Observation


class ConstantPolicy(Policy):
    def __init__(self, chunk):
        self.chunk, self.calls, self.resets = chunk, 0, 0

    def reset(self):
        self.resets += 1

    def predict_action_chunk(self, obs):
        self.calls += 1
        return self.chunk


def _obs(t=0.0):
    return Observation({}, np.zeros(7, np.float32), "", t)


def test_queue_requeries_every_horizon_with_schedule():
    pol = ConstantPolicy(np.zeros((50, 7), dtype=np.float32))
    q = ActionQueue(pol, 7, chunk_size=50, execution_horizon=10, dt=0.04)
    q.reset()
    times = [q.next_action(lambda: _obs(1.0))[1] for _ in range(25)]
    assert pol.calls == 3 and pol.resets == 1
    assert times[:3] == pytest.approx([1.0, 1.04, 1.08])


@pytest.mark.parametrize("shape", [(50, 6), (0, 7), (51, 7), (7,)])
def test_queue_rejects_bad_chunk_shapes(shape):
    q = ActionQueue(ConstantPolicy(np.zeros(shape, dtype=np.float32)), 7, 50, 10, 0.04)
    with pytest.raises(ValueError):
        q.next_action(_obs)


def _loop(env, chunk):
    q = ActionQueue(ConstantPolicy(chunk), 7, 50, 10, env.dt)
    s = SafetyValidator(env.robot, env.kinematics, env.collision, env.cfg.safety, env.cfg.controller.frequency_hz)
    return q, s


def test_unsafe_policy_triggers_safety_stop(make_env):
    env = make_env(render=False)
    bad = np.tile(np.r_[env.robot.home + 1.0, 0.0], (50, 1)).astype(np.float32)  # bước nhảy rất lớn
    q, s = _loop(env, bad)
    r = run_episode(env, q, s, seed=0, measure_clearance=False)
    assert r.termination == "safety_stop" and not r.success
    assert r.rejected_actions == env.cfg.safety.max_consecutive_rejections
    np.testing.assert_allclose(env.robot.read_state().q, env.robot.home, atol=1e-3)  # robot đứng yên


def test_scripted_demo_stops_at_the_first_rejected_action(make_env):
    env = make_env(render=False)
    bad = np.tile(np.r_[env.robot.home + 1.0, 0.0], (50, 1)).astype(np.float32)
    q, s = _loop(env, bad)
    r = run_episode(env, q, s, seed=0, measure_clearance=False, stop_on_rejection=True)
    assert r.termination == "safety_stop" and r.rejected_actions == 1 and r.steps == 0
    assert r.error == "rejected action: velocity_limit"  # demo không bao giờ chứa đoạn đứng giữ


class StagedPolicy(ConstantPolicy):
    def __init__(self, chunk, context):
        super().__init__(chunk)
        self.context = context

    def stage_context(self):
        return self.context


def test_stage_checks_apply_per_stage_and_reset_with_the_episode(make_env):
    from dataclasses import replace

    from fable_robot.policies.base import StageContext

    env = make_env(render=False)
    substeps = []

    def check():
        substeps.append(env.step_count)
        return "probe contact" if len(substeps) > env.cfg.substeps() + 10 else None

    hold = np.tile(np.r_[env.robot.home, 0.0], (50, 1)).astype(np.float32)
    stage = StageContext("probe", replace(env.cfg.safety, min_tcp_height_m=-1.0), env.scene_collision, 0.0, check)
    policy = StagedPolicy(hold, stage)
    q = ActionQueue(policy, 7, 50, 10, env.dt)
    s = SafetyValidator(env.robot, env.kinematics, env.collision, env.cfg.safety, env.cfg.controller.frequency_hz)
    r = run_episode(env, q, s, seed=0, measure_clearance=False)
    # kiểm tra chạy sau mỗi bước vật lý: vi phạm giữa bước điều khiển thứ hai dừng ngay bước đó
    assert r.termination == "safety_stop" and r.error == "probe: probe contact" and r.steps == 2
    assert s.cfg is stage.safety and s.min_clearance_m == 0.0
    policy.context = None
    r = run_episode(env, q, s, seed=0, measure_clearance=False, max_steps=3)
    assert r.termination == "timeout" and s.cfg is env.cfg.safety and s.min_clearance_m is None
    assert env.collision is env.scene_collision


def test_holding_policy_times_out(make_env):
    env = make_env(render=False)
    hold = np.tile(np.r_[env.robot.home, 0.0], (50, 1)).astype(np.float32)
    q, s = _loop(env, hold)
    r = run_episode(env, q, s, seed=0, measure_clearance=False)
    assert r.termination == "timeout" and r.rejected_actions == 0 and r.steps == env.task.max_episode_steps


@pytest.mark.parametrize("fault", ["black_image", "missing_camera", "nan_state", "stale"])
def test_invalid_observation_stops_before_policy_runs(make_env, monkeypatch, fault):
    env = make_env()  # có camera
    pol = ConstantPolicy(np.tile(np.r_[env.robot.home, 0.0], (50, 1)).astype(np.float32))
    q = ActionQueue(pol, 7, 50, 10, env.dt)
    s = SafetyValidator(env.robot, env.kinematics, env.collision, env.cfg.safety, env.cfg.controller.frequency_hz)
    real = env.observe

    def faulty(render=True):
        obs = real(render)
        if fault == "black_image":
            obs.images["eih"] = np.zeros_like(obs.images["eih"])
        elif fault == "missing_camera":
            obs.images.pop("eih")
        elif fault == "nan_state":
            obs.state[0] = np.nan
        else:
            obs.timestamp -= 1.0
        return obs

    monkeypatch.setattr(env, "observe", faulty)
    r = run_episode(env, q, s, seed=0, measure_clearance=False)
    assert r.termination == "invalid_observation" and not r.success and r.error
    assert pol.calls == 0 and r.steps == 0  # policy không bao giờ thấy observation lỗi; không có gì được áp dụng
