import numpy as np
import pytest

from fable_robot.safety.validator import SafetyValidator


@pytest.fixture
def setup(make_env):
    env = make_env(render=False)
    env.reset(0)
    v = SafetyValidator(env.robot, env.kinematics, env.collision, env.cfg.safety, env.cfg.controller.frequency_hz)
    v.reset()
    return env, v


def test_small_step_is_accepted(setup):
    env, v = setup
    a = np.r_[env.robot.home + 1e-4, 0.0]
    assert v.check(a, scheduled_time=0.0).ok
    np.testing.assert_allclose(v.hold_action(), a, atol=1e-6)


@pytest.mark.parametrize("make_action, reason", [
    (lambda h: np.r_[h, np.nan], "invalid_shape_or_nonfinite"),
    (lambda h: h, "invalid_shape_or_nonfinite"),
    (lambda h: np.r_[h, 1.2], "gripper_out_of_range"),
    (lambda h: np.r_[h + [0, 0, 10, 0, 0, 0], 0], "joint_limit"),
    (lambda h: np.r_[h + [0.5, 0, 0, 0, 0, 0], 0], "velocity_limit"),
    (lambda h: np.r_[h + [0.05, 0, 0, 0, 0, 0], 0], "acceleration_limit"),
])
def test_unsafe_actions_are_rejected_not_clipped(setup, make_action, reason):
    env, v = setup
    before = v.hold_action().copy()
    verdict = v.check(make_action(env.robot.home))
    assert not verdict.ok and verdict.reason == reason
    np.testing.assert_array_equal(v.hold_action(), before)  # reference an toàn cuối không đổi


def test_stale_action_is_rejected(setup):
    env, v = setup
    env.step(np.r_[env.robot.home, 0.0])  # thời gian tăng đúng một chu kỳ điều khiển
    verdict = v.check(np.r_[env.robot.home, 0.0], scheduled_time=0.0)
    assert not verdict.ok and verdict.reason == "stale"


def test_tracking_error_is_rejected(setup):
    env, v = setup
    env.sim.data.qpos[env.robot.qpos_adr[0]] += 0.5  # state đo xa reference cuối
    env.sim.forward()
    verdict = v.check(np.r_[env.robot.home, 0.0])
    assert not verdict.ok and verdict.reason == "tracking_error"


def test_tcp_height_and_collision(setup):
    env, v = setup
    v.cfg.velocity_limit_check = v.cfg.acceleration_limit_check = False
    low = np.array([0.0, -0.97, 1.5708, -1.5708, -1.5708, 0.0])  # ur3e vai hạ xuống -> TCP đâm xuống mặt bàn
    verdict = v.check(np.r_[low, 0])
    assert not verdict.ok and verdict.reason in ("tcp_below_min_height", "collision")
