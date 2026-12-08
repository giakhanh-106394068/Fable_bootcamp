import numpy as np
import pytest

from conftest import ROBOTS
from fable_robot.kinematics.transforms import compose, look_at_xyaxes, rotation_error, top_down_rotation
from fable_robot.types import Pose, mat_to_quat, quat_to_mat


def test_quaternion_convention_is_wxyz():
    q = mat_to_quat(top_down_rotation(0.0))  # xoay 180° quanh x
    np.testing.assert_allclose(np.abs(q), [0, 1, 0, 0], atol=1e-12)
    rng = np.random.default_rng(0)
    for _ in range(5):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        np.testing.assert_allclose(np.abs(mat_to_quat(quat_to_mat(q))), np.abs(q), atol=1e-9)


def test_frame_helpers():
    r = top_down_rotation(0.3)
    assert np.linalg.norm(rotation_error(r, r)) < 1e-9
    assert np.linalg.norm(rotation_error(np.eye(3), top_down_rotation(0.0))) == pytest.approx(np.pi)
    pos, quat = compose([1, 0, 0], [0, 0, 0, 1], [1, 0, 0], [1, 0, 0, 0])  # xoay 180° quanh z
    np.testing.assert_allclose(pos, [0, 0, 0], atol=1e-12)
    x, y = look_at_xyaxes([1, 0, 0], [0, 0, 0]).reshape(2, 3)
    np.testing.assert_allclose(np.cross(x, y), [1, 0, 0], atol=1e-12)  # camera nhìn theo -z
    p = Pose.from_matrix([0, 0, 1], r)
    np.testing.assert_allclose(p.rot, r, atol=1e-12)


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("profile", ["numerical", "analytic"])
def test_fk_ik_round_trip_and_jacobian(make_env, robot, profile):
    env = make_env(robot, render=False, kinematics=profile)
    env.reset(0)
    kin = env.kinematics
    q = env.robot.home + np.array([0.2, -0.15, 0.2, 0.1, -0.2, 0.3])
    target = kin.forward(q)
    r = kin.inverse(target, env.robot.home)
    assert r.success, r
    reached = kin.forward(r.q)
    assert np.linalg.norm(reached.pos - target.pos) < 1e-3
    assert np.linalg.norm(rotation_error(reached.rot, target.rot)) < 1e-2
    jac, eps = kin.jacobian(q), 1e-6
    dq = np.zeros(6)
    dq[1] = eps
    np.testing.assert_allclose((kin.forward(q + dq).pos - target.pos) / eps, jac[:3, 1], atol=1e-4)


@pytest.mark.parametrize("profile, reason", [("numerical", "not_converged"), ("analytic", "unreachable")])
def test_unreachable_target_reports_failure(make_env, profile, reason):
    env = make_env(render=False, kinematics=profile)
    env.reset(0)
    r = env.kinematics.inverse(Pose.from_matrix([3.0, 0, 0.3], top_down_rotation()), env.robot.home)
    assert not r.success and r.reason == reason and r.position_error_m > 1.0
    lim = env.robot.joint_limits()
    assert np.all(r.q >= lim[:, 0]) and np.all(r.q <= lim[:, 1])


@pytest.mark.parametrize("robot", ROBOTS)
def test_multi_seed_ik_returns_distinct_valid_solutions(make_env, robot):
    # IK số học khởi động lại rộng; inverse_all của IK giải tích nằm trong test_kinematics_analytic.py
    env = make_env(robot, render=False, kinematics="numerical",
                   overrides={"kinematics": {"seed_std_rad": 1.5, "random_seeds": 40}})
    env.reset(0)
    kin, home = env.kinematics, env.robot.home
    target = kin.forward(home + np.array([0.2, -0.15, 0.2, 0.1, -0.2, 0.3]))
    sols = kin.inverse_all(target, home, np.random.default_rng(0))
    assert len(sols) >= 2
    lim = env.robot.joint_limits()
    for s in sols:
        assert s.success and np.all(s.q >= lim[:, 0]) and np.all(s.q <= lim[:, 1])
        assert np.linalg.norm(kin.forward(s.q).pos - target.pos) < 1e-3
        assert np.linalg.norm(rotation_error(kin.forward(s.q).rot, target.rot)) < 1e-2
    dist = [float(np.abs(s.q - home).sum()) for s in sols]
    assert dist == sorted(dist)  # gần seed nhất trước
    assert max(np.linalg.norm(a.q - b.q) for a in sols for b in sols) > 0.5  # các nghiệm khớp khác nhau


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("profile", ["numerical", "analytic"])
def test_ik_is_stable_at_a_singularity(make_env, robot, profile):
    env = make_env(robot, render=False, kinematics=profile)
    env.reset(0)
    kin = env.kinematics
    q = env.robot.home.copy()
    q[2] = 0.0  # khuỷu duỗi thẳng: Jacobian 6x6 mất hạng
    assert np.linalg.svd(kin.jacobian(q), compute_uv=False).min() < 1e-9  # thật sự kỳ dị
    r = kin.inverse(kin.forward(q), q + 0.05)
    lim = env.robot.joint_limits()
    assert np.all(np.isfinite(r.q)) and np.all(r.q >= lim[:, 0]) and np.all(r.q <= lim[:, 1])
    assert r.success and np.linalg.norm(kin.forward(r.q).pos - kin.forward(q).pos) < 1e-3


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("profile", ["numerical", "analytic"])
def test_ik_converges_at_an_exact_singularity(make_env, robot, profile):
    env = make_env(robot, render=False, kinematics=profile)
    env.reset(0)
    kin = env.kinematics
    for joint in (2, 4):  # khuỷu duỗi thẳng, cổ tay thẳng hàng: JJ^T suy biến đúng
        q = env.robot.home.copy()
        q[joint] = 0.0
        for eps in (1e-9, 3e-9, 1e-8):  # sai số đầu cỡ 1e-10 m nên giảm chấn LM |e|^2 gần như bằng 0
            seed = q.copy()
            seed[0] += eps
            r = kin.inverse(kin.forward(q), seed)
            assert r.success and np.all(np.isfinite(r.q)) and r.position_error_m < 1e-10


@pytest.mark.parametrize("profile", ["numerical", "analytic"])
def test_ik_respects_software_joint_limits(make_env, profile):
    env = make_env(render=False, kinematics=profile, scene={"check_reachability": False},
                   robot={"joint_limits_deg": [[-10, 10]] + [[-170, 170]] * 5})  # ur3e: pan ±10°
    env.reset(0)
    kin = env.kinematics
    full = kin.forward(env.robot.home + np.array([-0.7, -0.1, 0.1, 0.0, 0.0, 0.0]))  # cần pan khoảng -40°
    r = kin.inverse(full, env.robot.home)
    lim = env.robot.joint_limits()
    assert np.all(r.q >= lim[:, 0] - 1e-9) and np.all(r.q <= lim[:, 1] + 1e-9)
    assert not r.success  # báo thất bại, không cắt lặng lẽ thành tư thế sai


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("profile", ["numerical", "analytic"])
def test_kinematics_and_collision_checks_do_not_touch_live_state(make_env, robot, profile):
    env = make_env(robot, render=False, kinematics=profile)
    env.reset(0)
    d = env.sim.data
    before = {k: getattr(d, k).copy() for k in ("qpos", "qvel", "ctrl", "xpos")} | {"time": d.time, "ncon": d.ncon}
    rng = np.random.default_rng(3)
    q = env.robot.home + rng.uniform(-0.3, 0.3, 6)
    target = env.kinematics.forward(q)
    env.kinematics.inverse(target, env.robot.home)
    env.kinematics.inverse_all(target, env.robot.home, rng)
    env.kinematics.jacobian(q)
    env.collision.check(q)
    env.collision.clearance(q)
    for k in ("qpos", "qvel", "ctrl", "xpos"):
        np.testing.assert_array_equal(getattr(d, k), before[k], err_msg=k)
    assert d.time == before["time"] and d.ncon == before["ncon"]


def test_joint_limits_that_cut_off_the_workspace_are_rejected(make_env):
    from fable_robot.config import ConfigError

    with pytest.raises(ConfigError, match="cannot reach"):
        make_env(render=False, robot={"joint_limits_deg": [[-10, 10]] + [[-170, 170]] * 5})


@pytest.mark.parametrize("robot", ROBOTS)
def test_ik_solutions_stay_inside_the_validator_limits_after_float32_rounding(make_env, robot):
    from fable_robot.runtime.runner import make_safety

    # hồi quy: nghiệm IK cắt đúng ở giới hạn mềm, action qua hàng đợi float32 vượt nó và bị từ chối
    env = make_env(robot, render=False)
    safety, kin = make_safety(env.cfg, env), env.kinematics
    for bound in (kin.lo, kin.hi):
        rounded = bound.astype(np.float32).astype(np.float64)
        assert np.all(rounded > safety.lo) and np.all(rounded < safety.hi)
