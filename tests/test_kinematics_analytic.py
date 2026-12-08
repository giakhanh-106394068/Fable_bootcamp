"""Closed-form IK of the UR-type arms: every branch of the DH table, refinement to the tolerance on the model,
singular poses, unreachable targets and profile validation."""
import numpy as np
import pytest

from conftest import ROBOTS
from fable_robot.config import ConfigError, load_config
from fable_robot.kinematics.analytic import dh_forward, ur_type_solutions
from fable_robot.kinematics.transforms import rotation_error
from fable_robot.types import Pose


def _same_angles(a, b, tol):
    return np.abs(np.angle(np.exp(1j * (np.asarray(a) - np.asarray(b))))).max() < tol


@pytest.mark.parametrize("robot", ROBOTS)
def test_closed_form_finds_every_branch_of_the_dh_table(robot):
    dh = load_config("config.yaml", {"robot": robot}).robot.dh
    rng = np.random.default_rng(0)
    for q in rng.uniform(-np.pi, np.pi, (2000, 6)):
        t = dh_forward(q, dh)
        sols = ur_type_solutions(t, dh, q)
        assert 1 <= len(sols) <= 8
        assert any(_same_angles(s, q, 1e-7) for s in sols)  # cấu hình sinh ra đích luôn là một nhánh
        exact = []
        for s in sols:
            f = dh_forward(s, dh)
            error = max(np.linalg.norm(f[:3, 3] - t[:3, 3]), np.linalg.norm(rotation_error(f[:3, :3], t[:3, :3])))
            if error < 1e-9:
                exact.append(s)
            else:  # nhất quán: nhánh lệch pose chỉ có thể là xấp xỉ bị kẹp ở biên (khuỷu hoặc cổ tay thẳng)
                assert min(abs(np.sin(s[2])), abs(np.sin(s[4]))) < 1e-12
        assert len(exact) >= 1
        for i, a in enumerate(exact):  # các nghiệm đúng là các cấu hình khác nhau
            assert all(not _same_angles(a, b, 1e-6) for b in exact[:i])


@pytest.mark.parametrize("robot", ROBOTS)
def test_analytic_ik_reaches_the_tolerance_on_the_model(make_env, robot):
    env = make_env(robot, render=False, kinematics="analytic")
    env.reset(0)
    kin = env.kinematics
    rng = np.random.default_rng(1)
    for _ in range(100):
        q = rng.uniform(kin.lo, kin.hi)
        target = kin.forward(q)
        sols = kin.inverse_all(target, q, rng=None)  # tất định: không dùng seed ngẫu nhiên
        assert 1 <= len(sols) <= 8
        for s in sols:
            assert s.success and s.position_error_m < 1e-10 and s.orientation_error_rad < 1e-2
            assert np.all(s.q >= kin.lo) and np.all(s.q <= kin.hi)
            reached = kin.forward(s.q)
            assert np.linalg.norm(reached.pos - target.pos) < 1e-10
            assert np.linalg.norm(rotation_error(reached.rot, target.rot)) < 1e-2
        for i, a in enumerate(sols):  # không trả cùng một cấu hình hai lần sau tinh chỉnh
            assert all(np.abs(a.q - b.q).max() > kin.p.duplicate_tolerance_rad for b in sols[:i])
        nearest = kin.inverse(target, q)
        assert nearest.success and np.abs(nearest.q - q).max() < 1e-2  # nghiệm gần seed nhất là chính nhánh của q


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("joint", [2, 4])  # khuỷu duỗi thẳng, cổ tay thẳng hàng (q6 tự do)
def test_analytic_ik_is_stable_at_singular_poses(make_env, robot, joint):
    env = make_env(robot, render=False, kinematics="analytic")
    env.reset(0)
    kin = env.kinematics
    q = env.robot.home.copy()
    q[joint] = 0.0
    r = kin.inverse(kin.forward(q), q + 0.02)
    assert r.success and np.all(np.isfinite(r.q)) and r.position_error_m < 1e-10
    assert np.all(r.q >= kin.lo) and np.all(r.q <= kin.hi)


def test_unreachable_target_and_invalid_tables_are_refused(make_env, make_cfg):
    env = make_env("ur3e", render=False, kinematics="analytic")
    env.reset(0)
    far = Pose.from_matrix([3.0, 0.0, 0.3], np.diag([1.0, -1.0, -1.0]))
    r = env.kinematics.inverse(far, env.robot.home)
    assert not r.success and r.reason == "unreachable" and r.position_error_m > 1.0
    assert env.kinematics.inverse_all(far, env.robot.home, None) == []

    with pytest.raises(ConfigError, match="UR-type dh"):
        make_cfg(kinematics="analytic", robot={"dh": None})
    with pytest.raises(ConfigError, match="UR-type dh"):
        make_cfg(kinematics="analytic", robot={"dh": {"d": [0.15185, 0.01, 0, 0.13105, 0.08535, 0.0921]}})
    flipped = {"dh": {"a": [0.0, 0.24355, -0.2132, 0.0, 0.0, 0.0]}}  # sai dấu a2: lệch model hàng chục cm
    with pytest.raises(ConfigError, match="dh parameters differ"):
        make_env(render=False, kinematics="analytic", robot=flipped)  # robot dạng dict = ghi đè trường của ur3e
