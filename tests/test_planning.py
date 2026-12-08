import numpy as np
import pytest

from conftest import ROBOTS
from fable_robot.config import ConfigError
from fable_robot.kinematics.transforms import top_down_rotation
from fable_robot.planning.trajectory import interpolate, min_jerk
from fable_robot.types import Pose


def test_min_jerk_and_interpolation():
    path = min_jerk(np.zeros(2), np.ones(2), 10)
    assert len(path) == 10 and np.allclose(path[-1], 1) and np.all(np.diff(path[:, 0]) > 0)
    pts = interpolate(np.zeros(2), np.array([0.2, 0.0]), 0.05)
    assert len(pts) == 4 and np.allclose(pts[-1], [0.2, 0])


@pytest.mark.parametrize("robot", ROBOTS)
def test_reachable_plan_respects_limits(make_env, robot):
    env = make_env(robot, render=False)
    env.reset(3)
    target = env.task.target_tcp_pose()
    plan = env.planner.plan_to_pose(env.robot.read_state().q, target, env.rng)
    assert plan.success, plan.info
    traj = plan.trajectory
    assert traj.actions.shape == (len(traj), 7) and traj.dt == pytest.approx(env.dt)
    assert np.linalg.norm(env.kinematics.forward(traj.joints[-1]).pos - target.pos) < 1e-3
    q = np.vstack([env.robot.read_state().q, traj.joints])
    vel = np.diff(q, axis=0) / traj.dt
    acc = np.diff(vel, axis=0) / traj.dt
    assert np.all(np.abs(vel) <= env.robot.max_velocity)
    assert np.all(np.abs(acc) <= env.robot.max_acceleration)
    assert plan.info["min_clearance_m"] >= env.cfg.planner.min_clearance_m


@pytest.mark.parametrize("pos", [[3.0, 0.0, 0.3], [-0.3, 0.0, -0.05]])  # ngoài tầm với, dưới mặt bàn
def test_invalid_goals_fail_with_reason(make_env, pos):
    env = make_env(render=False)
    env.reset(0)
    plan = env.planner.plan_to_pose(env.robot.read_state().q, Pose.from_matrix(pos, top_down_rotation()), env.rng)
    assert not plan.success and plan.info["reason"] == "no_collision_free_ik" and plan.trajectory is None


def test_collision_along_path_is_detected(make_env):
    env = make_env(render=False)
    env.reset(0)
    down = np.array([0.0, -0.67, 1.5708, -1.5708, -1.5708, 0.0])  # ur3e nghiêng hẳn về trước: tay đâm xuống bàn
    path = np.linspace(env.robot.home, down, 20)
    r = env.collision.path_collision(path)
    assert r.in_collision and r.contacts


def test_unreachable_workspace_is_rejected(make_env):
    with pytest.raises(ConfigError, match="cannot reach"):
        make_env(render=False, robot={"workspace": {"x": [-0.84, -0.70], "y": [-0.1, 0.1]}})  # trên bàn, quá xa
