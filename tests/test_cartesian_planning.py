from dataclasses import replace
from time import perf_counter

import numpy as np
import pytest

from helpers import run_pick_place
from fable_robot.config import CartesianProfile, ConfigError, load_config
from fable_robot.kinematics.transforms import rot_z
from fable_robot.planning.bidirectional_rrt import birrt
from fable_robot.planning.cartesian_astar import astar
from fable_robot.planning.obstacle_map import ObstacleMap, RouteError, Solid, shortcut
from fable_robot.types import Pose

PLANNERS = ["cartesian_astar", "bidirectional_rrt"]
START, GOAL = np.array([-0.15, 0., 0.]), np.array([0.15, 0., 0.])


def wall_map(half_size=(0.002, 0.09, 0.12), yaw=0.0):
    wall = Solid(1, "box", np.zeros(3), rot_z(yaw), np.array(half_size))
    return ObstacleMap((wall,), np.full(3, -0.2), np.full(3, 0.2), margin=0.01)


def search(name, world, cfg=CartesianProfile(), seed=2, timeout=5.):
    deadline = perf_counter() + timeout
    if name == "cartesian_astar":
        return astar(START, GOAL, world, cfg, deadline, [])
    return birrt(START, GOAL, world, cfg, deadline, np.random.default_rng(seed))


@pytest.mark.parametrize("kind,size,point,want", [
    ("box", [1., 1., 1.], [1.3, 1.4, 0.], .5),
    ("sphere", [1., 0., 0.], [0., 0., 0.], -1.),
    ("cylinder", [1., 2., 0.], [0., 1.3, 2.4], .5),
])
def test_signed_distance(kind, size, point, want):
    solid = Solid(0, kind, np.zeros(3), np.eye(3), np.array(size))
    assert solid.distance(np.array(point)) == pytest.approx(want)


def test_approach_only_crosses_permitted_shell_outward():
    world = wall_map()
    p = np.array([.006, 0., 0.])
    outward = np.array([1., 0., 0.])
    deadline = perf_counter() + 1.
    assert world.approach(p, outward, .005, {99}, deadline) is None
    assert world.approach(p, -outward, .005, {1}, deadline) is None
    assert world.approach(np.zeros(3), outward, .005, {1}, deadline) is None
    p1, local = world.approach(p, outward, .005, {1}, deadline)
    assert world.clearance(p1) > 0 and not world.segment_free(p, p1)
    assert local.segment_free(p, p1) and not local.segment_free(p, -p)
    retreat, _ = world.approach(p, outward, .005, None, deadline)
    np.testing.assert_array_equal(p1, retreat)


@pytest.mark.parametrize("name", PLANNERS)
def test_search_detours_and_shortcut_preserves_clearance(name):
    world = wall_map(yaw=0.3)
    assert world.clearance(START) > 0 and world.clearance(GOAL) > 0
    assert not world.segment_free(START, GOAL)
    raw = search(name, world)
    np.testing.assert_array_equal(raw, search(name, world))
    route = shortcut(raw, world, perf_counter() + 2.)
    assert len(raw) >= len(route) > 2
    np.testing.assert_array_equal(route[[0, -1]], [START, GOAL])
    assert all(world.segment_free(a, b) for a, b in zip(route[:-1], route[1:], strict=True))


@pytest.mark.parametrize("name", PLANNERS)
def test_no_path_through_full_height_wall_or_after_timeout(name):
    world = wall_map((.002, .5, .5))
    with pytest.raises(RouteError, match="no_cartesian_path|rrt_iteration_budget"):
        search(name, world, replace(CartesianProfile(), rrt_iterations=120))
    with pytest.raises(RouteError, match="timeout"):
        search(name, world, timeout=0.)


def test_invalid_cartesian_configuration(make_cfg):
    with pytest.raises(ConfigError, match="sampling probabilities"):
        make_cfg(planner="bidirectional_rrt", overrides={"planner": {"cartesian": {"goal_bias": .9}}})
    with pytest.raises(ConfigError, match="size|diameter"):
        make_cfg(scene={"obstacles": [{"name": "ball", "type": "sphere", "size_m": [-1.], "position_m": [0, 0, 0]}]})


def test_main_selects_planner_and_overrides_its_margin():
    from main import SETTINGS, build_overrides

    settings = SETTINGS | {"scene": "obstacles", "planner": "bidirectional_rrt", "set": ["planner.cartesian.inflation_m=0.03"]}
    cfg = load_config("config.yaml", build_overrides(settings))
    assert cfg.planner.algorithm == "bidirectional_rrt" and cfg.planner.cartesian.inflation_m == .03


def test_cartesian_plan_uses_private_state_and_respects_joint_limits(make_env):
    env = make_env("ur3e", render=False, scene="obstacles", planner="cartesian_astar")
    env.reset(46)
    q = env.robot.read_state().q
    data = env.sim.data
    before = [a.copy() for a in (data.qpos, data.qvel, data.ctrl)]
    timestamp = data.time
    target = env.task.target_tcp_pose()
    plan = env.planner.plan_to_pose(q, target, env.rng)
    assert plan.success, plan.info
    np.testing.assert_allclose(env.kinematics.forward(plan.trajectory.joints[-1]).pos, target.pos, atol=.001)
    assert len(plan.trajectory) <= env.task.max_episode_steps
    assert np.all((plan.trajectory.joints >= env.kinematics.lo) & (plan.trajectory.joints <= env.kinematics.hi))
    assert plan.info["preview_clearance_m"] >= env.cfg.planner.min_clearance_m
    assert plan.info["max_tcp_deviation_m"] <= env.cfg.planner.cartesian.path_tolerance_m
    wall = env.planner.snapshot().solids
    obstacle = next(s for s in wall if env.sim.model.geom(s.geom_id).name == "obstacle_wall")
    failure = env.planner.plan_to_pose(q, Pose(obstacle.center, target.quat), env.rng)
    assert failure.trajectory is None and failure.info["reason"] == "invalid_goal_or_approach"
    for old, new in zip(before, (data.qpos, data.qvel, data.ctrl), strict=True):
        np.testing.assert_array_equal(old, new)
    assert data.time == timestamp


@pytest.mark.parametrize("name", PLANNERS)
def test_pick_one_block_detours_and_releases(make_env, name):
    env = make_env("ur3e", render=False, planner=name, scene="obstacles", task="pick_place",
                   overrides={"task": {"max_episode_steps": 300}, "planner": {"cartesian": {"timeout_s": 30.}}})
    result = run_pick_place(env, 0)
    assert result["success"] and result["rejected_actions"] == 0, result
    assert result["instruction"] == env.observe(render=False).task
    assert result["block"] == result["zone"] == "blue" and result["lift_m"] > .05
    assert result["error_xy_m"] < .008
    transfer = result["routes"]["transfer"]
    assert transfer["planner"] == name and transfer["direct_blocked"] and transfer["waypoints"] > 2
    assert env.collision_events == 0


@pytest.mark.parametrize("name", ["bidirectional_rrt", "cartesian_astar"])
def test_pick_place_carries_the_block_over_the_divider(make_env, name):
    env = make_env("ur3e", render=False, planner=name, scene="rgb_sorting_wall", task="pick_place",
                   overrides={"planner": {"cartesian": {"timeout_s": 30.}}})
    wall = env.task.divider
    top, y0 = wall.position_m[2] + wall.size_m[2] / 2, wall.position_m[1]
    reach = wall.size_m[1] / 2 + np.linalg.norm(env.task.size[:2]) / 2  # khối chồng lên tường theo y ở mọi yaw
    bottoms = []

    def record():
        block = env.task.object_pose().pos
        if abs(block[1] - y0) < reach:
            bottoms.append(block[2] - env.task.size[2] / 2)

    result = run_pick_place(env, 1, on_step=record)
    assert result["success"] and result["rejected_actions"] == 0 and env.collision_events == 0, result
    assert result["routes"]["transfer"]["planner"] == name
    assert bottoms and min(bottoms) > top  # khối đi qua phía trên tường, không vòng qua đầu tường


def test_pick_command_to_a_different_zone_and_reset_grasp_history(make_env):
    env = make_env("ur3e", render=False, planner="cartesian_astar", scene="obstacles", task="pick_place",
                   overrides={"planner": {"cartesian": {"timeout_s": 30.}}})
    instruction = "Gắp khối đỏ và đặt vào ô xanh lá"
    result = run_pick_place(env, 0, {"instruction": instruction})
    assert result["success"] and result["lifted"] and result["instruction"] == instruction
    assert (result["block"], result["zone"]) == ("red", "green")
    assert result["target_index"] != 0 and result["error_xy_m"] < .008
    assert env.collision_events == 0
    env.reset(0, instruction="Place the red block in the blue zone")
    assert env.task.command.drop_zone == "blue" and env.task.max_grasp_lift_m == 0.
    assert not env.task.evaluate()["success"] and env.collision is env.scene_collision
