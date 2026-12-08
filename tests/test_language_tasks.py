from dataclasses import replace

import numpy as np
import pytest

from fable_robot.config import ConfigError
from fable_robot.policies import create_policy
from fable_robot.tasks.language import ground_command


def test_reaching_instruction_selects_the_goal_without_changing_the_scene(make_env, monkeypatch):
    env = make_env(render=False, task="reaching", scene="rgb_sorting_table", planner="cartesian_astar")
    env.reset(0)
    task = env.task
    default = task.command
    blue_goal = task.target_tcp_pose()
    positions, colours = env.sim.data.qpos.copy(), env.sim.model.geom_rgba.copy()
    assert default.target_color == "blue"

    instruction = "Di chuyển đến phía trên khối đỏ"
    env.reset(0, instruction=instruction)
    np.testing.assert_array_equal(env.sim.data.qpos, positions)
    np.testing.assert_array_equal(env.sim.model.geom_rgba, colours)
    obs = env.observe(render=False)
    assert obs.task == instruction and task.command.target_color == "red"
    assert task.command.target_index != default.target_index
    geom = env.sim.model.geom(f"object_{task.command.target_index}_geom")
    assert task.target_geom_id == env.planner.target_geom_id == geom.id
    np.testing.assert_allclose(obs.extras["object_pose"], task.object_pose(task.command.target_index).as_array())
    np.testing.assert_allclose(task.goal_position_m(), task.object_pose().pos + [0., 0., task.p.pregrasp_offset_m])
    state = env.robot.read_state()
    monkeypatch.setattr(env.robot, "read_state", lambda: replace(state, tcp=blue_goal))
    assert not task.evaluate()["success"]
    monkeypatch.setattr(env.robot, "read_state", lambda: replace(state, tcp=task.target_tcp_pose()))
    assert task.evaluate()["success"]
    env.reset(0)
    assert task.command == default


@pytest.mark.parametrize("name,instruction,selectors,expected", [
    ("reaching", "Move above the green block.", {}, ("green", None)),
    ("pick_place", "Place the green block in the red zone", {}, ("green", "red")),
    ("pick_place", "GẮP KHỐI ĐỎ VÀ ĐẶT VÀO Ô XANH DƯƠNG.", {}, ("red", "blue")),
    ("pick_place", "Gắp khối {color} và đặt vào ô {zone}", {"drop_zone": "green"}, ("blue", "green")),
])
def test_instruction_forms(make_cfg, name, instruction, selectors, expected):
    profile = make_cfg(task=name).task.params["instruction"]
    colors = ["blue", "green", "red"]
    cmd = ground_command(name, profile, colors, colors, instruction=instruction, **selectors)
    assert (cmd.target_color, cmd.drop_zone) == expected and colors[cmd.target_index] == cmd.target_color
    if "{" in instruction:
        assert cmd.instruction == "Gắp khối xanh dương và đặt vào ô xanh lá"
    else:
        assert cmd.instruction == instruction


@pytest.mark.parametrize("text,colors,zones,selectors,error", [
    ("Place the green block in the red zone", ["blue", "red"], ["red"], {}, "no 'green' block"),
    ("Place the green block in the red zone", ["green"], ["green"], {}, "no 'red' drop zone"),
    ("Place the red block in the red zone", ["red", "red"], ["red"], {}, "uniquely"),
    ("Move above the red block", ["red"], ["red"], {}, "unrecognized"),
    ("Place the red block somewhere", ["red"], ["red"], {}, "unrecognized"),
    ("Gắp khối đỏ và đặt vào ô đỏ", ["red", "green"], ["red"], {"color": "green"}, "conflicts"),
    ("Gắp khối đỏ và đặt vào ô đỏ", ["red"], ["red", "blue"], {"drop_zone": "blue"}, "conflicts"),
    ("Pick up the {color} block", ["red"], ["red"], {}, "template needs"),
])
def test_invalid_instructions_fail_before_planning(make_cfg, text, colors, zones, selectors, error):
    profile = make_cfg(task="pick_place").task.params["instruction"]
    with pytest.raises(ConfigError, match=error):
        ground_command("pick_place", profile, colors, zones, instruction=text, **selectors)


def test_custom_profile_template_round_trips_and_invalid_placeholders_are_rejected():
    template = "Carry {color} to the {zone} square"
    colors = ["blue", "red"]
    cmd = ground_command("pick_place", template, colors, colors, color="red", drop_zone="blue")
    assert cmd.instruction == "Carry red to the blue square"
    assert ground_command("pick_place", template, colors, colors, instruction=cmd.instruction) == cmd
    with pytest.raises(ConfigError, match="malformed"):
        ground_command("pick_place", "Pick {color", colors, colors)


def test_pick_place_goal_and_success_belong_to_the_instructed_object(make_env):
    sentence = "Gắp khối đỏ và đặt vào ô xanh lá"
    env = make_env(render=False, task="pick_place", scene="obstacles", planner="bidirectional_rrt",
                   overrides={"task": {"instruction": sentence}})
    env.reset(0)
    task = env.task
    obs = env.observe(render=False)
    goal = task.goal_position_m()
    assert obs.task == sentence
    assert task.command.target_color == "red" and task.command.drop_zone == "green"
    assert env.planner.target_geom_id == task.grasp.target == task.target_geom_id
    np.testing.assert_allclose(obs.extras["object_pose"], task.object_pose().as_array())
    green = next(center for color, center, _ in task.place_zones() if color == "green")
    np.testing.assert_array_equal(goal[:2], green)
    assert goal[2] == pytest.approx(task.surface_z + task.size[2] / 2)

    def put_on_table(index, xy):
        model, data = env.sim.model, env.sim.data
        joint = model.joint(f"object_{index}_joint")
        start = int(joint.qposadr[0])
        data.qpos[start:start + 7] = [*xy, goal[2], 1., 0., 0., 0.]
        data.qvel[joint.dofadr[0]:joint.dofadr[0] + 6] = 0.
        env.sim.forward()
        for _ in range(12):
            env.step(np.r_[env.robot.home, 0.])

    green_index = task.object_colors.index("green")
    spawn_xy = task.object_pose(green_index).pos[:2]
    put_on_table(green_index, goal[:2])
    assert not task.evaluate()["inside"]
    put_on_table(green_index, spawn_xy)
    put_on_table(task.command.target_index, goal[:2])
    metrics = task.evaluate()
    assert all(metrics[k] for k in ("inside", "on_table", "released", "settled"))
    assert not metrics["lifted"] and not metrics["success"]


def test_pick_place_requires_zones_and_a_cartesian_expert(make_cfg, make_env):
    with pytest.raises(ConfigError, match="requires drop zones"):
        make_env(render=False, task="pick_place", scene="tabletop")
    with pytest.raises(ConfigError, match="cartesian_astar or bidirectional_rrt"):
        create_policy(make_cfg(task="pick_place", policy="expert", planner="expert"), env=None)
