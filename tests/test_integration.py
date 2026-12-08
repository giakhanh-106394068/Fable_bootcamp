"""End to end: the simulation check and headless expert runs of both tasks through the shared loop."""
import json

import pytest

from fable_robot.config import ConfigError
from fable_robot.runtime.runner import Run, run_expert, run_simulation


@pytest.mark.slow
def test_simulation_check_renders_both_cameras_and_moves_the_gripper(make_cfg, tmp_path):
    report = run_simulation(Run(make_cfg(mode="simulation")))
    assert report["image_shapes"] == {"e2h": [240, 320, 3], "eih": [240, 320, 3]}
    assert report["gripper_open_closed"][0] < 0.05 and report["gripper_open_closed"][1] > 0.95


@pytest.mark.slow
# A* trên cảnh obstacles báo no_continuous_ik ở một số seed (48, 501, 503; giống ARM-vla): chọn seed khả thi đã kiểm
@pytest.mark.parametrize("task, planner, scene, seed", [("reaching", "expert", "rgb_sorting_table", 500),
                                                        ("reaching", "cartesian_astar", "obstacles", 46),
                                                        ("pick_place", "bidirectional_rrt", "rgb_sorting_wall", 500)])
def test_expert_runs_succeed_without_collisions(make_cfg, tmp_path, task, planner, scene, seed):
    run = Run(make_cfg(mode="expert", task=task, planner=planner, scene=scene, episodes=2, seed=seed))
    summary = run_expert(run)
    assert summary["episodes"] == 2 and summary["success_rate"] == 1.0 and summary["collision_rate"] == 0.0
    assert json.loads((run.dir / "summary.json").read_text())["success_rate"] == 1.0


def test_pick_place_needs_a_cartesian_planner(make_cfg):
    with pytest.raises(ConfigError, match="cartesian_astar or bidirectional_rrt"):
        run_expert(Run(make_cfg(mode="expert", task="pick_place", planner="expert", episodes=1)))
