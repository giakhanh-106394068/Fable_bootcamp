"""Task-defined contact rules for policies without stage rules (learned policies): grasp contact and carrying."""
import numpy as np

from fable_robot.policies.base import Policy
from fable_robot.runtime.inference import run_episode
from fable_robot.runtime.runner import make_loop
from fable_robot.tasks.pick_place import GRASP_FLOOR_M


class Replay(Policy):
    """Stands in for a learned policy: recorded actions by simulation step, no stage rules."""

    def __init__(self, env, actions=None):
        self.env, self.actions = env, actions

    def predict_action_chunk(self, obs):
        i = self.env.step_count
        if self.actions is None:  # đứng yên ở Home
            return np.r_[self.env.robot.read_state().q, 0.0][None].astype(np.float32)
        return self.actions[i:i + 50] if i < len(self.actions) else self.actions[-1:]


class Collect:
    def __init__(self):
        self.actions = []

    def add(self, obs, action):
        self.actions.append(np.asarray(action, dtype=np.float64))


def test_reaching_keeps_the_scene_rules(make_env):
    env = make_env("ur3e", render=False)
    env.reset(0)
    assert env.task.contact_rules() is None


def test_learned_pick_place_runs_under_the_task_rules(make_env):
    env = make_env("ur3e", render=False, task="pick_place", planner="cartesian_astar")
    _, queue, safety = make_loop(env.cfg, env, Replay(env))
    run_episode(env, queue, safety, 0, max_steps=2)
    assert env.collision is env.task.grasp  # đếm va chạm cũng theo luật của task
    assert safety.collision is env.task.grasp and safety.min_clearance_m is None
    assert np.isclose(safety.cfg.min_tcp_height_m, GRASP_FLOOR_M)  # tính từ mặt bàn
    assert env.task.grasp.offset is None  # chưa kẹp: khối là vật tĩnh


