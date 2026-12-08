import os

os.environ.setdefault("MUJOCO_GL", "egl")  # render headless; phải đặt trước mọi dùng GL của MuJoCo

import pytest  # noqa: E402

from fable_robot.config import load_config  # noqa: E402

ROBOTS = ["ur3e"]
J6_KEYS = ("t_cam2J6", "q_cam2J6", "t_gripper2J6", "q_gripper2J6", "t_TCP2J6", "q_TCP2J6")
SETUPS = {"ur3e": {"robot": "ur3e", "gripper": "robotiq_2f85", "camera": "front_rgb_wrist_d435i"}}


@pytest.fixture
def make_cfg(tmp_path):
    def make(robot="ur3e", **over):
        from fable_robot.config import PROFILE_KINDS, deep_merge

        # dict của một loại profile là ghi đè trường của profile đã ghim dưới đây, không của lựa chọn trong config.yaml
        fields = {k: over.pop(k) for k in list(over) if k in PROFILE_KINDS and isinstance(over[k], dict)}
        if isinstance(robot, dict):
            fields["robot"], robot = robot, "ur3e"
        if fields:
            over["overrides"] = deep_merge(fields, over.get("overrides", {}))
        # test không được phụ thuộc lựa chọn người dùng sửa trong config.yaml (công tắc camera, scene, task, planner)
        base = {"robot": robot, "e2h_camera": True, "camera": "default", "scene": "rgb_sorting_table",
                "task": "reaching", "planner": "expert", "policy": "expert", "kinematics": "analytic",
                "J6_frames": {k: [] for k in J6_KEYS},
                "runtime": {"headless": True}, "output_dir": str(tmp_path / "runs")}
        return load_config("config.yaml", deep_merge(base, over))
    return make


@pytest.fixture
def make_env(make_cfg):
    envs = []

    def make(robot="ur3e", render=True, **over):
        from fable_robot.simulation.environment import Environment

        env = Environment(make_cfg(robot, **over), render=render)
        envs.append(env)
        return env
    yield make
    for e in envs:
        e.close()
