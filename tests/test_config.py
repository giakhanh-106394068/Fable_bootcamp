"""Configuration: the default file resolves, unknown keys and incompatible choices are refused, main.py maps its
SETTINGS onto the profiles."""
import pytest

from fable_robot.config import ConfigError, available, dump_config, load_config, parse_set_args


def test_default_config_resolves_the_ur3e_setup():
    cfg = load_config("config.yaml")
    assert (cfg.robot.name, cfg.gripper.name, cfg.camera.name) == ("ur3e", "robotiq_2f85", "front_rgb_wrist_d435i")
    assert cfg.action_dim() == 7 and cfg.state_names()[-1] == "gripper"
    assert cfg.substeps() == 20  # 25 Hz điều khiển, bước vật lý 2 ms
    assert "robot:" in dump_config(cfg)


def test_only_the_base_profiles_are_shipped():
    assert available("robot") == ["ur3e"]
    assert available("planner") == ["bidirectional_rrt", "cartesian_astar", "expert"]
    assert available("task") == ["pick_place", "reaching"]
    assert available("policy") == ["expert"]


@pytest.mark.parametrize("cli, match", [
    ({"colour": "red"}, "unknown field"),
    ({"overrides": {"planner": {"speed": 1}}}, "unknown field"),
    ({"overrides": {"dataset": {"version": "v1"}}}, "unknown profile kind"),
    ({"mode": "collect"}, "mode"),
    ({"scene": "kitting_table"}, "Unknown scene"),
    ({"overrides": {"kinematics": {"backend": "pinocchio"}}}, "only mujoco"),
    ({"overrides": {"policy": {"type": "smolvla"}}}, "only the scripted expert"),
    ({"overrides": {"planner": {"name": "x"}}}, "select another profile"),
    ({"episodes": 0}, "episodes"),
    ({"webui": {"host": "0.0.0.0"}}, "loopback"),
    # 4 khối với 2 khối lặp màu chỉ còn 2 màu khác nhau: không đủ để mỗi màu lặp nhiều nhất một lần
    ({"scene": "rgb_sorting_pairs", "overrides": {"scene": {"repeated_colors": 3}}}, "repeated_colors"),
    ({"scene": "rgb_sorting_table", "overrides": {"scene": {"num_distractors": 3}}}, "repeated_colors"),
])
def test_invalid_configurations_are_refused(cli, match):
    with pytest.raises(ConfigError, match=match):
        load_config("config.yaml", cli)


def test_set_items_are_yaml_values_and_must_agree():
    assert parse_set_args(["task.pregrasp_offset_m=0.12", "webui.port=8770"]) == {
        "task": {"pregrasp_offset_m": 0.12}, "webui": {"port": 8770}}
    with pytest.raises(ConfigError, match="twice"):
        parse_set_args(["webui.port=1", "webui.port=2"])


def test_main_settings_select_profiles_and_override_fields():
    import main

    settings = {**main.SETTINGS, "mode": "expert", "task": "reaching", "planner": "cartesian_astar",
                "headless": True, "episodes": 3, "set": ["task.pregrasp_offset_m=0.12"]}
    cfg = load_config("config.yaml", main.build_overrides(settings))
    assert (cfg.mode, cfg.task.name, cfg.planner.name, cfg.episodes) == ("expert", "reaching", "cartesian_astar", 3)
    assert cfg.runtime.headless and cfg.task.params["pregrasp_offset_m"] == 0.12
