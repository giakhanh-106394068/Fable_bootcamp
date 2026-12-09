"""Referring expressions for blocks that share a colour (tasks/referring.py) and the stage B scene that uses them."""
import numpy as np
import pytest

from fable_robot.config import ConfigError
from fable_robot.tasks.referring import MARGIN_M, examples, pick, read, relations_for, sentence

FACING = np.array([-1.0, 0.0])  # robot nhìn về -x: bên trái robot là -y
ZONES = ["red", "green", "blue"]
# hai khối đỏ: khối 0 gần robot hơn và lệch về bên trái robot (-y); khối xanh lá cạnh khối 1
COLORS = ["red", "red", "green", "blue"]
POSITIONS = np.array([[-0.35, -0.15], [-0.45, 0.05], [-0.45, -0.05], [-0.36, 0.10]])


def test_relations_single_out_each_red_block():
    # khối 0: nông hơn 100 mm, gần đế hơn 72 mm, lệch trái 200 mm; khối 1 gần khối xanh lá hơn 41 mm, xanh dương 147 mm
    assert relations_for(COLORS, POSITIONS, 0, FACING) == [("near", None), ("left", None)]
    assert relations_for(COLORS, POSITIONS, 1, FACING) == [("far", None), ("right", None), ("next_to", "green"),
                                                           ("next_to", "blue")]
    assert relations_for(COLORS, POSITIONS, 2, FACING) == [("plain", None)]  # màu duy nhất


def test_pick_needs_a_margin_and_reads_status():
    assert pick(COLORS, POSITIONS, "red", "near", None, FACING) == ("ok", 0)
    assert pick(COLORS, POSITIONS, "red", "plain", None, FACING) == ("ambiguous", None)
    assert pick(COLORS, POSITIONS, "yellow", "plain", None, FACING) == ("infeasible", None)
    assert pick(COLORS, POSITIONS, "red", "next_to", "purple", FACING) == ("infeasible", None)
    close = POSITIONS.copy()
    close[1] = close[0] + [-(MARGIN_M - 0.005), 0.12]  # sâu hơn chưa đủ 30 mm: "gần robot" không phân biệt được
    assert pick(COLORS, close, "red", "near", None, FACING) == ("ambiguous", None)
    assert pick(COLORS, close, "red", "left", None, FACING) == ("ok", 0)
    # nông hơn 60 mm theo hướng robot nhìn nhưng chỉ gần đế hơn 6 mm: hai cách hiểu "gần robot" không cùng rõ ràng
    sideways = np.array([[-0.34, -0.20], [-0.40, 0.0], [-0.45, -0.05], [-0.36, 0.10]])
    assert pick(COLORS, sideways, "red", "near", None, FACING) == ("ambiguous", None)


def test_rules_read_templates_only():
    text = sentence("pick_place", "template", "near", "red", None, "blue")
    assert text == "Pick up the red block closest to the robot and place it in the blue zone"
    r = read("pick_place", text, COLORS, POSITIONS, ZONES, FACING)
    assert (r.status, r.index, r.zone) == ("ok", 0, "blue")
    r = read("pick_place", "place the RED block next to the green block in the red zone.", COLORS, POSITIONS, ZONES,
             FACING)
    assert (r.status, r.index, r.zone) == ("ok", 1, "red")
    assert read("pick_place", "Place the red block in the green zone", COLORS, POSITIONS, ZONES, FACING).status == \
        "ambiguous"
    assert read("pick_place", "Place the green block in the purple zone", COLORS, POSITIONS, ZONES, FACING).status == \
        "infeasible"
    paraphrase = sentence("pick_place", "paraphrase", "near", "red", None, "blue")
    assert read("pick_place", paraphrase, COLORS, POSITIONS, ZONES, FACING) is None  # ngoài ngữ pháp của luật
    for text in examples("pick_place", COLORS, POSITIONS, ZONES, FACING):  # mọi câu mẫu đều đọc ra đúng một khối
        assert read("pick_place", text, COLORS, POSITIONS, ZONES, FACING).status == "ok"


@pytest.fixture
def pairs(make_env):
    return make_env(task="pick_place", scene="rgb_sorting_pairs", planner="bidirectional_rrt", render=False)


def test_pairs_scene_repeats_one_colour_and_names_the_target_by_position(pairs):
    task = pairs.task
    for seed in range(5):
        pairs.reset(seed)
        colors = task.object_colors
        assert len(colors) == 4 and len(set(colors)) == 3, colors
        twins = [i for i, c in enumerate(colors) if colors.count(c) == 2]
        for index in twins:  # mọi khối trùng màu đều nêu được bằng một quan hệ
            pairs.reset(seed, target=index)
            assert task.command.target_index == index and task.color == colors[index]
            again = task.instruction()
            assert again.startswith(f"Pick up the {colors[index]} block ") and " block and " not in again
            pairs.reset(seed, instruction=again)  # câu task sinh ra được đọc lại đúng khối đó
            assert task.command.target_index == index
    twin = twins[0]
    with pytest.raises(ConfigError, match="ambiguous"):
        pairs.reset(4, instruction=f"Pick up the {colors[twin]} block and place it in the red zone")
    with pytest.raises(ConfigError, match="select one by index"):
        pairs.reset(4, color=colors[twin])
    with pytest.raises(ConfigError, match="infeasible"):
        pairs.reset(4, instruction="Pick up the purple block and place it in the red zone")
    with pytest.raises(ConfigError, match="block index"):
        pairs.reset(4, target=4)


def test_scenes_without_repeats_keep_their_seeded_layouts(make_env):
    # cảnh 3 màu khác nhau: cùng seed cho đúng màu và vị trí như trước khi thêm khối lặp màu (giữ thứ tự gọi rng)
    env = make_env(task="pick_place", scene="rgb_sorting_table", planner="bidirectional_rrt", render=False)
    env.reset(2000)
    assert env.task.object_colors == ["blue", "green", "red"]
    np.testing.assert_allclose([env.task.placements[0]["x_m"], env.task.placements[0]["y_m"]],
                               [-0.4567554755272903, -0.04803283141437542])
    env.reset(2000, target=1)
    assert env.task.color == "green"
