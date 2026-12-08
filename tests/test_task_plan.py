import numpy as np
import pytest

from fable_robot.config import ConfigError
from fable_robot.tasks.plan import baseline_plan, plan_correct, stage_a_instructions

COLORS = ["red", "green", "blue"]
PROFILE = "Pick up the {color} block and place it in the {zone} zone"


@pytest.mark.parametrize("text,expected", [
    ("Pick up the red block and place it in the green zone", (("red", "green"),)),
    ("PLACE THE BLUE BLOCK IN THE RED ZONE.", (("blue", "red"),)),
])
def test_baseline_reads_stage_a_sentences(text, expected):
    assert baseline_plan(text, COLORS, COLORS, PROFILE) == expected


@pytest.mark.parametrize("text,colors", [
    ("Put the red block somewhere", COLORS),                                   # không phải câu mẫu
    ("Pick up the yellow block and place it in the red zone", COLORS),         # màu không có trong cảnh
    ("Pick up the red block and place it in the blue zone", ["red", "green"]),  # ô không có trong cảnh
    ("Gắp khối xanh lá và đặt vào ô xanh dương", COLORS),                       # VLM chỉ nhận tiếng Anh
    ("Sort all blocks into the zones of the same colour", COLORS),              # đã bỏ câu "xếp hết"
])
def test_baseline_rejects_other_sentences(text, colors):
    with pytest.raises(ConfigError):
        baseline_plan(text, colors, colors, PROFILE)


def test_plan_scoring():
    expected = (("red", "green"),)
    assert plan_correct([("red", "green")], expected)
    assert plan_correct([["red", "green"]], expected)  # JSON cho list, không phải tuple
    assert not plan_correct([("red", "red")], expected)
    assert not plan_correct([("red", "green"), ("blue", "blue")], expected)  # bước thừa
    assert not plan_correct([], expected)
    assert not plan_correct(None, expected)


def test_stage_a_instructions_are_seeded_english_and_read_by_the_baseline():
    a = stage_a_instructions(COLORS, COLORS, np.random.default_rng(7))
    assert a == stage_a_instructions(COLORS, COLORS, np.random.default_rng(7))
    assert len(a) == 3 and len(set(a)) == 3
    for text in a:
        assert text.isascii() and len(baseline_plan(text, COLORS, COLORS, PROFILE)) == 1
