"""Benchmark sentences with expected answers, the rules' reading and scoring (tasks/plan.py)."""
import numpy as np
import pytest

from fable_robot.tasks.plan import TASK, answer_correct, benchmark_items, rule_reading, training_items
from fable_robot.tasks.referring import PARAPHRASE_REFS, relations_for, sentence

FACING = np.array([-1.0, 0.0])
ZONES = ["red", "green", "blue"]
PAIRS = (["red", "red", "green", "blue"], np.array([[-0.35, -0.15], [-0.45, 0.05], [-0.45, -0.05], [-0.36, 0.10]]))
TABLE = (["blue", "green", "red"], np.array([[-0.46, -0.05], [-0.38, -0.12], [-0.36, 0.01]]))


@pytest.mark.parametrize("text,expected", [
    ("Pick up the red block and place it in the green zone", ("ok", 2, "green")),
    ("PLACE THE BLUE BLOCK IN THE RED ZONE.", ("ok", 0, "red")),
    ("Pick up the yellow block and place it in the red zone", ("infeasible", None, None)),  # màu không có trên bàn
    ("Pick up the red block and place it in the purple zone", ("infeasible", None, None)),  # ô không có trong cảnh
])
def test_rules_read_template_sentences(text, expected):
    r = rule_reading(text, *TABLE, ZONES, FACING)
    assert (r.status, r.index, r.zone) == expected


@pytest.mark.parametrize("text", [
    "Put the red block somewhere",                          # không phải câu mẫu
    "Gắp khối xanh lá và đặt vào ô xanh dương",              # VLM và luật chỉ nhận tiếng Anh
    "Sort all blocks into the zones of the same colour",    # đã bỏ câu "xếp hết"
])
def test_rules_do_not_read_other_sentences(text):
    assert rule_reading(text, *TABLE, ZONES, FACING) is None


def test_items_cover_every_kind_and_the_rules_read_only_templates():
    colors, positions = PAIRS
    items = benchmark_items(colors, positions, ZONES, FACING, np.random.default_rng(3))
    assert items == benchmark_items(colors, positions, ZONES, FACING, np.random.default_rng(3))  # theo seed
    assert [i["kind"] for i in items] == ["relation", "relation", "unique", "ambiguous", "infeasible"]
    assert [i["split"] for i in items[:2]] == ["template", "paraphrase"]
    assert {i["expected"]["index"] for i in items[:2]} == {0, 1}  # mỗi khối đỏ được nêu một lần
    assert [i["expected"]["status"] for i in items] == ["ok", "ok", "ok", "ambiguous", "infeasible"]
    for item in items:
        assert item["instruction"].isascii()
        r = rule_reading(item["instruction"], colors, positions, ZONES, FACING)
        if item["split"] == "paraphrase":
            assert r is None  # câu diễn đạt khác nằm ngoài ngữ pháp của luật
        else:  # luật đọc đúng mọi câu mẫu trên vị trí thật
            assert answer_correct(item["expected"], r.status, r.index, r.zone), item


def test_scenes_without_repeats_get_unique_and_infeasible_sentences():
    items = benchmark_items(*TABLE, ZONES, FACING, np.random.default_rng(0))
    assert [(i["kind"], i["split"]) for i in items[:2]] == [("unique", "template"), ("unique", "paraphrase")]
    assert items[2]["kind"] == "infeasible"
    assert items[2]["expected"] == {"status": "infeasible", "index": None, "zone": None}


def test_training_items_name_every_singled_out_block_and_never_use_held_out_phrasings():
    colors, positions = PAIRS
    items = training_items(colors, positions, ZONES, FACING, np.random.default_rng(1))
    assert items == training_items(colors, positions, ZONES, FACING, np.random.default_rng(1))  # theo seed
    named = [(i["expected"]["index"], i["kind"]) for i in items if i["expected"]["status"] == "ok"]
    wanted = [(index, "unique" if r == "plain" else "relation")
              for index in range(len(colors)) for r, _ in relations_for(colors, positions, index, FACING)]
    assert named == wanted  # mọi quan hệ chỉ ra được một khối, mỗi quan hệ một câu
    assert [i["kind"] for i in items[len(named):]] == ["ambiguous", "infeasible"]
    held_out = {sentence(TASK, "paraphrase", r, c, o, z, form, frame).lower()
                for r, refs in PARAPHRASE_REFS.items() for form in range(len(refs)) for frame in range(3)
                for c in colors for o in (*colors, None) for z in ZONES}
    for item in items:
        assert item["split"] in ("template", "train") and item["instruction"].lower() not in held_out
        r = rule_reading(item["instruction"], colors, positions, ZONES, FACING)
        if item["split"] == "train":
            assert r is None  # câu huấn luyện riêng nằm ngoài ngữ pháp của luật
        else:
            assert answer_correct(item["expected"], r.status, r.index, r.zone), item


def test_answers_match_on_status_block_and_zone():
    expected = {"status": "ok", "index": 1, "zone": "green"}
    assert answer_correct(expected, "ok", 1, "green")
    assert not answer_correct(expected, "ok", 0, "green") and not answer_correct(expected, "ok", 1, "red")
    assert not answer_correct(expected, "ambiguous", None, None) and not answer_correct(expected, None, None, None)
    ambiguous = {"status": "ambiguous", "index": None, "zone": None}
    assert answer_correct(ambiguous, "ambiguous", None, None) and not answer_correct(ambiguous, "ok", 0, "red")
