"""English referring expressions for blocks that share a colour (VLM stage B, ARCHITECTURE.md mục 11): which spatial
relations single a block out, the sentences that name it, and the rule-based reading of such a sentence.

Frames: block centres in the world frame (robot base, m). ``facing`` is the robot's forward direction over the table
(unit xy, from the base towards the spawn region); the robot's left is ``facing`` turned +90° about z.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from fable_robot.tasks.language import _normalize

# Một quan hệ chỉ đúng khi khối thắng mọi khối cùng màu ít nhất 30 mm: nhìn ảnh 320 x 240 vẫn phân biệt rõ.
MARGIN_M = 0.03
# Từ màu đọc được trong câu (bảng màu của randomizer); màu không có trên bàn cho câu "infeasible".
COLOR_WORDS = ("red", "green", "blue", "yellow", "orange", "purple", "black")

# quan hệ -> cụm danh từ; "{c}" màu khối, "{o}" màu khối mốc. "plain" chỉ nêu màu.
TEMPLATE_REFS = {
    "plain": ("the {c} block",),
    "near": ("the {c} block closest to the robot", "the {c} block nearer to the robot"),
    "far": ("the {c} block farthest from the robot", "the {c} block further from the robot"),
    "left": ("the {c} block on the robot's left", "the left {c} block"),
    "right": ("the {c} block on the robot's right", "the right {c} block"),
    "next_to": ("the {c} block next to the {o} block", "the {c} block closest to the {o} block"),
}
# Câu diễn đạt khác, ngoài ngữ pháp của luật: chỉ dùng để đánh giá VLM với ngôn ngữ tự do, không đưa vào huấn luyện.
PARAPHRASE_REFS = {
    "plain": ("the {c} cube",),
    "near": ("the {c} cube nearest to you", "whichever {c} block is closer to the arm"),
    "far": ("the {c} cube that is farther away from you", "the {c} block furthest from the arm"),
    "left": ("the {c} cube on your left", "the {c} block on the left side"),
    "right": ("the {c} cube on your right", "the {c} block on the right side"),
    "next_to": ("the {c} cube beside the {o} one", "the {c} block that sits by the {o} block"),
}
# Diễn đạt chỉ để sinh dữ liệu huấn luyện: khác cả mẫu của luật lẫn bộ "paraphrase" giữ lại để đánh giá, nên điểm
# trên "paraphrase" đo được cách nói model chưa từng thấy.
TRAIN_REFS = {
    "plain": ("the {c} piece", "the {c} one"),
    "near": ("the {c} block closest to the base", "the nearer {c} block"),
    "far": ("the {c} block far from the base", "the more distant {c} block"),
    "left": ("the {c} block toward the robot's left", "the {c} block to the left"),
    "right": ("the {c} block toward the robot's right", "the {c} block to the right"),
    "next_to": ("the {c} block near the {o} block", "the {c} block adjacent to the {o} block"),
}
SENTENCES = {
    ("pick_place", "template"): ("Pick up {ref} and place it in the {zone} zone", "Place {ref} in the {zone} zone"),
    ("pick_place", "paraphrase"): ("Grab {ref} and drop it in the {zone} zone",
                                   "Could you move {ref} to the {zone} area", "Take {ref} and put it on the {zone} square"),
    ("pick_place", "train"): ("Pick {ref} up and put it in the {zone} zone", "Bring {ref} to the {zone} zone",
                              "Transfer {ref} into the {zone} zone"),
    ("reaching", "template"): ("Move above {ref}",),
}
REFS = {"template": TEMPLATE_REFS, "paraphrase": PARAPHRASE_REFS, "train": TRAIN_REFS}


@dataclass(frozen=True)
class Reading:
    status: str            # "ok" | "ambiguous" (nhiều khối hợp) | "infeasible" (không khối/ô nào hợp)
    index: int | None      # khối được nêu (chỉ số trong danh sách khối) khi "ok"
    zone: str | None       # ô thả được nêu; None với reaching hoặc khi không "ok"


def left_of(facing: np.ndarray) -> np.ndarray:
    return np.array([-facing[1], facing[0]])


def _scores(relation: str, xy: np.ndarray, facing: np.ndarray, landmark: np.ndarray | None) -> list[np.ndarray]:
    """Scores (higher wins) a block must win by MARGIN_M for ``relation`` to single it out."""
    depth, dist = xy @ facing, np.linalg.norm(xy, axis=1)
    if relation == "near":  # gần robot: cả theo chiều sâu phía trước robot lẫn khoảng cách tới đế phải cùng kết luận
        return [-depth, -dist]
    if relation == "far":
        return [depth, dist]
    if relation in ("left", "right"):
        lateral = xy @ left_of(facing)
        return [lateral if relation == "left" else -lateral]
    if relation == "next_to":
        return [-np.linalg.norm(xy - landmark, axis=1)]
    raise ValueError(f"unknown relation {relation!r}")


def pick(colors: list[str], positions: np.ndarray, color: str, relation: str, landmark: str | None,
         facing: np.ndarray) -> tuple[str, int | None]:
    """(status, index) of the block "the ``color`` block <relation> [the ``landmark`` block]" names."""
    same = [i for i, c in enumerate(colors) if c == color]
    if not same:
        return "infeasible", None
    marks = [i for i, c in enumerate(colors) if c == landmark] if relation == "next_to" else []
    if relation == "next_to" and len(marks) != 1:
        return ("infeasible" if not marks else "ambiguous"), None
    if len(same) == 1:  # màu duy nhất: quan hệ thừa nhưng vẫn chỉ một khối
        return "ok", same[0]
    if relation == "plain":
        return "ambiguous", None
    xy = np.asarray(positions, dtype=float)[same, :2]
    landmark_xy = np.asarray(positions, dtype=float)[marks[0], :2] if marks else None
    winners = set()
    for score in _scores(relation, xy, facing, landmark_xy):
        order = np.argsort(-score)
        if score[order[0]] - score[order[1]] < MARGIN_M:
            return "ambiguous", None
        winners.add(int(order[0]))
    return ("ok", same[winners.pop()]) if len(winners) == 1 else ("ambiguous", None)


def relations_for(colors: list[str], positions: np.ndarray, index: int,
                  facing: np.ndarray) -> list[tuple[str, str | None]]:
    """(relation, landmark colour) pairs that single out block ``index``; ("plain", None) alone for a unique colour.
    Landmarks are blocks of another colour that appears once."""
    color = colors[index]
    if colors.count(color) == 1:
        return [("plain", None)]
    found = [(r, None) for r in ("near", "far", "left", "right")]
    found += [("next_to", o) for o in dict.fromkeys(colors) if o != color and colors.count(o) == 1]
    return [(r, o) for r, o in found if pick(colors, positions, color, r, o, facing) == ("ok", index)]


def sentence(task: str, split: str, relation: str, color: str, landmark: str | None, zone: str | None,
             form: int = 0, frame: int = 0) -> str:
    refs, frames = REFS[split][relation], SENTENCES[(task, split)]
    ref = refs[form % len(refs)].format(c=color, o=landmark)
    return frames[frame % len(frames)].format(ref=ref, zone=zone)


def read(task: str, text: str, colors: list[str], positions: np.ndarray, zones: list[str],
         facing: np.ndarray) -> Reading | None:
    """Rule-based reading of a template sentence (TEMPLATE_REFS x SENTENCES) on these blocks; None when the sentence
    is not one of the templates. A colour or drop zone missing from the scene reads as "infeasible"."""
    wanted = _normalize(text)
    destinations = list(dict.fromkeys([*zones, *COLOR_WORDS])) if task == "pick_place" else [None]
    for relation, refs in TEMPLATE_REFS.items():
        landmarks = COLOR_WORDS if relation == "next_to" else (None,)
        for ref, frame, color, landmark, zone in product(refs, SENTENCES[(task, "template")], COLOR_WORDS, landmarks,
                                                         destinations):
            if landmark == color or _normalize(frame.format(ref=ref.format(c=color, o=landmark), zone=zone)) != wanted:
                continue
            status, index = pick(colors, positions, color, relation, landmark, facing)
            if zone is not None and zone not in zones:
                status, index = "infeasible", None
            return Reading(status, index, zone if status == "ok" else None)
    return None


def examples(task: str, colors: list[str], positions: np.ndarray, zones: list[str], facing: np.ndarray) -> list[str]:
    """One template sentence per block and relation that singles it out, for the scene as it is."""
    out = []
    for i, color in enumerate(colors):
        for relation, landmark in relations_for(colors, positions, i, facing):
            out.append(sentence(task, "template", relation, color, landmark, zones[i % len(zones)] if zones else None))
    return out
