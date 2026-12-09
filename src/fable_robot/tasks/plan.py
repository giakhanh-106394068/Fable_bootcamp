"""Task plans of the edge VLM (ARCHITECTURE.md mục 8, 11): benchmark sentences with their expected answers, the
rule-based reading the VLM is compared with, and scoring.

An answer is (status, block index, drop zone): status "ok" names one block by its index in the scene's block list;
"ambiguous" (several blocks fit) and "infeasible" (no block or zone fits) name none. Sentences come in two splits:
"template" (the grammar the rules read, tasks/referring.py) and "paraphrase" (outside it: free language the rules
cannot read, kept for evaluation only).
"""
from __future__ import annotations

import numpy as np

from fable_robot.tasks.referring import COLOR_WORDS, Reading, read, relations_for, sentence

TASK = "pick_place"  # VLM chỉ nhận câu gắp-thả một bước tiếng Anh (ARCHITECTURE.md mục 11)


def _item(text: str, split: str, kind: str, status: str, index: int | None, zone: str | None) -> dict:
    return {"instruction": text, "split": split, "kind": kind,
            "expected": {"status": status, "index": index, "zone": zone if status == "ok" else None}}


def benchmark_items(colors: list[str], positions: np.ndarray, zones: list[str], facing: np.ndarray,
                    rng: np.random.Generator) -> list[dict]:
    """English pick-and-place sentences for one scene with their expected answers (seeded by ``rng``).

    Each block of a repeated colour is named once by a relation that singles it out (one template sentence, one
    paraphrase); then one block of a unique colour, the repeated colour alone (ambiguous) and a colour that is not on
    the table (infeasible). A scene without repeats gets two unique-colour sentences and an infeasible one."""
    def pick_split() -> str:
        return str(rng.choice(["template", "paraphrase"]))

    def text(split: str, relation: str, color: str, landmark: str | None, zone: str) -> str:
        return sentence(TASK, split, relation, color, landmark, zone, form=int(rng.integers(2)),
                        frame=int(rng.integers(3)))

    items = []
    repeated = [c for c in dict.fromkeys(colors) if colors.count(c) > 1]
    unique = [i for i, c in enumerate(colors) if colors.count(c) == 1]
    if repeated:
        twins = [i for i, c in enumerate(colors) if c == repeated[0]]
        for split, index in zip(("template", "paraphrase"), rng.permutation(twins)):
            found = relations_for(colors, positions, int(index), facing)
            if found:
                relation, landmark = found[int(rng.integers(len(found)))]
                zone = str(rng.choice(zones))
                items.append(_item(text(split, relation, colors[index], landmark, zone), split, "relation", "ok",
                                   int(index), zone))
    for n, index in enumerate(rng.choice(unique, size=1 if repeated else 2, replace=False)):
        split = pick_split() if repeated else ("template", "paraphrase")[n]
        zone = str(rng.choice(zones))
        items.append(_item(text(split, "plain", colors[index], None, zone), split, "unique", "ok", int(index), zone))
    if repeated:
        split, zone = pick_split(), str(rng.choice(zones))
        items.append(_item(text(split, "plain", repeated[0], None, zone), split, "ambiguous", "ambiguous", None, None))
    absent = [c for c in COLOR_WORDS if c not in colors]
    split, zone = pick_split(), str(rng.choice(zones))
    items.append(_item(text(split, "plain", str(rng.choice(absent)), None, zone), split, "infeasible", "infeasible",
                       None, None))
    return items


def training_items(colors: list[str], positions: np.ndarray, zones: list[str], facing: np.ndarray,
                   rng: np.random.Generator) -> list[dict]:
    """Fine-tuning sentences for one scene (seeded by ``rng``): every relation that singles out a block of a repeated
    colour, every block of a unique colour, the repeated colour alone (ambiguous) and a colour that is not on the
    table (infeasible); each in the template grammar or the "train" phrasings, never the held-out "paraphrase" ones."""
    def text(split: str, relation: str, color: str, landmark: str | None, zone: str) -> str:
        return sentence(TASK, split, relation, color, landmark, zone, form=int(rng.integers(2)),
                        frame=int(rng.integers(3)))

    items = []
    for index, color in enumerate(colors):
        for relation, landmark in relations_for(colors, positions, index, facing):
            split, zone = str(rng.choice(["template", "train"])), str(rng.choice(zones))
            kind = "unique" if relation == "plain" else "relation"
            items.append(_item(text(split, relation, color, landmark, zone), split, kind, "ok", index, zone))
    for color in dict.fromkeys(c for c in colors if colors.count(c) > 1):
        split, zone = str(rng.choice(["template", "train"])), str(rng.choice(zones))
        items.append(_item(text(split, "plain", color, None, zone), split, "ambiguous", "ambiguous", None, None))
    absent = [c for c in COLOR_WORDS if c not in colors]
    split, zone = str(rng.choice(["template", "train"])), str(rng.choice(zones))
    items.append(_item(text(split, "plain", str(rng.choice(absent)), None, zone), split, "infeasible", "infeasible",
                       None, None))
    return items


def rule_reading(instruction: str, colors: list[str], positions: np.ndarray, zones: list[str],
                 facing: np.ndarray) -> Reading | None:
    """What the rules answer: the template grammar read on these blocks (perceived or true); None when the sentence
    is outside the grammar."""
    return read(TASK, instruction, colors, positions, zones, facing)


def answer_correct(expected: dict, status: str | None, index: int | None, zone: str | None) -> bool:
    """Same status and, when "ok", the same block and drop zone."""
    if status != expected["status"]:
        return False
    return status != "ok" or (index == expected["index"] and zone == expected["zone"])
