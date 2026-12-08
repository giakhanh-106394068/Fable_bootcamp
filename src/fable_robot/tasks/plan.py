"""Task plans of the edge VLM (ARCHITECTURE.md, stage A): (block colour, drop zone) steps, the rule-based baseline
that reads the same English pick-and-place sentences, and plan scoring."""
from __future__ import annotations

import numpy as np

from fable_robot.config import ConfigError
from fable_robot.tasks.language import example_instructions, read_instruction

Step = tuple[str, str]  # (màu khối, ô thả)


def baseline_plan(instruction: str, colors: list[str], zones: list[str], profile_text: str) -> tuple[Step, ...]:
    """Plan the rule-based baseline reads from an English pick-and-place ``instruction``: one step. Raises
    ConfigError for any other sentence; the edge VLM takes English only, so Vietnamese sentences are refused too."""
    if not instruction.isascii():
        raise ConfigError(f"stage A: {instruction!r} is not an English sentence")
    color, zone = read_instruction("pick_place", instruction, profile_text)
    if color not in colors or zone not in zones:
        raise ConfigError(f"stage A: {instruction!r} names a block or zone that is not in the scene")
    return ((color, zone),)


def stage_a_instructions(colors: list[str], zones: list[str], rng: np.random.Generator) -> list[str]:
    """Three different English pick-and-place sentences for one scene."""
    # câu mẫu tiếng Việt luôn có chữ có dấu, câu tiếng Anh chỉ có ASCII
    english = [s for s in example_instructions("pick_place", colors, zones) if s.isascii()]
    return [str(s) for s in rng.choice(english, size=3, replace=False)]


def plan_correct(predicted: list[tuple[str, str]] | None, expected: tuple[Step, ...]) -> bool:
    """Exact match: the same steps in the same order and nothing extra."""
    return predicted is not None and tuple(tuple(step) for step in predicted) == tuple(expected)
