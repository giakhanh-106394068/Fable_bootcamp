"""Ground a tabletop instruction in the blocks and drop zones of one episode."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from string import Formatter
from unicodedata import normalize

from fable_robot.config import ConfigError


@dataclass(frozen=True)
class BlockCommand:
    task: str
    instruction: str
    target_index: int
    target_color: str
    drop_zone: str | None


_VI = {"red": "đỏ", "green": "xanh lá", "blue": "xanh dương", "yellow": "vàng", "orange": "cam", "purple": "tím",
       "black": "đen"}
_FORMS = {
    "reaching": (("Move above the {color} block", "en"), ("Di chuyển đến phía trên khối {color}", "vi")),
    "pick_place": (("Pick up the {color} block and place it in the {zone} zone", "en"),
                   ("Place the {color} block in the {zone} zone", "en"),
                   ("Gắp khối {color} và đặt vào ô {zone}", "vi")),
}


def _normalize(text: str) -> str:
    return " ".join(normalize("NFC", text).casefold().strip().rstrip(".").split())


def _slots(text: str, task: str) -> set[str]:
    required = {"color", "zone"} if task == "pick_place" else {"color"}
    try:
        parts = list(Formatter().parse(text))
    except ValueError as exc:
        raise ConfigError(f"{task}: malformed instruction template {text!r}") from exc
    fields: set[str] = set()
    for _, field, spec, conversion in parts:
        if field is not None:
            if field not in required or spec or conversion:
                raise ConfigError(f"{task}: unsupported instruction placeholder {{{field}}}")
            fields.add(field)
    if fields and fields != required:
        raise ConfigError(f"{task}: instruction template needs {sorted(required)}")
    return fields


def _render(template: str, language: str, color: str, zone: str | None) -> str:
    if language == "vi":
        return template.format(color=_VI[color], zone=_VI[zone] if zone is not None else "")
    return template.format(color=color, zone=zone)


def example_instructions(task: str, colors: list[str], zones: list[str]) -> list[str]:
    """Every accepted sentence form of ``task`` for these block colours and drop zones, English and Vietnamese."""
    pairs = product(colors, zones if task == "pick_place" else [None])
    return [_render(form, lang, c, z) for c, z in pairs for form, lang in _FORMS.get(task, ())]


def read_instruction(task: str, text: str, profile_text: str) -> tuple[str, str | None]:
    """(block colour, drop zone or None) named by a complete sentence, without looking at the scene."""
    forms = _FORMS[task]
    if _slots(profile_text, task) and all(_normalize(f) != _normalize(profile_text) for f, _ in forms):
        forms = (*forms, (profile_text, "en"))
    wanted = _normalize(text)
    # Khớp toàn câu để phân biệt màu của phôi với màu của ô thả.
    destinations = _VI if task == "pick_place" else (None,)
    matches = [(c, z) for c, z in product(_VI, destinations)
               if any(_normalize(_render(form, lang, c, z)) == wanted for form, lang in forms)]
    if len(matches) != 1:
        raise ConfigError(f"{task}: unrecognized or ambiguous instruction {text!r}. Example: {forms[0][0]}")
    return matches[0]


def ground_command(task: str, profile_text: str, colors: list[str], zones: list[str], *,
                   instruction: str | None = None, color: str | None = None,
                   drop_zone: str | None = None) -> BlockCommand:
    """Resolve a template or a complete instruction to exactly one spawned block and optional zone."""
    text = profile_text if instruction is None else instruction
    if not isinstance(text, str) or not text.strip():
        raise ConfigError(f"{task}: instruction must be a non-empty sentence")
    if not colors or len(set(colors)) != len(colors):
        raise ConfigError(f"{task}: block colours must uniquely identify the spawned objects")
    placing = task == "pick_place"
    if drop_zone is not None and not placing:
        raise ConfigError("reaching has no drop zone")
    language = None
    if _slots(text, task):
        target = colors[0] if color is None else color
        zone = target if placing and drop_zone is None else drop_zone
        language = next((lang for form, lang in _FORMS[task] if _normalize(form) == _normalize(text)), "en")
    else:
        target, zone = read_instruction(task, text, profile_text)
        if (color is not None and color != target) or (drop_zone is not None and drop_zone != zone):
            raise ConfigError(f"{task}: instruction conflicts with the selected block or drop zone")
    if target not in colors:
        raise ConfigError(f"{task}: no {target!r} block in this episode; available blocks: {', '.join(colors)}")
    if placing and zone not in zones:
        raise ConfigError(f"{task}: no {zone!r} drop zone in this scene; available zones: {', '.join(zones)}")
    sentence = _render(text.strip(), language, target, zone) if language is not None else text.strip()
    return BlockCommand(task, sentence, colors.index(target), target, zone)
