"""Task planning by colour (prompt v5, stage A): when every block on the table has its own colour, the VLM names the
block by colour on the unmarked wrist image and the edge service maps the colour to the block perception numbered.

On the board, LFM2.5-VL-450M answered 40/40 stage A sentences right with v5 against 23/40 with the numbered prompt v6
(ARCHITECTURE.md mục 8): naming the colour copies a word of the sentence, matching a colour to a drawn number is beyond
a 450M model. The prompt, schema and parsing are those of the committed v5, unchanged, so that result still holds.
Standard library only, like edge/task_planner.py whose transport and errors this module shares.
"""
from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass, field

from edge.task_planner import EdgeError, PlanError, post_json

# Prompt ngắn: trên Cortex-A53 đọc prompt chỉ vài chục token/s. Phần này giống nhau giữa các request nên đặt trước ảnh
# (llama-server dùng lại KV cache). v1 không có luật "chỉ các khối được nêu" và ví dụ: SmolVLM-500M thêm bước thừa vào
# mọi câu một bước. v5 chỉ còn câu gắp-thả một bước bằng tiếng Anh: bỏ bảng từ tiếng Việt (từ v4) và ví dụ "xếp hết".
PROMPT_VERSION = "v5"
PROMPT = (
    "You are the task planner of a robot arm. The image shows coloured blocks on a table, seen from the camera on "
    "the robot's wrist.\nBlocks: {colors}. Drop zones: {zones}.\n"
    "Reply with JSON: one step for each block the instruction asks to move, in that order, and no other steps.\n"
    "Example: \"Place the {c} block in the {z} zone\" -> {{\"steps\":[{{\"color\":\"{c}\",\"zone\":\"{z}\"}}]}}"
)


@dataclass
class ColorPlan:
    steps: list[tuple[str, str]] | None  # (màu khối, ô thả) theo thứ tự; None khi output không phải plan hợp lệ
    error: str                           # lý do output không hợp lệ; "" khi hợp lệ
    content: str                         # text thô model sinh ra
    finish_reason: str
    wall_s: float                        # thời gian request đo ở client, gồm cả truyền ảnh
    usage: dict = field(default_factory=dict)    # số token prompt/sinh do server báo
    timings: dict = field(default_factory=dict)  # `timings` của llama-server (ms); rỗng nếu server không trả


def prompt_text(colors: list[str], zones: list[str]) -> str:
    """Fixed part of the prompt for these block colours and drop zones."""
    return PROMPT.format(colors=", ".join(colors), zones=", ".join(zones), c=colors[-1], z=zones[0])


def plan_schema(colors: list[str], zones: list[str]) -> dict:
    """JSON schema llama-server turns into a grammar: 1..len(colors) steps, closed vocabularies, no extra keys."""
    step = {"type": "object", "additionalProperties": False, "required": ["color", "zone"],
            "properties": {"color": {"enum": list(colors)}, "zone": {"enum": list(zones)}}}
    return {"type": "object", "additionalProperties": False, "required": ["steps"],
            "properties": {"steps": {"type": "array", "minItems": 1, "maxItems": len(colors), "items": step}}}


def chat_request(image_png: bytes, instruction: str, colors: list[str], zones: list[str], *,
                 max_tokens: int) -> dict:
    """Body of POST /v1/chat/completions: fixed text, then the image, then the instruction."""
    url = "data:image/png;base64," + base64.b64encode(image_png).decode("ascii")
    content = [{"type": "text", "text": prompt_text(colors, zones)},
               {"type": "image_url", "image_url": {"url": url}},
               {"type": "text", "text": f"Instruction: {instruction}"}]
    return {"model": "edge-vlm", "messages": [{"role": "user", "content": content}],
            "temperature": 0, "max_tokens": max_tokens, "stream": False,
            "cache_prompt": True,  # tham số riêng của llama-server: dùng lại KV cache của phần prompt trùng
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "task_plan", "schema": plan_schema(colors, zones)}}}


def parse_plan(content: str, colors: list[str], zones: list[str]) -> list[tuple[str, str]]:
    """Steps of a plan that satisfies ``plan_schema``; raises PlanError otherwise (grammar or not, check again)."""
    try:
        data = json.loads(content)
    except json.JSONDecodeError as e:
        raise PlanError(f"not JSON: {e.msg}") from None
    if not isinstance(data, dict) or set(data) != {"steps"}:
        raise PlanError("expected an object with the single key 'steps'")
    steps = data["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= len(colors):
        raise PlanError(f"'steps' must be a list of 1..{len(colors)} steps")
    out = []
    for i, step in enumerate(steps):
        if not isinstance(step, dict) or set(step) != {"color", "zone"}:
            raise PlanError(f"step {i} must have exactly 'color' and 'zone'")
        if step["color"] not in colors or step["zone"] not in zones:
            raise PlanError(f"step {i}: unknown block {step['color']!r} or zone {step['zone']!r}")
        out.append((step["color"], step["zone"]))
    return out


def request_plan(base_url: str, image_png: bytes, instruction: str, colors: list[str], zones: list[str], *,
                 timeout_s: float, max_tokens: int) -> ColorPlan:
    """Ask the VLM for a task plan by colour. An output that is not a valid plan is returned with ``steps`` None and
    the reason; transport and HTTP failures raise EdgeError."""
    body = chat_request(image_png, instruction, colors, zones, max_tokens=max_tokens)
    t0 = time.perf_counter()
    reply = post_json(base_url.rstrip("/") + "/v1/chat/completions", body, timeout_s)
    wall_s = time.perf_counter() - t0
    try:
        choice = reply["choices"][0]
        content = choice["message"]["content"] or ""
        finish = choice.get("finish_reason") or ""
    except (KeyError, IndexError, TypeError):
        raise EdgeError(f"unexpected reply: {str(reply)[:300]}") from None
    try:
        steps, error = parse_plan(content, colors, zones), ""
    except PlanError as e:
        steps, error = None, f"{e} (finish_reason={finish})"
    return ColorPlan(steps, error, content, finish, wall_s, reply.get("usage") or {}, reply.get("timings") or {})
