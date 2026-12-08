"""Task planning with a VLM served by llama-server (OpenAI-compatible API): prompt, JSON schema, request, parsing.

Runs on the Arduino UNO Q (later inside the edge service) and on the PC (stage A benchmark through a tunnel), so it
uses the standard library only: no fable_robot, MuJoCo or third-party packages.
"""
from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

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


def prompt_text(colors: list[str], zones: list[str]) -> str:
    """Fixed part of the prompt for these block colours and drop zones."""
    return PROMPT.format(colors=", ".join(colors), zones=", ".join(zones), c=colors[-1], z=zones[0])


class EdgeError(RuntimeError):
    """The server cannot be reached, timed out or answered with an HTTP error."""


class EdgeTimeout(EdgeError):
    """The server did not answer within the timeout."""


class PlanError(ValueError):
    """The model output is not a valid task plan."""


@dataclass
class PlanResult:
    steps: list[tuple[str, str]] | None  # (màu khối, ô thả) theo thứ tự; None khi output không phải plan hợp lệ
    error: str                           # lý do output không hợp lệ; "" khi hợp lệ
    content: str                         # text thô model sinh ra
    finish_reason: str
    wall_s: float                        # thời gian request đo ở client, gồm cả truyền ảnh
    usage: dict = field(default_factory=dict)    # số token prompt/sinh do server báo
    timings: dict = field(default_factory=dict)  # `timings` của llama-server (ms); rỗng nếu server không trả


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


def _send(request: urllib.request.Request, timeout_s: float) -> dict:
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as reply:
            raw = reply.read()
    except urllib.error.HTTPError as e:  # lớp con của URLError: phải bắt trước
        detail = e.read().decode("utf-8", "replace")[:300]
        raise EdgeError(f"{request.full_url}: HTTP {e.code} {detail}") from None
    except urllib.error.URLError as e:
        if isinstance(e.reason, TimeoutError):  # timeout lúc kết nối
            raise EdgeTimeout(f"{request.full_url}: no answer within {timeout_s} s") from None
        raise EdgeError(f"{request.full_url}: {e.reason}") from None
    except TimeoutError:
        raise EdgeTimeout(f"{request.full_url}: no answer within {timeout_s} s") from None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        raise EdgeError(f"{request.full_url}: reply is not JSON: {raw[:200]!r}") from None


def get_json(url: str, timeout_s: float) -> dict:
    return _send(urllib.request.Request(url), timeout_s)


def post_json(url: str, body: dict, timeout_s: float) -> dict:
    data = json.dumps(body).encode("utf-8")
    return _send(urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}), timeout_s)


def health(base_url: str, timeout_s: float = 10.0) -> dict:
    """GET /health; raises EdgeError unless the model is loaded (llama-server answers 503 while loading)."""
    reply = get_json(base_url.rstrip("/") + "/health", timeout_s)
    if reply.get("status") != "ok":
        raise EdgeError(f"{base_url}: not ready: {reply}")
    return reply


def request_plan(base_url: str, image_png: bytes, instruction: str, colors: list[str], zones: list[str], *,
                 timeout_s: float, max_tokens: int) -> PlanResult:
    """Ask the VLM for a task plan. An output that is not a valid plan is returned with ``steps`` None and the reason;
    transport and HTTP failures raise EdgeError."""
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
    return PlanResult(steps, error, content, finish, wall_s, reply.get("usage") or {}, reply.get("timings") or {})
