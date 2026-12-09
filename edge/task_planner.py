"""Task planning with a VLM served by llama-server (OpenAI-compatible API): prompt, JSON schema, request, parsing.

Prompt v6 (stage B): the image carries a number on every block perception found (edge/marks.py) and the VLM answers
with that number, so two blocks of the same colour stay apart; it may also answer that the instruction fits several
blocks (ambiguous) or none (infeasible).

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

# Prompt ngắn: trên Cortex-A53 đọc prompt chỉ vài chục token/s. Phần cố định (chỉ phụ thuộc các ô thả) đặt trước ảnh
# để llama-server dùng lại KV cache; danh sách khối đổi theo ảnh nên đặt sau ảnh, cùng câu lệnh. v5 (giai đoạn A) trả
# màu khối; v6 trả số khối trên ảnh vì màu không còn là định danh khi hai khối cùng màu.
PROMPT_VERSION = "v6"
PROMPT = (
    "You are the task planner of a robot arm. The image shows blocks on a table from above. The robot is at the "
    "bottom of the image: lower in the image is closer to the robot, and the image's left and right are the robot's "
    "left and right. Every block has a white mark with its number. Drop zones: {zones}.\n"
    "Reply with JSON. If exactly one block fits the instruction: "
    "{{\"status\":\"ok\",\"steps\":[{{\"object\":<number>,\"zone\":\"<zone>\"}}]}}. "
    "If several blocks fit: {{\"status\":\"ambiguous\",\"steps\":[]}}. "
    "If no block or zone fits: {{\"status\":\"infeasible\",\"steps\":[]}}."
)
STATUSES = ("ok", "ambiguous", "infeasible")


def prompt_text(zones: list[str]) -> str:
    """Fixed part of the prompt for these drop zones."""
    return PROMPT.format(zones=", ".join(zones))


def blocks_text(objects: list[tuple[int, str]]) -> str:
    """The numbered blocks of one image, e.g. "Blocks: 1 red, 2 red, 3 green." """
    return "Blocks: " + ", ".join(f"{number} {color}" for number, color in objects) + "."


class EdgeError(RuntimeError):
    """The server cannot be reached, timed out or answered with an HTTP error."""


class EdgeTimeout(EdgeError):
    """The server did not answer within the timeout."""


class PlanError(ValueError):
    """The model output is not a valid task plan."""


@dataclass
class PlanResult:
    status: str | None                   # "ok" | "ambiguous" | "infeasible"; None khi output không phải plan hợp lệ
    steps: list[tuple[int, str]] | None  # (số khối trên ảnh, ô thả); [] khi không "ok"; None khi output không hợp lệ
    error: str                           # lý do output không hợp lệ; "" khi hợp lệ
    content: str                         # text thô model sinh ra
    finish_reason: str
    wall_s: float                        # thời gian request đo ở client, gồm cả truyền ảnh
    usage: dict = field(default_factory=dict)    # số token prompt/sinh do server báo
    timings: dict = field(default_factory=dict)  # `timings` của llama-server (ms); rỗng nếu server không trả


def plan_schema(numbers: list[int], zones: list[str]) -> dict:
    """JSON schema llama-server turns into a grammar: a status and 0..1 step (one-step sentences only), closed
    vocabularies (block numbers of this image, drop zones), no extra keys."""
    step = {"type": "object", "additionalProperties": False, "required": ["object", "zone"],
            "properties": {"object": {"enum": list(numbers)}, "zone": {"enum": list(zones)}}}
    return {"type": "object", "additionalProperties": False, "required": ["status", "steps"],
            "properties": {"status": {"enum": list(STATUSES)},
                           "steps": {"type": "array", "minItems": 0, "maxItems": 1, "items": step}}}


def chat_request(image_png: bytes, instruction: str, objects: list[tuple[int, str]], zones: list[str], *,
                 max_tokens: int) -> dict:
    """Body of POST /v1/chat/completions: fixed text, then the marked image, then its numbered blocks and the
    instruction."""
    url = "data:image/png;base64," + base64.b64encode(image_png).decode("ascii")
    content = [{"type": "text", "text": prompt_text(zones)},
               {"type": "image_url", "image_url": {"url": url}},
               {"type": "text", "text": f"{blocks_text(objects)}\nInstruction: {instruction}"}]
    return {"model": "edge-vlm", "messages": [{"role": "user", "content": content}],
            "temperature": 0, "max_tokens": max_tokens, "stream": False,
            "cache_prompt": True,  # tham số riêng của llama-server: dùng lại KV cache của phần prompt trùng
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "task_plan",
                                                "schema": plan_schema([n for n, _ in objects], zones)}}}


def parse_plan(content: str, numbers: list[int], zones: list[str]) -> tuple[str, list[tuple[int, str]]]:
    """(status, steps) of an answer that satisfies ``plan_schema``: one step when "ok", none otherwise; raises
    PlanError for anything else (grammar or not, check again)."""
    try:
        data = json.loads(content)
    except json.JSONDecodeError as e:
        raise PlanError(f"not JSON: {e.msg}") from None
    if not isinstance(data, dict) or set(data) != {"status", "steps"}:
        raise PlanError("expected an object with exactly the keys 'status' and 'steps'")
    status, steps = data["status"], data["steps"]
    if status not in STATUSES:
        raise PlanError(f"unknown status {status!r}")
    if not isinstance(steps, list) or len(steps) != (1 if status == "ok" else 0):
        raise PlanError(f"status {status!r} needs {1 if status == 'ok' else 0} step(s), got {steps!r}")
    out = []
    for i, step in enumerate(steps):
        if not isinstance(step, dict) or set(step) != {"object", "zone"}:
            raise PlanError(f"step {i} must have exactly 'object' and 'zone'")
        number = step["object"]
        if isinstance(number, bool) or number not in numbers or step["zone"] not in zones:
            raise PlanError(f"step {i}: unknown block {number!r} or zone {step['zone']!r}")
        out.append((int(number), step["zone"]))
    return status, out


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


def request_plan(base_url: str, image_png: bytes, instruction: str, objects: list[tuple[int, str]],
                 zones: list[str], *, timeout_s: float, max_tokens: int) -> PlanResult:
    """Ask the VLM for a task plan for the marked image and its (number, colour) blocks. An output that is not a
    valid plan is returned with ``status`` and ``steps`` None and the reason; transport and HTTP failures raise
    EdgeError."""
    if not objects:
        raise ValueError("a task plan needs at least one numbered block")
    body = chat_request(image_png, instruction, objects, zones, max_tokens=max_tokens)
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
        (status, steps), error = parse_plan(content, [n for n, _ in objects], zones), ""
    except PlanError as e:
        status, steps, error = None, None, f"{e} (finish_reason={finish})"
    return PlanResult(status, steps, error, content, finish, wall_s, reply.get("usage") or {},
                      reply.get("timings") or {})
