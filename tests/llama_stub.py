"""Stub of llama-server's OpenAI-compatible API for tests without a board or a model."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from fable_robot.tasks.plan import rule_reading


def perfect(instruction: str, objects: list[tuple[int, str]], zones: list[str]) -> str:
    """A model that reads only colours: right for blocks of a unique colour, "ambiguous" when the colour repeats
    (it ignores the positions) and "infeasible" for sentences outside the rules' grammar."""
    colors = [c for _, c in objects]
    r = rule_reading(instruction, colors, np.zeros((len(colors), 2)), zones, np.array([-1.0, 0.0]))
    if r is None:
        return json.dumps({"status": "infeasible", "steps": []})
    steps = [{"object": objects[r.index][0], "zone": r.zone}] if r.status == "ok" else []
    return json.dumps({"status": r.status, "steps": steps})


def by_colour(content: str, colors: list[str]) -> str:
    """An answer in block numbers written as a prompt v5 answer, where block n is ``colors[n - 1]``. Anything but an
    "ok" plan stays as it is: v5 has no way to refuse, so the service reads it as an invalid plan."""
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        return content
    if not isinstance(data, dict) or data.get("status") != "ok":
        return content
    steps = [{"color": colors[s["object"] - 1], "zone": s["zone"]} for s in data["steps"]]
    return json.dumps({"steps": steps})


def blocks_of(text: str) -> tuple[list[tuple[int, str]], str]:
    """(numbered blocks, instruction) of the request text after the image: "Blocks: 1 red, 2 green.\nInstruction: ..."."""
    blocks, instruction = text.split("\n", 1)
    pairs = [part.split() for part in blocks.removeprefix("Blocks: ").rstrip(".").split(", ")]
    return [(int(n), c) for n, c in pairs], instruction.removeprefix("Instruction: ")


class StubLlamaServer(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def _reply(self, code: int, data: dict) -> None:
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._reply(*self.server.health)
        elif self.path == "/props":
            self._reply(200, {"model_path": "/models/stub-vlm.gguf", "build_info": "b0-stub"})
        else:
            self._reply(404, {"error": "not found"})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(body)
        props = body["response_format"]["json_schema"]["schema"]["properties"]["steps"]["items"]["properties"]
        text = body["messages"][0]["content"][-1]["text"]
        if "color" in props:  # prompt v5: khối gọi theo màu; ``answer`` vẫn chọn theo số, khối n là màu thứ n
            colors = props["color"]["enum"]
            content = by_colour(self.server.answer(text.removeprefix("Instruction: "), list(enumerate(colors, 1)),
                                                   props["zone"]["enum"]), colors)
        else:
            objects, instruction = blocks_of(text)
            assert [n for n, _ in objects] == props["object"]["enum"]  # schema chỉ nhận đúng các số trên ảnh
            content = self.server.answer(instruction, objects, props["zone"]["enum"])
        self._reply(200, {"choices": [{"index": 0, "finish_reason": "stop",
                                       "message": {"role": "assistant", "content": content}}],
                          "usage": {"prompt_tokens": 90, "completion_tokens": 20},
                          "timings": {"prompt_n": 90, "prompt_ms": 50.0, "predicted_n": 20, "predicted_ms": 30.0}})


def start_stub() -> ThreadingHTTPServer:
    """Running stub on a free loopback port; ``health``, ``answer`` and ``requests`` are adjustable attributes."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), StubLlamaServer)
    server.health, server.answer, server.requests = (200, {"status": "ok"}), perfect, []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def url(server) -> str:
    return f"http://127.0.0.1:{server.server_address[1]}"
