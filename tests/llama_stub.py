"""Stub of llama-server's OpenAI-compatible API for tests without a board or a model."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from fable_robot.tasks.plan import baseline_plan

PROFILE = "Pick up the {color} block and place it in the {zone} zone"


def perfect(instruction: str, colors: list[str], zones: list[str]) -> str:
    """A model that answers exactly what the rule-based baseline reads."""
    steps = baseline_plan(instruction, colors, zones, PROFILE)
    return json.dumps({"steps": [{"color": c, "zone": z} for c, z in steps]})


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
        instruction = body["messages"][0]["content"][-1]["text"].removeprefix("Instruction: ")
        content = self.server.answer(instruction, props["color"]["enum"], props["zone"]["enum"])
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
