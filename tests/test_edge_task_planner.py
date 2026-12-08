"""Edge task planner against a stub llama-server (no board, no model): request layout, plan parsing, transport errors
and the stage A benchmark script end to end."""
import base64
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pytest
from llama_stub import start_stub, url
from PIL import Image

from edge import task_planner as tp

ROOT = Path(__file__).resolve().parents[1]
COLORS = ["red", "green", "blue"]
PNG = b"\x89PNG\r\n\x1a\nfake"


@pytest.fixture
def stub():
    server = start_stub()
    yield server
    server.shutdown()
    server.server_close()


def test_request_puts_fixed_text_before_the_image_and_constrains_the_output():
    body = tp.chat_request(PNG, "Place the red block in the blue zone", COLORS, COLORS, max_tokens=64)
    text, image, instruction = body["messages"][0]["content"]
    assert text["type"] == "text" and "red, green, blue" in text["text"]
    assert "Vietnamese" not in text["text"] and "Sort all" not in text["text"]  # chỉ câu một bước tiếng Anh
    assert base64.b64decode(image["image_url"]["url"].removeprefix("data:image/png;base64,")) == PNG
    assert instruction == {"type": "text", "text": "Instruction: Place the red block in the blue zone"}
    assert body["temperature"] == 0 and body["max_tokens"] == 64
    schema = body["response_format"]["json_schema"]["schema"]
    steps = schema["properties"]["steps"]
    assert schema["required"] == ["steps"] and not schema["additionalProperties"]
    assert (steps["minItems"], steps["maxItems"]) == (1, 3)
    assert steps["items"]["properties"]["zone"]["enum"] == COLORS and steps["items"]["required"] == ["color", "zone"]


def test_parse_plan_accepts_a_valid_plan():
    content = ' {"steps": [{"color": "blue", "zone": "red"}, {"zone": "green", "color": "green"}]} '
    assert tp.parse_plan(content, COLORS, COLORS) == [("blue", "red"), ("green", "green")]


@pytest.mark.parametrize("content", [
    "", "red -> green", "[]", '{"steps": []}', '{"steps": [{"color": "red"}]}',
    '{"steps": [{"color": "pink", "zone": "red"}]}', '{"steps": [{"color": "red", "zone": "red"}], "note": 1}',
    '{"steps": [{"color": "red", "zone": "red", "why": "x"}]}',
    json.dumps({"steps": [{"color": "red", "zone": "red"}] * 4}),
])
def test_parse_plan_rejects_invalid_output(content):
    with pytest.raises(tp.PlanError):
        tp.parse_plan(content, COLORS, COLORS)


def test_request_plan_against_a_stub_server(stub):
    r = tp.request_plan(url(stub), PNG, "Pick up the red block and place it in the green zone", COLORS, COLORS,
                        timeout_s=5, max_tokens=64)
    assert r.steps == [("red", "green")] and r.error == "" and r.finish_reason == "stop"
    assert r.timings["prompt_n"] == 90 and r.usage["completion_tokens"] == 20 and r.wall_s > 0
    stub.answer = lambda *_: "I would pick the red one"
    r = tp.request_plan(url(stub), PNG, "Place the red block in the blue zone", COLORS, COLORS, timeout_s=5,
                        max_tokens=64)
    assert r.steps is None and "not JSON" in r.error and "finish_reason=stop" in r.error


def test_transport_failures_raise(stub):
    stub.health = (503, {"error": {"code": 503, "message": "Loading model"}})
    with pytest.raises(tp.EdgeError, match="HTTP 503"):
        tp.health(url(stub))
    port = stub.server_address[1]
    stub.shutdown()
    stub.server_close()
    with pytest.raises(tp.EdgeError):
        tp.health(f"http://127.0.0.1:{port}", timeout_s=2)


def test_stage_a_script_end_to_end(stub, tmp_path):
    spec = importlib.util.spec_from_file_location("vlm_stage_a", ROOT / "scripts" / "vlm_stage_a.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    settings = {**script.SETTINGS, "server": url(stub), "scenes": 2, "output_dir": str(tmp_path), "timeout_s": 5}
    assert script.main(settings) == 0

    (run,) = tmp_path.iterdir()
    summary = json.loads((run / "summary.json").read_text())
    assert summary["n"] == 6 and summary["accuracy"] == 1.0 and summary["valid_plan_rate"] == 1.0
    assert summary["model"] == {"model_path": "/models/stub-vlm.gguf", "build_info": "b0-stub"}
    # request đầu tiên trùng ảnh với warm-up; chỉ câu đầu của cảnh thứ hai có ảnh mới
    assert summary["latency_s"]["new_image"]["n"] == 1 and summary["latency_s"]["same_image"]["n"] == 5
    assert summary["server_timings_mean"]["new_image"]["prompt_n"] == 90
    rows = [json.loads(line) for line in (run / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 7 and rows[0]["warmup"] and not any(r["warmup"] for r in rows[1:])
    assert len(stub.requests) == 7
    manifest = json.loads((run / "dataset" / "manifest.json").read_text())
    assert manifest["version"] == script.DATASET_VERSION
    assert [s["seed"] for s in manifest["scenes"]] == [1000, 1001] and len(manifest["scenes"][0]["layout"]) == 3
    assert all(len(item["expected"]) == 1 for s in manifest["scenes"] for item in s["items"])
    # ảnh gửi đi đúng là ảnh eih 320 x 240 đã render, không phải ảnh rỗng
    sent = stub.requests[1]["messages"][0]["content"][1]["image_url"]["url"].removeprefix("data:image/png;base64,")
    img = np.asarray(Image.open(io.BytesIO(base64.b64decode(sent))).convert("RGB"))
    assert img.shape == (240, 320, 3) and len(np.unique(img.reshape(-1, 3), axis=0)) > 100

    # chạy lại trên đúng dataset cũ, với model trả lời sai: điểm phản ánh đúng
    stub.answer = lambda *_: json.dumps({"steps": [{"color": "blue", "zone": "red"}]})
    again = {**settings, "dataset": str(run / "dataset"), "output_dir": str(tmp_path / "again")}
    assert script.main(again) == 0
    (run2,) = (tmp_path / "again").iterdir()
    summary2 = json.loads((run2 / "summary.json").read_text())
    assert summary2["valid_plan_rate"] == 1.0 and summary2["accuracy"] < 1.0

    # dataset kiểu cũ (danh sách cảnh, có câu "xếp hết"/tiếng Việt) bị từ chối, không bị chấm theo luật mới
    old = tmp_path / "old_dataset"
    old.mkdir()
    (old / "manifest.json").write_text(json.dumps(manifest["scenes"]))
    assert script.main({**settings, "dataset": str(old), "output_dir": str(tmp_path / "old_run")}) == 1
