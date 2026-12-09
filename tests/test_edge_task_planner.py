"""Edge task planner against a stub llama-server (no board, no model): request layout, answer parsing, transport
errors and the benchmark script end to end through the edge service."""
import base64
import importlib.util
import io
import json
import threading
from pathlib import Path

import numpy as np
import pytest
from llama_stub import start_stub, url
from PIL import Image

from edge import task_planner as tp

ROOT = Path(__file__).resolve().parents[1]
ZONES = ["red", "green", "blue"]
OBJECTS = [(1, "red"), (2, "green"), (3, "red")]
PNG = b"\x89PNG\r\n\x1a\nfake"


@pytest.fixture
def stub():
    server = start_stub()
    yield server
    server.shutdown()
    server.server_close()


def test_request_puts_fixed_text_before_the_image_and_constrains_the_output():
    body = tp.chat_request(PNG, "Place the green block in the blue zone", OBJECTS, ZONES, max_tokens=64)
    text, image, instruction = body["messages"][0]["content"]
    # phần cố định chỉ phụ thuộc ô thả: giống nhau giữa các ảnh, llama-server dùng lại KV cache
    assert text == {"type": "text", "text": tp.prompt_text(ZONES)} and "red, green, blue" in text["text"]
    assert "Vietnamese" not in text["text"] and "Sort all" not in text["text"]  # chỉ câu một bước tiếng Anh
    assert base64.b64decode(image["image_url"]["url"].removeprefix("data:image/png;base64,")) == PNG
    assert instruction == {"type": "text",
                           "text": "Blocks: 1 red, 2 green, 3 red.\nInstruction: Place the green block in the blue zone"}
    assert body["temperature"] == 0 and body["max_tokens"] == 64
    schema = body["response_format"]["json_schema"]["schema"]
    steps = schema["properties"]["steps"]
    assert schema["required"] == ["status", "steps"] and not schema["additionalProperties"]
    assert schema["properties"]["status"]["enum"] == ["ok", "ambiguous", "infeasible"]
    assert (steps["minItems"], steps["maxItems"]) == (0, 1)
    assert steps["items"]["properties"]["object"]["enum"] == [1, 2, 3]
    assert steps["items"]["properties"]["zone"]["enum"] == ZONES and steps["items"]["required"] == ["object", "zone"]


def test_parse_plan_accepts_valid_answers():
    content = ' {"status": "ok", "steps": [{"zone": "red", "object": 3}]} '
    assert tp.parse_plan(content, [1, 2, 3], ZONES) == ("ok", [(3, "red")])
    assert tp.parse_plan('{"status":"ambiguous","steps":[]}', [1, 2, 3], ZONES) == ("ambiguous", [])
    assert tp.parse_plan('{"status":"infeasible","steps":[]}', [1, 2, 3], ZONES) == ("infeasible", [])


@pytest.mark.parametrize("content", [
    "", "red -> green", "[]", '{"steps": []}', '{"status": "ok", "steps": []}',
    '{"status": "ambiguous", "steps": [{"object": 1, "zone": "red"}]}', '{"status": "maybe", "steps": []}',
    '{"status": "ok", "steps": [{"object": 4, "zone": "red"}]}', '{"status": "ok", "steps": [{"object": true, '
    '"zone": "red"}]}', '{"status": "ok", "steps": [{"object": 1, "zone": "pink"}]}',
    '{"status": "ok", "steps": [{"object": 1, "zone": "red", "why": "x"}]}', '{"status": "ok", "steps": [], "n": 1}',
    json.dumps({"status": "ok", "steps": [{"object": 1, "zone": "red"}] * 2}),
])
def test_parse_plan_rejects_invalid_output(content):
    with pytest.raises(tp.PlanError):
        tp.parse_plan(content, [1, 2, 3], ZONES)


def test_request_plan_against_a_stub_server(stub):
    r = tp.request_plan(url(stub), PNG, "Pick up the green block and place it in the red zone", OBJECTS, ZONES,
                        timeout_s=5, max_tokens=64)
    assert (r.status, r.steps, r.error, r.finish_reason) == ("ok", [(2, "red")], "", "stop")
    assert r.timings["prompt_n"] == 90 and r.usage["completion_tokens"] == 20 and r.wall_s > 0
    r = tp.request_plan(url(stub), PNG, "Pick up the red block and place it in the red zone", OBJECTS, ZONES,
                        timeout_s=5, max_tokens=64)
    assert (r.status, r.steps) == ("ambiguous", [])  # hai khối đỏ
    stub.answer = lambda *_: "I would pick the red one"
    r = tp.request_plan(url(stub), PNG, "Place the green block in the blue zone", OBJECTS, ZONES, timeout_s=5,
                        max_tokens=64)
    assert r.status is None and r.steps is None and "not JSON" in r.error and "finish_reason=stop" in r.error
    with pytest.raises(ValueError, match="at least one"):
        tp.request_plan(url(stub), PNG, "Place the green block in the blue zone", [], ZONES, timeout_s=5,
                        max_tokens=64)


def test_transport_failures_raise(stub):
    stub.health = (503, {"error": {"code": 503, "message": "Loading model"}})
    with pytest.raises(tp.EdgeError, match="HTTP 503"):
        tp.health(url(stub))
    port = stub.server_address[1]
    stub.shutdown()
    stub.server_close()
    with pytest.raises(tp.EdgeError):
        tp.health(f"http://127.0.0.1:{port}", timeout_s=2)


def load_script(name: str = "vlm_benchmark"):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def test_benchmark_script_end_to_end(stub, tmp_path):
    from edge.server import make_server

    edge = make_server("127.0.0.1", 0, url(stub), vlm_timeout_s=10)
    threading.Thread(target=edge.serve_forever, daemon=True).start()
    script = load_script()
    settings = {**script.SETTINGS, "service": f"http://127.0.0.1:{edge.server_address[1]}", "autostart": False,
                "llama_props": url(stub) + "/props", "scenes": 2, "output_dir": str(tmp_path), "timeout_s": 10}
    try:
        assert script.main(settings) == 0
        (run,) = tmp_path.iterdir()
        summary = json.loads((run / "summary.json").read_text())
        assert summary["n"] == 10 and summary["perception_ok_rate"] == 1.0 and summary["valid_answer_rate"] == 1.0
        # service báo cả hai prompt: v5 với khung mỗi khối một màu, v6 với khung có màu lặp (cảnh này)
        assert summary["model"] == {"model_path": "/models/stub-vlm.gguf", "build_info": "b0-stub",
                                    "prompt_version": "v5/v6"}
        groups = summary["groups"]
        # luật đọc đúng mọi câu mẫu và không đọc được câu diễn đạt khác; model giả chỉ đọc màu nên sai câu quan hệ
        assert all(g["rules"] == g["n"] for k, g in groups.items() if k.endswith("/template"))
        assert all(g["rules"] == 0 for k, g in groups.items() if k.endswith("/paraphrase"))
        assert groups["relation/template"]["vlm"] == 0 and groups["relation/paraphrase"]["vlm"] == 0
        rows = [json.loads(line) for line in (run / "results.jsonl").read_text().splitlines()]
        assert len(rows) == 11 and rows[0]["warmup"] and not any(r["warmup"] for r in rows[1:])
        assert sum(r["new_image"] for r in rows[1:]) == 1  # câu đầu trùng ảnh với warm-up; cảnh thứ hai ảnh mới
        manifest = json.loads((run / "dataset" / "manifest.json").read_text())
        assert manifest["version"] == script.DATASET_VERSION and manifest["scene"] == "rgb_sorting_pairs"
        assert [s["seed"] for s in manifest["scenes"]] == [3000, 3001] and len(manifest["scenes"][0]["layout"]) == 4
        # ảnh gửi VLM là ảnh eih 320 x 240 đã xoay và đánh số, không phải ảnh rỗng
        sent = stub.requests[1]["messages"][0]["content"][1]["image_url"]["url"].removeprefix("data:image/png;base64,")
        img = np.asarray(Image.open(io.BytesIO(base64.b64decode(sent))).convert("RGB"))
        assert img.shape == (240, 320, 3) and len(np.unique(img.reshape(-1, 3), axis=0)) > 100

        # chạy lại trên đúng dataset cũ với model trả lời sai định dạng: 422 là câu trả lời sai, không làm dừng
        stub.answer = lambda *_: "the red one"
        again = {**settings, "dataset": str(run / "dataset"), "output_dir": str(tmp_path / "again")}
        assert script.main(again) == 0
        (run2,) = (tmp_path / "again").iterdir()
        summary2 = json.loads((run2 / "summary.json").read_text())
        assert summary2["n"] == 10 and summary2["valid_answer_rate"] == 0.0 and summary2["vlm_accuracy"] == 0.0

        # dataset giai đoạn A (chỉ ảnh màu, đáp án theo màu) bị từ chối, không bị chấm theo cách mới
        old = tmp_path / "old_dataset"
        old.mkdir()
        (old / "manifest.json").write_text(json.dumps({"version": 2, "scenes": []}))
        assert script.main({**settings, "dataset": str(old), "output_dir": str(tmp_path / "old_run")}) == 1
    finally:
        edge.shutdown()
        edge.server_close()


def test_training_data_script_writes_numbered_images_and_answers_the_grammar_allows(tmp_path):
    script = load_script("vlm_training_data")
    settings = {**script.SETTINGS, "scenes": {"rgb_sorting_pairs": 3, "rgb_sorting_table": 1}, "val_fraction": 0.5,
                "output_dir": str(tmp_path)}
    assert script.main(settings) == 0
    (run,) = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert (tmp_path / f"{run.name}.zip").is_file()
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["prompt_version"] == tp.PROMPT_VERSION and manifest["seeds"] == [100000, 100003]
    rows = {split: [json.loads(line) for line in (run / f"{split}.jsonl").read_text().splitlines()]
            for split in ("train", "val")}
    # chia theo cảnh: cảnh thứ 0 và 2 của mỗi loại bàn sang val, không cảnh nào nằm ở cả hai phần
    assert {r["seed"] for r in rows["val"]} == {100000, 100002, 100003} - set(manifest["skipped_seeds"])
    assert not {r["seed"] for r in rows["val"]} & {r["seed"] for r in rows["train"]}
    for row in rows["train"] + rows["val"]:
        blocks = row["user"].split("\n")[0].removeprefix("Blocks: ").rstrip(".").split(", ")
        numbers = [int(b.split()[0]) for b in blocks]
        zones = ["red", "green", "blue"]
        assert row["prompt"] == tp.prompt_text(zones) and row["split"] in ("template", "train")
        status, steps = tp.parse_plan(row["answer"], numbers, zones)  # đáp án đúng định dạng VLM phải sinh
        assert json.loads(row["answer"])["status"] == status == {"relation": "ok", "unique": "ok"}.get(
            row["kind"], row["kind"])
        img = np.asarray(Image.open(run / row["image"]).convert("RGB"))
        assert img.shape == (240, 320, 3) and len(blocks) == (4 if row["scene"] == "rgb_sorting_pairs" else 3)
