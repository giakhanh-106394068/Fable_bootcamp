"""Task planning by colour (edge/color_planner.py, prompt v5) against a stub llama-server: request layout, plan
parsing, answers."""
import base64
import json

import pytest
from llama_stub import start_stub, url

from edge import color_planner as cp

COLORS = ["red", "green", "blue"]
PNG = b"\x89PNG\r\n\x1a\nfake"


@pytest.fixture
def stub():
    server = start_stub()
    yield server
    server.shutdown()
    server.server_close()


def test_request_puts_fixed_text_before_the_image_and_constrains_the_output():
    body = cp.chat_request(PNG, "Place the red block in the blue zone", COLORS, COLORS, max_tokens=64)
    text, image, instruction = body["messages"][0]["content"]
    assert text == {"type": "text", "text": cp.prompt_text(COLORS, COLORS)}
    assert "Blocks: red, green, blue." in text["text"]
    assert base64.b64decode(image["image_url"]["url"].removeprefix("data:image/png;base64,")) == PNG
    assert instruction == {"type": "text", "text": "Instruction: Place the red block in the blue zone"}
    assert body["temperature"] == 0 and body["max_tokens"] == 64 and body["cache_prompt"] is True
    schema = body["response_format"]["json_schema"]["schema"]
    steps = schema["properties"]["steps"]
    assert schema["required"] == ["steps"] and not schema["additionalProperties"]
    assert (steps["minItems"], steps["maxItems"]) == (1, 3)
    assert steps["items"]["properties"]["color"]["enum"] == COLORS and steps["items"]["required"] == ["color", "zone"]


def test_parse_plan_accepts_a_valid_plan():
    content = ' {"steps": [{"color": "blue", "zone": "red"}, {"zone": "green", "color": "green"}]} '
    assert cp.parse_plan(content, COLORS, COLORS) == [("blue", "red"), ("green", "green")]


@pytest.mark.parametrize("content", [
    "", "red -> green", "[]", '{"steps": []}', '{"steps": [{"color": "red"}]}',
    '{"steps": [{"color": "pink", "zone": "red"}]}', '{"steps": [{"color": "red", "zone": "red"}], "note": 1}',
    '{"steps": [{"color": "red", "zone": "red", "why": "x"}]}', '{"status": "infeasible", "steps": []}',
    json.dumps({"steps": [{"color": "red", "zone": "red"}] * 4}),
])
def test_parse_plan_rejects_invalid_output(content):
    with pytest.raises(cp.PlanError):
        cp.parse_plan(content, COLORS, COLORS)


def test_request_plan_against_a_stub_server(stub):
    r = cp.request_plan(url(stub), PNG, "Pick up the red block and place it in the green zone", COLORS, COLORS,
                        timeout_s=5, max_tokens=64)
    assert r.steps == [("red", "green")] and r.error == "" and r.finish_reason == "stop"
    assert r.timings["prompt_n"] == 90 and r.usage["completion_tokens"] == 20 and r.wall_s > 0
    stub.answer = lambda *_: "I would pick the red one"
    r = cp.request_plan(url(stub), PNG, "Place the red block in the blue zone", COLORS, COLORS, timeout_s=5,
                        max_tokens=64)
    assert r.steps is None and "not JSON" in r.error and "finish_reason=stop" in r.error
