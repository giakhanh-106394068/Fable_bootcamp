"""Edge service (edge/server.py) with a stub llama-server and a real rendered RGB-D frame of the simulator."""
import io
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
from llama_stub import start_stub, url
from PIL import Image

from edge.server import encode_multipart, make_server
from fable_robot.runtime import edge_client
from fable_robot.runtime.edge_client import frame_parts


@pytest.fixture
def services():
    llama = start_stub()
    edge = make_server("127.0.0.1", 0, url(llama), vlm_timeout_s=5)
    threading.Thread(target=edge.serve_forever, daemon=True).start()
    yield llama, edge
    for s in (edge, llama):
        s.shutdown()
        s.server_close()


def frame_request(env, instruction: str | None = None) -> dict[str, tuple[bytes, str]]:
    """Parts of a request for the eih frame of the current scene, built by the PC client itself."""
    return frame_parts(env, instruction, "test-1")


def post(edge, path: str, parts: dict) -> tuple[int, dict]:
    content_type, body = encode_multipart(parts)
    request = urllib.request.Request(f"http://127.0.0.1:{edge.server_address[1]}{path}", data=body,
                                     headers={"Content-Type": content_type})
    try:
        with urllib.request.urlopen(request, timeout=30) as reply:
            return reply.status, json.loads(reply.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


@pytest.fixture
def scene(make_env):
    env = make_env(task="pick_place", scene="rgb_sorting_table", planner="bidirectional_rrt")
    env.reset(3)
    return env


def test_plan_and_perceive_from_a_rendered_frame(services, scene):
    llama, edge = services
    status, reply = post(edge, "/v1/plan", frame_request(scene, "Place the green block in the red zone"))
    assert status == 200, reply
    assert reply["plan"] == {"steps": [{"color": "green", "zone": "red"}]} and reply["request_id"] == "test-1"
    task = scene.task
    assert sorted(o["color"] for o in reply["objects"]) == sorted(task.object_colors)
    for o in reply["objects"]:
        truth = task.object_pose(task.object_colors.index(o["color"])).pos
        assert np.linalg.norm(np.asarray(o["position_m"]) - truth) < 0.005
    assert {"decode", "perception", "vlm", "total"} <= set(reply["timings_ms"])
    # ảnh gửi cho VLM là ảnh màu của request, không phải depth
    sent = llama.requests[-1]["messages"][0]["content"][1]["image_url"]["url"]
    assert sent.startswith("data:image/png;base64,")

    n = len(llama.requests)
    status, reply = post(edge, "/v1/perceive", frame_request(scene))
    assert status == 200 and "plan" not in reply and len(reply["objects"]) == 3
    assert len(llama.requests) == n  # perceive không gọi VLM


def test_bad_requests_are_refused(services, scene):
    llama, edge = services
    parts = frame_request(scene, "Place the green block in the red zone")
    status, reply = post(edge, "/v1/plan", {k: v for k, v in parts.items() if k != "depth"})
    assert status == 400 and "depth" in reply["error"]
    status, _ = post(edge, "/v1/plan", frame_request(scene, None))  # plan cần câu lệnh
    assert status == 400
    status, reply = post(edge, "/v1/plan", frame_request(scene, "Gắp khối xanh lá và đặt vào ô đỏ"))
    assert status == 400 and "English" in reply["error"] and not llama.requests  # không gọi VLM
    skewed = frame_request(scene, "x")
    meta = json.loads(skewed["meta"][0])
    meta["camera"]["world_T_cam"][0][0] = 2.0  # không còn là phép biến đổi cứng
    skewed["meta"] = (json.dumps(meta).encode(), "application/json")
    status, reply = post(edge, "/v1/perceive", skewed)
    assert status == 400 and "rigid" in reply["error"]
    jpeg = io.BytesIO()
    Image.open(io.BytesIO(parts["rgb"][0])).save(jpeg, format="JPEG")
    status, reply = post(edge, "/v1/perceive", {**parts, "rgb": (jpeg.getvalue(), "image/jpeg")})
    assert status == 400 and "PNG" in reply["error"]


def test_invalid_vlm_output_busy_and_health(services, scene):
    llama, edge = services
    llama.answer = lambda *_: "the red one"
    status, reply = post(edge, "/v1/plan", frame_request(scene, "Place the green block in the red zone"))
    assert status == 422 and "no valid plan" in reply["error"]
    with urllib.request.urlopen(f"http://127.0.0.1:{edge.server_address[1]}/health", timeout=5) as r:
        assert json.loads(r.read())["status"] == "ok"
    edge.busy.acquire()  # một request khác đang chạy
    try:
        status, reply = post(edge, "/v1/perceive", frame_request(scene))
        assert status == 503 and reply["error"] == "busy"
    finally:
        edge.busy.release()
    llama.health = (503, {"error": {"code": 503, "message": "Loading model"}})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(f"http://127.0.0.1:{edge.server_address[1]}/health", timeout=5)
    assert e.value.code == 503


def test_pc_client_reads_answers_and_names_every_failure(services, scene):
    llama, edge = services
    base = f"http://127.0.0.1:{edge.server_address[1]}"
    reply = edge_client.read_reply(edge_client.post(base, "/v1/plan", frame_request(scene, "Place the green block in "
                                                                                     "the red zone"), 30), True)
    assert reply["steps"] == [{"color": "green", "zone": "red"}] and len(reply["objects"]) == 3
    with pytest.raises(edge_client.EdgeClientError, match="HTTP 400: .*English"):
        edge_client.post(base, "/v1/plan", frame_request(scene, "Gắp khối xanh lá"), 30)
    llama.answer = lambda *_: "the red one"
    with pytest.raises(edge_client.EdgeClientError, match="HTTP 422: .*no valid plan"):
        edge_client.post(base, "/v1/plan", frame_request(scene, "Place the green block in the red zone"), 30)
    good = {"api_version": "0", "frame": "world", "objects": [{"color": "red", "position_m": [0.3, 0.0, 0.02],
                                                               "yaw_rad": 0.1}], "plan": {"steps": []}}
    assert edge_client.read_reply(good, need_plan=False)["objects"][0]["color"] == "red"
    for bad, match in (({**good, "frame": "camera"}, "world frame"),
                       ({**good, "objects": [{"color": "red", "position_m": [0.3, float("nan"), 0.0],
                                              "yaw_rad": 0.0}]}, "malformed object"),
                       (good, "malformed plan")):  # plan rỗng không phải kế hoạch
        with pytest.raises(edge_client.EdgeClientError, match=match):
            edge_client.read_reply(bad, need_plan=True)
