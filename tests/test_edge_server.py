"""Edge service (edge/server.py) with a stub llama-server and a real rendered RGB-D frame of the simulator."""
import base64
import io
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
from llama_stub import start_stub, url
from PIL import Image

from edge import color_planner as cp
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


@pytest.fixture
def pairs(make_env):
    """Four blocks, one colour twice (stage B): colour no longer names a block."""
    env = make_env(task="pick_place", scene="rgb_sorting_pairs", planner="bidirectional_rrt")
    env.reset(3)
    assert len(set(env.task.object_colors)) < len(env.task.object_colors)
    return env


def test_plan_and_perceive_from_a_rendered_frame(services, scene):
    llama, edge = services
    parts = frame_request(scene, "Place the green block in the red zone")
    status, reply = post(edge, "/v1/plan", parts)
    assert status == 200, reply
    green = next(o["id"] for o in reply["objects"] if o["color"] == "green")
    # mỗi khối một màu: VLM gọi khối theo màu (prompt v5), service đổi màu ra số khối perception đánh
    assert reply["plan"] == {"status": "ok", "steps": [{"object": green, "zone": "red"}]}
    assert reply["request_id"] == "test-1" and reply["api_version"] == "1"
    assert reply["model"]["prompt_version"] == "v5"
    task = scene.task
    assert sorted(o["color"] for o in reply["objects"]) == sorted(task.object_colors)
    assert [o["id"] for o in reply["objects"]] == [1, 2, 3]
    for o in reply["objects"]:
        truth = task.object_pose(task.object_colors.index(o["color"])).pos
        assert np.linalg.norm(np.asarray(o["position_m"]) - truth) < 0.005
    assert {"decode", "perception", "vlm_image", "vlm", "total"} <= set(reply["timings_ms"])
    # ảnh gửi VLM là đúng ảnh màu của request, không xoay, không vẽ số; service trả lại đúng ảnh đó cho PC
    request = llama.requests[-1]
    content = request["messages"][0]["content"]
    sent = content[1]["image_url"]["url"].removeprefix("data:image/png;base64,")
    assert base64.b64decode(sent) == parts["rgb"][0] and sent == reply["vlm_image_png"]
    assert content[0]["text"] == cp.prompt_text(["red", "green", "blue"], ["red", "green", "blue"])
    steps = request["response_format"]["json_schema"]["schema"]["properties"]["steps"]["items"]["properties"]
    assert steps["color"]["enum"] == ["red", "green", "blue"]  # màu theo thứ tự của cảnh, chỉ các màu perception thấy

    n = len(llama.requests)
    status, reply = post(edge, "/v1/perceive", frame_request(scene))
    assert status == 200 and "plan" not in reply and "vlm_image_png" not in reply and len(reply["objects"]) == 3
    assert len(llama.requests) == n  # perceive không gọi VLM


def test_repeated_colours_are_numbered_on_the_image(services, pairs):
    llama, edge = services
    colors = pairs.task.object_colors
    unique = next(c for c in colors if colors.count(c) == 1)
    parts = frame_request(pairs, f"Place the {unique} block in the red zone")
    status, reply = post(edge, "/v1/plan", parts)
    assert status == 200, reply
    number = next(o["id"] for o in reply["objects"] if o["color"] == unique)
    assert reply["plan"] == {"status": "ok", "steps": [{"object": number, "zone": "red"}]}
    assert reply["model"]["prompt_version"] == "v6"
    # ảnh gửi VLM là ảnh màu của request đã xoay 180° và có số khối, đúng ảnh service trả về cho PC
    sent = llama.requests[-1]["messages"][0]["content"][1]["image_url"]["url"].removeprefix("data:image/png;base64,")
    assert sent == reply["vlm_image_png"]
    marked = np.asarray(Image.open(io.BytesIO(base64.b64decode(sent))).convert("RGB"))
    rgb = np.asarray(Image.open(io.BytesIO(parts["rgb"][0])).convert("RGB"))
    assert marked.shape == rgb.shape
    for o in reply["objects"]:  # đĩa trắng ở tâm mặt trên của khối, sau khi xoay; cách tâm 7 px: ngoài chữ số
        u, v = o["pixel_uv"]
        assert tuple(marked[int(rgb.shape[0] - v), int(rgb.shape[1] - u) + 7]) == (255, 255, 255), o
    unmarked = np.rot90(rgb, 2)
    assert (marked != unmarked).any(axis=-1).sum() < 0.05 * marked.shape[0] * marked.shape[1]
    status, reply = post(edge, "/v1/plan", frame_request(pairs, "Place the purple block in the red zone"))
    assert status == 200 and reply["plan"] == {"status": "infeasible", "steps": []}  # câu trả lời, không phải lỗi


def test_frames_without_blocks_are_not_planned(services, scene):
    llama, edge = services
    empty = frame_request(scene, "Place the green block in the red zone")
    depth = io.BytesIO()
    Image.fromarray(np.zeros((240, 320), np.uint16)).save(depth, format="PNG")  # không có điểm nào: không có khối
    n = len(llama.requests)
    status, reply = post(edge, "/v1/plan", {**empty, "depth": (depth.getvalue(), "image/png")})
    assert status == 422 and "no block" in reply["error"] and len(llama.requests) == n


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
    # v5 đúng schema nhưng hai bước: chỉ chạy câu một bước
    llama.answer = lambda *_: json.dumps({"status": "ok", "steps": [{"object": 1, "zone": "red"},
                                                                    {"object": 2, "zone": "blue"}]})
    status, reply = post(edge, "/v1/plan", frame_request(scene, "Place the green block in the red zone"))
    assert status == 422 and "only one-step plans" in reply["error"]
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
    green = next(o["id"] for o in reply["objects"] if o["color"] == "green")
    assert reply["status"] == "ok" and reply["steps"] == [{"object": green, "color": "green", "zone": "red"}]
    assert len(reply["objects"]) == 3 and base64.b64decode(reply["vlm_image_png"]).startswith(b"\x89PNG")
    with pytest.raises(edge_client.EdgeClientError, match="HTTP 400: .*English"):
        edge_client.post(base, "/v1/plan", frame_request(scene, "Gắp khối xanh lá"), 30)
    llama.answer = lambda *_: "the red one"
    with pytest.raises(edge_client.EdgeClientError, match="HTTP 422: .*no valid plan") as error:
        edge_client.post(base, "/v1/plan", frame_request(scene, "Place the green block in the red zone"), 30)
    assert error.value.http_status == 422
    red = {"id": 1, "color": "red", "position_m": [0.3, 0.0, 0.02], "yaw_rad": 0.1}
    good = {"api_version": "1", "frame": "world", "objects": [red, {**red, "id": 2}],
            "plan": {"status": "ambiguous", "steps": []}}
    assert edge_client.read_reply(good, need_plan=False)["objects"][1] == {**red, "id": 2}
    assert edge_client.read_reply(good, need_plan=True)["status"] == "ambiguous"
    ok = {**good, "plan": {"status": "ok", "steps": [{"object": 2, "zone": "blue"}]}}
    assert edge_client.read_reply(ok, need_plan=True)["steps"] == [{"object": 2, "color": "red", "zone": "blue"}]
    for bad, match in (({**good, "frame": "camera"}, "world frame"),
                       ({**good, "api_version": "0"}, "api_version"),  # trả lời theo màu của giai đoạn A
                       ({**good, "objects": [{**red, "position_m": [0.3, float("nan"), 0.0]}]}, "malformed object"),
                       ({**good, "objects": [red, red]}, "numbers two blocks alike"),
                       ({**good, "plan": {"status": "ok", "steps": []}}, "malformed plan"),  # "ok" cần một bước
                       ({**good, "plan": {"status": "ok", "steps": [{"object": 3, "zone": "red"}]}}, "malformed plan"),
                       ({**good, "plan": {"status": "unsure", "steps": []}}, "malformed plan")):
        with pytest.raises(edge_client.EdgeClientError, match=match):
            edge_client.read_reply(bad, need_plan=True)
