"""Tests for edge numeric feature conversion, dataset store, rule-based robot control, and HTTP endpoints.

Runs with stdlib + numpy + Pillow + pytest only (no MuJoCo or board required), matching edge/README.md.
"""
from __future__ import annotations

import csv
import io
import json
import threading
import urllib.error
import urllib.request
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from edge.dataset_store import DatasetStore
from edge.features import build_training_sample, detect_rgb_objects, featurize_robot, validate_robot_state
from edge.rule_controller import decide_rule_based, parse_instruction_keywords
from edge.server import encode_multipart, make_server
from fable_robot.runtime import edge_client
from llama_stub import start_stub, url as stub_url


def make_rgb_scene(width: int = 160, height: int = 120, blocks: dict[str, tuple[int, int, int, int]] | None = None):
    """Create a synthetic uint8 RGB table image with solid coloured rectangles: {color: (r0, r1, c0, c1)}."""
    img = np.full((height, width, 3), [140, 107, 76], dtype=np.uint8)  # brown tabletop
    palette = {
        "red": [220, 35, 35],
        "green": [35, 185, 50],
        "blue": [35, 90, 220],
    }
    for color, (r0, r1, c0, c1) in (blocks or {}).items():
        img[r0:r1, c0:c1] = palette[color]
    return img


def make_png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_robot_featurization_and_validation():
    raw = {
        "q_rad": [0.0, -2.149, 1.171, -1.162, -1.5708, 0.0],
        "dq_rad_s": [0.5, -0.5, 0.0, 1.0, 0.0, 0.0],
        "gripper": 0.25,
        "tcp_pose": [-0.35, -0.05, 0.25, 0.0, 1.0, 0.0, 0.0],
    }
    state = validate_robot_state(raw)
    summary, names, values = featurize_robot(state)
    assert len(names) == len(values) == 28  # 6*4 (q_norm, q_sin, q_cos, dq_norm) + 1 gripper + 3 tcp_pos
    assert summary["gripper"] == pytest.approx(0.25)
    assert np.isclose(summary["q_sin"][4], -1.0, atol=1e-4)
    assert np.isclose(summary["q_cos"][0], 1.0, atol=1e-6)
    assert all(-1.0 <= v <= 1.0 for v in summary["q_norm"])

    with pytest.raises(ValueError):
        validate_robot_state({"q_rad": [0.0, 1.0]})
    with pytest.raises(ValueError):
        validate_robot_state({"q_rad": [0.0] * 6, "gripper": 1.5})


def test_rgb_object_detection_and_rule_based_control():
    rgb = make_rgb_scene(160, 120, {"red": (40, 80, 100, 140), "blue": (10, 30, 10, 30)})
    objs = detect_rgb_objects(rgb, ["red", "green", "blue"], min_pixels=20)
    assert objs["red"]["detected"] and not objs["green"]["detected"] and objs["blue"]["detected"]
    assert objs["red"]["cx_norm"] > 0.7  # right half of image -> dx_norm > 0

    meta = {
        "api_version": "0",
        "episode_id": "ep_test",
        "step": 3,
        "timestamp_s": 0.12,
        "instruction": "Pick up the red block and place it in the green zone",
        "robot": {"q_rad": [0.0, -2.0, 1.1, -1.1, -1.57, 0.0], "gripper": 0.0},
        "scene": {"colors": ["red", "green", "blue"], "zones": ["red", "green", "blue"]},
    }
    sample = build_training_sample(rgb, meta)
    assert len(sample["feature_names"]) == len(sample["feature_vector"])
    # 28 robot + 3 img_mean + 3 colors * (6 2D + 5 3D) = 64 features
    assert len(sample["feature_vector"]) == 64

    decision = decide_rule_based(sample, meta)
    assert decision["policy"] == "rule_based_v1"
    assert decision["target_color"] == "red" and decision["target_zone"] == "green"
    assert decision["status"] == "tracking"
    assert decision["visual_servo_error"]["dx_norm"] > 0.2
    assert decision["joint_delta_rad"][0] < 0.0  # pan left when object is on the right
    assert decision["gripper_cmd"] == 0.0
    assert decision["plan_steps"] == [{"color": "red", "zone": "green"}]
    assert decision["mcu_signal"]["led_color"] == "red"

    # Centered + large blob -> ready_to_grasp with gripper_cmd = 1.0
    centered = make_rgb_scene(160, 120, {"red": (35, 85, 55, 105)})
    sample_close = build_training_sample(centered, meta)
    decision_close = decide_rule_based(sample_close, meta)
    assert decision_close["status"] == "ready_to_grasp"
    assert decision_close["visual_servo_error"]["aligned"] is True
    assert decision_close["gripper_cmd"] == 1.0
    assert decision_close["mcu_signal"]["gripper_pwm"] == 255


def test_parse_instruction_keywords():
    assert parse_instruction_keywords("Place the blue block in the red zone", ["red", "green", "blue"],
                                     ["red", "green", "blue"]) == ("blue", "red")
    assert parse_instruction_keywords("Pick up the green block", ["red", "green", "blue"],
                                     ["red", "green", "blue"]) == ("green", None)
    assert parse_instruction_keywords("", ["red"], ["red"]) == (None, None)


def test_rgbd_ingest_computes_world_pose_and_cartesian_target(edge_only_server):
    server, _ = edge_only_server
    base = f"http://127.0.0.1:{server.server_address[1]}"

    # Camera looking straight down along -z_world from z = 0.5 m:
    # OpenCV optical frame: x_cam = +x_world, y_cam = -y_world, z_cam = -z_world.
    world_T_cam = [
        [1.0, 0.0, 0.0, -0.40],
        [0.0, -1.0, 0.0, 0.05],
        [0.0, 0.0, -1.0, 0.50],
        [0.0, 0.0, 0.0, 1.0],
    ]
    w, h = 160, 120
    rgb = make_rgb_scene(w, h, {"blue": (45, 75, 65, 95)})
    # Table at surface_z_m = 0 -> z_cam = 0.50 m (500 mm); block top height 0.035 m -> z_cam = 0.465 m (465 mm)
    depth = np.full((h, w), 500, dtype=np.uint16)
    depth[45:75, 65:95] = 465

    cam_meta = {
        "key": "eih",
        "width": w,
        "height": h,
        "fx": 200.0,
        "fy": 200.0,
        "cx": w / 2.0,
        "cy": h / 2.0,
        "depth_unit_m": 0.001,
        "world_T_cam": world_T_cam,
    }
    parts = edge_client.ingest_parts(
        rgb,
        [0.0, -2.149, 1.171, -1.162, -1.5708, 0.0],
        depth=depth,
        camera=cam_meta,
        colors=["red", "green", "blue"],
        zones=["red", "green", "blue"],
        block_size_m=[0.035, 0.040, 0.035],
        surface_z_m=0.0,
        instruction="Pick up the blue block and place it in the red zone",
        record=False,
    )
    reply = edge_client.read_ingest_reply(edge_client.post(base, "/v1/predict", parts, 5.0))
    assert reply["vision"]["mode"] == "rgbd"
    assert len(reply["vision"]["objects_world"]) == 1
    obj = reply["vision"]["objects_world"][0]
    assert obj["color"] == "blue"
    np.testing.assert_allclose(obj["position_m"], [-0.40, 0.05, 0.0175], atol=0.005)
    ct = reply["decision"]["cartesian_target"]
    assert ct is not None and ct["pregrasp_pos_m"][2] == pytest.approx(obj["position_m"][2] + 0.10, abs=1e-4)
    assert reply["decision"]["plan_steps"] == [{"color": "blue", "zone": "red"}]


def test_dataset_store_writes_and_exports(tmp_path):
    store = DatasetStore(tmp_path)
    rgb = make_rgb_scene(80, 60, {"green": (15, 45, 25, 55)})
    for step in range(3):
        meta = {
            "api_version": "0",
            "episode_id": "ep_001",
            "step": step,
            "timestamp_s": step * 0.04,
            "robot": {"q_rad": [0.1 * step, -2.0, 1.0, -1.0, -1.5, 0.0], "gripper": 0.0},
            "scene": {"colors": ["red", "green", "blue"]},
            "target": {"action": [0.1 * (step + 1), -2.0, 1.0, -1.0, -1.5, 0.0, 0.0]},
        }
        sample = build_training_sample(rgb, meta)
        decision = decide_rule_based(sample, meta)
        info = store.append(sample, decision, dataset_id="train_v1")
    assert info["total_samples"] == 3

    stats = store.stats("train_v1")
    assert stats["exists"] and stats["total_samples"] == 3 and stats["episodes"] == ["ep_001"]

    csv_bytes, ctype, fname = store.export_bytes("train_v1", "csv")
    assert "text/csv" in ctype and fname == "train_v1_features.csv"
    rows = list(csv.reader(io.StringIO(csv_bytes.decode("utf-8"))))
    assert len(rows) == 4  # header + 3 samples
    assert "target_q_0" in rows[0] and "target_gripper" in rows[0]

    npz_bytes, _, _ = store.export_bytes("train_v1", "npz")
    loaded = np.load(io.BytesIO(npz_bytes))
    assert loaded["X"].shape == (3, 64)
    assert loaded["y"].shape == (3, 7)


@pytest.fixture
def edge_only_server(tmp_path):
    decisions = []
    server = make_server(
        "127.0.0.1",
        0,
        "http://127.0.0.1:59999",  # unused in rule-based / dataset mode
        dataset_dir=tmp_path / "datasets",
        on_decision=lambda d, s: decisions.append((d["status"], s["step"])),
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server, decisions
    server.shutdown()
    server.server_close()


def _http_get(base: str, path: str) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(base + path, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_http_ingest_predict_and_export_end_to_end(edge_only_server):
    server, decisions = edge_only_server
    base = f"http://127.0.0.1:{server.server_address[1]}"

    # /v1/status works without llama-server running
    status, raw = _http_get(base, "/v1/status")
    assert status == 200 and json.loads(raw)["mode"] == "rule_based_and_dataset"

    rgb = make_rgb_scene(160, 120, {"red": (40, 80, 100, 140)})
    parts = edge_client.ingest_parts(
        rgb,
        [0.0, -2.1, 1.1, -1.1, -1.57, 0.0],
        dq_rad_s=[0.0] * 6,
        gripper=0.0,
        tcp_pose=[-0.35, -0.05, 0.25, 0.0, 1.0, 0.0, 0.0],
        action=[0.02, -2.1, 1.1, -1.1, -1.57, 0.0, 0.0],
        colors=["red", "green", "blue"],
        zones=["red", "green", "blue"],
        instruction="Pick up the red block and place it in the green zone",
        episode_id="ep_http",
        step=0,
        dataset_id="unoq_demo",
    )
    reply = edge_client.read_ingest_reply(edge_client.post(base, "/v1/ingest", parts, 5.0))
    assert reply["features"]["dim"] == 64
    assert reply["dataset"]["recorded"] is True and reply["dataset"]["total_samples"] == 1
    assert reply["decision"]["target_color"] == "red"
    assert reply["decision"]["status"] == "tracking"
    assert decisions == [("tracking", 0)]

    # /v1/predict does not record by default and returns rule-based control
    pred_parts = edge_client.ingest_parts(
        rgb,
        [0.0, -2.1, 1.1, -1.1, -1.57, 0.0],
        record=False,
        dataset_id="unoq_demo",
    )
    pred_reply = edge_client.read_ingest_reply(edge_client.post(base, "/v1/predict", pred_parts, 5.0))
    assert pred_reply["dataset"]["recorded"] is False
    assert pred_reply["decision"]["policy"] == "rule_based_v1"

    # Stats & export endpoints
    status, stats_raw = _http_get(base, "/v1/dataset/stats?dataset_id=unoq_demo")
    assert status == 200 and json.loads(stats_raw)["total_samples"] == 1

    status, npz_raw = _http_get(base, "/v1/dataset/export?dataset_id=unoq_demo&format=npz")
    assert status == 200
    data = np.load(io.BytesIO(npz_raw))
    assert data["X"].shape == (1, 64) and data["y"].shape == (1, 7)

    # EdgeDatasetRecorder compatible with run_episode(..., recorder=...)
    recorder = edge_client.EdgeDatasetRecorder(base, dataset_id="unoq_demo", episode_id="ep_rec")
    fake_obs = SimpleNamespace(
        images={"eih": rgb},
        state=np.array([0.0, -2.1, 1.1, -1.1, -1.57, 0.0, 0.0], dtype=np.float32),
        timestamp=0.04,
        task="Pick up the red block and place it in the green zone",
        extras={"joint_velocity": np.zeros(6, dtype=np.float32), "tcp_pose": np.zeros(7, dtype=np.float32)},
    )
    rec_reply = recorder.add(fake_obs, np.array([0.01, -2.1, 1.1, -1.1, -1.57, 0.0, 0.0], dtype=np.float32))
    assert rec_reply["dataset"]["total_samples"] == 2


def test_ingest_rejects_bad_inputs_and_busy(edge_only_server):
    server, _ = edge_only_server
    base = f"http://127.0.0.1:{server.server_address[1]}"

    # Missing robot field
    bad_meta = json.dumps({"api_version": "0"}).encode()
    ct, body = encode_multipart({"rgb": (make_png_bytes(make_rgb_scene(32, 24)), "image/png"),
                                 "meta": (bad_meta, "application/json")})
    req = urllib.request.Request(base + "/v1/ingest", data=body, headers={"Content-Type": ct})
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(req, timeout=5)
    assert err.value.code == 400

    # Busy returns 503
    server.busy.acquire()
    try:
        parts = edge_client.ingest_parts(make_rgb_scene(32, 24), [0.0] * 6)
        with pytest.raises(edge_client.EdgeClientError, match="HTTP 503"):
            edge_client.post(base, "/v1/predict", parts, 5.0)
    finally:
        server.busy.release()


def test_legacy_plan_perceive_and_health_remain_compatible(tmp_path):
    llama = start_stub()
    server = make_server("127.0.0.1", 0, stub_url(llama), dataset_dir=tmp_path / "ds")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        status, health_raw = _http_get(base, "/health")
        assert status == 200 and json.loads(health_raw)["status"] == "ok"

        w, h = 160, 120
        rgb = make_rgb_scene(w, h, {"green": (45, 75, 65, 95)})
        depth = np.full((h, w), 500, dtype=np.uint16)
        depth[45:75, 65:95] = 465
        meta = {
            "api_version": "0",
            "request_id": "legacy-1",
            "instruction": "Pick up the green block and place it in the red zone",
            "camera": {
                "key": "eih",
                "width": w,
                "height": h,
                "fx": 200.0,
                "fy": 200.0,
                "cx": w / 2.0,
                "cy": h / 2.0,
                "depth_unit_m": 0.001,
                "world_T_cam": [[1, 0, 0, -0.4], [0, -1, 0, 0.05], [0, 0, -1, 0.5], [0, 0, 0, 1]],
            },
            "scene": {
                "colors": ["red", "green", "blue"],
                "zones": ["red", "green", "blue"],
                "block_size_m": [0.035, 0.040, 0.035],
                "surface_z_m": 0.0,
            },
        }
        parts = {
            "rgb": (make_png_bytes(rgb), "image/png"),
            "depth": (make_png_bytes(depth), "image/png"),
            "meta": (json.dumps(meta).encode(), "application/json"),
        }
        reply = edge_client.read_reply(edge_client.post(base, "/v1/plan", parts, 5.0), need_plan=True)
        assert reply["steps"] == [{"color": "green", "zone": "red"}]
        assert reply["objects"][0]["color"] == "green"
    finally:
        server.shutdown()
        server.server_close()
        llama.shutdown()
        llama.server_close()
