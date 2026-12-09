"""Edge service on the Arduino UNO Q (ARCHITECTURE.md, mục 5): one HTTP front for perception, VLM, robot
telemetry ingestion, numeric dataset conversion and rule-based robot control.

    cd ~/edge_vlm && python3 -m edge.server

Environment: EDGE_HOST (127.0.0.1), EDGE_PORT (8090), EDGE_LLAMA_URL (http://127.0.0.1:8080), EDGE_VLM_TIMEOUT_S
(120), EDGE_MAX_TOKENS (128), EDGE_DATASET_DIR (~/edge_vlm/dataset).

GET  /health          - checks llama-server + edge readiness
GET  /v1/status       - edge readiness without requiring llama-server (for rule-based / dataset mode)
GET  /v1/dataset/stats?dataset_id=default
GET  /v1/dataset/export?dataset_id=default&format=csv|jsonl|npz
POST /v1/plan         - perception + VLM task plan (multipart: rgb, depth, meta)
POST /v1/perceive     - perception only (multipart: rgb, depth, meta)
POST /v1/ingest       - read robot RGB[/D] + joint state -> numeric features + save dataset + rule response
POST /v1/predict      - read robot RGB[/D] + joint state -> numeric features + rule-based robot control response
"""
from __future__ import annotations

import io
import json
import logging
import os
import threading
import time
import uuid
from collections.abc import Callable
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image

from edge import task_planner as tp
from edge.dataset_store import DatasetStore
from edge.features import DEFAULT_COLORS, build_training_sample
from edge.perception import CameraModel, detect_blocks
from edge.rule_controller import decide_rule_based

API_VERSION = "0"
MAX_BODY_BYTES = 16 * 1024 * 1024
log = logging.getLogger("edge")


class RequestError(ValueError):
    """The request is malformed; answered with ``status`` and the message."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def encode_multipart(parts: dict[str, tuple[bytes, str]]) -> tuple[str, bytes]:
    """(Content-Type, body) of a multipart/form-data request; ``parts`` maps name -> (bytes, content type)."""
    boundary = uuid.uuid4().hex
    body = io.BytesIO()
    for name, (data, kind) in parts.items():
        body.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n'
                   f"Content-Type: {kind}\r\n\r\n".encode())
        body.write(data)
        body.write(b"\r\n")
    body.write(f"--{boundary}--\r\n".encode())
    return f"multipart/form-data; boundary={boundary}", body.getvalue()


def decode_multipart(content_type: str, body: bytes) -> dict[str, bytes]:
    """Named parts of a multipart/form-data body (the standard library's email parser; cgi is gone in 3.13)."""
    if not content_type.startswith("multipart/form-data"):
        raise RequestError(400, "expected multipart/form-data")
    msg = BytesParser(policy=policy.HTTP).parsebytes(b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body)
    parts = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name:
            parts[name] = part.get_payload(decode=True)
    return parts


def _number(value, what: str, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise RequestError(400, f"{what} must be a finite number")
    if positive and value <= 0:
        raise RequestError(400, f"{what} must be positive")
    return float(value)


def _parse_meta_json(raw: bytes) -> dict:
    try:
        meta = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise RequestError(400, "meta is not JSON") from None
    if not isinstance(meta, dict) or meta.get("api_version") != API_VERSION:
        raise RequestError(400, f"meta.api_version must be {API_VERSION!r}")
    return meta


def _validate_rgbd_camera_and_scene(cam: dict, scene: dict) -> None:
    if not isinstance(cam, dict) or not isinstance(scene, dict):
        raise RequestError(400, "meta needs camera and scene objects")
    for key in ("fx", "fy", "depth_unit_m"):
        _number(cam.get(key), f"camera.{key}", positive=True)
    for key in ("cx", "cy"):
        _number(cam.get(key), f"camera.{key}")
    if not all(isinstance(cam.get(k), int) and cam[k] > 0 for k in ("width", "height")):
        raise RequestError(400, "camera.width and camera.height must be positive integers")
    try:
        T = np.asarray(cam.get("world_T_cam"), dtype=np.float64)
    except (TypeError, ValueError):
        raise RequestError(400, "camera.world_T_cam must be a 4x4 matrix") from None
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        raise RequestError(400, "camera.world_T_cam must be a finite 4x4 matrix")
    R = T[:3, :3]
    # phép biến đổi cứng: R trực chuẩn, det = +1, hàng cuối [0 0 0 1]; sai thì vị trí trả về vô nghĩa
    if not (np.allclose(R.T @ R, np.eye(3), atol=1e-4) and np.isclose(np.linalg.det(R), 1.0, atol=1e-4)
            and np.allclose(T[3], [0, 0, 0, 1])):
        raise RequestError(400, "camera.world_T_cam is not a rigid transform")
    colors, zones = scene.get("colors"), scene.get("zones")
    for name, words in (("colors", colors), ("zones", zones)):
        if (not isinstance(words, list) or not words or len(set(words)) != len(words)
                or not all(isinstance(w, str) and w for w in words)):
            raise RequestError(400, f"scene.{name} must be a non-empty list of distinct names")
    size = scene.get("block_size_m")
    if not isinstance(size, list) or len(size) != 3:
        raise RequestError(400, "scene.block_size_m must be [x, y, z]")
    for i, v in enumerate(size):
        _number(v, f"scene.block_size_m[{i}]", positive=True)
    _number(scene.get("surface_z_m"), "scene.surface_z_m")


def read_meta(raw: bytes, need_instruction: bool) -> dict:
    """Validated meta part: camera intrinsics, rigid world_T_cam, scene vocabulary and block size."""
    meta = _parse_meta_json(raw)
    if need_instruction and not (isinstance(meta.get("instruction"), str) and meta["instruction"].strip()):
        raise RequestError(400, "meta.instruction must be a non-empty sentence")
    # prompt chỉ có tiếng Anh; câu tiếng Việt (có dấu) bị từ chối thay vì để VLM đoán
    if need_instruction and not meta["instruction"].isascii():
        raise RequestError(400, "meta.instruction must be an English sentence (ASCII only)")
    _validate_rgbd_camera_and_scene(meta.get("camera"), meta.get("scene"))
    return meta


def read_ingest_meta(raw: bytes, has_depth: bool) -> dict:
    """Validated meta part for /v1/ingest and /v1/predict (RGB + joint state, optional depth)."""
    meta = _parse_meta_json(raw)
    if not isinstance(meta.get("robot"), dict):
        raise RequestError(400, "meta.robot must be a JSON object with joint state")
    scene = meta.get("scene")
    if scene is not None:
        if not isinstance(scene, dict):
            raise RequestError(400, "meta.scene must be a JSON object")
        colors = scene.get("colors", DEFAULT_COLORS)
        if (not isinstance(colors, list) or not colors or len(set(colors)) != len(colors)
                or not all(isinstance(w, str) and w for w in colors)):
            raise RequestError(400, "scene.colors must be a non-empty list of distinct names")
    cam = meta.get("camera")
    if cam is not None:
        if not isinstance(cam, dict):
            raise RequestError(400, "meta.camera must be a JSON object")
        if ("width" in cam or "height" in cam) and not all(
                isinstance(cam.get(k), int) and cam[k] > 0 for k in ("width", "height")):
            raise RequestError(400, "camera.width and camera.height must be positive integers")
    if has_depth:
        _validate_rgbd_camera_and_scene(cam, scene)
    return meta


def _decode_png(raw: bytes, name: str) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except (OSError, ValueError):
        raise RequestError(400, f"{name} must be an image file") from None
    if image.format != "PNG":
        raise RequestError(400, f"{name} must be PNG (lossless)")
    return image


def _decode_depth_png(raw: bytes) -> np.ndarray:
    depth_image = _decode_png(raw, "depth")
    if depth_image.mode not in ("I;16", "I;16B", "I"):
        raise RequestError(400, f"depth must be a 16-bit PNG, got mode {depth_image.mode}")
    depth = np.asarray(depth_image)
    if depth.min() < 0 or depth.max() > 65535:
        raise RequestError(400, "depth values outside 16 bits")
    return depth.astype(np.uint16)


def read_images(parts: dict[str, bytes], width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """(H, W, 3) uint8 RGB and (H, W) uint16 depth of the rgb and depth parts, both of the declared size."""
    for name in ("rgb", "depth"):
        if name not in parts:
            raise RequestError(400, f"missing part {name!r}")
    rgb = np.asarray(_decode_png(parts["rgb"], "rgb").convert("RGB"))
    depth = _decode_depth_png(parts["depth"])
    if rgb.shape != (height, width, 3) or depth.shape != (height, width):
        raise RequestError(400, f"images {rgb.shape} / {depth.shape} do not match camera {width}x{height}")
    return rgb, depth


def read_rgb_optional_depth(parts: dict[str, bytes], meta: dict) -> tuple[np.ndarray, np.ndarray | None]:
    """Decode required lossless PNG rgb and optional 16-bit PNG depth for /v1/ingest and /v1/predict."""
    if "rgb" not in parts:
        raise RequestError(400, "missing part 'rgb'")
    rgb = np.asarray(_decode_png(parts["rgb"], "rgb").convert("RGB"))
    cam = meta.get("camera")
    if isinstance(cam, dict) and "width" in cam and "height" in cam:
        if rgb.shape != (cam["height"], cam["width"], 3):
            raise RequestError(400, f"rgb {rgb.shape} does not match camera {cam['width']}x{cam['height']}")
    depth = None
    if "depth" in parts:
        depth = _decode_depth_png(parts["depth"])
        if depth.shape != rgb.shape[:2]:
            raise RequestError(400, f"depth {depth.shape} does not match rgb {rgb.shape[:2]}")
    return rgb, depth


def perceive(rgb: np.ndarray, depth: np.ndarray, meta: dict) -> list[dict]:
    cam, scene = meta["camera"], meta["scene"]
    model = CameraModel(cam["fx"], cam["fy"], cam["cx"], cam["cy"], cam["depth_unit_m"],
                        np.asarray(cam["world_T_cam"], dtype=np.float64))
    found = detect_blocks(rgb, depth, model, colors=scene["colors"], block_size_m=scene["block_size_m"],
                          surface_z_m=scene["surface_z_m"])
    return [{"color": d.color, "position_m": [float(v) for v in d.position_m], "yaw_rad": d.yaw_rad,
             "pixels": d.pixels, "top_pixels": d.top_pixels, "extent_m": [float(v) for v in d.extent_m],
             "color_share": d.color_share} for d in found]


class EdgeHandler(BaseHTTPRequestHandler):
    server_version = "fable-edge/0"

    def log_message(self, fmt: str, *args) -> None:
        log.info("%s %s", self.address_string(), fmt % args)

    def _reply_bytes(self, status: int, body: bytes, content_type: str, filename: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def _reply(self, status: int, data: dict) -> None:
        body = json.dumps(data, ensure_ascii=False).encode()
        self._reply_bytes(status, body, "application/json")

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        if path == "/health":
            try:
                tp.health(self.server.llama_url, timeout_s=2.0)
            except tp.EdgeError as e:
                self._reply(503, {"status": "unavailable", "detail": f"llama-server: {e}", "api_version": API_VERSION})
                return
            self._reply(200, {"status": "ok", "busy": self.server.busy.locked(), "api_version": API_VERSION,
                              "prompt_version": tp.PROMPT_VERSION})
            return
        if path == "/v1/status":
            self._reply(200, {
                "status": "ok",
                "busy": self.server.busy.locked(),
                "api_version": API_VERSION,
                "mode": "rule_based_and_dataset",
                "dataset_dir": str(self.server.dataset_store.root_dir),
            })
            return
        if path == "/v1/dataset/stats":
            dataset_id = query.get("dataset_id", ["default"])[0]
            try:
                self._reply(200, self.server.dataset_store.stats(dataset_id))
            except ValueError as e:
                self._reply(400, {"error": str(e)})
            return
        if path == "/v1/dataset/export":
            dataset_id = query.get("dataset_id", ["default"])[0]
            fmt = query.get("format", ["csv"])[0]
            try:
                payload, content_type, filename = self.server.dataset_store.export_bytes(dataset_id, fmt)
            except ValueError as e:
                self._reply(400, {"error": str(e)})
                return
            except FileNotFoundError as e:
                self._reply(404, {"error": str(e)})
                return
            self._reply_bytes(200, payload, content_type, filename=filename)
            return
        self._reply(404, {"error": "not found"})

    def _handle_plan_or_perceive(self, path: str, parts: dict[str, bytes], t0: float) -> tuple[int, dict, str | None]:
        meta = read_meta(parts["meta"], need_instruction=path == "/v1/plan")
        request_id = meta.get("request_id")
        rgb, depth = read_images(parts, meta["camera"]["width"], meta["camera"]["height"])
        t1 = time.perf_counter()
        objects = perceive(rgb, depth, meta)
        t2 = time.perf_counter()
        reply = {"api_version": API_VERSION, "request_id": request_id, "frame": "world", "objects": objects,
                 "timings_ms": {"decode": (t1 - t0) * 1000, "perception": (t2 - t1) * 1000}}
        if path == "/v1/plan":
            scene = meta["scene"]
            try:
                result = tp.request_plan(self.server.llama_url, parts["rgb"], meta["instruction"], scene["colors"],
                                         scene["zones"], timeout_s=self.server.vlm_timeout_s,
                                         max_tokens=self.server.max_tokens)
            except tp.EdgeTimeout as e:
                raise RequestError(504, f"llama-server: {e}") from None
            except tp.EdgeError as e:
                raise RequestError(502, f"llama-server: {e}") from None
            reply["timings_ms"].update(vlm=result.wall_s * 1000, vlm_server=result.timings)
            reply["model"] = {"prompt_version": tp.PROMPT_VERSION, "usage": result.usage}
            if result.steps is None:
                raise RequestError(422, f"the VLM gave no valid plan: {result.error}; output {result.content!r}")
            reply["plan"] = {"steps": [{"color": c, "zone": z} for c, z in result.steps]}
        reply["timings_ms"]["total"] = (time.perf_counter() - t0) * 1000
        return 200, reply, request_id

    def _handle_ingest_or_predict(self, path: str, parts: dict[str, bytes], t0: float) -> tuple[int, dict, str | None]:
        meta = read_ingest_meta(parts["meta"], has_depth="depth" in parts)
        request_id = meta.get("request_id")
        rgb, depth = read_rgb_optional_depth(parts, meta)
        t1 = time.perf_counter()
        try:
            sample = build_training_sample(rgb, meta, depth=depth)
        except ValueError as e:
            raise RequestError(400, str(e)) from None
        t2 = time.perf_counter()

        run_inference = True if path == "/v1/predict" else bool(meta.get("run_inference", True))
        decision = decide_rule_based(sample, meta) if run_inference else None
        t3 = time.perf_counter()

        default_record = path == "/v1/ingest"
        record = bool(meta.get("record", default_record))
        dataset_info = {"recorded": False, "dataset_id": str(meta.get("dataset_id") or "default")}
        if record:
            try:
                stored = self.server.dataset_store.append(sample, decision, dataset_id=dataset_info["dataset_id"])
            except ValueError as e:
                raise RequestError(400, str(e)) from None
            dataset_info = {"recorded": True, **stored}
        t4 = time.perf_counter()

        if decision is not None and self.server.on_decision is not None:
            try:
                self.server.on_decision(decision, sample)
            except Exception as e:
                log.warning("on_decision callback failed: %s", e)

        reply = {
            "api_version": API_VERSION,
            "request_id": request_id,
            "episode_id": sample["episode_id"],
            "step": sample["step"],
            "timestamp_s": sample["timestamp_s"],
            "features": {
                "names": sample["feature_names"],
                "vector": sample["feature_vector"],
                "dim": len(sample["feature_vector"]),
            },
            "robot": sample["robot"],
            "vision": sample["vision"],
            "target": sample["target"],
            "decision": decision,
            "dataset": dataset_info,
            "timings_ms": {
                "decode": (t1 - t0) * 1000,
                "featurize": (t2 - t1) * 1000,
                "rule_controller": (t3 - t2) * 1000,
                "store": (t4 - t3) * 1000,
                "total": (time.perf_counter() - t0) * 1000,
            },
        }
        return 200, reply, request_id

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path not in ("/v1/plan", "/v1/perceive", "/v1/ingest", "/v1/predict"):
            self._reply(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY_BYTES:
            self._reply(413, {"error": "request too large"})
            return
        body = self.rfile.read(length)
        # mỗi lúc một request: board chỉ có 4 nhân, xếp hàng chỉ làm latency tăng dần
        if not self.server.busy.acquire(blocking=False):
            self._reply(503, {"error": "busy", "detail": "another request is running"})
            return
        request_id = None
        try:
            t0 = time.perf_counter()
            parts = decode_multipart(self.headers.get("Content-Type", ""), body)
            if "meta" not in parts:
                raise RequestError(400, "missing part 'meta'")
            if path in ("/v1/plan", "/v1/perceive"):
                status, reply, request_id = self._handle_plan_or_perceive(path, parts, t0)
            else:
                status, reply, request_id = self._handle_ingest_or_predict(path, parts, t0)
            self._reply(status, reply)
        except RequestError as e:
            self._reply(e.status, {"request_id": request_id, "error": str(e)})
        finally:
            self.server.busy.release()


def make_server(
    host: str,
    port: int,
    llama_url: str,
    *,
    vlm_timeout_s: float = 120.0,
    max_tokens: int = 128,
    dataset_dir: str | Path | None = None,
    on_decision: Callable[[dict, dict], None] | None = None,
) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), EdgeHandler)
    server.llama_url, server.vlm_timeout_s, server.max_tokens = llama_url.rstrip("/"), vlm_timeout_s, max_tokens
    server.busy = threading.Lock()
    default_dir = Path(os.environ.get("EDGE_DATASET_DIR", "~/edge_vlm/dataset"))
    server.dataset_store = DatasetStore(dataset_dir if dataset_dir is not None else default_dir)
    server.on_decision = on_decision
    return server


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    server = make_server(os.environ.get("EDGE_HOST", "127.0.0.1"), int(os.environ.get("EDGE_PORT", "8090")),
                         os.environ.get("EDGE_LLAMA_URL", "http://127.0.0.1:8080"),
                         vlm_timeout_s=float(os.environ.get("EDGE_VLM_TIMEOUT_S", "120")),
                         max_tokens=int(os.environ.get("EDGE_MAX_TOKENS", "128")))
    log.info(
        "edge service on http://%s:%d, llama-server %s, dataset %s",
        *server.server_address[:2],
        server.llama_url,
        server.dataset_store.root_dir,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
