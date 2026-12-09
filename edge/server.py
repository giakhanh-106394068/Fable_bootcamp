"""Edge service on the Arduino UNO Q (ARCHITECTURE.md, mục 5): one HTTP front for perception and the VLM.

    cd ~/edge_vlm && python3 -m edge.server

Environment: EDGE_HOST (127.0.0.1), EDGE_PORT (8090), EDGE_LLAMA_URL (http://127.0.0.1:8080), EDGE_VLM_TIMEOUT_S
(120), EDGE_MAX_TOKENS (128).

GET /health; POST /v1/plan (perception + task plan) and POST /v1/perceive (perception only) take multipart/form-data
with the parts rgb (PNG), depth (16-bit PNG on the same pixel grid) and meta (JSON, api_version "1"). One request runs
at a time; another one meanwhile gets 503 instead of waiting in a queue.

api_version "1": every detected block gets a number (``id``, 1.. in detection order) and the plan names blocks by
number, with a status (ok | ambiguous | infeasible). When every block has its own colour (stage A), the VLM sees the
unmarked image and names the block by colour (prompt v5, edge/color_planner.py), which the service maps to the
block's number; otherwise /v1/plan draws the numbers on the image (edge/marks.py) and the VLM answers with a number
(prompt v6, edge/task_planner.py).
"""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import threading
import time
import uuid
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

from edge import color_planner as cp
from edge import task_planner as tp
from edge.marks import upright_turns, vlm_image
from edge.perception import CameraModel, detect_blocks

API_VERSION = "1"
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


def read_meta(raw: bytes, need_instruction: bool) -> dict:
    """Validated meta part: camera intrinsics, rigid world_T_cam, scene vocabulary and block size."""
    try:
        meta = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise RequestError(400, "meta is not JSON") from None
    if not isinstance(meta, dict) or meta.get("api_version") != API_VERSION:
        raise RequestError(400, f"meta.api_version must be {API_VERSION!r}")
    if need_instruction and not (isinstance(meta.get("instruction"), str) and meta["instruction"].strip()):
        raise RequestError(400, "meta.instruction must be a non-empty sentence")
    # prompt chỉ có tiếng Anh; câu tiếng Việt (có dấu) bị từ chối thay vì để VLM đoán
    if need_instruction and not meta["instruction"].isascii():
        raise RequestError(400, "meta.instruction must be an English sentence (ASCII only)")
    cam, scene = meta.get("camera"), meta.get("scene")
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
    return meta


def read_images(parts: dict[str, bytes], width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """(H, W, 3) uint8 RGB and (H, W) uint16 depth of the rgb and depth parts, both of the declared size."""
    for name in ("rgb", "depth"):
        if name not in parts:
            raise RequestError(400, f"missing part {name!r}")
    try:
        rgb_image, depth_image = Image.open(io.BytesIO(parts["rgb"])), Image.open(io.BytesIO(parts["depth"]))
        rgb_image.load()
        depth_image.load()
    except (OSError, ValueError):
        raise RequestError(400, "rgb and depth must be image files") from None
    if rgb_image.format != "PNG" or depth_image.format != "PNG":
        raise RequestError(400, "rgb and depth must be PNG (lossless)")
    if depth_image.mode not in ("I;16", "I;16B", "I"):
        raise RequestError(400, f"depth must be a 16-bit PNG, got mode {depth_image.mode}")
    rgb = np.asarray(rgb_image.convert("RGB"))
    depth = np.asarray(depth_image)
    if depth.min() < 0 or depth.max() > 65535:
        raise RequestError(400, "depth values outside 16 bits")
    depth = depth.astype(np.uint16)
    if rgb.shape != (height, width, 3) or depth.shape != (height, width):
        raise RequestError(400, f"images {rgb.shape} / {depth.shape} do not match camera {width}x{height}")
    return rgb, depth


def perceive(rgb: np.ndarray, depth: np.ndarray, meta: dict) -> list[dict]:
    """Detected blocks numbered 1.. in detection order (largest blob first); ``pixel_uv`` is the top face's centre in
    the request's image (column, row)."""
    cam, scene = meta["camera"], meta["scene"]
    model = CameraModel(cam["fx"], cam["fy"], cam["cx"], cam["cy"], cam["depth_unit_m"],
                        np.asarray(cam["world_T_cam"], dtype=np.float64))
    found = detect_blocks(rgb, depth, model, colors=scene["colors"], block_size_m=scene["block_size_m"],
                          surface_z_m=scene["surface_z_m"])
    return [{"id": i, "color": d.color, "position_m": [float(v) for v in d.position_m], "yaw_rad": d.yaw_rad,
             "pixel_uv": [float(v) for v in d.pixel_uv], "pixels": d.pixels, "top_pixels": d.top_pixels,
             "extent_m": [float(v) for v in d.extent_m], "color_share": d.color_share}
            for i, d in enumerate(found, start=1)]


def marked_png(rgb: np.ndarray, objects: list[dict], meta: dict) -> bytes:
    """PNG of the image the VLM sees: turned so that the robot is at the bottom, each block's number drawn on it."""
    try:
        turns = upright_turns(np.asarray(meta["camera"]["world_T_cam"]), meta["scene"]["surface_z_m"])
    except ValueError as e:
        raise RequestError(400, f"camera.world_T_cam: {e}") from None
    image = vlm_image(rgb, [(o["id"], np.asarray(o["pixel_uv"])) for o in objects], turns)
    out = io.BytesIO()
    Image.fromarray(image).save(out, format="PNG")
    return out.getvalue()


class EdgeHandler(BaseHTTPRequestHandler):
    server_version = "fable-edge/0"

    def log_message(self, fmt: str, *args) -> None:
        log.info("%s %s", self.address_string(), fmt % args)

    def _reply(self, status: int, data: dict) -> None:
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path != "/health":
            self._reply(404, {"error": "not found"})
            return
        try:
            tp.health(self.server.llama_url, timeout_s=2.0)
        except tp.EdgeError as e:
            self._reply(503, {"status": "unavailable", "detail": f"llama-server: {e}", "api_version": API_VERSION})
            return
        # v5 khi mỗi khối một màu, v6 khi có màu lặp; mỗi reply của /v1/plan ghi prompt đã dùng
        self._reply(200, {"status": "ok", "busy": self.server.busy.locked(), "api_version": API_VERSION,
                          "prompt_version": f"{cp.PROMPT_VERSION}/{tp.PROMPT_VERSION}"})

    def do_POST(self) -> None:
        if self.path not in ("/v1/plan", "/v1/perceive"):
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
            meta = read_meta(parts["meta"], need_instruction=self.path == "/v1/plan")
            request_id = meta.get("request_id")
            rgb, depth = read_images(parts, meta["camera"]["width"], meta["camera"]["height"])
            t1 = time.perf_counter()
            objects = perceive(rgb, depth, meta)
            t2 = time.perf_counter()
            reply = {"api_version": API_VERSION, "request_id": request_id, "frame": "world", "objects": objects,
                     "timings_ms": {"decode": (t1 - t0) * 1000, "perception": (t2 - t1) * 1000}}
            if self.path == "/v1/plan":
                if not objects:  # VLM chọn khối theo số perception đánh: không có khối thì không có gì để chọn
                    raise RequestError(422, "perception found no block in the frame; nothing to plan with")
                colors = [o["color"] for o in objects]
                # mỗi khối một màu đã biết: màu là định danh, VLM gọi khối theo màu trên ảnh gốc (v5); có màu lặp
                # hoặc "unknown" thì phải phân biệt theo số vẽ trên ảnh (v6)
                by_color = "unknown" not in colors and len(set(colors)) == len(colors)
                image = parts["rgb"] if by_color else marked_png(rgb, objects, meta)
                reply["timings_ms"]["vlm_image"] = (time.perf_counter() - t2) * 1000
                reply["vlm_image_png"] = base64.b64encode(image).decode("ascii")
                zones, limits = meta["scene"]["zones"], {"timeout_s": self.server.vlm_timeout_s,
                                                         "max_tokens": self.server.max_tokens}
                try:
                    if by_color:  # màu theo thứ tự của cảnh, chỉ các màu perception thấy: câu trả lời luôn có khối
                        result = cp.request_plan(self.server.llama_url, image, meta["instruction"],
                                                 [c for c in meta["scene"]["colors"] if c in colors], zones, **limits)
                    else:
                        result = tp.request_plan(self.server.llama_url, image, meta["instruction"],
                                                 [(o["id"], o["color"]) for o in objects], zones, **limits)
                except tp.EdgeTimeout as e:
                    raise RequestError(504, f"llama-server: {e}") from None
                except tp.EdgeError as e:
                    raise RequestError(502, f"llama-server: {e}") from None
                reply["timings_ms"].update(vlm=result.wall_s * 1000, vlm_server=result.timings)
                reply["model"] = {"prompt_version": cp.PROMPT_VERSION if by_color else tp.PROMPT_VERSION,
                                  "usage": result.usage}
                if result.steps is None:
                    raise RequestError(422, f"the VLM gave no valid plan: {result.error}; output {result.content!r}")
                if by_color:
                    # schema v5 giữ nguyên bản đã đo (1..số màu bước); chỉ chạy câu một bước như v6
                    if len(result.steps) != 1:
                        raise RequestError(422, f"the VLM gave {len(result.steps)} steps; only one-step plans run")
                    number = {o["color"]: o["id"] for o in objects}
                    reply["plan"] = {"status": "ok",
                                     "steps": [{"object": number[c], "zone": z} for c, z in result.steps]}
                else:
                    reply["plan"] = {"status": result.status,
                                     "steps": [{"object": n, "zone": z} for n, z in result.steps]}
            reply["timings_ms"]["total"] = (time.perf_counter() - t0) * 1000
            self._reply(200, reply)
        except RequestError as e:
            self._reply(e.status, {"request_id": request_id, "error": str(e)})
        finally:
            self.server.busy.release()


def make_server(host: str, port: int, llama_url: str, *, vlm_timeout_s: float = 120.0,
                max_tokens: int = 128) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), EdgeHandler)
    server.llama_url, server.vlm_timeout_s, server.max_tokens = llama_url.rstrip("/"), vlm_timeout_s, max_tokens
    server.busy = threading.Lock()
    return server


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    server = make_server(os.environ.get("EDGE_HOST", "127.0.0.1"), int(os.environ.get("EDGE_PORT", "8090")),
                         os.environ.get("EDGE_LLAMA_URL", "http://127.0.0.1:8080"),
                         vlm_timeout_s=float(os.environ.get("EDGE_VLM_TIMEOUT_S", "120")),
                         max_tokens=int(os.environ.get("EDGE_MAX_TOKENS", "128")))
    log.info("edge service on http://%s:%d, llama-server %s", *server.server_address[:2], server.llama_url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
