"""Client of the edge VLM service (edge/server.py; ARCHITECTURE.md mục 5) on the PC.

The thread that owns the simulation builds a request from the eih RGB-D frame it renders (``frame_parts``); another
thread sends it (``post``), because one request takes seconds. The same code reaches the service on this laptop and
on the Arduino UNO Q: only the base URL differs. Standard library plus numpy and Pillow.
"""
from __future__ import annotations

import http.client
import io
import json
import urllib.error
import urllib.request
import uuid

import numpy as np

API_VERSION = "1"
STATUSES = ("ok", "ambiguous", "infeasible")


class EdgeClientError(RuntimeError):
    """The edge service cannot be reached, timed out, refused the request or sent a malformed reply; ``http_status``
    is the service's HTTP error code (422: the VLM gave no valid plan), None for the other failures."""

    def __init__(self, message: str, http_status: int | None = None):
        super().__init__(message)
        self.http_status = http_status


def png_bytes(image: np.ndarray) -> bytes:
    """Lossless PNG of an RGB uint8 image or a uint16 depth image."""
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(image).save(out, format="PNG")
    return out.getvalue()


def frame_parts(env, instruction: str | None, request_id: str) -> dict[str, tuple[bytes, str]]:
    """Request parts for the eih frame of the current scene: RGB, aligned depth and the meta (camera model, pose of the
    depth optical frame in the world frame at capture, scene vocabulary, instruction; None for /v1/perceive).
    Renders, so it runs on the thread that owns ``env``."""
    cfg = env.cfg
    if env.cameras is None or "eih" not in cfg.camera.cameras:
        raise ValueError("the edge service needs the eih camera")
    frames = env.cameras.capture(depth=True)
    d = env.cameras.describe()["eih"]["depth"]
    meta = {"api_version": API_VERSION, "request_id": request_id, "instruction": instruction,
            "captured_at_s": env.sim.time(),
            # depth căn theo ảnh màu: cùng K cho cả hai ảnh; pose của hệ quang học depth lúc chụp
            "camera": {"key": "eih", "width": cfg.camera.width, "height": cfg.camera.height, "fx": d["fx"],
                       "fy": d["fy"], "cx": d["cx"], "cy": d["cy"], "depth_unit_m": d["unit_m"],
                       "world_T_cam": env.cameras.optical_pose("eih", "depth").tolist()},
            "scene": {"colors": list(cfg.scene.colors), "zones": list(cfg.scene.place_zones),
                      "block_size_m": list(cfg.scene.object_size_m),
                      "surface_z_m": cfg.robot.workspace.surface_height_m}}
    return {"rgb": (png_bytes(frames.images["eih"]), "image/png"),
            "depth": (png_bytes(frames.depth["eih"]), "image/png"),
            "meta": (json.dumps(meta).encode(), "application/json")}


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


def _error_text(error: urllib.error.HTTPError) -> str:
    raw = error.read()
    try:
        data = json.loads(raw)
    except ValueError:
        return raw[:200].decode("utf-8", "replace")
    return str(data.get("error", data)) if isinstance(data, dict) else str(data)


def _fetch(request: urllib.request.Request, timeout_s: float) -> bytes:
    """Body of the reply; every failure raises EdgeClientError (with the HTTP status for HTTP errors)."""
    url = request.full_url
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as reply:
            return reply.read()
    except urllib.error.HTTPError as e:
        raise EdgeClientError(f"{url}: HTTP {e.code}: {_error_text(e)}", e.code) from None
    except urllib.error.URLError as e:
        if isinstance(e.reason, TimeoutError):
            raise EdgeClientError(f"{url}: no answer within {timeout_s:g} s") from None
        raise EdgeClientError(f"cannot reach {url}: {e.reason}") from None
    except TimeoutError:
        raise EdgeClientError(f"{url}: no answer within {timeout_s:g} s") from None
    except (OSError, http.client.HTTPException) as e:  # kết nối bị đóng giữa chừng
        raise EdgeClientError(f"{url}: connection failed: {type(e).__name__}: {e}") from None


def get_text(url: str, timeout_s: float) -> str:
    """Body of a GET (service /health, llama-server /props); every failure raises EdgeClientError."""
    return _fetch(urllib.request.Request(url), timeout_s).decode("utf-8", "replace")


def post(base_url: str, path: str, parts: dict[str, tuple[bytes, str]], timeout_s: float) -> dict:
    """POST ``parts`` to the edge service and return its JSON reply; every failure raises EdgeClientError."""
    content_type, body = encode_multipart(parts)
    url = base_url.rstrip("/") + path
    data = _fetch(urllib.request.Request(url, data=body, headers={"Content-Type": content_type}), timeout_s)
    try:
        return json.loads(data)
    except ValueError:
        raise EdgeClientError(f"{url}: the reply is not JSON") from None


def _finite(values, n: int) -> bool:
    return (isinstance(values, list) and len(values) == n and
            all(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) for v in values))


def read_reply(reply, need_plan: bool) -> dict:
    """The parts of a /v1/plan or /v1/perceive reply the PC uses, checked: detected blocks (number, colour, finite
    world position and yaw), the plan's status and steps (block number of a detected block, drop zone; one step when
    "ok", none otherwise), the image the VLM saw (base64 PNG), timings and model; anything else raises
    EdgeClientError."""
    if not isinstance(reply, dict) or reply.get("api_version") != API_VERSION or reply.get("frame") != "world":
        raise EdgeClientError(f"the reply is not an api_version {API_VERSION!r} answer in the world frame")
    objects = []
    for o in reply.get("objects") if isinstance(reply.get("objects"), list) else [None]:
        if (not isinstance(o, dict) or isinstance(o.get("id"), bool) or not isinstance(o.get("id"), int)
                or not isinstance(o.get("color"), str) or not _finite(o.get("position_m"), 3)
                or not _finite([o.get("yaw_rad")], 1)):
            raise EdgeClientError(f"malformed object in the reply: {o!r}")
        objects.append({"id": o["id"], "color": o["color"], "position_m": [float(v) for v in o["position_m"]],
                        "yaw_rad": float(o["yaw_rad"])})
    numbers = [o["id"] for o in objects]
    if len(set(numbers)) != len(numbers):
        raise EdgeClientError(f"the reply numbers two blocks alike: {numbers}")
    out = {"objects": objects, "timings_ms": reply.get("timings_ms") or {}, "model": reply.get("model") or {}}
    if need_plan:
        plan = reply.get("plan") if isinstance(reply.get("plan"), dict) else {}
        status, steps = plan.get("status"), plan.get("steps")
        if (status not in STATUSES or not isinstance(steps, list) or len(steps) != (1 if status == "ok" else 0)
                or not all(isinstance(s, dict) and not isinstance(s.get("object"), bool) and s.get("object") in numbers
                           and isinstance(s.get("zone"), str) for s in steps)):
            raise EdgeClientError(f"malformed plan in the reply: {reply.get('plan')!r}")
        color = {o["id"]: o["color"] for o in objects}
        out["status"] = status
        out["steps"] = [{"object": s["object"], "color": color[s["object"]], "zone": s["zone"]} for s in steps]
        image = reply.get("vlm_image_png")
        out["vlm_image_png"] = image if isinstance(image, str) else None
    return out
