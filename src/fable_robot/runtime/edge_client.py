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

API_VERSION = "0"


class EdgeClientError(RuntimeError):
    """The edge service cannot be reached, timed out, refused the request or sent a malformed reply."""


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


def post(base_url: str, path: str, parts: dict[str, tuple[bytes, str]], timeout_s: float) -> dict:
    """POST ``parts`` to the edge service and return its JSON reply; every failure raises EdgeClientError."""
    content_type, body = encode_multipart(parts)
    url = base_url.rstrip("/") + path
    request = urllib.request.Request(url, data=body, headers={"Content-Type": content_type})
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as reply:
            data = reply.read()
    except urllib.error.HTTPError as e:
        raise EdgeClientError(f"{url}: HTTP {e.code}: {_error_text(e)}") from None
    except urllib.error.URLError as e:
        if isinstance(e.reason, TimeoutError):
            raise EdgeClientError(f"{url}: no answer within {timeout_s:g} s") from None
        raise EdgeClientError(f"cannot reach {url}: {e.reason}") from None
    except TimeoutError:
        raise EdgeClientError(f"{url}: no answer within {timeout_s:g} s") from None
    except (OSError, http.client.HTTPException) as e:  # kết nối bị đóng giữa chừng
        raise EdgeClientError(f"{url}: connection failed: {type(e).__name__}: {e}") from None
    try:
        return json.loads(data)
    except ValueError:
        raise EdgeClientError(f"{url}: the reply is not JSON") from None


def _finite(values, n: int) -> bool:
    return (isinstance(values, list) and len(values) == n and
            all(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) for v in values))


def read_reply(reply, need_plan: bool) -> dict:
    """The parts of a /v1/plan or /v1/perceive reply the PC uses, checked: plan steps (block colour, drop zone),
    detected blocks with a finite world position and yaw, timings and model; anything else raises EdgeClientError."""
    if not isinstance(reply, dict) or reply.get("api_version") != API_VERSION or reply.get("frame") != "world":
        raise EdgeClientError(f"the reply is not an api_version {API_VERSION!r} answer in the world frame")
    objects = []
    for o in reply.get("objects") if isinstance(reply.get("objects"), list) else [None]:
        if (not isinstance(o, dict) or not isinstance(o.get("color"), str) or not _finite(o.get("position_m"), 3)
                or not _finite([o.get("yaw_rad")], 1)):
            raise EdgeClientError(f"malformed object in the reply: {o!r}")
        objects.append({"color": o["color"], "position_m": [float(v) for v in o["position_m"]],
                        "yaw_rad": float(o["yaw_rad"])})
    out = {"objects": objects, "timings_ms": reply.get("timings_ms") or {}, "model": reply.get("model") or {}}
    if need_plan:
        steps = (reply.get("plan") or {}).get("steps") if isinstance(reply.get("plan"), dict) else None
        if not isinstance(steps, list) or not steps or not all(
                isinstance(s, dict) and isinstance(s.get("color"), str) and isinstance(s.get("zone"), str)
                for s in steps):
            raise EdgeClientError(f"malformed plan in the reply: {reply.get('plan')!r}")
        out["steps"] = [{"color": s["color"], "zone": s["zone"]} for s in steps]
    return out


def ingest_parts(
    rgb: np.ndarray,
    q_rad,
    *,
    dq_rad_s=None,
    gripper: float = 0.0,
    tcp_pose=None,
    action=None,
    depth: np.ndarray | None = None,
    camera: dict | None = None,
    colors: list[str] | None = None,
    zones: list[str] | None = None,
    block_size_m: list[float] | None = None,
    surface_z_m: float = 0.0,
    instruction: str | None = None,
    episode_id: str = "default",
    step: int = 0,
    timestamp_s: float = 0.0,
    record: bool = True,
    run_inference: bool = True,
    dataset_id: str = "default",
    request_id: str | None = None,
) -> dict[str, tuple[bytes, str]]:
    """Build multipart parts for ``POST /v1/ingest`` or ``POST /v1/predict`` from RGB[/D] and robot joint state."""
    scene: dict = {"colors": list(colors or ["red", "green", "blue"])}
    if zones is not None:
        scene["zones"] = list(zones)
    if block_size_m is not None:
        scene["block_size_m"] = [float(v) for v in block_size_m]
    if depth is not None:
        scene["surface_z_m"] = float(surface_z_m)
        if "zones" not in scene:
            scene["zones"] = list(scene["colors"])

    robot: dict = {
        "q_rad": [float(v) for v in q_rad],
        "gripper": float(gripper),
    }
    if dq_rad_s is not None:
        robot["dq_rad_s"] = [float(v) for v in dq_rad_s]
    if tcp_pose is not None:
        robot["tcp_pose"] = [float(v) for v in tcp_pose]

    meta: dict = {
        "api_version": API_VERSION,
        "request_id": request_id or uuid.uuid4().hex[:12],
        "episode_id": episode_id,
        "step": int(step),
        "timestamp_s": float(timestamp_s),
        "record": bool(record),
        "run_inference": bool(run_inference),
        "dataset_id": dataset_id,
        "robot": robot,
        "scene": scene,
    }
    if instruction is not None:
        meta["instruction"] = instruction
    if camera is not None:
        meta["camera"] = camera
    if action is not None:
        meta["target"] = {"action": [float(v) for v in action]}

    parts = {
        "rgb": (png_bytes(rgb), "image/png"),
        "meta": (json.dumps(meta).encode(), "application/json"),
    }
    if depth is not None:
        parts["depth"] = (png_bytes(depth), "image/png")
    return parts


def env_ingest_parts(
    env,
    *,
    action=None,
    episode_id: str = "default",
    step: int = 0,
    record: bool = True,
    run_inference: bool = True,
    dataset_id: str = "default",
    request_id: str | None = None,
    camera_key: str = "eih",
) -> dict[str, tuple[bytes, str]]:
    """Capture ``camera_key`` RGB-D + robot state from ``env`` into parts for ``/v1/ingest`` or ``/v1/predict``."""
    cfg = env.cfg
    if env.cameras is None or camera_key not in cfg.camera.cameras:
        raise ValueError(f"the edge service needs the {camera_key!r} camera")
    frames = env.cameras.capture(depth=camera_key in env.cameras.depth_keys)
    state = env.robot.read_state()
    cam_info = None
    depth_img = frames.depth.get(camera_key)
    if depth_img is not None:
        d = env.cameras.describe()[camera_key]["depth"]
        cam_info = {
            "key": camera_key,
            "width": cfg.camera.width,
            "height": cfg.camera.height,
            "fx": d["fx"],
            "fy": d["fy"],
            "cx": d["cx"],
            "cy": d["cy"],
            "depth_unit_m": d["unit_m"],
            "world_T_cam": env.cameras.optical_pose(camera_key, "depth").tolist(),
        }
    return ingest_parts(
        frames.images[camera_key],
        state.q,
        dq_rad_s=state.dq,
        gripper=state.gripper,
        tcp_pose=state.tcp.as_array(),
        action=action,
        depth=depth_img,
        camera=cam_info,
        colors=list(cfg.scene.colors),
        zones=list(cfg.scene.place_zones),
        block_size_m=list(cfg.scene.object_size_m),
        surface_z_m=cfg.robot.workspace.surface_height_m,
        instruction=env.task.instruction(),
        episode_id=episode_id,
        step=step,
        timestamp_s=state.timestamp,
        record=record,
        run_inference=run_inference,
        dataset_id=dataset_id,
        request_id=request_id,
    )


def read_ingest_reply(reply) -> dict:
    """Validate a ``/v1/ingest`` or ``/v1/predict`` JSON reply from the edge server."""
    if not isinstance(reply, dict) or reply.get("api_version") != API_VERSION:
        raise EdgeClientError(f"the reply is not an api_version {API_VERSION!r} answer")
    features = reply.get("features")
    if not isinstance(features, dict) or not isinstance(features.get("vector"), list):
        raise EdgeClientError(f"malformed features in the reply: {features!r}")
    decision = reply.get("decision")
    if decision is not None and (not isinstance(decision, dict) or not isinstance(decision.get("q_target_rad"), list)):
        raise EdgeClientError(f"malformed rule-based decision in the reply: {decision!r}")
    return reply


class EdgeDatasetRecorder:
    """Recorder compatible with ``run_episode(..., recorder=...)`` that streams samples to ``/v1/ingest``."""

    def __init__(
        self,
        base_url: str,
        *,
        camera_key: str = "eih",
        colors: list[str] | None = None,
        dataset_id: str = "default",
        episode_id: str = "ep_000",
        timeout_s: float = 10.0,
    ):
        self.base_url = base_url
        self.camera_key = camera_key
        self.colors = list(colors or ["red", "green", "blue"])
        self.dataset_id = dataset_id
        self.episode_id = episode_id
        self.timeout_s = timeout_s
        self.step = 0
        self.replies: list[dict] = []

    def add(self, obs, action) -> dict:
        rgb = obs.images[self.camera_key]
        q_rad = obs.state[:-1]
        gripper = float(obs.state[-1])
        dq = obs.extras.get("joint_velocity")
        tcp_pose = obs.extras.get("tcp_pose")
        parts = ingest_parts(
            rgb,
            q_rad,
            dq_rad_s=dq,
            gripper=gripper,
            tcp_pose=tcp_pose,
            action=action,
            colors=self.colors,
            instruction=obs.task,
            episode_id=self.episode_id,
            step=self.step,
            timestamp_s=obs.timestamp,
            record=True,
            run_inference=True,
            dataset_id=self.dataset_id,
        )
        reply = read_ingest_reply(post(self.base_url, "/v1/ingest", parts, self.timeout_s))
        self.replies.append(reply)
        self.step += 1
        return reply
