"""Local web UI server: the page, JSON commands and one WebSocket stream per browser tab. Routes are registered with
add_api_route (no decorators); all simulation work runs in the SimSession thread."""
from __future__ import annotations

import asyncio
import json
import logging
import socket
from pathlib import Path

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware

from fable_robot.config import ConfigError
from fable_robot.webui.session import BusyError, CommandError, SimSession

log = logging.getLogger("fable_robot.webui")
STATIC = Path(__file__).resolve().parent / "static"
COMMAND_TIMEOUT_S = 120.0  # lập kế hoạch Cartesian có ngân sách 10-30 s tính cả IK và mô phỏng thử
SEND_PERIOD_S = 0.02       # chu kỳ kiểm tra snapshot mới cho mỗi trình duyệt; chỉ gửi bản mới nhất


async def send_loop(ws: WebSocket, session: SimSession) -> None:
    """Push the newest telemetry (text) and frames (binary: name length, name, JPEG) to a browser."""
    sent, seen = 0, {}
    while True:
        (seq, text), frames = session.snapshot()
        if seq != sent and text:
            await ws.send_text(text)
            sent = seq
        for name, (frame_seq, data) in frames.items():
            if seen.get(name) != frame_seq:
                await ws.send_bytes(bytes([len(name)]) + name.encode() + data)
                seen[name] = frame_seq
        await asyncio.sleep(SEND_PERIOD_S)


def handle_client_message(session: SimSession, message) -> None:
    """Viewer mouse actions, the flange target preview and overlay switches; commands that change the simulation go
    through /api/command."""
    if not isinstance(message, dict):
        return
    kind = message.get("type")
    if kind == "view":
        dx, dy = message.get("dx", 0.0), message.get("dy", 0.0)
        if isinstance(dx, (int, float)) and isinstance(dy, (int, float)):
            session.add_view_event(str(message.get("action")), float(dx), float(dy))
    elif kind == "target":
        target = message.get("target")
        session.set_target(target if isinstance(target, dict) else None)
    elif kind == "overlay":
        session.set_overlay(bool(message.get("plan", True)), bool(message.get("s2", False)),
                            bool(message.get("task", True)), bool(message.get("search", True)))


async def revalidate_page(request: Request, call_next):
    """The page and its scripts are revalidated on every load, so an updated server never runs with stale scripts."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"  # vẫn dùng ETag: file không đổi chỉ tốn một lượt 304
    return response


def create_app(session: SimSession) -> FastAPI:
    app = FastAPI(title="Fable Robot", docs_url=None, redoc_url=None, openapi_url=None)

    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    async def describe() -> JSONResponse:
        return JSONResponse(session.describe())

    async def command(request: Request) -> JSONResponse:
        try:
            body = json.loads(await request.body())
        except ValueError:
            return JSONResponse({"ok": False, "error": "the body must be JSON"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"ok": False, "error": "the body must be a JSON object"}, status_code=400)
        future = session.submit(body.get("name"), body.get("args"))
        try:
            result = await asyncio.wait_for(asyncio.wrap_future(future), COMMAND_TIMEOUT_S)
        except BusyError as e:
            return JSONResponse({"ok": False, "error": str(e)}, status_code=409)
        except CommandError as e:
            return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
        except TimeoutError:
            return JSONResponse({"ok": False, "error": f"no answer within {COMMAND_TIMEOUT_S:.0f} s"}, status_code=504)
        return JSONResponse({"ok": True, "result": result})

    async def stop() -> JSONResponse:
        session.request_stop()
        return JSONResponse({"ok": True})

    async def stream(ws: WebSocket) -> None:
        await ws.accept()
        session.add_client(1)
        sender = asyncio.create_task(send_loop(ws, session))
        try:
            while True:
                text = await ws.receive_text()
                try:
                    message = json.loads(text)
                except ValueError:
                    log.warning("ignored a malformed viewer message: %.80s", text)
                    continue
                handle_client_message(session, message)
        except WebSocketDisconnect:  # tab đóng hoặc tải lại: kết thúc bình thường của luồng
            pass
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)  # thu lỗi gửi của socket đã đóng
            session.add_client(-1)

    app.add_api_route("/", index, methods=["GET"], include_in_schema=False)
    app.add_api_route("/api/session", describe, methods=["GET"])
    app.add_api_route("/api/command", command, methods=["POST"])
    app.add_api_route("/api/stop", stop, methods=["POST"])
    app.add_api_websocket_route("/ws", stream)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    app.add_middleware(BaseHTTPMiddleware, dispatch=revalidate_page)
    return app


def server_url(host: str, port: int) -> str:
    """Browser URL of the server (IPv6 hosts in brackets)."""
    return f"http://{f'[{host}]' if ':' in host else host}:{port}"


def listen_socket(host: str, port: int) -> socket.socket:
    """Bound TCP socket for the server; a port in use is a ConfigError that names the likely cause."""
    url = server_url(host, port)
    sock = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # như uvicorn: cho bind lại ngay sau khi tắt
    try:
        sock.bind((host, port))
    except OSError as e:
        sock.close()
        raise ConfigError(f"cannot listen on {url}: {e.strerror}; another web UI may already be running there "
                          "(open it, or stop it with Ctrl+C), or set webui.port to a free port") from e
    return sock


def serve(run) -> dict:
    """Run the simulation thread and the HTTP server until Ctrl+C."""
    import uvicorn

    cfg = run.cfg
    if run.source is None:
        raise ConfigError("mode webui rebuilds profiles from the config source; start it from main.py")
    # giữ cổng trước khi dựng mô phỏng: cổng bận thì dừng ngay, không tải MuJoCo và GL vô ích
    with listen_socket(cfg.webui.host, cfg.webui.port) as sock:
        url = server_url(cfg.webui.host, cfg.webui.port)
        session = SimSession(cfg, run.source, run.dir)
        session.start()
        try:
            server = uvicorn.Server(uvicorn.Config(create_app(session), host=cfg.webui.host, port=cfg.webui.port,
                                                   log_level="warning"))
            log.info("web UI at %s (Ctrl+C to stop)", url)
            server.run(sockets=[sock])
        except KeyboardInterrupt:  # Ctrl+C là cách dừng đã hướng dẫn; uvicorn đã tắt êm rồi mới ném lại tín hiệu
            log.info("web UI stopped")
        finally:
            session.close()
    return {"url": url}
