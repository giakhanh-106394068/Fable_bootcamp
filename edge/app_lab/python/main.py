"""Arduino App Lab entry point for the Fable Robot edge HTTP service on Arduino UNO Q.

Starts ``edge.server`` on port 8090 (configurable via EDGE_HOST / EDGE_PORT) and forwards compact
rule-based status/control signals to the STM32U585 MCU via ``arduino.app_utils.Bridge`` when running
inside Arduino App Lab. Falls back cleanly to standalone Python execution on PC or UNO Q CLI.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
from pathlib import Path

# Allow running from edge/app_lab/python/main.py when edge/ sits two levels up (or in ~/edge_vlm/edge).
REPO_OR_EDGE_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_OR_EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_OR_EDGE_ROOT))

from edge.server import make_server  # noqa: E402

try:
    from arduino.app_utils import App, Bridge  # type: ignore
    HAS_APP_LAB = True
except ImportError:
    App = None
    Bridge = None
    HAS_APP_LAB = False

log = logging.getLogger("edge.app_lab")


def forward_to_mcu(decision: dict, _sample: dict) -> None:
    """Send compact rule-based visual-servoing / gripper signal to STM32 MCU via App Lab Bridge."""
    if not HAS_APP_LAB or Bridge is None:
        return
    sig = decision.get("mcu_signal") or {}
    Bridge.notify(
        "robot_status",
        str(sig.get("state", "idle")),
        str(sig.get("led_color", "none")),
        int(sig.get("gripper_pwm", 0)),
        int(sig.get("servo_dx_pct", 0)),
        int(sig.get("servo_dy_pct", 0)),
    )


def start_edge_server():
    host = os.environ.get("EDGE_HOST", "0.0.0.0" if HAS_APP_LAB else "127.0.0.1")
    port = int(os.environ.get("EDGE_PORT", "8090"))
    llama_url = os.environ.get("EDGE_LLAMA_URL", "http://127.0.0.1:8080")
    dataset_dir = os.environ.get("EDGE_DATASET_DIR", "~/edge_vlm/dataset")
    server = make_server(
        host,
        port,
        llama_url,
        vlm_timeout_s=float(os.environ.get("EDGE_VLM_TIMEOUT_S", "120")),
        max_tokens=int(os.environ.get("EDGE_MAX_TOKENS", "128")),
        dataset_dir=dataset_dir,
        on_decision=forward_to_mcu if HAS_APP_LAB else None,
    )
    thread = threading.Thread(target=server.serve_forever, name="edge-http", daemon=True)
    thread.start()
    log.info("App Lab edge HTTP server listening on http://%s:%d (dataset=%s)", host, port, dataset_dir)
    return server


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    server = start_edge_server()
    try:
        if HAS_APP_LAB and App is not None:
            App.run()
        else:
            threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
