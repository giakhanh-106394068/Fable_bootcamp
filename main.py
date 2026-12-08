"""Entry point. Edit SETTINGS below and run `python main.py` (or press Run in the IDE)."""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

# chạy được từ thư mục repo mà không cần cài gói (pip install -e . cũng được)
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

# None giữ giá trị trong config.yaml.
SETTINGS = {
    "mode": "webui",          # simulation | expert | webui
    "task": None,             # reaching | pick_place
    "planner": None,          # expert | cartesian_astar | bidirectional_rrt (pick_place cần A* hoặc RRT)
    "scene": None,            # rgb_sorting_table | rgb_sorting_wall | obstacles | tabletop
    "kinematics": None,       # analytic | numerical
    "camera": None,           # mặc định = profile camera của robot
    "seed": None,
    "headless": None,         # True: không viewer, render offscreen (EGL)
    "episodes": None,         # expert không viewer: số cảnh
    "print_config": False,    # in config đã resolve rồi thoát
    "set": [],                # ghi đè trường, ví dụ ["task.pregrasp_offset_m=0.12", "webui.port=8770"]
    "config": "config.yaml",
}


def build_overrides(s: dict) -> dict:
    from fable_robot.config import PROFILE_KINDS, deep_merge, parse_set_args

    keys = ("mode", "task", "planner", "scene", "kinematics", "camera", "seed", "episodes")
    o: dict = {k: s[k] for k in keys if s.get(k) is not None}
    if s.get("headless") is not None:
        o["runtime"] = {"headless": s["headless"]}
    fields = parse_set_args(s["set"])
    # SETTINGS có thể chọn cả tên profile lẫn ghi đè trường của nó.
    profile_fields = {k: fields.pop(k) for k in PROFILE_KINDS if isinstance(fields.get(k), dict)}
    if profile_fields:
        fields["overrides"] = deep_merge(fields.get("overrides", {}), profile_fields)
    return deep_merge(o, fields)


def main() -> int:
    s = SETTINGS
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from fable_robot.config import ConfigError, dump_config, load_config

    try:
        overrides = build_overrides(s)
        cfg = load_config(s["config"], overrides)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    if s["print_config"]:
        print(dump_config(cfg))
        return 0
    if cfg.runtime.headless or cfg.mode == "webui":  # web UI render offscreen, không mở viewer MuJoCo
        os.environ.setdefault("MUJOCO_GL", "egl")  # phải đặt trước khi MuJoCo tạo GL context

    from fable_robot.runtime.runner import run_mode

    try:
        run_mode(cfg, source=(s["config"], overrides))
    except (ConfigError, ImportError, NotImplementedError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
