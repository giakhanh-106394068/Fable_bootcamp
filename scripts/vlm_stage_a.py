"""Stage A benchmark of the edge VLM task planner (ARCHITECTURE.md, mục 11).

Renders the wrist-camera (eih) image of seeded `rgb_sorting_table` scenes, asks llama-server for a task plan per
sentence (three different English pick-and-place sentences per scene; the edge VLM takes English only) and scores
the plans against the rule-based baseline. Edit SETTINGS and run from the repo root:

    python scripts/vlm_stage_a.py

llama-server is reached through `adb forward tcp:8080 tcp:8080` or `ssh -N -L 8080:127.0.0.1:8080 arduino@<ip>`
(board), or runs on this PC for accuracy checks (its latency then says nothing about the board).
Results: outputs/runs/<time>_vlm_stage_a/ with dataset/ (eih PNGs + manifest.json), results.jsonl, summary.json.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))  # gói edge/ ở repo root
os.environ.setdefault("MUJOCO_GL", "egl")  # render offscreen; phải đặt trước khi MuJoCo tạo GL context

SETTINGS = {
    "server": "http://127.0.0.1:8080",  # llama-server: board qua adb forward / SSH tunnel, hoặc chạy trên PC
    "scenes": 10,                        # số cảnh; mỗi cảnh 3 câu lệnh
    "first_seed": 1000,
    "dataset": None,                     # thư mục dataset đã render để chạy lại đúng ảnh cũ; None: render mới
    "render_only": False,                # True: chỉ render ảnh + manifest (ví dụ để chép lên board)
    "timeout_s": 600,                    # một request; lần đầu sau khi khởi động server chậm hơn
    "max_tokens": 128,                   # JSON 3 bước ngắn hơn nhiều; "length" nghĩa là output bị cắt
    "output_dir": None,                  # None: output_dir của config
    "config": "config.yaml",
}
# Giai đoạn A: 3 khối khác màu trên bàn; planner chỉ để config pick_place hợp lệ, không dùng để lập kế hoạch ở đây.
# Phiên bản dataset: 2 = chỉ câu gắp-thả một bước tiếng Anh. Dataset cũ (có câu tiếng Việt, "xếp hết") bị từ chối
# thay vì bị chấm theo luật mới.
DATASET_VERSION = 2
STAGE_A = {"mode": "simulation", "task": "pick_place", "scene": "rgb_sorting_table", "planner": "bidirectional_rrt",
           "runtime": {"headless": True}}


def render_dataset(cfg, out: Path, seeds: list[int]) -> list[dict]:
    """eih image after reset, scene colours/zones, true layout and the stage A sentences with their baseline plans."""
    from PIL import Image

    from fable_robot.simulation.environment import Environment
    from fable_robot.tasks.plan import baseline_plan, stage_a_instructions

    out.mkdir(parents=True, exist_ok=True)
    env = Environment(cfg, render=True)
    scenes = []
    try:
        task = env.task
        # thứ tự màu của profile (không phải thứ tự slot ngẫu nhiên): prompt giống nhau giữa các cảnh
        colors, zones = list(cfg.scene.colors), list(cfg.scene.place_zones)
        profile = cfg.task.params["instruction"]
        for seed in seeds:
            env.reset(seed)
            if sorted(task.object_colors) != sorted(colors):
                raise RuntimeError(f"seed {seed}: stage A needs every colour on the table, got {task.object_colors}")
            name = f"seed{seed}_eih.png"
            Image.fromarray(env.cameras.capture(depth=False).images["eih"]).save(out / name)
            items = [{"instruction": text, "expected": [list(s) for s in baseline_plan(text, colors, zones, profile)]}
                     for text in stage_a_instructions(colors, zones, np.random.default_rng(seed))]
            scenes.append({"seed": seed, "image": name, "colors": colors, "zones": zones,
                           "layout": task.placements, "items": items})
    finally:
        env.close()
    manifest = {"version": DATASET_VERSION, "scenes": scenes}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return scenes


def summarize(rows: list[dict]) -> dict:
    """Accuracy and valid-plan rate of the scored (non warm-up) requests; latency and llama-server timings apart for
    requests with a new image and for those that reuse the previous request's image."""
    rows = [r for r in rows if not r["warmup"]]
    if not rows:
        return {"n": 0}
    out = {"n": len(rows), "correct": sum(int(r["correct"]) for r in rows),
           "accuracy": float(np.mean([r["correct"] for r in rows])),
           "valid_plan_rate": float(np.mean([r["predicted"] is not None for r in rows])), "latency_s": {}}
    # cùng ảnh với request trước thì llama-server có thể lấy cả phần ảnh từ KV cache (SmolVLM: ~0,6 s so với ~4 s
    # trên PC); robot luôn gửi ảnh mới, nên latency thực tế là nhóm new_image
    keys = ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms")
    for group, new in (("new_image", True), ("same_image", False)):
        part = [r for r in rows if r["new_image"] == new]
        if not part:
            continue
        wall = np.array([r["wall_s"] for r in part])
        out["latency_s"][group] = {"n": len(part), "p50": float(np.percentile(wall, 50)),
                                   "p95": float(np.percentile(wall, 95)), "max": float(wall.max()),
                                   "mean": float(wall.mean())}
        # timings của llama-server: chỉ báo khi mọi request trong nhóm đều có, không điền giá trị thiếu
        if all(all(k in r["timings"] for k in keys) for r in part):
            out.setdefault("server_timings_mean", {})[group] = {k: float(np.mean([r["timings"][k] for r in part]))
                                                                for k in keys}
    return out


def main(settings: dict) -> int:
    from fable_robot.config import load_config, resolve_path
    from fable_robot.tasks.plan import plan_correct
    from edge import task_planner as tp

    cfg = load_config(settings["config"], STAGE_A)
    root = Path(settings["output_dir"]) if settings["output_dir"] else resolve_path(cfg.output_dir)
    run_dir = root / f"{time.strftime('%Y%m%d-%H%M%S')}_vlm_stage_a"
    if settings["dataset"]:
        data_dir = Path(settings["dataset"])
        manifest = json.loads((data_dir / "manifest.json").read_text())
        if not isinstance(manifest, dict) or manifest.get("version") != DATASET_VERSION:
            print(f"error: {data_dir} is not a version {DATASET_VERSION} stage A dataset (English pick-and-place "
                  "sentences only); render a new one", file=sys.stderr)
            return 1
        scenes = manifest["scenes"]
    else:
        data_dir = run_dir / "dataset"
        first = settings["first_seed"]
        scenes = render_dataset(cfg, data_dir, list(range(first, first + settings["scenes"])))
    jobs = [(scene, item) for scene in scenes for item in scene["items"]]
    print(f"dataset: {len(scenes)} scenes, {len(jobs)} instructions in {data_dir}")
    if settings["render_only"] or not jobs:
        return 0

    server = settings["server"].rstrip("/")
    try:
        tp.health(server)
        # alias "edge-vlm" giống nhau cho mọi model: lấy file model và bản build từ /props để phân biệt kết quả
        props = tp.get_json(server + "/props", 10.0)
        model = {"model_path": props.get("model_path"), "build_info": props.get("build_info")}
    except tp.EdgeError as e:
        print(f"error: llama-server is not ready: {e}", file=sys.stderr)
        return 1
    run_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    status = 0
    previous_image = None
    with open(run_dir / "results.jsonl", "w") as log:
        # lần gọi đầu (warm-up) nạp model/encoder vào cache; ghi lại nhưng không tính vào thống kê
        for k, (scene, item) in enumerate([jobs[0], *jobs]):
            image = (data_dir / scene["image"]).read_bytes()
            try:
                r = tp.request_plan(server, image, item["instruction"], scene["colors"], scene["zones"],
                                    timeout_s=settings["timeout_s"], max_tokens=settings["max_tokens"])
            except tp.EdgeError as e:
                print(f"error: {e}; stopping, partial results kept", file=sys.stderr)
                status = 1
                break
            correct = plan_correct(r.steps, tuple(tuple(s) for s in item["expected"]))
            new_image = scene["image"] != previous_image
            previous_image = scene["image"]
            row = {"warmup": k == 0, "seed": scene["seed"], "new_image": new_image, "instruction": item["instruction"],
                   "expected": item["expected"],
                   "predicted": [list(s) for s in r.steps] if r.steps is not None else None, "correct": correct,
                   "error": r.error, "content": r.content, "finish_reason": r.finish_reason, "wall_s": r.wall_s,
                   "usage": r.usage, "timings": r.timings}
            rows.append(row)
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            mark = "warm-up" if k == 0 else ("ok" if correct else "WRONG")
            print(f"[{k}/{len(jobs)}] {mark:7s} {r.wall_s:6.1f} s  {item['instruction']!r} -> {r.content.strip()}")
    summary = {"server": server, "model": model, "dataset": str(data_dir), "settings": settings,
               "prompt_version": tp.PROMPT_VERSION,
               "board_note": "attach ~/edge_vlm/llama_cpp_commit.txt and models/SHA256SUMS of the server",
               **summarize(rows)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({k: summary[k] for k in ("n", "correct", "accuracy", "valid_plan_rate", "latency_s")
                      if k in summary}, indent=2))
    print(f"results in {run_dir}")
    return status


if __name__ == "__main__":
    sys.exit(main(SETTINGS))
