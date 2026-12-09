"""Benchmark of the edge VLM task planner through the edge service (ARCHITECTURE.md mục 8, 11).

Renders the wrist-camera (eih) RGB-D frame of seeded scenes, sends each English pick-and-place sentence to the
service's /v1/plan exactly as the web UI does (perception numbers the blocks, the VLM answers with a number and a
status) and scores the answers against the expected ones, next to the rules (tasks/referring.py) read on the same
perception. Stage B scene `rgb_sorting_pairs` (a colour repeats) by default; `rgb_sorting_table` is stage A.

    python scripts/vlm_benchmark.py

Service: the laptop one (started like the web UI does when nothing answers, with the model of configs/webui.yaml or
SETTINGS["model"]) or the board one through a forwarded port. Results: outputs/runs/<time>_vlm_benchmark/ with
dataset/ (RGB, depth, meta per scene + manifest.json), results.jsonl, summary.json.
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MUJOCO_GL", "egl")  # render offscreen; phải đặt trước khi MuJoCo tạo GL context

SETTINGS = {
    "service": "http://127.0.0.1:8090",  # service edge: laptop, hoặc board qua cổng forward (ví dụ :8091)
    "autostart": True,                   # laptop: chưa có service thì chạy llama-server + service như web UI
    "model": None,                       # laptop, khi tự khởi động: (model, mmproj) trong models/; None: theo webui
    "llama_props": "http://127.0.0.1:8080/props",  # để ghi file model và bản build; None với board
    "scene": "rgb_sorting_pairs",
    "scenes": 20,                        # số cảnh; mỗi cảnh 5 câu (cảnh không lặp màu: 3 câu)
    "first_seed": 3000,
    "dataset": None,                     # thư mục dataset đã render để chạy lại đúng ảnh cũ; None: render mới
    "render_only": False,
    "timeout_s": 600,                    # một request; lần đầu sau khi khởi động chậm hơn
    "output_dir": None,                  # None: output_dir của config
    "config": "config.yaml",
}
# Phiên bản dataset: 3 = ảnh RGB-D + meta camera, câu có đáp án (status, khối, ô) cho prompt v6. Dataset giai đoạn A
# (chỉ ảnh màu, đáp án theo màu) bị từ chối.
DATASET_VERSION = 3
MATCH_M = 0.015  # khối perception ứng với khối thật cùng màu gần nhất trong 15 mm (sai số đo được ~2-3 mm)


def scene_settings(scene: str) -> dict:
    # planner chỉ để config pick_place hợp lệ; benchmark không lập kế hoạch chuyển động
    return {"mode": "simulation", "task": "pick_place", "scene": scene, "planner": "bidirectional_rrt",
            "runtime": {"headless": True}}


def render_dataset(cfg, out: Path, seeds: list[int]) -> list[dict]:
    """eih RGB, depth and meta after reset, the true layout and the benchmark sentences with expected answers."""
    from fable_robot.runtime.edge_client import frame_parts
    from fable_robot.simulation.environment import Environment
    from fable_robot.tasks.plan import benchmark_items

    out.mkdir(parents=True, exist_ok=True)
    env = Environment(cfg, render=True)
    scenes = []
    try:
        task, zones = env.task, list(cfg.scene.place_zones)
        for seed in seeds:
            env.reset(seed)
            parts = frame_parts(env, None, f"seed{seed}")
            names = {k: f"seed{seed}_{k}" + (".json" if k == "meta" else ".png") for k in ("rgb", "depth", "meta")}
            for key, name in names.items():
                (out / name).write_bytes(parts[key][0])
            colors = list(task.object_colors)
            positions = np.array([[b["x_m"], b["y_m"]] for b in task.placements])
            items = benchmark_items(colors, positions, zones, task.facing, np.random.default_rng(seed))
            scenes.append({"seed": seed, **names, "colors": colors, "zones": zones, "facing": task.facing.tolist(),
                           "layout": task.placements, "items": items})
    finally:
        env.close()
    manifest = {"version": DATASET_VERSION, "scene": cfg.scene.name, "scenes": scenes}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return scenes


def block_indices(objects: list[dict], scene: dict) -> dict[int, int] | None:
    """Block index of every detected block (true block of the same colour within MATCH_M); None when perception
    missed, added or mis-coloured a block, so the answer cannot be scored against the layout."""
    truth = np.array([[b["x_m"], b["y_m"]] for b in scene["layout"]])
    out: dict[int, int] = {}
    for o in objects:
        d = np.linalg.norm(truth - np.asarray(o["position_m"][:2]), axis=1)
        i = int(d.argmin())
        if d[i] > MATCH_M or scene["colors"][i] != o["color"] or i in out.values():
            return None
        out[o["id"]] = i
    return out if len(out) == len(scene["colors"]) else None


def rules_answer(item: dict, objects: list[dict], scene: dict, index_of: dict[int, int] | None) -> dict:
    """The rules' answer on the perceived blocks; status None when the sentence is outside their grammar."""
    from fable_robot.tasks.plan import rule_reading

    r = rule_reading(item["instruction"], [o["color"] for o in objects],
                     np.array([o["position_m"][:2] for o in objects]).reshape(-1, 2), scene["zones"],
                     np.asarray(scene["facing"]))
    if r is None:
        return {"status": None, "index": None, "zone": None}
    index = index_of.get(objects[r.index]["id"]) if (r.status == "ok" and index_of) else None
    return {"status": r.status, "index": index, "zone": r.zone}


def summarize(rows: list[dict]) -> dict:
    """Accuracy of the VLM and of the rules, overall and per (kind, split); valid-answer and perception rates;
    latency of the VLM (service timing) and of the round trip, apart for a new image and a reused one."""
    rows = [r for r in rows if not r["warmup"]]
    if not rows:
        return {"n": 0}

    def score(part: list[dict]) -> dict:
        return {"n": len(part), "vlm": sum(r["vlm_correct"] for r in part),
                "rules": sum(r["rules_correct"] for r in part)}

    out = {"n": len(rows), **{f"{who}_accuracy": float(np.mean([r[f"{who}_correct"] for r in rows]))
                              for who in ("vlm", "rules")},
           "valid_answer_rate": float(np.mean([r["vlm"]["status"] is not None for r in rows])),
           "perception_ok_rate": float(np.mean([r["perception_ok"] for r in rows])),
           "groups": {}, "latency_s": {}}
    for key in sorted({(r["kind"], r["split"]) for r in rows}):
        out["groups"]["/".join(key)] = score([r for r in rows if (r["kind"], r["split"]) == key])
    # cùng ảnh với request trước thì llama-server có thể lấy phần ảnh từ KV cache (SmolVLM); robot luôn gửi ảnh mới
    for group, new in (("new_image", True), ("same_image", False)):
        part = [r for r in rows if r["new_image"] == new and r["vlm_ms"] is not None]
        if part:
            out["latency_s"][group] = {
                name: {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)), "max": float(v.max())}
                for name, v in (("vlm", np.array([r["vlm_ms"] for r in part]) / 1000),
                                ("round_trip", np.array([r["wall_s"] for r in part])))}
            out["latency_s"][group]["n"] = len(part)
    return out


def run_jobs(service: str, data_dir: Path, jobs: list[tuple[dict, dict]], timeout_s: float, log) -> list[dict]:
    """Send every sentence (the first one twice: warm-up, kept but not scored) and score the answers; rows are
    written to ``log`` as they come. A 422 (the VLM gave no valid plan) is a wrong answer; any other service
    failure raises EdgeClientError."""
    from fable_robot.runtime import edge_client
    from fable_robot.tasks.plan import answer_correct

    rows, previous = [], None
    for k, (scene, item) in enumerate([jobs[0], *jobs]):
        meta = json.loads((data_dir / scene["meta"]).read_text())
        meta.update(instruction=item["instruction"], request_id=f"bench-{k}")
        parts = {"rgb": ((data_dir / scene["rgb"]).read_bytes(), "image/png"),
                 "depth": ((data_dir / scene["depth"]).read_bytes(), "image/png"),
                 "meta": (json.dumps(meta).encode(), "application/json")}
        t0 = time.perf_counter()
        try:
            reply, error = edge_client.read_reply(edge_client.post(service, "/v1/plan", parts, timeout_s), True), ""
        except edge_client.EdgeClientError as e:
            if e.http_status != 422:
                raise
            reply, error = None, str(e)
        wall_s = time.perf_counter() - t0
        objects = reply["objects"] if reply else []
        index_of = block_indices(objects, scene) if reply else None
        vlm = {"status": None, "index": None, "zone": None, "object": None}
        if reply:
            step = reply["steps"][0] if reply["steps"] else None
            vlm = {"status": reply["status"], "object": step and step["object"], "zone": step and step["zone"],
                   "index": index_of.get(step["object"]) if (step and index_of) else None}
        rules = rules_answer(item, objects, scene, index_of) if reply else {"status": None, "index": None,
                                                                             "zone": None}
        expected = item["expected"]
        new_image = scene["rgb"] != previous
        previous = scene["rgb"]
        row = {"warmup": k == 0, "seed": scene["seed"], "new_image": new_image, "instruction": item["instruction"],
               "kind": item["kind"], "split": item["split"], "expected": expected, "vlm": vlm, "rules": rules,
               "vlm_correct": index_of is not None and answer_correct(expected, vlm["status"], vlm["index"],
                                                                      vlm["zone"]),
               "rules_correct": index_of is not None and answer_correct(expected, rules["status"], rules["index"],
                                                                        rules["zone"]),
               "perception_ok": index_of is not None, "error": error, "wall_s": wall_s,
               "vlm_ms": reply["timings_ms"].get("vlm") if reply else None,
               "objects": [{k2: o[k2] for k2 in ("id", "color", "position_m")} for o in objects],
               "model": reply["model"] if reply else None}
        rows.append(row)
        log.write(json.dumps(row, ensure_ascii=False) + "\n")
        log.flush()
        mark = "warm-up" if k == 0 else ("ok" if row["vlm_correct"] else "WRONG")
        print(f"[{k}/{len(jobs)}] {mark:7s} {wall_s:5.1f} s  {item['kind']}/{item['split']}  "
              f"{item['instruction']!r} -> {vlm['status']} {vlm['object']} {vlm['zone']} (rules {rules['status']})")
    return rows


def main(settings: dict) -> int:
    from fable_robot.config import load_config, resolve_path
    from fable_robot.runtime import edge_client, edge_local

    cfg = load_config(settings["config"], scene_settings(settings["scene"]))
    root = Path(settings["output_dir"]) if settings["output_dir"] else resolve_path(cfg.output_dir)
    run_dir = root / f"{time.strftime('%Y%m%d-%H%M%S')}_vlm_benchmark"
    if settings["dataset"]:
        data_dir = Path(settings["dataset"])
        manifest = json.loads((data_dir / "manifest.json").read_text())
        if not isinstance(manifest, dict) or manifest.get("version") != DATASET_VERSION:
            print(f"error: {data_dir} is not a version {DATASET_VERSION} dataset (RGB-D frames, answers for prompt v6); "
                  "render a new one", file=sys.stderr)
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

    service = settings["service"].rstrip("/")
    run_dir.mkdir(parents=True, exist_ok=True)
    local = None
    if settings["autostart"]:
        local = edge_local.local_edge(cfg.webui, run_dir)
        if settings["model"]:
            local = dataclasses.replace(local, model=settings["model"][0], mmproj=settings["model"][1])
        if f"http://127.0.0.1:{local.edge_port}" != service:
            print(f"error: autostart serves http://127.0.0.1:{local.edge_port}, not {service}", file=sys.stderr)
            return 1
    rows: list[dict] = []
    status, model = 0, {}
    try:
        if local is not None:
            startup = edge_local.ensure_running(local, lambda: print("starting llama-server + edge service..."))
            print(f"service ready ({startup:.1f} s to start)")
        health = json.loads(edge_client.get_text(service + "/health", 10.0))
        if settings["llama_props"]:
            # alias "edge-vlm" giống nhau cho mọi model: lấy file model và bản build từ /props để phân biệt kết quả
            props = json.loads(edge_client.get_text(settings["llama_props"], 10.0))
            model = {"model_path": props.get("model_path"), "build_info": props.get("build_info")}
        model["prompt_version"] = health.get("prompt_version")
        with open(run_dir / "results.jsonl", "w") as log:
            rows = run_jobs(service, data_dir, jobs, settings["timeout_s"], log)
    except edge_client.EdgeClientError as e:
        print(f"error: {e}; partial results kept in {run_dir / 'results.jsonl'}", file=sys.stderr)
        status = 1
    finally:
        if local is not None:
            edge_local.stop(local)
    summary = {"service": service, "model": model, "dataset": str(data_dir), "settings": settings, **summarize(rows)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({k: summary[k] for k in ("n", "vlm_accuracy", "rules_accuracy", "valid_answer_rate",
                                             "perception_ok_rate", "groups", "latency_s") if k in summary}, indent=2))
    print(f"results in {run_dir}")
    return status


if __name__ == "__main__":
    sys.exit(main(SETTINGS))
