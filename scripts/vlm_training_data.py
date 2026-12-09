"""Fine-tuning data for the edge VLM task planner (prompt v6; notebooks/train_vlm_planner.ipynb trains on it).

For each seeded scene: the eih RGB-D frame, perception and the numbered image exactly as the edge service builds them
(edge/server.py: ``perceive``, ``marked_png``), then English sentences with their answers (tasks/plan.py
``training_items``: template grammar and training phrasings, never the held-out paraphrases of the benchmark).
Answers name blocks by the number perception gave them; a scene whose perception misses, adds or mis-colours a block
is left out. Seeds stay away from the benchmark's (scripts/vlm_benchmark.py, 3000+).

    python scripts/vlm_training_data.py

Result: outputs/runs/<time>_vlm_training_data/ with images/, train.jsonl, val.jsonl (split by scene), manifest.json
and the same as a zip to upload to Google Drive.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))  # gói edge/ ở repo root
os.environ.setdefault("MUJOCO_GL", "egl")  # render offscreen; phải đặt trước khi MuJoCo tạo GL context

SETTINGS = {
    "scenes": {"rgb_sorting_pairs": 1600, "rgb_sorting_table": 400},  # cảnh lặp màu là việc chính; cảnh A giữ kỹ năng cũ
    "first_seed": 100000,
    "val_fraction": 0.05,      # tỉ lệ cảnh để kiểm tra trong lúc huấn luyện (theo cảnh, không theo câu)
    "output_dir": None,        # None: output_dir của config
    "config": "config.yaml",
}
DATA_VERSION = 1
MATCH_M = 0.015  # khối perception ứng với khối thật cùng màu gần nhất trong 15 mm (sai số đo ~2-3 mm)


def numbers_of_blocks(objects: list[dict], colors: list[str], positions: np.ndarray) -> list[int] | None:
    """Perception number of each block (by block index); None unless perception found every block once."""
    numbers: dict[int, int] = {}
    for o in objects:
        d = np.linalg.norm(positions - np.asarray(o["position_m"][:2]), axis=1)
        i = int(d.argmin())
        if d[i] > MATCH_M or colors[i] != o["color"] or i in numbers:
            return None
        numbers[i] = o["id"]
    return [numbers[i] for i in range(len(colors))] if len(numbers) == len(colors) else None


def answer_json(expected: dict, numbers: list[int]) -> str:
    """The answer the VLM should give, compact JSON as its grammar allows (edge/task_planner.py ``plan_schema``)."""
    steps = [{"object": numbers[expected["index"]], "zone": expected["zone"]}] if expected["status"] == "ok" else []
    return json.dumps({"status": expected["status"], "steps": steps}, separators=(",", ":"))


def render_scene(env, seed: int, out: Path, rng: np.random.Generator) -> list[dict] | None:
    """Rows of one scene (image written to ``out``/images); None when perception does not match the layout."""
    from edge import task_planner as tp
    from edge.server import marked_png, perceive
    from fable_robot.runtime.edge_client import frame_parts
    from fable_robot.tasks.plan import training_items

    env.reset(seed)
    task, scene = env.task, env.cfg.scene
    frames = env.cameras.capture(depth=True)
    meta = json.loads(frame_parts(env, None, f"seed{seed}")["meta"][0])
    rgb = frames.images["eih"]
    objects = perceive(rgb, frames.depth["eih"], meta)
    colors = list(task.object_colors)
    positions = np.array([[b["x_m"], b["y_m"]] for b in task.placements])
    numbers = numbers_of_blocks(objects, colors, positions)
    if numbers is None:
        return None
    image = f"images/{scene.name}_{seed}.png"
    (out / image).write_bytes(marked_png(rgb, objects, meta))
    zones = list(scene.place_zones)
    blocks = tp.blocks_text([(o["id"], o["color"]) for o in objects])
    return [{"image": image, "prompt": tp.prompt_text(zones), "user": f"{blocks}\nInstruction: {item['instruction']}",
             "answer": answer_json(item["expected"], numbers), "kind": item["kind"], "split": item["split"],
             "scene": scene.name, "seed": seed}
            for item in training_items(colors, positions, zones, task.facing, rng)]


def main(settings: dict) -> int:
    from edge import task_planner as tp
    from fable_robot.config import load_config, resolve_path
    from fable_robot.simulation.environment import Environment

    root = None
    t0, seed = time.perf_counter(), settings["first_seed"]
    rows: dict[str, list[dict]] = {"train": [], "val": []}
    skipped: list[int] = []
    for name, count in settings["scenes"].items():
        cfg = load_config(settings["config"], {"mode": "simulation", "task": "pick_place", "scene": name,
                                               "planner": "bidirectional_rrt", "runtime": {"headless": True}})
        if root is None:
            base = Path(settings["output_dir"]) if settings["output_dir"] else resolve_path(cfg.output_dir)
            root = base / f"{time.strftime('%Y%m%d-%H%M%S')}_vlm_training_data"
            (root / "images").mkdir(parents=True)
        env = Environment(cfg, render=True)
        try:
            val_every = round(1 / settings["val_fraction"]) if settings["val_fraction"] else 0
            for k in range(count):
                scene_rows = render_scene(env, seed, root, np.random.default_rng(seed))
                if scene_rows is None:
                    skipped.append(seed)
                else:
                    rows["val" if val_every and k % val_every == 0 else "train"].extend(scene_rows)
                seed += 1
                if (k + 1) % 200 == 0:
                    print(f"{name}: {k + 1}/{count} scenes, {time.perf_counter() - t0:.0f} s")
        finally:
            env.close()
    for split, part in rows.items():
        with open(root / f"{split}.jsonl", "w") as f:
            for row in part:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = {split: {"rows": len(part), "by_kind": {k: sum(r["kind"] == k for r in part)
                                                     for k in ("relation", "unique", "ambiguous", "infeasible")}}
              for split, part in rows.items()}
    manifest = {"version": DATA_VERSION, "prompt_version": tp.PROMPT_VERSION, "settings": settings,
                "seeds": [settings["first_seed"], seed - 1], "skipped_seeds": skipped, "counts": counts,
                "prompt_example": rows["train"][0] if rows["train"] else None}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    archive = shutil.make_archive(str(root), "zip", root)
    print(json.dumps(counts, indent=2))
    print(f"{len(skipped)} scenes left out (perception mismatch); {time.perf_counter() - t0:.0f} s")
    print(f"data in {root}\nzip to upload: {archive}")
    return 0


if __name__ == "__main__":
    sys.exit(main(SETTINGS))
