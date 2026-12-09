"""Append-only numeric dataset storage (JSONL, CSV, NPZ export) for the Arduino UNO Q edge service.

Pure stdlib + numpy only so the exact same code runs on Debian aarch64 on the board and in pytest on PC.
"""
from __future__ import annotations

import csv
import io
import json
import re
import threading
from pathlib import Path

import numpy as np

DATASET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def valid_dataset_id(dataset_id: str) -> str:
    if not isinstance(dataset_id, str) or not DATASET_ID_RE.match(dataset_id):
        raise ValueError("dataset_id must match ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    return dataset_id


class DatasetStore:
    """Thread-safe store writing converted numeric robot samples to JSONL and CSV files."""

    def __init__(self, root_dir: str | Path):
        self.root_dir = Path(root_dir).expanduser()
        self._lock = threading.Lock()

    def _dir(self, dataset_id: str) -> Path:
        return self.root_dir / valid_dataset_id(dataset_id)

    def append(self, sample: dict, decision: dict | None = None, *, dataset_id: str = "default") -> dict:
        """Append one featurized sample (and optional rule decision) to JSONL and CSV."""
        folder = self._dir(dataset_id)
        feature_names: list[str] = list(sample["feature_names"])
        feature_vector: list[float] = [float(v) for v in sample["feature_vector"]]
        target = sample.get("target") or {}
        action = target.get("action")

        target_names: list[str] = []
        target_values: list[float] = []
        if isinstance(action, list):
            for i in range(len(action) - 1):
                target_names.append(f"target_q_{i}")
                target_values.append(float(action[i]))
            target_names.append("target_gripper")
            target_values.append(float(action[-1]))

        header = ["episode_id", "step", "timestamp_s", *feature_names, *target_names]
        row = [sample["episode_id"], sample["step"], sample["timestamp_s"], *feature_vector, *target_values]

        record = {
            "request_id": sample.get("request_id"),
            "episode_id": sample["episode_id"],
            "step": sample["step"],
            "timestamp_s": sample["timestamp_s"],
            "colors": sample["colors"],
            "feature_names": feature_names,
            "feature_vector": feature_vector,
            "target": target or None,
            "decision_status": decision.get("status") if isinstance(decision, dict) else None,
        }

        with self._lock:
            folder.mkdir(parents=True, exist_ok=True)
            csv_path = folder / "features.csv"
            jsonl_path = folder / "samples.jsonl"

            write_header = not csv_path.exists() or csv_path.stat().st_size == 0
            if not write_header:
                with csv_path.open("r", newline="", encoding="utf-8") as f:
                    existing_header = next(csv.reader(f), [])
                if existing_header != header:
                    raise ValueError(
                        f"dataset {dataset_id!r} CSV schema mismatch: existing {len(existing_header)} cols, "
                        f"new {len(header)} cols; use a different dataset_id"
                    )

            with jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

            with csv_path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if write_header:
                    writer.writerow(header)
                writer.writerow(row)

            total = self._count_lines(jsonl_path)
            return {
                "dataset_id": dataset_id,
                "total_samples": total,
                "feature_dim": len(feature_vector),
                "has_action_target": bool(target_values),
                "csv_path": str(csv_path),
                "jsonl_path": str(jsonl_path),
            }

    @staticmethod
    def _count_lines(path: Path) -> int:
        if not path.is_file():
            return 0
        with path.open("rb") as f:
            return sum(1 for _ in f)

    def stats(self, dataset_id: str = "default") -> dict:
        folder = self._dir(dataset_id)
        jsonl_path = folder / "samples.jsonl"
        csv_path = folder / "features.csv"
        with self._lock:
            if not jsonl_path.is_file():
                return {
                    "dataset_id": dataset_id,
                    "exists": False,
                    "total_samples": 0,
                    "episodes": [],
                    "feature_dim": 0,
                    "feature_names": [],
                }
            episodes: list[str] = []
            seen_ep: set[str] = set()
            feature_names: list[str] = []
            count = 0
            with jsonl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    count += 1
                    ep = str(row.get("episode_id", "default"))
                    if ep not in seen_ep:
                        seen_ep.add(ep)
                        episodes.append(ep)
                    if not feature_names:
                        feature_names = list(row.get("feature_names") or [])
            return {
                "dataset_id": dataset_id,
                "exists": True,
                "total_samples": count,
                "episodes": episodes,
                "feature_dim": len(feature_names),
                "feature_names": feature_names,
                "jsonl_bytes": jsonl_path.stat().st_size,
                "csv_bytes": csv_path.stat().st_size if csv_path.is_file() else 0,
            }

    def export_bytes(self, dataset_id: str = "default", fmt: str = "csv") -> tuple[bytes, str, str]:
        """Return (payload_bytes, content_type, filename) for csv, jsonl, or npz."""
        folder = self._dir(dataset_id)
        fmt = fmt.lower()
        if fmt not in ("csv", "jsonl", "npz"):
            raise ValueError("format must be 'csv', 'jsonl', or 'npz'")

        with self._lock:
            if fmt == "csv":
                path = folder / "features.csv"
                if not path.is_file():
                    raise FileNotFoundError(f"dataset {dataset_id!r} has no features.csv")
                return path.read_bytes(), "text/csv; charset=utf-8", f"{dataset_id}_features.csv"

            jsonl_path = folder / "samples.jsonl"
            if not jsonl_path.is_file():
                raise FileNotFoundError(f"dataset {dataset_id!r} has no samples.jsonl")
            if fmt == "jsonl":
                return jsonl_path.read_bytes(), "application/x-ndjson; charset=utf-8", f"{dataset_id}_samples.jsonl"

            rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if not rows:
                raise FileNotFoundError(f"dataset {dataset_id!r} is empty")
            feature_names = np.asarray(rows[0]["feature_names"], dtype=str)
            x = np.asarray([r["feature_vector"] for r in rows], dtype=np.float32)
            timestamps = np.asarray([float(r.get("timestamp_s", 0.0)) for r in rows], dtype=np.float32)
            episodes = np.asarray([str(r.get("episode_id", "default")) for r in rows], dtype=str)
            steps = np.asarray([int(r.get("step", 0)) for r in rows], dtype=np.int32)

            arrays: dict[str, np.ndarray] = {
                "X": x,
                "feature_names": feature_names,
                "timestamps_s": timestamps,
                "episode_ids": episodes,
                "steps": steps,
            }
            actions = [
                r["target"]["action"]
                for r in rows
                if isinstance(r.get("target"), dict) and "action" in r["target"]
            ]
            if len(actions) == len(rows):
                arrays["y"] = np.asarray(actions, dtype=np.float32)

            buf = io.BytesIO()
            np.savez_compressed(buf, **arrays)
            return buf.getvalue(), "application/octet-stream", f"{dataset_id}_dataset.npz"
