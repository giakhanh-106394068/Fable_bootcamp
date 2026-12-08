"""Aggregate per-episode results. Times are simulation time unless marked wall."""
from __future__ import annotations

import numpy as np


def _pct(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def summarize(results: list, latencies_s: list[float], planning_failures: int) -> dict:
    n = len(results) + planning_failures
    ok = [r for r in results if r.success]
    pos = [r.final["position_error_m"] * 1000 for r in results]
    ori = [np.rad2deg(r.final["orientation_error_rad"]) for r in results]
    lat = [x * 1000 for x in latencies_s]
    return {
        "episodes": n,
        "success_rate": len(ok) / n if n else 0.0,
        "collision_rate": sum(r.collision_steps > 0 for r in results) / n if n else 0.0,
        "timeouts": sum(r.termination == "timeout" for r in results),
        "safety_stops": sum(r.termination == "safety_stop" for r in results),
        "invalid_observations": sum(r.termination == "invalid_observation" for r in results),
        "planning_failures": planning_failures,
        "rejected_actions": sum(r.rejected_actions for r in results),
        "position_error_mm": {"mean": float(np.mean(pos)) if pos else None, "max": max(pos, default=None)},
        "orientation_error_deg": {"mean": float(np.mean(ori)) if ori else None, "max": max(ori, default=None)},
        "max_tracking_error_rad": max((r.max_tracking_error_rad for r in results), default=None),
        "min_clearance_mm": min((r.min_clearance_m * 1000 for r in results), default=None),
        "joint_travel_rad_mean": float(np.mean([r.joint_travel_rad for r in results])) if results else None,
        "tcp_path_m_mean": float(np.mean([r.tcp_path_m for r in results])) if results else None,
        "episode_sim_time_s_mean": float(np.mean([r.sim_time_s for r in results])) if results else None,
        "inference_latency_ms_wall": {"p50": _pct(lat, 50), "p95": _pct(lat, 95), "p99": _pct(lat, 99), "n": len(lat)},
    }
