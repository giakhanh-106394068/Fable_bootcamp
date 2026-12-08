"""Configured RGB(-D) capture. Every frame set carries the simulation timestamp it was rendered at.

Depth emulates an RGB-D sensor such as the RealSense D435i: rendered depth along the optical axis
+ zero-mean Gaussian noise with std = noise_rel_std * depth, returns outside [min, max] range set to 0
(invalid), quantized to uint16 counts of ``unit_m``. Noise is seeded per episode for reproducibility.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from fable_robot.config import CameraRigProfile, DepthProfile, depth_fovy_deg
from fable_robot.simulation.scene import depth_name


@dataclass
class Frames:
    images: dict[str, np.ndarray]    # key policy -> (H, W, 3) uint8
    timestamp: float                 # s
    depth: dict[str, np.ndarray] = field(default_factory=dict)  # key -> (H, W) số đếm uint16


def intrinsics(fovy_deg: float, width: int, height: int) -> dict:
    """Pinhole intrinsics of a MuJoCo camera (square pixels, principal point at the centre)."""
    f = 0.5 * height / np.tan(np.deg2rad(fovy_deg) / 2)
    hfov = 2 * np.degrees(np.arctan(0.5 * width / f))
    return {"fx": f, "fy": f, "cx": width / 2, "cy": height / 2, "width": width, "height": height,
            "fovy_deg": fovy_deg, "fovx_deg": hfov}


def depth_to_counts(depth_m: np.ndarray, p: DepthProfile, rng: np.random.Generator | None) -> np.ndarray:
    """Metric depth -> noisy, range-gated uint16 counts (0 = invalid)."""
    z = depth_m.astype(np.float64)
    if rng is not None and p.noise_rel_std > 0:
        z = z + rng.normal(0.0, 1.0, z.shape) * p.noise_rel_std * z
    valid = (z >= p.min_range_m) & (z <= p.max_range_m)
    return np.where(valid, np.round(z / p.unit_m), 0).astype(np.uint16)


class CameraRig:
    def __init__(self, profile: CameraRigProfile, sim):
        self.profile, self.sim = profile, sim
        for key, c in profile.cameras.items():
            sim.id_of(mujoco.mjtObj.mjOBJ_CAMERA, key)
            if c.depth is not None:
                sim.id_of(mujoco.mjtObj.mjOBJ_CAMERA, depth_name(key))
        self.keys = list(profile.cameras)
        self.depth_keys = [k for k, c in profile.cameras.items() if c.depth is not None]
        self.rng = np.random.default_rng(0)

    def reset(self, seed: int) -> None:
        self.rng = np.random.default_rng([seed, 0xD3])  # độc lập với luồng ngẫu nhiên của cảnh

    def depth_m(self, key: str) -> np.ndarray:
        """Noise-free depth of camera ``key`` in metres (for checks and evaluation)."""
        p = self.profile
        return self.sim.render_depth(depth_name(key), p.height, p.width)

    def optical_pose(self, key: str, stream: str = "depth") -> np.ndarray:
        """world_T_cam (4x4) of the depth (or "rgb") stream of camera ``key`` in the OpenCV optical frame (x right,
        y down, z forward), at its declared mount: the simulation's perfectly calibrated extrinsics."""
        if stream not in ("depth", "rgb"):
            raise ValueError(f"camera stream {stream!r} is not depth or rgb")
        cid = self.sim.id_of(mujoco.mjtObj.mjOBJ_CAMERA, depth_name(key) if stream == "depth" else key)
        pose = np.eye(4)
        # camera MuJoCo nhìn theo -z, ảnh hướng lên = +y: lật y và z để ra hệ quang học OpenCV
        pose[:3, :3] = self.sim.data.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        pose[:3, 3] = self.sim.data.cam_xpos[cid]
        return pose

    def capture(self, depth: bool = True) -> Frames:
        p = self.profile
        images = {k: self.sim.render(k, p.height, p.width) for k in self.keys}
        frames = Frames(images, self.sim.time())
        if depth:
            frames.depth = {k: depth_to_counts(self.depth_m(k), p.cameras[k].depth, self.rng) for k in self.depth_keys}
        return frames

    def describe(self) -> dict:
        p = self.profile
        out = {}
        for k, c in p.cameras.items():
            out[k] = {"mount": c.mount, "model": c.model, **intrinsics(c.fovy_deg, p.width, p.height)}
            if c.depth is not None:
                d = c.depth
                out[k]["depth"] = {"key": depth_name(k), "min_range_m": d.min_range_m, "max_range_m": d.max_range_m,
                                   "noise_rel_std": d.noise_rel_std, "unit_m": d.unit_m,
                                   "aligned_to_colour": d.aligned_to_colour,
                                   **intrinsics(depth_fovy_deg(c), p.width, p.height)}
        return out
