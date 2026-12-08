"""MuJoCo simulator: owns the single authoritative MjModel/MjData of a run and physics stepping.
Robot, gripper and camera adapters share this state; planners use their own scratch MjData."""
from __future__ import annotations

import threading
import time

import mujoco
import numpy as np

from fable_robot.config import SimulatorProfile


class MuJoCoSimulator:
    def __init__(self, profile: SimulatorProfile, model: mujoco.MjModel):
        self.profile = profile
        self.model = model
        self.data = mujoco.MjData(model)
        self.timestep = float(model.opt.timestep)
        self._renderer: mujoco.Renderer | None = None
        self._viewer = None
        self._viewer_threads: set[threading.Thread] = set()
        self._wall0: float | None = None
        self._sim0 = 0.0

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self._wall0 = None

    def step(self, n: int = 1) -> None:
        mujoco.mj_step(self.model, self.data, nstep=n)

    def forward(self) -> None:
        mujoco.mj_forward(self.model, self.data)

    def time(self) -> float:
        return float(self.data.time)

    def id_of(self, obj: mujoco.mjtObj, name: str) -> int:
        i = mujoco.mj_name2id(self.model, obj, name)
        if i < 0:
            raise KeyError(f"{obj.name.removeprefix('mjOBJ_').lower()} {name!r} not found in model")
        return i

    def joint_addresses(self, names: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(joint ids, qpos addresses, dof addresses) of single-dof joints."""
        ids = np.array([self.id_of(mujoco.mjtObj.mjOBJ_JOINT, n) for n in names])
        return ids, self.model.jnt_qposadr[ids].copy(), self.model.jnt_dofadr[ids].copy()

    def subtree_bodies(self, root: str) -> set[int]:
        base = self.id_of(mujoco.mjtObj.mjOBJ_BODY, root)
        bodies = {base}
        for b in range(base + 1, self.model.nbody):  # body lưu theo thứ tự topo
            if self.model.body_parentid[b] in bodies:
                bodies.add(b)
        return bodies

    def render(self, camera: str, height: int, width: int) -> np.ndarray:
        r = self._renderer
        if r is None or (r.height, r.width) != (height, width):
            if r is not None:
                r.close()
            r = self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        r.update_scene(self.data, camera=camera)
        return r.render().copy()

    def render_depth(self, camera: str, height: int, width: int) -> np.ndarray:
        """(H, W) float32 depth along the optical axis, m (MuJoCo linearizes the z-buffer)."""
        self.render(camera, height, width)  # đảm bảo renderer đúng kích thước
        r = self._renderer
        r.enable_depth_rendering()
        try:
            r.update_scene(self.data, camera=camera)
            return r.render().astype(np.float32)
        finally:
            r.disable_depth_rendering()

    def render_geom_ids(self, camera: str, height: int, width: int) -> np.ndarray:
        """(H, W) int32 ID of the geom seen at each pixel, -1 where no geom is (segmentation render)."""
        self.render(camera, height, width)
        r = self._renderer
        r.enable_segmentation_rendering()
        try:
            r.update_scene(self.data, camera=camera)
            seg = r.render()
        finally:
            r.disable_segmentation_rendering()
        return np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1).astype(np.int32)

    def open_viewer(self) -> None:
        import mujoco.viewer

        if self._viewer is None:
            before = set(threading.enumerate())
            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self._viewer_threads = {t for t in threading.enumerate() if t not in before and t.daemon}

    def sync_viewer(self) -> bool:
        """Refresh the viewer (throttled to wall clock if realtime). False once it was closed."""
        if self._viewer is None:
            return True
        if not self._viewer.is_running():
            return False
        self._viewer.sync()
        if self.profile.realtime:
            now = time.perf_counter()
            if self._wall0 is None:
                self._wall0, self._sim0 = now, self.data.time
            ahead = (self.data.time - self._sim0) - (now - self._wall0)
            if ahead > 0:
                time.sleep(min(ahead, 0.1))
        return True

    def close(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
            # Handle.close() chỉ yêu cầu thoát: hoàn tất đóng cửa sổ native trước khi hook thoát interpreter của GLFW chạy,
            # như trong chẩn đoán mô phỏng tương tác.
            for thread in self._viewer_threads:
                thread.join(timeout=5)
            self._viewer_threads.clear()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
