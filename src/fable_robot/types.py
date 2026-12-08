"""Typed data shared by all layers.

Units: m, rad, s. Poses are expressed in a named frame (V1: "world" = robot base frame, base at
the origin); quaternions are (w, x, y, z). Images are uint8 RGB (H, W, 3). Gripper command and
state are normalized to [0, 1] (0 = open, 1 = closed).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


def mat_to_quat(rot: np.ndarray) -> np.ndarray:
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(rot, dtype=np.float64).reshape(9))
    return q


def quat_to_mat(quat) -> np.ndarray:
    import mujoco

    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(quat, dtype=np.float64))
    return m.reshape(3, 3)


@dataclass
class Pose:
    pos: np.ndarray                  # (3,) m
    quat: np.ndarray                 # (4,) w, x, y, z
    frame: str = "world"
    rot: np.ndarray = field(init=False, repr=False, compare=False)  # (3, 3), tính từ quat lúc tạo

    def __post_init__(self) -> None:
        self.rot = quat_to_mat(self.quat)

    def from_matrix(pos, rot, frame: str = "world") -> "Pose":  # gọi qua lớp: Pose.from_matrix(pos, rot)
        return Pose(np.asarray(pos, dtype=np.float64).copy(), mat_to_quat(rot), frame)

    def as_array(self) -> np.ndarray:
        """(7,) position + wxyz quaternion."""
        return np.concatenate([self.pos, self.quat])


@dataclass
class RobotState:
    q: np.ndarray                    # (dof,) vị trí khớp đo được, rad
    dq: np.ndarray                   # (dof,) vận tốc khớp đo được, rad/s
    gripper: float                   # vị trí gripper chuẩn hoá đo được
    tcp: Pose
    timestamp: float                 # s (thời gian mô phỏng trong V1)
    vector: np.ndarray = field(init=False, repr=False, compare=False)  # state cho policy [q1..qn, gripper], float32

    def __post_init__(self) -> None:
        self.vector = np.concatenate([self.q, [self.gripper]]).astype(np.float32)


@dataclass
class Observation:
    images: dict[str, np.ndarray]    # key camera của policy -> (H, W, 3) uint8
    state: np.ndarray                # (action_dim,) float32, đo trước khi áp action
    task: str                        # câu lệnh ngôn ngữ
    timestamp: float                 # s, dùng chung cho ảnh và state
    extras: dict[str, Any] = field(default_factory=dict)  # đặc quyền; chỉ để đánh giá, không bao giờ là đầu vào VLA
    depth: dict[str, np.ndarray] = field(default_factory=dict)  # key camera -> (H, W) uint16 (đơn vị theo profile)


@dataclass
class Trajectory:
    """Absolute joint references at a fixed rate; row i is applied at ``t0 + (i + 1) * dt``."""
    joints: np.ndarray               # (T, dof) rad
    gripper: np.ndarray              # (T,) chuẩn hoá
    dt: float                        # s
    actions: np.ndarray = field(init=False, repr=False, compare=False)  # (T, dof + 1) float32 [q1..qn, gripper]

    def __post_init__(self) -> None:
        self.actions = np.hstack([self.joints, self.gripper[:, None]]).astype(np.float32)

    def __len__(self) -> int:
        return len(self.joints)
