"""Rotation helpers. Quaternions are (w, x, y, z), the MuJoCo convention."""
from __future__ import annotations

import numpy as np

from fable_robot.types import mat_to_quat, quat_to_mat

__all__ = ["mat_to_quat", "quat_to_mat", "rot_z", "top_down_rotation", "rotation_error", "look_at_xyaxes",
           "compose", "rotvec_to_matrix", "invert", "xyzw_to_wxyz", "wxyz_to_xyzw", "OPTICAL_FLIP",
           "rpy_from_matrix", "matrix_from_rpy"]

# Camera MuJoCo nhìn theo -z, +y hướng lên; frame quang học (OpenCV, driver RealSense/Orbbec, hiệu chuẩn hand-eye)
# nhìn theo +z, y hướng xuống. R_optical = R_mujoco @ OPTICAL_FLIP; phép lật là nghịch đảo của chính nó.
OPTICAL_FLIP = np.diag([1.0, -1.0, -1.0])


def rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def top_down_rotation(yaw: float = 0.0) -> np.ndarray:
    """TCP frame with +z pointing to world -z (approach from above), rotated by ``yaw`` about world z."""
    flip = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])  # xoay 180° quanh x
    return rot_z(yaw) @ flip


def rotation_error(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Axis-angle vector (world frame) rotating ``current`` onto ``target``."""
    r = target @ current.T
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])  # 2 sin(góc) * trục
    n = np.linalg.norm(axis)
    # atan2 giữ độ chính xác ~1e-16 rad khi góc nhỏ; arccos(trace) chỉ được ~1e-8 rad, làm IK kẹt quanh 1e-9 m
    angle = np.arctan2(n / 2.0, (np.trace(r) - 1.0) / 2.0)
    if n < 1e-9 and angle > np.pi / 2:  # góc ~ pi: lấy trục từ phần đối xứng
        w, v = np.linalg.eigh((r + np.eye(3)) / 2.0)
        return v[:, np.argmax(w)] * angle
    if n == 0.0:
        return np.zeros(3)
    return axis / n * angle


def rpy_from_matrix(rot: np.ndarray) -> np.ndarray:
    """Roll, pitch, yaw (rad) with rot = Rz(yaw) @ Ry(pitch) @ Rx(roll): rotations about the fixed x, y, z axes."""
    rot = np.asarray(rot, dtype=float)
    return np.array([np.arctan2(rot[2, 1], rot[2, 2]), np.arcsin(-np.clip(rot[2, 0], -1.0, 1.0)),
                     np.arctan2(rot[1, 0], rot[0, 0])])


def matrix_from_rpy(rpy) -> np.ndarray:
    """Rotation matrix Rz(yaw) @ Ry(pitch) @ Rx(roll) of roll, pitch, yaw in rad (inverse of rpy_from_matrix)."""
    cr, cp, cy = np.cos(rpy)
    sr, sp, sy = np.sin(rpy)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def rotvec_to_matrix(v) -> np.ndarray:
    """Rotation matrix of the axis-angle vector ``v`` (rad), Rodrigues' formula."""
    v = np.asarray(v, dtype=float)
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3)
    k = v / angle
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(angle) * kx + (1.0 - np.cos(angle)) * kx @ kx


def compose(pos_a, quat_a, pos_b, quat_b) -> tuple[np.ndarray, np.ndarray]:
    """Pose of frame b given in frame a, expressed in a's parent: (pos, wxyz quat)."""
    ra = quat_to_mat(quat_a)
    return np.asarray(pos_a, float) + ra @ np.asarray(pos_b, float), mat_to_quat(ra @ quat_to_mat(quat_b))


def invert(pos, quat) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of the pose (pos, wxyz quat)."""
    r = quat_to_mat(quat).T
    return -r @ np.asarray(pos, float), mat_to_quat(r)


def xyzw_to_wxyz(q) -> np.ndarray:
    """[qx, qy, qz, qw] (ROS, SciPy, most calibration tools) -> the wxyz order used inside this code base."""
    x, y, z, w = (float(v) for v in q)
    return np.array([w, x, y, z])


def wxyz_to_xyzw(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([x, y, z, w])


def look_at_xyaxes(pos, lookat, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """MuJoCo camera ``xyaxes`` so a camera at ``pos`` looks at ``lookat``."""
    pos, lookat, up = (np.asarray(v, dtype=float) for v in (pos, lookat, up))
    f = lookat - pos
    f /= np.linalg.norm(f)
    x = np.cross(f, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(f, [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    return np.concatenate([x, np.cross(x, f)])
