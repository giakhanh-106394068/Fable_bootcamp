"""Robot contract shared by the simulation adapter and future vendor-SDK adapters.

Semantics: ``send_joint_reference`` is non-blocking and only sets the reference the controller
tracks; validation happens before it is called (safety/validator.py). Resetting a simulation is the
environment's job: a hardware ``connect`` or ``stop`` must never imply physical motion.
"""
from __future__ import annotations

import numpy as np

from fable_robot.config import RobotProfile
from fable_robot.types import Pose, RobotState


class Robot:
    name: str
    dof: int
    profile: RobotProfile

    def connect(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def read_state(self) -> RobotState:
        """Measured joints, velocities, gripper and TCP pose."""
        raise NotImplementedError

    def joint_limits(self) -> np.ndarray:
        """(dof, 2) lower/upper joint position limits, rad."""
        raise NotImplementedError

    def flange_pose(self) -> Pose:
        """Measured pose of the J6 flange (tool mounting face) in the robot base frame."""
        raise NotImplementedError

    def send_joint_reference(self, q: np.ndarray) -> None:
        """Absolute joint position reference, rad, shape (dof,)."""
        raise NotImplementedError

    def stop(self) -> None:
        """Hold the current measured configuration."""
        raise NotImplementedError

    def status(self) -> dict:
        """Capabilities, connection state and communication faults."""
        raise NotImplementedError
