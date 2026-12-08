"""Tracks validated absolute joint references for one control period; it never plans or chooses
targets. Physics advances ``substeps`` steps per action (e.g. 20 x 2 ms at 25 Hz)."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np


class JointPositionController:
    def __init__(self, robot, gripper, sim, substeps: int):
        self.robot, self.gripper, self.sim, self.substeps = robot, gripper, sim, substeps
        self.reference = robot.read_state().q

    def reset(self) -> None:
        self.reference = self.robot.read_state().q

    def apply(self, action: np.ndarray, on_substep: Callable[[], None] | None = None) -> None:
        a = np.asarray(action, dtype=np.float64)
        dof = self.robot.dof
        if a.shape != (dof + 1,):
            raise ValueError(f"action must have shape ({dof + 1},), got {a.shape}")
        self.robot.send_joint_reference(a[:dof])
        self.gripper.command(float(a[dof]))
        self.reference = a[:dof].copy()
        if on_substep is None:
            self.sim.step(self.substeps)
        else:
            for _ in range(self.substeps):
                self.sim.step()
                on_substep()

    def tracking_error(self) -> float:
        """max |reference - measured| over the arm joints, rad."""
        return float(np.abs(self.reference - self.robot.read_state().q).max())
