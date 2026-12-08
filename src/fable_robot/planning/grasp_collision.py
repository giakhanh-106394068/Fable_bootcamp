"""Contact rules for a single physical grasp. The carried pose is projected only in scratch IK queries."""
from __future__ import annotations

import mujoco
import numpy as np

from fable_robot.planning.collision import CollisionChecker
from fable_robot.types import mat_to_quat


class GraspCollisionChecker(CollisionChecker):
    def __init__(self, robot, object_geom: int):
        super().__init__(robot)
        m = self.model
        self.target = object_geom
        self.body = m.geom_bodyid[object_geom]
        j = m.body_jntadr[self.body]
        if m.body_jntnum[self.body] != 1 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("the grasped block must be a free body")
        self.adr = int(m.jnt_qposadr[j])
        self.surface = m.geom("surface").id
        names = robot.gripper.profile.pad_geoms
        if len(names) != 2 or not all(names):
            raise ValueError(f"{robot.gripper.profile.name}: configure the collision pads for both jaws")
        self.jaws = [{m.geom(n).id for n in jaw} for jaw in names]
        self.pads = set.union(*self.jaws)
        if self.jaws[0] & self.jaws[1] or not self.pads <= set(self._robot_coll):
            raise ValueError("jaw pads must be distinct collidable tool geoms")
        self.environment_geoms = tuple(g for g in self.environment_geoms if g != self.target)
        # Má kẹp và link ngón chuyển động sát chúng bao quanh khối; ngón không được chạm ngoài má.
        # Lòng bàn, camera cổ tay và tay vẫn phải giữ khoảng cách.
        jaw_bodies = {m.geom_bodyid[g] for g in self.pads}
        finger_links = jaw_bodies | {m.body_parentid[b] for b in jaw_bodies if m.body_jntnum[m.body_parentid[b]]}
        self._arm_pairs = [(a, b) for a, b in self.distance_pairs
                           if b != self.target or m.geom_bodyid[a] not in finger_links]
        self.offset: np.ndarray | None = None
        self.support_allowed = True
        self.distance_pairs = self._arm_pairs

    def target_contacts(self, data: mujoco.MjData) -> set[int]:
        touching = set()
        for c in data.contact[:data.ncon]:
            if c.dist <= 0 and self.target in (c.geom1, c.geom2):
                touching.add(int(c.geom2 if c.geom1 == self.target else c.geom1))
        return touching

    def grasped(self, data: mujoco.MjData) -> bool:
        touching = self.target_contacts(data)
        return all(touching & jaw for jaw in self.jaws)

    def set_carry(self, *, supported: bool) -> None:
        d = self.robot.sim.data
        if not self.grasped(d):
            raise ValueError("the target is not in contact with both jaws")
        tcp = self.robot.tcp_pose()
        self.offset = tcp.rot.T @ (d.xpos[self.body] - tcp.pos)
        self.relative_rot = tcp.rot.T @ d.xmat[self.body].reshape(3, 3)
        self.support_allowed = supported
        self.distance_pairs = self._arm_pairs + [(self.target, g) for g in (*self.environment_geoms, *self._base_geoms)
                                                 if not (supported and g == self.surface)
                                                 and (self.model.geom_contype[g] or self.model.geom_conaffinity[g])]

    def release(self) -> None:
        self.offset = None
        self.support_allowed = True
        self.distance_pairs = self._arm_pairs

    def forbidden_pair(self, g1: int, g2: int) -> bool:
        if self.target in (g1, g2):
            other = g2 if g1 == self.target else g1
            return other not in self.pads and not (other == self.surface and self.support_allowed)
        return super().forbidden_pair(g1, g2)

    def carry_along(self, data: mujoco.MjData) -> None:
        """Put the carried object in ``data`` (forward kinematics done) at its measured grasp pose on the TCP there."""
        sid = self.robot.tcp_site_id
        rot = data.site_xmat[sid].reshape(3, 3)
        data.qpos[self.adr:self.adr + 3] = data.site_xpos[sid] + rot @ self.offset
        data.qpos[self.adr + 3:self.adr + 7] = mat_to_quat(rot @ self.relative_rot)
        mujoco.mj_forward(self.model, data)

    def _set(self, q: np.ndarray, live_data: mujoco.MjData) -> None:
        super()._set(q, live_data)
        if self.offset is not None:
            self.carry_along(self.data)
