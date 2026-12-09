"""Composes the selected robot, gripper, cameras, scene, task, kinematics, planner and controller
for one simulated run. Simulation reset lives here, not in the robot adapter."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from fable_robot.cameras.camera import CameraRig
from fable_robot.config import ConfigError, RunConfig
from fable_robot.controllers.joint_position import JointPositionController
from fable_robot.grippers.gripper import create_gripper
from fable_robot.kinematics.solver import Kinematics
from fable_robot.planning.collision import CollisionChecker
from fable_robot.planning.expert import ExpertPlanner
from fable_robot.robots.factory import create_robot
from fable_robot.simulation.scene import build_model
from fable_robot.simulation.simulator import MuJoCoSimulator
from fable_robot.tasks import create_task
from fable_robot.types import Observation


class Environment:
    def __init__(self, cfg: RunConfig, *, render: bool = True):
        self.cfg = cfg
        self.task = create_task(cfg)
        model, self.scene_mjcf = build_model(cfg, self.task.objects_xml())
        self.sim = MuJoCoSimulator(cfg.simulator, model)
        self.gripper = create_gripper(cfg.gripper, self.sim)
        self.robot = create_robot(cfg, self.sim, self.gripper)
        self.robot.connect()
        self.task.bind(self.sim, self.robot)
        self.cameras = CameraRig(cfg.camera, self.sim) if render else None
        self.kinematics = Kinematics(self.robot, cfg.kinematics)
        self.scene_collision = CollisionChecker(self.robot)
        self.collision = self.scene_collision
        self.planner = self.make_planner(cfg.planner)
        self.controller = JointPositionController(self.robot, self.gripper, self.sim, cfg.substeps())
        self.dt = 1.0 / cfg.controller.frequency_hz
        self.step_count = 0
        self.collision_events = 0
        self.rng = np.random.default_rng(cfg.seed)
        self._reset_robot()
        if cfg.scene.check_reachability:
            self.check_reachability()

    def make_planner(self, profile, safety=None, collision=None):
        """Planner for ``profile``; ``collision`` defaults to the environment's current contact rules."""
        rate = self.cfg.controller.frequency_hz
        collision = self.collision if collision is None else collision
        if profile.algorithm == "joint":
            return ExpertPlanner(self.robot, self.kinematics, collision, profile, rate)
        from fable_robot.planning.cartesian import CartesianExpertPlanner

        self._check_search_volume(profile)
        safety = self.cfg.safety if safety is None else safety
        surface = self.cfg.robot.workspace.surface_height_m
        min_height = surface + safety.min_tcp_height_m if safety.min_tcp_height_check else -np.inf
        tracking = safety.max_tracking_error_rad if safety.tracking_check else np.inf
        return CartesianExpertPlanner(self.robot, self.kinematics, collision, profile, rate,
                                      self.task.max_episode_steps, min_height, tracking, self.task.target_geom_id)

    def _check_search_volume(self, profile) -> None:
        """A Cartesian planner searches a fixed world box: the home TCP and the pre-grasp poses must lie inside it."""
        c = profile.cartesian
        points = [self.kinematics.forward(self.robot.home).pos]
        points += [options[0].pos for options in self.task.reachability_targets()]
        outside = [p for p in points if np.any(p < c.lower_m) or np.any(p > c.upper_m)]
        if outside:
            raise ConfigError(f"planner {profile.name}: {np.round(outside[0], 3).tolist()} (home TCP or a pre-grasp "
                              f"pose of robot {self.robot.name}) lies outside the Cartesian search volume "
                              f"{c.lower_m}..{c.upper_m} m; set planner.cartesian lower_m/upper_m or use the expert "
                              "planner")

    def _reset_robot(self) -> None:
        self.sim.reset()
        d = self.sim.data
        d.qpos[self.robot.qpos_adr] = self.robot.home
        d.qvel[self.robot.dof_adr] = 0.0
        self.robot.send_joint_reference(self.robot.home)
        self.gripper.set_state(0.0)
        self.sim.forward()

    def check_reachability(self) -> None:
        """Every spawn-region corner and drop-zone centre must have a collision-free top-down IK solution."""
        rng = np.random.default_rng(0)
        for options in self.task.reachability_targets():
            ok = any(not self.collision.check(r.q).in_collision
                     for pose in options for r in self.kinematics.inverse_all(pose, self.robot.home, rng))
            if not ok:
                raise ConfigError(f"scene {self.cfg.scene.name}: robot {self.robot.name} cannot reach "
                                  f"{np.round(options[0].pos, 3).tolist()} from above; "
                                  "shrink the workspace or move the place area")

    def reset(self, seed: int, *, instruction: str | None = None, color: str | None = None,
              drop_zone: str | None = None, layout: list[dict] | None = None, target: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)
        self._reset_robot()
        self.task.reset(self.rng, instruction=instruction, color=color, drop_zone=drop_zone, layout=layout,
                        target=target)
        self.episode_seed = seed
        self.collision = self.scene_collision
        if self.cfg.planner.cartesian is not None:
            self.planner.target_geom_id = self.task.target_geom_id
        if self.cameras is not None:
            self.cameras.reset(seed)
        self.controller.reset()
        self.step_count = 0
        self.collision_events = 0

    def observe(self, render: bool = True) -> Observation:
        state = self.robot.read_state()
        frames = self.cameras.capture() if (render and self.cameras) else None
        obj = self.task.object_pose()
        extras = {"joint_velocity": state.dq.astype(np.float32),
                  "tcp_pose": state.tcp.as_array().astype(np.float32)}
        if obj is not None:
            extras["object_pose"] = obj.as_array().astype(np.float32)
        return Observation(frames.images if frames else {}, state.vector, self.task.instruction(), state.timestamp,
                           extras, frames.depth if frames else {})

    def step(self, action: np.ndarray, *, on_substep: Callable[[], None] | None = None) -> bool:
        """Apply one validated action for one control period. False once the viewer is closed."""
        self.controller.apply(action, on_substep)
        self.task.after_step()
        self.step_count += 1
        if self.collision.forbidden_contacts(self.sim.data):
            self.collision_events += 1
        return self.sim.sync_viewer()

    def close(self) -> None:
        self.robot.close()
        self.sim.close()
