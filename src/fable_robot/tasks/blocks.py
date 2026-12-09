"""Shared scene binding and pre-grasp geometry for language-conditioned block tasks."""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from fable_robot.config import ConfigError, SceneProfile, WorkspaceProfile
from fable_robot.kinematics.transforms import rot_z, rotation_error, top_down_rotation
from fable_robot.planning.obstacle_map import Solid
from fable_robot.simulation.randomizer import COLORS, sample_placements, table_layout
from fable_robot.tasks.base import Task
from fable_robot.tasks.language import BlockCommand, _slots, example_instructions, ground_command
from fable_robot.tasks.referring import examples, read, relations_for, sentence
from fable_robot.types import Pose, quat_to_mat


@dataclass
class BlockTaskParams:
    instruction: str
    pregrasp_offset_m: float
    success_hold_steps: int
    max_episode_steps: int


@dataclass
class PerceivedTarget:
    """Target of the pick-and-place expert at a block pose measured by perception, in place of the simulator's pose:
    the members the expert reads from the task. The drop zone stays the scene's static map."""
    pose: Pose                         # khối đo được, hệ world: tâm (m) và yaw trục x của khối quanh z
    pregrasp_poses: list[Pose]         # tư thế tiền-gắp trên pose đo được, xếp theo lượng xoay cổ tay
    goal_m: np.ndarray                 # tâm khối khi nằm trong ô thả, lấy từ cấu hình cảnh
    closing_axis: np.ndarray | None

    def object_pose(self) -> Pose:
        return self.pose

    def goal_position_m(self) -> np.ndarray:
        return self.goal_m.copy()

    def release_closing_axis(self) -> np.ndarray | None:
        return self.closing_axis


class BlockTask(Task):
    def __init__(self, params: BlockTaskParams, scene: SceneProfile, workspace: WorkspaceProfile):
        self.p = params
        self.scene = scene
        unknown = [c for c in scene.colors if c not in COLORS]
        if unknown:
            raise ValueError(f"scene {scene.name}: unknown colours {unknown}; available {list(COLORS)}")
        self.size = np.asarray(scene.object_size_m, dtype=float)  # hộp [x, y, z]
        self.n_objects = 1 + scene.num_distractors               # khối màu chọn theo seed
        self.repeated = scene.repeated_colors                    # khối lặp màu của khối khác (giai đoạn B)
        self.half_size = self.size / 2
        self.surface_z = workspace.surface_height_m
        layout = table_layout(scene, workspace)
        self.lo, self.hi, self.zones = layout.spawn_lo, layout.spawn_hi, layout.zones
        # hướng robot nhìn ra bàn (từ đế tới tâm vùng sinh, hệ base): gốc của trái/phải, gần/xa trong câu lệnh
        centre = (np.asarray(self.lo, float)[:2] + np.asarray(self.hi, float)[:2]) / 2
        self.facing = centre / np.linalg.norm(centre)
        self.divider, self.obstacles = layout.divider, layout.obstacles  # profile vật cản trong hệ base robot
        if not scene.colors or len(set(scene.colors)) != len(scene.colors):
            raise ValueError(f"scene {scene.name}: block colours must uniquely identify objects")
        self.max_episode_steps, self.success_hold_steps = self.p.max_episode_steps, self.p.success_hold_steps
        if self.success_hold_steps < 1 or self.max_episode_steps < 1:
            raise ValueError(f"{self.name}: success_hold_steps and max_episode_steps must be positive")
        self.command: BlockCommand | None = None
        self.pregrasp_poses: list[Pose] = []

    def objects_xml(self) -> str:
        bodies = []
        hx, hy, hz = self.half_size
        for i in range(self.n_objects):
            bodies.append(
                f'    <body name="object_{i}" pos="0 0 {self.surface_z + hz + i}">\n'
                f'      <freejoint name="object_{i}_joint"/>\n'
                f'      <geom name="object_{i}_geom" type="box" size="{hx} {hy} {hz}" '
                f'mass="{self.scene.object_mass_kg}" friction="1 0.01 0.001"/>\n'
                f'    </body>')
        return "\n".join(bodies)

    def bind(self, sim, robot) -> None:
        self.sim, self.robot = sim, robot
        J = mujoco.mjtObj.mjOBJ_JOINT
        joints = [sim.id_of(J, f"object_{i}_joint") for i in range(self.n_objects)]
        self._qadr = [int(sim.model.jnt_qposadr[j]) for j in joints]
        self._vadr = [int(sim.model.jnt_dofadr[j]) for j in joints]
        self._geoms = [sim.id_of(mujoco.mjtObj.mjOBJ_GEOM, f"object_{i}_geom") for i in range(self.n_objects)]
        # Vật cản cố định trong thế giới: loại thể tích của chúng khỏi vị trí khối ngẫu nhiên với mọi yaw.
        sim.forward()
        self._obstacles = [Solid.from_geom(sim.model, sim.data, sim.model.geom(f"obstacle_{ob.name}").id)
                           for ob in self.obstacles]

    def spawn_free(self, xy: np.ndarray) -> bool:
        """A block centred at ``xy`` stays clear of the fixed obstacles (divider, walls) at any yaw."""
        center = np.r_[xy, self.surface_z + self.size[2] / 2]
        radius = np.linalg.norm(self.size) / 2
        return all(s.distance(center) > radius for s in self._obstacles)

    def check_layout(self, layout: list[dict]) -> tuple[list[str], list[tuple[np.ndarray, float]]]:
        """Colours and (xy, yaw) placements of an explicit layout, one {color, x_m, y_m, yaw_rad} per block on the
        table in the robot base frame; blocks must be colours of the scene (distinct, or with exactly the scene's
        repeated_colors repeats, each colour at most twice), apart, on the table and clear of obstacles."""
        if not isinstance(layout, (list, tuple)) or len(layout) != self.n_objects:
            raise ConfigError(f"{self.name}: a layout needs {self.n_objects} blocks")
        colors, placements = [], []
        for i, block in enumerate(layout):
            try:
                color, yaw = str(block["color"]), float(block["yaw_rad"])
                xy = np.array([block["x_m"], block["y_m"]], float)
            except (KeyError, TypeError, ValueError):
                raise ConfigError(f"{self.name}: layout block {i} needs color, x_m, y_m and yaw_rad") from None
            if color not in self.scene.colors:
                raise ConfigError(f"{self.name}: layout colour {color!r} is not one of {self.scene.colors}")
            if not np.all(np.isfinite([*xy, yaw])):
                raise ConfigError(f"{self.name}: layout block {i} has a non-finite pose")
            if self._obstacles and not self.spawn_free(xy):
                raise ConfigError(f"{self.name}: the {color} block intersects an obstacle")
            table = self.scene.table
            # tâm khối cách mép bàn ít nhất nửa đường chéo: khối không bao giờ thò ra ngoài, với mọi yaw
            half = np.linalg.norm(self.size[:2]) / 2
            if table is not None and np.any(np.abs(xy - table.center_m) > np.asarray(table.size_m) / 2 - half):
                raise ConfigError(f"{self.name}: the {color} block is not on the table")
            colors.append(color)
            placements.append((xy, yaw))
        if len(set(colors)) != self.n_objects - self.repeated or max(colors.count(c) for c in colors) > 2:
            raise ConfigError(f"{self.name}: layout colours must be {self.n_objects - self.repeated} different colours"
                              f" with {self.repeated} of them repeated once")
        for i, (a, _) in enumerate(placements):
            for j in range(i):
                if np.linalg.norm(a - placements[j][0]) < np.linalg.norm(self.size[:2]):  # chồng nhau ở một yaw nào đó
                    raise ConfigError(f"{self.name}: the {colors[i]} and {colors[j]} blocks overlap")
        return colors, placements

    def reset(self, rng: np.random.Generator, *, instruction: str | None = None,
              color: str | None = None, drop_zone: str | None = None, layout: list[dict] | None = None,
              target: int | None = None) -> None:
        self.command, self.target_geom_id, self.pregrasp_poses = None, None, []
        colors, placements = self._choose_colors(rng, layout)
        # đặt khối trước khi đọc câu lệnh: khi màu lặp lại, khối đích được chọn theo vị trí (không dùng rng)
        self._place(rng, colors, placements)
        self.object_colors = colors
        command = self._ground(colors, instruction, color, drop_zone, target)
        self.color = command.target_color
        self.command = command
        self.target_geom_id = self._geoms[command.target_index]
        self.pregrasp_poses = self._pregrasp_poses(command.target_index)

    def _ground(self, colors: list[str], instruction: str | None, color: str | None, drop_zone: str | None,
                target: int | None) -> BlockCommand:
        """The episode command; ``target`` selects a block by slot index. With repeated colours a colour no longer
        identifies a block, so the block is named by its position (``_ground_repeated``)."""
        if target is not None and (isinstance(target, bool) or not isinstance(target, int)
                                   or not 0 <= target < len(colors)):
            raise ConfigError(f"{self.name}: target must be a block index in 0..{len(colors) - 1}")
        if len(set(colors)) != len(colors):
            return self._ground_repeated(colors, instruction, color, drop_zone, target)
        if target is not None:
            if color is not None and color != colors[target]:
                raise ConfigError(f"{self.name}: block {target} is {colors[target]}, not {color}")
            color = colors[target]
        return ground_command(self.name, self.p.instruction, colors, self.scene.place_zones,
                              instruction=instruction, color=color, drop_zone=drop_zone)

    def _ground_repeated(self, colors: list[str], instruction: str | None, color: str | None,
                         drop_zone: str | None, target: int | None) -> BlockCommand:
        """Command in a scene where a colour repeats: a sentence is read with ``referring.read`` on the true layout;
        otherwise the block (``target``, the only block of ``color`` or the first one a relation singles out) gets a
        sentence generated from the relations that single it out. The profile template is not used here."""
        zones, placing = list(self.scene.place_zones), self.name == "pick_place"
        positions = np.array([[b["x_m"], b["y_m"]] for b in self.placements])
        if drop_zone is not None and not placing:
            raise ConfigError("reaching has no drop zone")
        text = self.p.instruction if instruction is None else instruction.strip()
        if instruction is not None or not _slots(text, self.name):
            r = read(self.name, text, colors, positions, zones, self.facing)
            if r is None:
                example = examples(self.name, colors, positions, zones, self.facing)[0]
                raise ConfigError(f"{self.name}: unrecognized instruction {text!r}. Example: {example}")
            if r.status != "ok":
                raise ConfigError(f"{self.name}: {r.status} instruction {text!r} for blocks {', '.join(colors)}")
            if ((target is not None and target != r.index) or (color is not None and color != colors[r.index])
                    or (drop_zone is not None and drop_zone != r.zone)):
                raise ConfigError(f"{self.name}: instruction conflicts with the selected block or drop zone")
            return BlockCommand(self.name, text, r.index, colors[r.index], r.zone)
        if target is None and color is not None:
            same = [i for i, c in enumerate(colors) if c == color]
            if len(same) != 1:
                raise ConfigError(f"{self.name}: {len(same)} {color} blocks in this episode; select one by index")
            target = same[0]
        if target is None:
            target = next(i for i in range(len(colors)) if relations_for(colors, positions, i, self.facing))
        elif color is not None and color != colors[target]:
            raise ConfigError(f"{self.name}: block {target} is {colors[target]}, not {color}")
        found = relations_for(colors, positions, target, self.facing)
        if not found:
            raise ConfigError(f"{self.name}: no relation singles out block {target} ({colors[target]})")
        zone = (colors[target] if drop_zone is None else drop_zone) if placing else None
        if placing and zone not in zones:
            raise ConfigError(f"{self.name}: no {zone!r} drop zone in this scene; available zones: {', '.join(zones)}")
        relation, landmark = found[0]
        return BlockCommand(self.name, sentence(self.name, "template", relation, colors[target], landmark, zone),
                            target, colors[target], zone)

    def _choose_colors(self, rng: np.random.Generator,
                       layout: list[dict] | None) -> tuple[list[str], list[tuple[np.ndarray, float]] | None]:
        """Colours in slot order and, for an explicit layout, the placements (None: drawn by ``_place``)."""
        # bố trí theo seed giữ đúng thứ tự gọi rng (màu, rồi vị trí) như ARM-vla: cùng seed cho cùng cảnh
        if layout is None:
            distinct = rng.choice(self.scene.colors, size=self.n_objects - self.repeated, replace=False)
            # màu lặp chọn trong các màu đã có trên bàn; cảnh không lặp màu không gọi thêm rng (seed cũ giữ nguyên)
            repeats = rng.choice(distinct, size=self.repeated, replace=False) if self.repeated else []
            return [str(c) for c in [*distinct, *repeats]], None
        return self.check_layout(layout)

    def instruction_examples(self) -> list[str]:
        """Sentences the task reads for the blocks as they are now."""
        zones = list(self.scene.place_zones)
        if len(set(self.object_colors)) == len(self.object_colors):
            return example_instructions(self.name, self.object_colors, zones)
        positions = np.array([self.object_pose(i).pos[:2] for i in range(self.n_objects)])
        return examples(self.name, self.object_colors, positions, zones if self.name == "pick_place" else [],
                        self.facing)

    def _place(self, rng: np.random.Generator, colors: list[str],
               placements: list[tuple[np.ndarray, float]] | None) -> None:
        """Write the objects' poses (drawn from ``rng`` when ``placements`` is None) and colours to the simulation."""
        m, sc = self.sim.model, self.scene
        self.custom_layout = placements is not None
        if placements is None:
            spacing = max(sc.min_object_spacing_m, 2.5 * float(self.size[:2].max()))
            placements = sample_placements(rng, self.lo, self.hi, self.n_objects, spacing, sc.random_yaw,
                                           allowed=self.spawn_free if self._obstacles else None)
        self.placements = [{"color": c, "x_m": float(p[0][0]), "y_m": float(p[0][1]), "yaw_rad": float(p[1])}
                           for c, p in zip(colors, placements, strict=True)]
        for i, (xy, yaw) in enumerate(placements):
            m.geom_rgba[self._geoms[i]] = COLORS[colors[i]]
            self._write_pose(i, xy, yaw, self.surface_z + self.half_size[2])
        self.sim.forward()

    def _write_pose(self, i: int, xy: np.ndarray, yaw: float, z: float) -> None:
        d, a = self.sim.data, self._qadr[i]
        d.qpos[a:a + 3] = [xy[0], xy[1], z]
        d.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        d.qvel[self._vadr[i]:self._vadr[i] + 6] = 0.0

    def object_pose(self, i: int | None = None) -> Pose:
        if i is None:
            if self.command is None:
                raise RuntimeError(f"{self.name}: reset before reading the target object")
            i = self.command.target_index
        q, a = self.sim.data.qpos, self._qadr[i]
        return Pose(q[a:a + 3].copy(), q[a + 3:a + 7].copy())

    def _goal_rotations(self, yaw: float) -> list[np.ndarray]:
        """Equivalent top-down grasp yaws: fingers (TCP x) close across the narrower horizontal side; a square
        footprint gives four, a rectangular one two."""
        sx, sy = self.size[:2]
        if np.isclose(sx, sy):
            return [top_down_rotation(yaw + k * np.pi / 2) for k in range(4)]
        base = yaw if sx < sy else yaw + np.pi / 2
        return [top_down_rotation(base + k * np.pi) for k in range(2)]

    def _pregrasp_poses(self, index: int) -> list[Pose]:
        return self.pregrasp_poses_at(self.object_pose(index))

    def pregrasp_poses_at(self, obj: Pose) -> list[Pose]:
        """Equivalent top-down pre-grasp poses above a block at ``obj``, ordered by wrist rotation from the TCP."""
        r = quat_to_mat(obj.quat)
        current = self.robot.tcp_pose().rot
        rotations = sorted(self._goal_rotations(np.arctan2(r[1, 0], r[0, 0])),
                           key=lambda g: np.linalg.norm(rotation_error(current, g)))
        xyz = obj.pos + [0., 0., self.p.pregrasp_offset_m]
        return [Pose.from_matrix(xyz, rot) for rot in rotations]

    def perceived_target(self, position_m, yaw_rad: float) -> PerceivedTarget:
        """Expert target for the current command at a block pose measured by perception (world frame, m; yaw of the
        block's x axis about z, rad); pre-grasp poses ordered from the TCP as it is now."""
        pos = np.asarray(position_m, dtype=float)
        if pos.shape != (3,) or not np.all(np.isfinite([*pos, yaw_rad])):
            raise ValueError(f"{self.name}: a perceived block pose needs a finite position (3,) and yaw")
        pose = Pose.from_matrix(pos, rot_z(float(yaw_rad)))
        return PerceivedTarget(pose, self.pregrasp_poses_at(pose), self.goal_position_m(),
                               self.release_closing_axis())

    def pregrasp_for(self, color: str) -> tuple[int, int, list[Pose]]:
        """Object index, geom ID and equivalent grasp poses ordered by wrist rotation."""
        if color not in self.object_colors:
            raise ValueError(f"no {color!r} block in this scene; available: {', '.join(self.object_colors)}")
        index = self.object_colors.index(color)
        return index, self._geoms[index], self._pregrasp_poses(index)

    def reachability_targets(self) -> list[list[Pose]]:
        """Pre-grasp poses at the spawn-region corners and above the drop-zone centres."""
        z = self.surface_z + self.size[2] / 2 + self.p.pregrasp_offset_m
        points = [(x, y) for x in (self.lo[0], self.hi[0]) for y in (self.lo[1], self.hi[1])]
        points += [tuple(centre) for _, centre, _ in self.zones]
        return [[Pose.from_matrix([x, y, z], r) for r in self._goal_rotations(0.0)] for x, y in points]

    def release_closing_axis(self) -> np.ndarray | None:
        """World direction the jaws should close along when releasing; None keeps the grasp's own alignment."""
        return None

    def place_zones(self) -> list[tuple[str, np.ndarray, np.ndarray]]:
        """(colour, centre xy, size xy) of the drop zones on the surface, robot base frame."""
        return self.zones

    def describe(self) -> dict:
        """Describe the grounded task and its world-frame goal after reset."""
        command = self.command
        if command is None:
            raise RuntimeError(f"{self.name}: reset before reading the task")
        return {
            "task": command.task,
            "instruction": command.instruction,
            "target_object": f"object_{command.target_index}",
            "target_color": command.target_color,
            "drop_zone": command.drop_zone,
            "goal_position_m": self.goal_position_m().tolist(),
            "layout": self.placements,  # bố trí lúc reset
            "custom_layout": self.custom_layout,
        }

    def instruction(self) -> str:
        if self.command is None:
            raise RuntimeError(f"{self.name}: reset before reading the instruction")
        return self.command.instruction

    def target_tcp_pose(self) -> Pose:
        if not self.pregrasp_poses:
            raise RuntimeError(f"{self.name}: reset before reading the pre-grasp pose")
        return self.pregrasp_poses[0]

    def marked_goal_m(self) -> np.ndarray | None:
        return self.goal_position_m() if self.command is not None and self.command.drop_zone else None
