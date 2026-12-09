"""Resolve and validate the run configuration: config.yaml names one profile per kind
(robot, gripper, camera, scene, ...), profiles live in configs/, `main.SETTINGS` overrides go last.

Precedence: main.SETTINGS (incl. its `set` list) > config.yaml `overrides:` > profile files > dataclass defaults.
Unknown keys, wrong types and incompatible profile combinations raise ConfigError.
"""
from __future__ import annotations

import copy
import dataclasses
import logging
import math
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

import numpy as np
import yaml

log = logging.getLogger("fable_robot")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
MODES = ("simulation", "expert", "webui")
DIVIDER = "divider"  # tên vật cản của tường ngăn trong scene (geom obstacle_divider)


class ConfigError(ValueError):
    pass


@dataclass
class GainsProfile:
    kp: list[float]                  # độ cứng actuator vị trí, N*m/rad
    force_limit: list[float]         # giới hạn |mô-men actuator|, N*m
    damping_ratio: float = 1.0


@dataclass
class LimitsProfile:
    velocity_rad_s: list[float]
    acceleration_rad_s2: list[float]
    joint_limit_margin_rad: float = 0.0


@dataclass
class WorkspaceProfile:
    """Tabletop regions (robot base frame, m) the robot is verified to reach from above: `x`/`y` is where
    objects are spawned (picked), `place_x`/`place_y` where drop zones go (empty = none)."""
    x: list[float]
    y: list[float]
    surface_height_m: float = 0.0
    place_x: list[float] = field(default_factory=list)
    place_y: list[float] = field(default_factory=list)


@dataclass
class DHProfile:
    """Standard DH table (m, rad) with q = DH joint angle (no zero offsets), base and flange as the model's."""
    d: list[float]
    a: list[float]
    alpha: list[float]


@dataclass
class RobotProfile:
    name: str
    dof: int
    model_path: str
    base_body: str
    flange_body: str                 # chỗ gắn gripper; +z hướng ra khỏi flange
    joint_names: list[str]
    actuator_names: list[str]
    home_position: list[float]
    gains: GainsProfile
    limits: LimitsProfile
    workspace: WorkspaceProfile
    default_gripper: str
    default_camera: str | None = None  # profile camera dùng khi config.yaml ghi `camera: default`
    # giới hạn khớp mềm [[min, max], ...] (độ), trong tầm MJCF; null = tầm MJCF
    joint_limits_deg: list[list[float]] | None = None
    dh: DHProfile | None = None       # DH công bố, cho IK giải tích (kinematics ik: analytic)
    # robot đứng trên sàn (A2 Ultra): z của sàn (lòng bàn chân) trong hệ base, bàn đặt phía trước;
    # null: robot gắn trên mặt bàn, sàn thấp hơn mặt bàn đúng chiều cao bàn
    floor_height_m: float | None = None
    sources: dict[str, str] = field(default_factory=dict)


@dataclass
class GripperProfile:
    name: str
    model_path: str | None           # null: tool là link cuối của tay (bàn tay cứng), không gắn model nào
    root_body: str                   # model_path null: chính body flange của robot
    actuators: list[str]             # rỗng: tool cứng, không kẹp được, luôn ở lệnh 0 (mở)
    joints: list[str]
    open_ctrl: float | None          # đích actuator cho lệnh chuẩn hoá 0 (mở); null với tool cứng
    closed_ctrl: float | None        # đích actuator cho lệnh chuẩn hoá 1 (đóng); null với tool cứng
    tcp_pos: list[float]             # TCP trong hệ body gốc, m; +z TCP = hướng tiếp cận
    tcp_quat: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])  # wxyz
    mount_pos: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])      # trong hệ flange
    mount_quat: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    # trung bình `joints` lúc mở/đóng, dùng cho state chuẩn hoá; null = bằng giá trị ctrl
    open_position: float | None = None
    closed_position: float | None = None
    pad_geoms: list[list[str]] = field(default_factory=list)  # tên geom va chạm mỗi hàm, dùng cho test kẹp vật lý
    prefix: str = ""                 # thêm vào mọi tên MJCF khi attach; tên trong profile đã gồm tiền tố
    sources: dict[str, str] = field(default_factory=dict)


@dataclass
class DepthProfile:
    """Depth stream rendered from the camera pose (aligned to the colour stream, like D2C)."""
    fovy_deg: float                  # FOV dọc của cảm biến depth (gốc, chưa căn)
    min_range_m: float               # điểm gần/xa hơn khoảng này không hợp lệ (0)
    max_range_m: float
    noise_rel_std: float = 0.0       # độ lệch chuẩn nhiễu Gauss theo tỉ lệ depth (0,01 = 1 %)
    unit_m: float = 0.001            # giá trị một đơn vị uint16 (Orbbec mặc định: 1 mm)
    # True (mặc định): depth căn theo ảnh màu như rs2::align / Orbbec D2C, cùng FOV và thông số nội tại,
    # nên pixel (u, v) là cùng một tia ở cả hai luồng
    aligned_to_colour: bool = True


@dataclass
class HousingProfile:
    """Visual/collision model of a tool camera's body, posed relative to the colour optical frame
    (MuJoCo camera convention: looks along -z, image up = +y)."""
    model_path: str
    root_body: str                   # như trong MJCF (tiền tố thêm lúc attach)
    pos: list[float]
    quat: list[float]
    back_point: list[float] | None = None  # nơi bracket gặp vỏ, trong hệ vỏ, m
    prefix: str = ""


@dataclass
class BracketProfile:
    """Camera bracket: an adapter plate clamped between the flange and the gripper (the gripper moves
    out by its thickness) plus an arm from the plate edge to the housing's back point."""
    plate_thickness_m: float = 0.006
    plate_radius_m: float = 0.0375
    arm_width_m: float = 0.03
    arm_thickness_m: float = 0.005
    density_kg_m3: float = 2700.0    # nhôm
    rgba: list[float] = field(default_factory=lambda: [0.62, 0.64, 0.67, 1.0])


def depth_fovy_deg(c: "CameraProfile") -> float:
    """Vertical field of view of the depth image actually produced for camera profile ``c``."""
    return c.fovy_deg if c.depth.aligned_to_colour else c.depth.fovy_deg


@dataclass
class CameraProfile:
    mount: str                       # world | tool
    fovy_deg: float                  # FOV dọc của luồng màu
    model: str | None = None         # cảm biến được mô phỏng, ví dụ realsense_d435i
    depth: DepthProfile | None = None
    housing: HousingProfile | None = None  # chỉ cho camera gắn tool
    bracket: BracketProfile | None = None  # chỉ cho camera gắn tool có vỏ
    # gắn tool: pose trong hệ TCP (m, wxyz)
    pos: list[float] | None = None
    quat: list[float] | None = None
    # gắn ngoài: nhìn vào tâm vùng làm việc từ một hướng, bao hết vùng
    azimuth_deg: float | None = None
    elevation_deg: float | None = None
    distance_scale: float | None = None
    target_height_m: float = 0.0


@dataclass
class CameraRigProfile:
    name: str
    width: int
    height: int
    fps: float
    cameras: dict[str, CameraProfile]  # key vai trò -> camera: e2h (ngoài), eih (trên tool)
    sources: dict[str, str] = field(default_factory=dict)


@dataclass
class J6FramesProfile:
    """Poses of the tool parts relative to the J6 flange frame (origin: centre of the flange face, +z out of
    the flange). Translation in m; quaternion [qx, qy, qz, qw]. An empty list keeps the value derived from
    the gripper and camera profiles; a filled value replaces it. Items are independent of each other.
    The camera frame is the optical frame (x right, y down, z forward), as in hand-eye calibration."""
    t_cam2J6: list[float] = field(default_factory=list)       # camera `eih`
    q_cam2J6: list[float] = field(default_factory=list)
    t_gripper2J6: list[float] = field(default_factory=list)   # body gốc gripper (`root_body` trong profile)
    q_gripper2J6: list[float] = field(default_factory=list)
    t_TCP2J6: list[float] = field(default_factory=list)       # TCP, +z = hướng tiếp cận
    q_TCP2J6: list[float] = field(default_factory=list)
    # thiết lập mà các giá trị đã điền thuộc về: tên profile {robot, gripper, camera}. Bắt buộc khi có giá trị;
    # với thiết lập khác, giá trị bị bỏ qua (có cảnh báo) và dùng giá trị của profile.
    measured_on: dict[str, str] = field(default_factory=dict)

    def filled(self) -> list[str]:
        return [f.name for f in dataclasses.fields(self) if f.name != "measured_on" and getattr(self, f.name)]


@dataclass
class PhysicsProfile:
    timestep_s: float = 0.002
    integrator: str = "implicitfast"
    cone: str = "elliptic"
    impratio: float = 1.0            # tỉ số trở kháng ma sát/pháp tuyến (Menagerie 2F-85 dùng 10)


@dataclass
class TableProfile:
    """Table at the workspace `surface_height_m`: a table-mounted robot stands on its top, a robot standing on
    the floor (`floor_height_m`) works at it from outside."""
    size_m: list[float]              # mặt bàn, [x, y]
    center_m: list[float]            # tâm mặt bàn trong hệ base robot, [x, y]
    height_m: float = 0.75           # mặt bàn cao so với sàn
    thickness_m: float = 0.04
    leg_size_m: float = 0.05
    rgba: list[float] = field(default_factory=lambda: [0.55, 0.42, 0.30, 1.0])


@dataclass
class ObstacleProfile:
    """Static solid in the world frame. Box lengths, sphere diameter, or cylinder [diameter, height] in m."""
    name: str
    type: str
    position_m: list[float]
    size_m: list[float]
    quat_wxyz: list[float] = field(default_factory=lambda: [1., 0., 0., 0.])
    rgba: list[float] | None = None     # màu hiển thị 0-1; None: xám mặc định (camera thấy, policy có thể bị nhiễu)





@dataclass
class DividerProfile:
    """Wall between the spawn region and the drop zones, placed from the robot's work regions (one scene serves
    every robot); random blocks spawn at least `clearance_m` from it."""
    height_m: float = 0.10
    thickness_m: float = 0.01
    clearance_m: float = 0.085       # mặt tường tới tâm khối hoặc tâm ô thả: chỗ cho gripper mở (2F-85 ±74 mm)
    overhang_m: float = 0.05         # tường dài quá vùng sinh và các ô thả ở mỗi đầu


@dataclass
class SceneProfile:
    name: str
    physics: PhysicsProfile = field(default_factory=PhysicsProfile)
    object_size_m: list[float] = field(default_factory=lambda: [0.04, 0.04, 0.04])  # hộp [x, y, z]; z = chiều cao
    object_mass_kg: float = 0.05
    colors: list[str] = field(default_factory=lambda: ["red", "green", "blue", "yellow"])
    num_distractors: int = 0
    repeated_colors: int = 0         # số khối lặp lại màu của một khối khác trên bàn (giai đoạn B của VLM)
    random_yaw: bool = True
    spawn_margin_m: float = 0.0      # thu nhỏ vùng làm việc của robot đoạn này ở mọi cạnh
    min_object_spacing_m: float = 0.10
    check_reachability: bool = True  # IK tới góc vùng sinh và tâm ô thả khi dựng cảnh
    table: TableProfile | None = None  # None: mặt phẳng vô hạn ở độ cao bề mặt
    place_zones: list[str] = field(default_factory=list)  # mỗi màu một ô thả, trong vùng đặt của robot
    place_zone_size_m: list[float] = field(default_factory=lambda: [0.07, 0.07])
    obstacles: list[ObstacleProfile] = field(default_factory=list)
    divider: DividerProfile | None = None  # tường ngăn vùng sinh khối với các ô thả; None: không có


@dataclass
class SimulatorProfile:
    name: str
    realtime: bool = True            # chạy theo đồng hồ thật khi mở viewer
    offscreen_width: int = 640
    offscreen_height: int = 480


@dataclass
class KinematicsProfile:
    name: str
    backend: str = "mujoco"          # FK/Jacobian từ model MuJoCo của lần chạy (backend duy nhất)
    ik: str = "numerical"            # numerical (DLS nhiều seed) | analytic (8 nghiệm công thức đóng + tinh chỉnh DLS)
    damping: float = 1e-3
    max_iterations: int = 300
    position_tolerance_m: float = 1e-3
    orientation_tolerance_rad: float = 1e-2
    random_seeds: int = 8
    seed_std_rad: float = 0.5
    max_step_rad: float = 0.3
    duplicate_tolerance_rad: float = 1e-2


@dataclass
class ControllerProfile:
    name: str
    action_space: str = "joint_position_absolute"
    frequency_hz: float = 25.0


@dataclass
class CartesianProfile:
    """World XYZ search volume, independent of the table's spawn region."""
    lower_m: list[float] = field(default_factory=lambda: [-0.75, -0.5, 0.035])
    upper_m: list[float] = field(default_factory=lambda: [0.15, 0.5, 0.75])
    inflation_m: float = 0.025
    resolution_m: float = 0.02
    interpolation_m: float = 0.005
    path_tolerance_m: float = 0.003
    joint_step_rad: float = 0.0174533     # khoảng cách tối đa giữa các mẫu va chạm của khớp
    timeout_s: float = 10.0              # tìm kiếm, IK và kiểm tra gộp lại
    attempts: int = 4
    max_expansions: int = 50000
    rrt_iterations: int = 2000
    rrt_step_m: float = 0.05
    rrt_connect_m: float = 0.20
    goal_bias: float = 0.2
    local_bias: float = 0.2


@dataclass
class PlannerProfile:
    name: str
    speed_scale: float = 0.3         # tỉ lệ so với giới hạn vận tốc/gia tốc của robot
    min_segment_duration_s: float = 0.6
    via_height_m: float = 0.12
    min_clearance_m: float = 0.01
    clearance_stride: int = 5        # kiểm tra khoảng cách mỗi n waypoint
    hold_steps: int = 10             # số bước điều khiển thêm tại đích
    algorithm: str = "joint"
    cartesian: CartesianProfile | None = None


@dataclass
class TaskProfile:
    name: str
    params: dict[str, Any] = field(default_factory=dict)  # do task tự định nghĩa






@dataclass
class PolicyProfile:
    name: str
    type: str
    chunk_size: int = 50
    execution_horizon: int = 10
    max_episode_steps: int | None = None  # null = giới hạn của task


@dataclass
class RuntimeConfig:
    headless: bool = False           # True: không mở viewer MuJoCo, render offscreen (EGL)






@dataclass
class SafetyProfile:
    collision_check: bool = True
    joint_limit_check: bool = True
    velocity_limit_check: bool = True
    acceleration_limit_check: bool = True
    min_tcp_height_check: bool = True
    tracking_check: bool = True
    min_tcp_height_m: float = 0.03         # TCP thấp nhất, tính từ mặt làm việc (workspace.surface_height_m)
    max_tracking_error_rad: float = 0.25   # đo so với reference cuối đã chấp nhận
    interpolation_step_rad: float = 0.05   # khoảng cách mẫu kiểm tra va chạm giữa các reference
    stale_tolerance_s: float = 1e-6        # action lên lịch trước (bây giờ - tolerance) là quá hạn
    max_consecutive_rejections: int = 3




@dataclass
class WebUIProfile:
    host: str = "127.0.0.1"          # web UI không có đăng nhập: chỉ nghe trên loopback
    port: int = 8765
    viewer_width: int = 640          # px; không vượt bộ đệm offscreen của simulator
    viewer_height: int = 480
    viewer_fps: float = 15.0         # ảnh gửi trình duyệt; không đổi nhịp mô phỏng
    camera_fps: float = 10.0
    telemetry_hz: float = 10.0
    jpeg_quality: int = 80
    joint_speed_scale: float = 0.3   # phần giới hạn vận tốc/gia tốc khớp dùng cho lệnh khớp và Home
    min_motion_s: float = 0.6        # thời gian tối thiểu của một chuyển động khớp, s
    # service edge VLM (edge/server.py): chạy trên laptop này, hoặc trên UNO Q qua `adb forward`/SSH tunnel
    vlm_laptop_url: str = "http://127.0.0.1:8090"
    vlm_board_url: str = "http://127.0.0.1:8091"
    vlm_timeout_s: float = 180.0     # một request /v1/plan, gồm cả truyền ảnh
    # chế độ laptop: web UI tự chạy llama-server + service edge khi cần và tắt chúng khi web UI dừng
    vlm_laptop_autostart: bool = True
    vlm_laptop_root: str = "~/edge_vlm_pc"                      # llama.cpp/build/bin/llama-server và models/
    vlm_laptop_model: str = "LFM2.5-VL-450M-Q8_0.gguf"          # tên file trong <root>/models
    vlm_laptop_mmproj: str = "mmproj-LFM2.5-VL-450m-Q8_0.gguf"
    vlm_laptop_llama_port: int = 8080
    vlm_startup_timeout_s: float = 120.0                        # đến khi service edge báo sẵn sàng


@dataclass
class RunConfig:
    robot: RobotProfile
    gripper: GripperProfile
    camera: CameraRigProfile
    scene: SceneProfile
    simulator: SimulatorProfile
    kinematics: KinematicsProfile
    controller: ControllerProfile
    planner: PlannerProfile
    task: TaskProfile
    policy: PolicyProfile
    execution: str = "simulation"
    mode: str = "simulation"
    seed: int = 42
    episodes: int = 5                # mode expert không viewer: số cảnh, seed, seed+1, ...
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    safety: SafetyProfile = field(default_factory=SafetyProfile)
    webui: WebUIProfile = field(default_factory=WebUIProfile)
    output_dir: str = "outputs/runs"
    e2h_camera: bool = True          # False: camera ngoài (eye-to-hand) không render, không ghi, không dùng
    J6_frames: J6FramesProfile = field(default_factory=J6FramesProfile)

    def action_dim(self) -> int:
        return self.robot.dof + 1    # V1: các khớp tay + một lệnh gripper chuẩn hoá

    def state_names(self) -> list[str]:
        return list(self.robot.joint_names) + ["gripper"]

    def substeps(self) -> int:
        return int(round(1.0 / (self.controller.frequency_hz * self.scene.physics.timestep_s)))

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


# Loại profile chọn theo tên trong config.yaml -> (thư mục trong configs/, dataclass)
PROFILE_KINDS: dict[str, tuple[str, type]] = {
    "robot": ("robots", RobotProfile),
    "gripper": ("grippers", GripperProfile),
    "camera": ("cameras", CameraRigProfile),
    "scene": ("scenes", SceneProfile),
    "simulator": ("simulators", SimulatorProfile),
    "kinematics": ("kinematics", KinematicsProfile),
    "controller": ("controllers", ControllerProfile),
    "planner": ("planners", PlannerProfile),
    "task": ("tasks", TaskProfile),
    "policy": ("policies", PolicyProfile),
}
# Profile một file: configs/<loại>.yaml
SINGLE_PROFILES = ("safety", "webui")
TOP_LEVEL = ("execution", "mode", "seed", "episodes", "runtime", "output_dir", "e2h_camera", "J6_frames")


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def read_yaml(path: Path) -> dict:
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


def deep_merge(base: Mapping, override: Mapping) -> dict:
    out = copy.deepcopy(dict(base))
    for k, v in override.items():
        both_maps = isinstance(v, Mapping) and isinstance(out.get(k), Mapping)
        out[k] = deep_merge(out[k], v) if both_maps else copy.deepcopy(v)
    return out


def parse_set_args(items: list[str]) -> dict:
    """Parse ``set`` items ``a.b=value`` (values are YAML-decoded); a key given twice must agree."""
    out: dict = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise ConfigError(f"set expects key=value, got {item!r}")
        node = out
        *parents, last = key.strip().split(".")
        for p in parents:
            node = node.setdefault(p, {})
            if not isinstance(node, dict):
                raise ConfigError(f"set {key}: conflicts with an earlier set item")
        value = yaml.safe_load(raw)
        if last in node and node[last] != value:
            raise ConfigError(f"set {key} given twice with different values")
        node[last] = value
    return out


def _check_type(value: Any, tp: Any, where: str) -> Any:
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        args = typing.get_args(tp)
        if value is None and type(None) in args:
            return None
        return _check_type(value, next(a for a in args if a is not type(None)), where)
    if dataclasses.is_dataclass(tp):
        return build_dataclass(tp, value, where)
    if origin is list:
        if not isinstance(value, list):
            raise ConfigError(f"{where}: expected a list, got {value!r}")
        (item_tp,) = typing.get_args(tp)
        return [_check_type(v, item_tp, f"{where}[{i}]") for i, v in enumerate(value)]
    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected a mapping, got {value!r}")
        _, val_tp = typing.get_args(tp)
        return {k: _check_type(v, val_tp, f"{where}.{k}") for k, v in value.items()}
    if tp is float:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        raise ConfigError(f"{where}: expected a number, got {value!r}")
    if tp is Any:
        return value
    if tp in (int, str, bool) and type(value) is not tp:
        raise ConfigError(f"{where}: expected {tp.__name__}, got {value!r}")
    return value


def build_dataclass(cls, data: Any, where: str):
    """Build ``cls`` from ``data``, rejecting unknown keys and wrong types."""
    if isinstance(data, cls):
        return data
    if not isinstance(data, Mapping):
        raise ConfigError(f"{where}: expected a mapping, got {data!r}")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise ConfigError(f"{where}: unknown field(s) {unknown}; allowed: {sorted(names)}")
    kwargs = {k: _check_type(v, hints[k], f"{where}.{k}") for k, v in data.items()}
    try:
        return cls(**kwargs)
    except TypeError as e:  # thiếu trường bắt buộc
        raise ConfigError(f"{where}: {e}") from None


def available(kind: str, config_dir: Path = CONFIG_DIR) -> list[str]:
    return sorted(p.stem for p in (config_dir / PROFILE_KINDS[kind][0]).glob("*.yaml"))


def load_profile(kind: str, name: str, overrides: Mapping | None = None, config_dir: Path = CONFIG_DIR):
    subdir, cls = PROFILE_KINDS[kind]
    path = config_dir / subdir / f"{name}.yaml"
    if not path.is_file():
        raise ConfigError(f"Unknown {kind} {name!r}; available: {available(kind, config_dir)}")
    data = read_yaml(path)
    if data.get("name") != name:
        raise ConfigError(f"{path}: name {data.get('name')!r} does not match the file name {name!r}")
    if kind == "task":  # file task phẳng; các khoá là tham số của task
        params = {k: v for k, v in data.items() if k != "name"}
        unknown = sorted(set(overrides or {}) - set(params))
        if unknown:
            raise ConfigError(f"{subdir}/{name}: unknown field(s) {unknown}; allowed: {sorted(params)}")
        data = {"name": name, "params": deep_merge(params, overrides or {})}
        return build_dataclass(cls, data, f"{subdir}/{name}")
    if overrides and "name" in overrides:
        raise ConfigError(f"overrides.{kind}.name: select another profile with `{kind}:` instead")
    return build_dataclass(cls, deep_merge(data, overrides or {}), f"{subdir}/{name}")


def load_config(path: str | Path | Mapping = "config.yaml", cli: Mapping | None = None,
                config_dir: str | Path | None = None) -> RunConfig:
    """Resolve a YAML path or parsed mapping with optional per-run selections and field overrides."""
    config_dir = Path(config_dir) if config_dir else CONFIG_DIR
    raw = copy.deepcopy(dict(path)) if isinstance(path, Mapping) else read_yaml(resolve_path(path))
    overrides = raw.pop("overrides", None) or {}
    if not isinstance(overrides, dict):
        raise ConfigError("overrides: expected a mapping of profile kind -> fields")
    for key, value in (cli or {}).items():
        if key == "overrides" and isinstance(value, Mapping):  # ghi đè trường đi kèm tên profile
            overrides = deep_merge(overrides, value)
        elif isinstance(value, Mapping) and (key in PROFILE_KINDS or key in SINGLE_PROFILES):
            overrides = deep_merge(overrides, {key: value})
        elif isinstance(value, Mapping) and isinstance(raw.get(key), Mapping):
            raw[key] = deep_merge(raw[key], value)
        else:
            raw[key] = value

    allowed = set(PROFILE_KINDS) | set(TOP_LEVEL)
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ConfigError(f"config: unknown field(s) {unknown}; allowed: {sorted(allowed | {'overrides'})}")
    bad = sorted(set(overrides) - set(PROFILE_KINDS) - set(SINGLE_PROFILES))
    if bad:
        raise ConfigError(f"overrides: unknown profile kind(s) {bad}")

    robot_name = raw.get("robot")
    if not isinstance(robot_name, str) or not robot_name:
        raise ConfigError("`robot` must name a profile in configs/robots (e.g. robot: ur3e)")
    robot = load_profile("robot", robot_name, overrides.get("robot"), config_dir)
    if raw.get("gripper") in (None, "default"):
        raw["gripper"] = robot.default_gripper
    if raw.get("camera") in (None, "default"):
        if robot.default_camera is None:
            raise ConfigError(f"camera: default, but robot {robot.name} has no default_camera")
        raw["camera"] = robot.default_camera

    built: dict[str, Any] = {"robot": robot}
    for kind in PROFILE_KINDS:
        if kind == "robot":
            continue
        name = raw.get(kind)
        if not isinstance(name, str) or not name:
            raise ConfigError(f"`{kind}` must name a profile in configs/{PROFILE_KINDS[kind][0]}")
        built[kind] = load_profile(kind, name, overrides.get(kind), config_dir)
    for kind in SINGLE_PROFILES:
        f = config_dir / f"{kind}.yaml"
        built[kind] = deep_merge(read_yaml(f) if f.is_file() else {}, overrides.get(kind) or {})
    for key in TOP_LEVEL:
        if key in raw:
            built[key] = raw[key]

    cfg = build_dataclass(RunConfig, built, "config")
    if not cfg.e2h_camera:
        cfg.camera.cameras = {k: c for k, c in cfg.camera.cameras.items() if c.mount != "world"}
    fr = cfg.J6_frames
    if fr.filled() and fr.measured_on and fr.measured_on != _setup(cfg):
        log.warning("J6_frames measured on %s are ignored for %s; using the profile poses", fr.measured_on,
                    _setup(cfg))
        cfg.J6_frames = J6FramesProfile()
    validate(cfg)
    return cfg


def _setup(cfg: RunConfig) -> dict[str, str]:
    return {"robot": cfg.robot.name, "gripper": cfg.gripper.name, "camera": cfg.camera.name}


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def _validate_obstacles(scene: SceneProfile) -> None:
    names = set()
    for ob in scene.obstacles:
        _require(ob.name.isidentifier() and ob.name not in names, "scene.obstacles: names must be unique identifiers")
        names.add(ob.name)
        dims = {"box": 3, "sphere": 1, "cylinder": 2}.get(ob.type)
        _require(dims is not None and len(ob.size_m) == dims and all(math.isfinite(x) and x > 0 for x in ob.size_m),
                 f"obstacle {ob.name}: use box [x,y,z], sphere [diameter], or cylinder [diameter,height] in m")
        _require(len(ob.position_m) == 3 and np.isfinite(ob.position_m).all(),
                 f"obstacle {ob.name}: position_m needs finite world XYZ")
        _require(len(ob.quat_wxyz) == 4 and np.isclose(np.linalg.norm(ob.quat_wxyz), 1., atol=1e-5),
                 f"obstacle {ob.name}: quat_wxyz must be a unit quaternion")
        _require(ob.rgba is None or (len(ob.rgba) == 4 and all(0.0 <= v <= 1.0 for v in ob.rgba)),
                 f"obstacle {ob.name}: rgba needs four values in [0, 1]")
    d = scene.divider
    if d is not None:
        _require(min(d.height_m, d.thickness_m, d.clearance_m) > 0 and d.overhang_m >= 0
                 and np.isfinite([d.height_m, d.thickness_m, d.clearance_m, d.overhang_m]).all(),
                 f"scene {scene.name}: divider needs height_m, thickness_m, clearance_m > 0 and overhang_m >= 0")
        _require(bool(scene.place_zones), f"scene {scene.name}: a divider separates the spawn region from the drop "
                                          "zones; the scene has no place_zones")
        _require(DIVIDER not in names, f"scene {scene.name}: obstacle name {DIVIDER!r} is the divider wall's")


def _validate_planner(p: PlannerProfile) -> None:
    _require(0 < p.speed_scale <= 1, "planner.speed_scale must be in (0, 1]")
    _require(p.hold_steps >= 0 and p.clearance_stride >= 1 and p.min_segment_duration_s > 0
             and math.isfinite(p.min_segment_duration_s) and math.isfinite(p.min_clearance_m) and p.min_clearance_m >= 0,
             "planner: invalid timing or clearance")
    c = p.cartesian
    _require(p.algorithm in ("joint", "cartesian_astar", "bidirectional_rrt"), "planner: unknown algorithm")
    _require((c is None) == (p.algorithm == "joint"), "planner.cartesian is required for a Cartesian algorithm only")
    if c is None:
        return
    _require(len(c.lower_m) == len(c.upper_m) == 3 and np.isfinite([c.lower_m, c.upper_m]).all()
             and np.all(np.less(c.lower_m, c.upper_m)), "planner.cartesian: invalid lower_m / upper_m bounds")
    positive = (c.resolution_m, c.interpolation_m, c.path_tolerance_m, c.joint_step_rad, c.timeout_s,
                c.rrt_step_m, c.rrt_connect_m)
    _require(all(math.isfinite(v) and v > 0 for v in positive) and math.isfinite(c.inflation_m) and c.inflation_m >= 0,
             "planner.cartesian: invalid distance, joint step or timeout")
    _require(min(c.attempts, c.max_expansions, c.rrt_iterations) >= 1, "planner.cartesian: budgets must be positive")
    _require(0 <= c.goal_bias and 0 <= c.local_bias and c.goal_bias + c.local_bias < 1,
             "planner.cartesian: sampling probabilities must leave room for global sampling")
    if p.algorithm == "cartesian_astar":
        shape = np.floor(np.subtract(c.upper_m, c.lower_m) / c.resolution_m + 1e-9)
        _require(np.all(shape >= 1) and shape.prod() <= 2_000_000,
                 "planner.cartesian: choose bounds and resolution for 1..2,000,000 voxels")


def facing_sign(ws: WorkspaceProfile) -> float:
    """+1 when the robot faces +x (its spawn area lies at +x of the base), -1 when it faces -x (UR3e)."""
    return 1.0 if float(np.mean(ws.x)) > 0.0 else -1.0


def kinematics_problem(k: KinematicsProfile, r: RobotProfile) -> str | None:
    """Why kinematics ``k`` cannot serve robot ``r``; None when it can."""
    if k.ik != "analytic":
        return None
    dh = r.dh
    # công thức đóng chỉ đúng cho tay kiểu UR: ba khớp giữa song song, cổ tay lệch d4/d5/d6
    if (dh is not None and r.dof == 6 and len(dh.d) == len(dh.a) == len(dh.alpha) == 6
            and np.allclose(dh.alpha, [np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0], atol=1e-9)
            and np.allclose([dh.a[0], dh.a[3], dh.a[4], dh.a[5], dh.d[1], dh.d[2]], 0.0, atol=1e-12)
            and min(abs(dh.a[1]), abs(dh.a[2]), abs(dh.d[5])) > 0):
        return None
    return (f"robot {r.name}: kinematics ik analytic needs UR-type dh parameters "
            "(alpha [pi/2, 0, 0, pi/2, -pi/2, 0], a = [0, a2, a3, 0, 0, 0], d = [d1, 0, 0, d4, d5, d6])")


def scene_problem(sc: SceneProfile, r: RobotProfile) -> str | None:
    """Why the table of scene ``sc`` does not fit robot ``r`` (its base and work regions); None when it fits."""
    ws, t = r.workspace, sc.table
    standing = r.floor_height_m is not None
    if t is None:
        return f"robot {r.name} stands on the floor: scene {sc.name} needs a table to work at" if standing else None
    lo, hi = np.subtract(t.center_m, np.divide(t.size_m, 2)), np.add(t.center_m, np.divide(t.size_m, 2))
    xs, ys = [*ws.x, *ws.place_x], [*ws.y, *ws.place_y]
    if not standing:  # đế robot nằm trên mặt bàn
        xs, ys = [0.0, *xs], [0.0, *ys]
    if not (lo[0] <= min(xs) and max(xs) <= hi[0] and lo[1] <= min(ys) and max(ys) <= hi[1]):
        what = f"the {r.name} work regions" if standing else f"the robot base and the {r.name} work regions"
        return f"scene {sc.name}: the table top must contain {what}"
    if standing:
        if lo[0] <= 0.0 <= hi[0] and lo[1] <= 0.0 <= hi[1]:
            return f"scene {sc.name}: robot {r.name} stands on the floor, so its base must be outside the table top"
        top = r.floor_height_m + t.height_m
        if not math.isclose(top, ws.surface_height_m, abs_tol=1e-6):
            return (f"scene {sc.name}: a table {t.height_m} m high puts its top at z = {top:.4f} m for robot {r.name} "
                    f"(floor at {r.floor_height_m} m), but the robot works at surface_height_m {ws.surface_height_m} m")
    return None


def planner_problem(p: PlannerProfile, r: RobotProfile) -> str | None:
    """Why planner ``p`` cannot plan for robot ``r`` (its Cartesian search box misses the robot's work regions in x
    and y; the environment also checks heights and the home TCP); None when it can."""
    c, ws = p.cartesian, r.workspace
    if c is None:
        return None
    xs, ys = [*ws.x, *ws.place_x], [*ws.y, *ws.place_y]
    if c.lower_m[0] <= min(xs) and max(xs) <= c.upper_m[0] and c.lower_m[1] <= min(ys) and max(ys) <= c.upper_m[1]:
        return None
    return (f"planner {p.name}: the Cartesian search volume x {[c.lower_m[0], c.upper_m[0]]} y "
            f"{[c.lower_m[1], c.upper_m[1]]} m does not contain the robot {r.name} work regions; set "
            "planner.cartesian lower_m/upper_m or use the expert planner")


def validate(cfg: RunConfig) -> None:
    """Field ranges and cross-profile compatibility."""
    r, g, cam = cfg.robot, cfg.gripper, cfg.camera
    _require(cfg.mode in MODES, f"mode {cfg.mode!r} not in {MODES}")
    _require(cfg.execution == "simulation",
             f"execution {cfg.execution!r}: only simulation exists in V1; hardware needs explicit authorization")
    _require(cfg.simulator.name == "mujoco", f"simulator {cfg.simulator.name!r}: only mujoco is implemented")
    _require(cfg.kinematics.backend == "mujoco", f"kinematics backend {cfg.kinematics.backend!r}: only mujoco exists")
    _require(cfg.kinematics.ik in ("numerical", "analytic"), f"kinematics ik {cfg.kinematics.ik!r}: use numerical or analytic")
    problem = kinematics_problem(cfg.kinematics, r)
    _require(problem is None, str(problem))
    _require(r.floor_height_m is None or math.isfinite(r.floor_height_m) and r.floor_height_m < 0,
             f"robot {r.name}: floor_height_m must be a finite height below the base, m")
    for key in ("joint_names", "actuator_names", "home_position"):
        _require(len(getattr(r, key)) == r.dof, f"robot {r.name}: {key} needs {r.dof} entries")
    for key in ("kp", "force_limit"):
        vals = getattr(r.gains, key)
        _require(len(vals) == r.dof and min(vals) > 0, f"robot {r.name}: gains.{key} needs {r.dof} positive values")
    for key in ("velocity_rad_s", "acceleration_rad_s2"):
        vals = getattr(r.limits, key)
        _require(len(vals) == r.dof and min(vals) > 0, f"robot {r.name}: limits.{key} needs {r.dof} positive values")
    ws = r.workspace
    _require(len(ws.x) == 2 and len(ws.y) == 2 and ws.x[0] < ws.x[1] and ws.y[0] < ws.y[1],
             f"robot {r.name}: workspace x/y must be [min, max]")
    _require(resolve_path(r.model_path).is_file(), f"robot {r.name}: model_path not found: {r.model_path}")
    if r.joint_limits_deg is not None:
        _require(len(r.joint_limits_deg) == r.dof and all(len(x) == 2 and x[0] < x[1] for x in r.joint_limits_deg),
                 f"robot {r.name}: joint_limits_deg needs {r.dof} [lo, hi] pairs with lo < hi")

    if g.model_path is None:
        _require(g.root_body == r.flange_body and not g.prefix and np.allclose(g.mount_pos, 0.0)
                 and np.allclose(g.mount_quat, [1.0, 0.0, 0.0, 0.0]),
                 f"gripper {g.name}: a tool without model_path is the robot's last link; its root_body must be the "
                 f"flange body {r.flange_body!r} with no prefix and an identity mount")
    else:
        _require(resolve_path(g.model_path).is_file(), f"gripper {g.name}: model_path not found: {g.model_path}")
    if g.actuators:
        _require(bool(g.joints) and None not in (g.open_ctrl, g.closed_ctrl) and g.open_ctrl != g.closed_ctrl,
                 f"gripper {g.name}: an actuated gripper needs joints and different open_ctrl and closed_ctrl")
    else:
        _require(not g.joints and g.open_ctrl is None and g.closed_ctrl is None and g.open_position is None
                 and g.closed_position is None and not g.pad_geoms,
                 f"gripper {g.name}: a rigid tool (no actuators) has no joints, open/closed values or pad_geoms")
    if g.open_position is not None or g.closed_position is not None:
        _require(None not in (g.open_position, g.closed_position) and g.open_position != g.closed_position,
                 f"gripper {g.name}: set both open_position and closed_position, and make them differ")
    for key in ("tcp_pos", "mount_pos"):
        _require(len(getattr(g, key)) == 3, f"gripper {g.name}: {key} needs 3 values")
    for key in ("tcp_quat", "mount_quat"):
        _require(len(getattr(g, key)) == 4, f"gripper {g.name}: {key} needs 4 values (w, x, y, z)")

    _require(cam.width >= 16 and cam.height >= 16, f"camera {cam.name}: width/height must be >= 16")
    _require(bool(cam.cameras), f"camera {cam.name}: no cameras defined")
    for key, c in cam.cameras.items():
        where = f"camera {cam.name}.{key}"
        _require(0 < c.fovy_deg < 180, f"{where}: fovy_deg must be in (0, 180)")
        if c.mount == "tool":
            _require(c.pos is not None and len(c.pos) == 3 and c.quat is not None and len(c.quat) == 4,
                     f"{where}: tool cameras need pos (3) and quat (4, wxyz) in the TCP frame")
            if c.housing is not None:
                h = c.housing
                _require(resolve_path(h.model_path).is_file(), f"{where}.housing: model_path not found: {h.model_path}")
                _require(len(h.pos) == 3 and len(h.quat) == 4, f"{where}.housing: pos (3) and quat (4, wxyz)")
        elif c.mount == "world":
            _require(None not in (c.azimuth_deg, c.elevation_deg, c.distance_scale),
                     f"{where}: world cameras need azimuth_deg, elevation_deg and distance_scale")
        else:
            raise ConfigError(f"{where}: mount must be world or tool, got {c.mount!r}")
        _require(c.mount == "tool" or c.housing is None, f"{where}: housing is only supported for tool cameras")
        if c.bracket is not None:
            b = c.bracket
            _require(c.housing is not None and c.housing.back_point is not None,
                     f"{where}.bracket: needs a housing with back_point")
            _require(min(b.plate_thickness_m, b.plate_radius_m, b.arm_width_m, b.arm_thickness_m) > 0,
                     f"{where}.bracket: dimensions must be > 0")
        if c.depth is not None:
            dp = c.depth
            _require(0 < dp.fovy_deg < 180 and 0 <= dp.min_range_m < dp.max_range_m,
                     f"{where}.depth: need 0 < fovy_deg < 180 and 0 <= min_range_m < max_range_m")
            _require(0 <= dp.noise_rel_std < 0.5 and dp.unit_m > 0,
                     f"{where}.depth: noise_rel_std in [0, 0.5), unit_m > 0")
            _require(dp.max_range_m / dp.unit_m <= 65535, f"{where}.depth: max_range_m does not fit uint16 at unit_m")
    fr = cfg.J6_frames
    for part in ("cam", "gripper", "TCP"):
        t, q = getattr(fr, f"t_{part}2J6"), getattr(fr, f"q_{part}2J6")
        _require(len(t) in (0, 3) and all(math.isfinite(v) for v in t),
                 f"J6_frames.t_{part}2J6 needs [] or 3 finite values (m)")
        _require(len(q) in (0, 4) and all(math.isfinite(v) for v in q) and (not q or sum(v * v for v in q) > 1e-12),
                 f"J6_frames.q_{part}2J6 needs [] or a non-zero quaternion [qx, qy, qz, qw]")
    _require(not fr.filled() or fr.measured_on == _setup(cfg),
             f"J6_frames {fr.filled()} need measured_on: {_setup(cfg)} (the setup they were measured on)")
    eih = cam.cameras.get("eih")
    _require(not (fr.t_cam2J6 or fr.q_cam2J6) or (eih is not None and eih.mount == "tool"),
             "J6_frames.t_cam2J6/q_cam2J6 are set but the camera profile has no tool-mounted `eih` camera")
    _require(g.model_path is not None or not (fr.t_gripper2J6 or fr.q_gripper2J6
                                              or any(c.bracket for c in cam.cameras.values())),
             f"gripper {g.name} is the robot's last link: it takes no camera bracket and no J6_frames gripper pose")
    _require(sum(c.bracket is not None for c in cam.cameras.values()) <= 1,
             f"camera {cam.name}: at most one bracket (it sits between flange and gripper)")
    _require(cam.width <= cfg.simulator.offscreen_width and cam.height <= cfg.simulator.offscreen_height,
             f"camera {cam.name}: {cam.width}x{cam.height} exceeds the simulator offscreen buffer")
    # một tần số cho tất cả: ảnh, state và action ghi cùng nhau
    _require(cam.fps == cfg.controller.frequency_hz,
             f"camera {cam.name}: fps {cam.fps} conflicts with controller frequency {cfg.controller.frequency_hz} Hz")

    sc = cfg.scene
    _validate_obstacles(sc)
    _require(sc.physics.timestep_s > 0, "scene.physics.timestep_s must be > 0")
    # khối lặp màu chọn trong các màu đã có trên bàn: mỗi màu xuất hiện nhiều nhất hai lần
    distinct = sc.num_distractors + 1 - sc.repeated_colors
    _require(0 <= sc.repeated_colors <= distinct <= len(sc.colors),
             f"scene {sc.name}: num_distractors + 1 - repeated_colors must be between repeated_colors and the number "
             "of colors")
    _require(len(sc.object_size_m) == 3 and min(sc.object_size_m) > 0,
             f"scene {sc.name}: object_size_m needs [x, y, z] > 0")
    ws = r.workspace
    if sc.table is not None:
        t = sc.table
        _require(len(t.size_m) == 2 and len(t.center_m) == 2 and min(t.size_m) > 0 and t.height_m > t.thickness_m > 0,
                 f"scene {sc.name}: table needs size_m [x, y] > 0, center_m [x, y] and height_m > thickness_m > 0")
    problem = scene_problem(sc, r)
    _require(problem is None, str(problem))
    if sc.place_zones:
        _require(len(ws.place_x) == 2 and len(ws.place_y) == 2 and ws.place_x[0] < ws.place_x[1]
                 and ws.place_y[0] < ws.place_y[1], f"scene {sc.name}: drop zones need robot {r.name} workspace "
                 "place_x/place_y")
        _require(len(set(sc.place_zones)) == len(sc.place_zones) and len(sc.place_zone_size_m) == 2,
                 f"scene {sc.name}: place_zones must be distinct colours and place_zone_size_m [x, y]")
        overlap = (ws.place_x[0] < ws.x[1] and ws.x[0] < ws.place_x[1]
                   and ws.place_y[0] < ws.y[1] and ws.y[0] < ws.place_y[1])
        _require(not overlap, f"robot {r.name}: workspace place area overlaps the spawn area")
    _require(cfg.controller.action_space == "joint_position_absolute",
             "controller.action_space: only joint_position_absolute is supported in V1")
    _require(cfg.controller.frequency_hz > 0, "controller.frequency_hz must be > 0")
    ratio = 1.0 / (cfg.controller.frequency_hz * sc.physics.timestep_s)
    _require(abs(ratio - round(ratio)) < 1e-6,
             f"1 / (controller frequency * physics timestep) = {ratio:.4f} must be an integer")
    _validate_planner(cfg.planner)
    problem = planner_problem(cfg.planner, r)
    _require(problem is None, str(problem))

    p = cfg.policy
    _require(p.type == "expert", f"policy {p.name}: only the scripted expert exists, got type {p.type!r}")
    _require(p.max_episode_steps is None or p.max_episode_steps >= 1, f"policy {p.name}: max_episode_steps >= 1")
    _require(1 <= p.execution_horizon <= p.chunk_size, f"policy {p.name}: require 1 <= execution_horizon <= chunk_size")
    _require(cfg.episodes >= 1, "episodes must be >= 1")
    _require(cfg.safety.max_consecutive_rejections >= 1, "safety.max_consecutive_rejections must be >= 1")

    w, sim, rate = cfg.webui, cfg.simulator, cfg.controller.frequency_hz
    _require(w.host in ("127.0.0.1", "localhost", "::1"),
             f"webui.host {w.host!r}: the web UI has no authentication and listens on loopback only")
    _require(1024 <= w.port <= 65535, "webui.port must be in 1024..65535")
    _require(0 < w.viewer_width <= sim.offscreen_width and 0 < w.viewer_height <= sim.offscreen_height,
             f"webui viewer size must fit the simulator offscreen buffer {sim.offscreen_width}x{sim.offscreen_height}")
    _require(0 < w.viewer_fps <= rate and 0 < w.camera_fps <= rate and 0 < w.telemetry_hz <= rate,
             f"webui viewer_fps, camera_fps and telemetry_hz must be in (0, {rate}] (one frame per control step)")
    _require(1 <= w.jpeg_quality <= 100, "webui.jpeg_quality must be in 1..100")
    _require(0 < w.joint_speed_scale <= 1 and w.min_motion_s > 0,
             "webui: joint_speed_scale in (0, 1] and min_motion_s > 0")
    for key in ("vlm_laptop_url", "vlm_board_url"):
        url = urlsplit(getattr(w, key))
        _require(url.scheme == "http" and bool(url.hostname) and url.path in ("", "/") and not url.query,
                 f"webui.{key} must be a plain http://host:port URL of the edge service, got {getattr(w, key)!r}")
    _require(w.vlm_timeout_s > 0, "webui.vlm_timeout_s must be > 0")
    if w.vlm_laptop_autostart:
        url = urlsplit(w.vlm_laptop_url)
        # tiến trình con chỉ nghe loopback: URL phải trỏ đúng cổng của chính máy này
        _require(url.hostname in ("127.0.0.1", "localhost") and url.port is not None,
                 f"webui.vlm_laptop_autostart needs vlm_laptop_url on 127.0.0.1 with a port, got {w.vlm_laptop_url!r}")
        _require(0 < w.vlm_laptop_llama_port < 65536 and w.vlm_laptop_llama_port != url.port,
                 "webui.vlm_laptop_llama_port must be a free TCP port other than the edge service's")
        _require(all(w.vlm_laptop_root.strip() and Path(name).name == name and name
                     for name in (w.vlm_laptop_model, w.vlm_laptop_mmproj)),
                 "webui: vlm_laptop_root must be set and vlm_laptop_model/mmproj must be file names in <root>/models")
        _require(w.vlm_startup_timeout_s > 0, "webui.vlm_startup_timeout_s must be > 0")


def dump_config(cfg: RunConfig) -> str:
    return yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True)
