import numpy as np
import pytest

from conftest import ROBOTS, SETUPS


@pytest.mark.parametrize("robot", ROBOTS)
def test_mapping_home_and_tcp(make_env, robot):
    env = make_env(robot, render=False)
    env.reset(0)
    s = env.robot.read_state()
    np.testing.assert_allclose(s.q, env.cfg.robot.home_position, atol=1e-9)
    assert s.tcp.rot[2, 2] < -0.5 and s.tcp.frame == "world"  # trục tiếp cận hướng xuống ở home (nghiêng < 60°)
    assert s.vector.shape == (7,) and s.vector.dtype == np.float32
    assert not env.collision.check(s.q).in_collision
    m = env.sim.model
    for a, j in zip(env.robot.act_ids, env.robot.joint_ids):  # actuator i điều khiển khớp i
        assert m.actuator_trnid[a, 0] == j
    np.testing.assert_allclose(m.actuator_gainprm[env.robot.act_ids, 0], env.cfg.robot.gains.kp)
    assert env.robot.status()["connected"]


@pytest.mark.parametrize("robot", ROBOTS)
def test_controller_tracking_and_gripper(make_env, robot):
    env = make_env(robot, render=False)
    env.reset(0)
    target = env.robot.home + np.array([0.1, -0.1, 0.1, -0.1, 0.1, 0.2])
    for _ in range(40):
        env.step(np.concatenate([target, [1.0]]))
    assert env.controller.tracking_error() < 2e-3
    assert env.robot.read_state().gripper > 0.95


@pytest.mark.parametrize("bad", [np.zeros(6), np.full(7, np.nan), np.r_[np.zeros(6), 1.5]])
def test_controller_validates_shape_and_values(make_env, bad):
    env = make_env(render=False)
    env.reset(0)
    with pytest.raises(ValueError):
        env.controller.apply(bad)


def test_stop_holds_measured_configuration(make_env):
    env = make_env(render=False)
    env.reset(0)
    for _ in range(3):
        env.step(np.r_[env.robot.home + 0.2, 0.0])
    env.robot.stop()
    q = env.robot.read_state().q
    env.sim.step(200)
    assert np.abs(env.robot.read_state().q - q).max() < 0.02


@pytest.mark.parametrize("robot", ROBOTS)
def test_cameras_timestamps_and_deterministic_reset(make_env, robot):
    env = make_env(robot)
    env.reset(7)
    p1 = env.task.object_pose().pos
    frames = env.cameras.capture()
    assert set(frames.images) == {"e2h", "eih"} and frames.timestamp == 0.0
    for img in frames.images.values():
        assert img.shape == (240, 320, 3) and img.dtype == np.uint8 and img.std() > 1
    env.step(np.r_[env.robot.home, 0.0])
    obs = env.observe()
    assert obs.timestamp == pytest.approx(env.dt)  # ảnh và state cùng thời điểm bước
    env.reset(7)
    np.testing.assert_array_equal(p1, env.task.object_pose().pos)
    env.reset(8)
    assert not np.allclose(p1, env.task.object_pose().pos)


def test_scratch_queries_do_not_touch_live_state(make_env):
    env = make_env(render=False)
    env.reset(0)
    before = env.sim.data.qpos.copy()
    env.collision.check(np.zeros(6))
    env.kinematics.forward(np.ones(6))
    env.kinematics.inverse(env.kinematics.forward(np.ones(6) * 0.3), env.robot.home)
    env.collision.clearance(np.zeros(6))
    np.testing.assert_array_equal(before, env.sim.data.qpos)


def test_soft_joint_limits_narrow_model_ranges(make_env):
    lim = [[-90, 90], [-180, 0], [-170, 170], [-360, 360], [-360, 360], [-360, 360]]
    env = make_env(render=False, robot={"joint_limits_deg": lim})
    np.testing.assert_allclose(np.rad2deg(env.robot.joint_limits()), lim, atol=1e-6)
    assert env.robot.model_limits[0, 1] > env.robot.joint_limits()[0, 1]
    with pytest.raises(ValueError, match="inside the MJCF"):
        make_env(render=False, robot={"joint_limits_deg": [[-400, 400]] + lim[1:]})
    with pytest.raises(ValueError, match="home_position"):
        make_env(render=False, robot={"joint_limits_deg": [[-90, 90], [-60, 0]] + lim[2:]})  # lift ở home = -90


def test_robotiq_2f85_linkage_gripper_and_d435i_housing(make_env):
    import mujoco

    env = make_env("ur3e", render=False)  # mặc định theo robot: Robotiq 2F-85 + RealSense D435i
    env.reset(0)
    assert env.gripper.read() == 0.0
    m = env.sim.model
    assert m.actuator_trntype[env.gripper.act_ids[0]] == mujoco.mjtTrn.mjTRN_TENDON
    env.gripper.command(1.0)
    env.sim.step(500)
    assert env.gripper.read() > 0.9  # hai driver cùng đóng qua gân + liên kết cân bằng
    env.gripper.command(0.0)
    env.sim.step(500)
    assert env.gripper.read() < 0.05
    housing = m.body("eih_d435i").id
    assert housing in env.sim.subtree_bodies(env.cfg.gripper.root_body)  # di chuyển cùng tool
    assert not env.collision.check(env.robot.home).in_collision  # vỏ và bracket không chạm gripper
    d, flange = env.sim.data, m.body("flange").id
    tcp_in_flange = d.xmat[flange].reshape(3, 3).T @ (env.robot.tcp_pose().pos - d.xpos[flange])
    plate = env.cfg.camera.cameras["eih"].bracket.plate_thickness_m
    np.testing.assert_allclose(tcp_in_flange, [0, 0, plate + 0.007 + 0.1488], atol=1e-6)  # gripper nằm trên tấm
    assert {"bracket_plate", "bracket_tab", "bracket_arm"} <= {m.geom(i).name for i in range(m.ngeom)}


def test_j6_frames_overrides_place_each_item_independently(make_env):
    import mujoco
    from helpers import j6_frame_values

    from fable_robot.kinematics.transforms import xyzw_to_wxyz

    default = j6_frame_values(make_env("ur3e", render=False))
    given = {"t_TCP2J6": [0.01, 0.0, 0.17], "q_TCP2J6": [0.0, 0.0, 0.2588190451, 0.9659258263],  # 30° quanh z
             "t_cam2J6": [0.02, -0.05, 0.09], "q_cam2J6": [0.1, 0.2, 0.3, 0.9273618495]}
    env = make_env("ur3e", render=False, J6_frames={**given, "measured_on": SETUPS["ur3e"]})
    got = j6_frame_values(env)
    np.testing.assert_allclose(got["TCP2J6"][0], given["t_TCP2J6"], atol=1e-9)
    np.testing.assert_allclose(got["cam2J6"][0], given["t_cam2J6"], atol=1e-9)
    for name, q in (("TCP2J6", given["q_TCP2J6"]), ("cam2J6", given["q_cam2J6"])):
        want = xyzw_to_wxyz(q) / np.linalg.norm(q)
        assert abs(float(xyzw_to_wxyz(got[name][1]) @ want)) > 1 - 1e-9
    for part in (0, 1):  # không điền gripper: nó giữ vị trí do profile đặt
        np.testing.assert_allclose(got["gripper2J6"][part], default["gripper2J6"][part], atol=1e-9)
    assert not env.collision.check(env.robot.home).in_collision
    # site TCP, nên kinematics và đích task, theo pose đã điền
    flange = env.sim.data.xpos[env.sim.model.body("flange").id]
    rot = env.sim.data.xmat[env.sim.model.body("flange").id].reshape(3, 3)
    np.testing.assert_allclose(rot.T @ (env.robot.tcp_pose().pos - flange), given["t_TCP2J6"], atol=1e-9)


def test_cam2j6_is_an_optical_frame(make_env):
    import mujoco

    env = make_env("ur3e", render=False, J6_frames={"t_cam2J6": [0.0, 0.0, 0.05], "q_cam2J6": [0.0, 0.0, 0.0, 1.0],
                                                    "measured_on": SETUPS["ur3e"]})
    m, d = env.sim.model, env.sim.data
    flange = d.xmat[m.body("flange").id].reshape(3, 3)
    cam = d.cam_xmat[env.sim.id_of(mujoco.mjtObj.mjOBJ_CAMERA, "eih")].reshape(3, 3)
    np.testing.assert_allclose(-cam[:, 2], flange[:, 2], atol=1e-9)  # z quang (phía trước) = z flange
    np.testing.assert_allclose(-cam[:, 1], flange[:, 1], atol=1e-9)  # y quang (xuống) = y flange; y của MuJoCo hướng lên
    np.testing.assert_allclose(cam[:, 0], flange[:, 0], atol=1e-9)   # x sang phải ở cả hai


def test_j6_frames_depth_camera_follows_colour_camera(make_env):
    import mujoco

    env = make_env("ur3e", J6_frames={"t_cam2J6": [0.0, -0.04, 0.07], "q_cam2J6": [0.0, 0.0, 0.0, 1.0],
                                      "measured_on": SETUPS["ur3e"]})
    m, d = env.sim.model, env.sim.data
    c, cd = (env.sim.id_of(mujoco.mjtObj.mjOBJ_CAMERA, k) for k in ("eih", "eih_depth"))
    np.testing.assert_allclose(d.cam_xpos[c], d.cam_xpos[cd], atol=1e-12)
    np.testing.assert_allclose(d.cam_xmat[c], d.cam_xmat[cd], atol=1e-12)


@pytest.mark.parametrize("robot", ROBOTS)
def test_rgb_sorting_table_scene(make_env, robot):
    import mujoco

    from fable_robot.simulation.randomizer import COLORS

    env = make_env(robot, render=False, scene="rgb_sorting_table")  # chỉ dựng được nếu góc và ô thả với tới được
    m, d, task, ws = env.sim.model, env.sim.data, env.task, env.cfg.robot.workspace
    table, floor = m.geom("surface"), m.geom("floor")
    assert table.type == mujoco.mjtGeom.mjGEOM_BOX
    assert m.geom_pos[table.id][2] + m.geom_size[table.id][2] == pytest.approx(0)  # mặt bàn ngang đế robot
    assert m.geom_pos[floor.id][2] == pytest.approx(-env.cfg.scene.table.height_m)  # robot đứng trên mặt bàn
    for seed in range(3):
        env.reset(seed)
        colors = {tuple(round(float(v), 3) for v in m.geom_rgba[g][:3]) for g in task._geoms}
        assert colors == {tuple(round(float(v), 3) for v in COLORS[c][:3]) for c in ("red", "green", "blue")}
        np.testing.assert_allclose(m.geom_size[task._geoms[0]], [0.0175, 0.020, 0.0175])  # 35 x 40 x 35 mm
        env.sim.step(250)
        for i in range(3):
            p = task.object_pose(i).pos
            assert p[2] == pytest.approx(0.0175, abs=1e-3)  # nằm yên trên mặt bàn
            assert ws.x[0] <= p[0] <= ws.x[1] and ws.y[0] <= p[1] <= ws.y[1]
    zones = task.place_zones()
    assert [c for c, _, _ in zones] == ["red", "green", "blue"]
    for color, centre, size in zones:
        g = m.geom(f"place_zone_{color}")
        assert m.geom_contype[g.id] == 0 and m.geom_conaffinity[g.id] == 0  # chỉ là điểm đánh dấu, không phải vật cản
        np.testing.assert_allclose(m.geom_rgba[g.id][:3], COLORS[color][:3])
        assert ws.place_x[0] <= centre[0] - size[0] / 2 and centre[0] + size[0] / 2 <= ws.place_x[1]
        assert ws.place_y[0] <= centre[1] - size[1] / 2 and centre[1] + size[1] / 2 <= ws.place_y[1]
    assert not env.collision.forbidden_contacts(d)


def test_rectangular_block_grasp_closes_across_the_narrow_side(make_env):
    env = make_env(render=False, scene="rgb_sorting_table")
    env.reset(0)
    block = env.task.object_pose(0).rot
    tcp_x = env.task.target_tcp_pose().rot[:, 0]  # hướng đóng của ngón
    assert abs(float(tcp_x @ block[:, 0])) > 1 - 1e-9  # x khối = cạnh 35 mm, y = 40 mm


def test_drop_zone_layout_fits_or_fails():
    from fable_robot.simulation.randomizer import place_zone_layout

    zones = place_zone_layout(["red", "green", "blue"], [0.06, 0.06], [-0.40, -0.18], [0.25, 0.33])
    np.testing.assert_allclose([c[0] for _, c, _ in zones], [-0.40 + 0.22 * (i + 0.5) / 3 for i in range(3)])
    with pytest.raises(ValueError, match="do not fit"):
        place_zone_layout(["red", "green", "blue"], [0.09, 0.06], [-0.40, -0.18], [0.25, 0.33])
    with pytest.raises(ValueError, match="unknown colours"):
        place_zone_layout(["pink"], [0.05, 0.05], [-0.40, -0.18], [0.25, 0.33])


@pytest.mark.parametrize("robot", ROBOTS)
def test_divider_wall_stands_between_spawned_blocks_and_drop_zones(make_cfg, robot):
    from fable_robot.simulation.randomizer import table_layout

    cfg = make_cfg(robot, scene="rgb_sorting_wall")
    d, layout = cfg.scene.divider, table_layout(cfg.scene, cfg.robot.workspace)
    wall = layout.divider
    centre, half = np.array(wall.position_m), np.array(wall.size_m) / 2
    zones = np.array([c for _, c, _ in layout.zones])
    # cả hai robot đặt ô thả phía +y của vùng sinh: tường chạy dọc x, cao từ mặt bàn
    np.testing.assert_allclose(2 * half[1:], [d.thickness_m, d.height_m])
    assert centre[2] - half[2] == pytest.approx(cfg.robot.workspace.surface_height_m)
    assert zones[:, 1].min() - (centre[1] + half[1]) == pytest.approx(d.clearance_m)
    assert (centre[1] - half[1]) - layout.spawn_hi[1] == pytest.approx(d.clearance_m)
    assert centre[0] - half[0] < min(layout.spawn_lo[0], zones[:, 0].min()) - d.overhang_m + 0.03
    assert centre[0] + half[0] > max(layout.spawn_hi[0], zones[:, 0].max()) + d.overhang_m - 0.03
    assert layout.obstacles == [wall] and wall.name == "divider"
    assert layout.spawn_hi[1] < cfg.robot.workspace.y[1]  # vùng sinh lùi lại, các cạnh khác giữ nguyên
    np.testing.assert_allclose(layout.spawn_lo, [cfg.robot.workspace.x[0], cfg.robot.workspace.y[0]])


def test_divider_needs_zones_beside_the_spawn_region_and_room_on_both_sides():
    from fable_robot.config import DividerProfile
    from fable_robot.simulation.randomizer import divider_wall

    lo, hi, size = np.array([-0.46, -0.20]), np.array([-0.34, 0.10]), np.array([0.05, 0.05])
    below = [("red", np.array([-0.40, -0.30]), size)]  # ô thả phía -y: tường và vùng sinh lật lại
    wall, new_lo, new_hi = divider_wall(DividerProfile(), lo, hi, below, 0.0)
    assert wall.position_m[1] == pytest.approx(-0.30 + 0.085 + 0.005)
    assert new_lo[1] == pytest.approx(-0.30 + 0.085 + 0.01 + 0.085) and np.array_equal(new_hi, hi)
    with pytest.raises(ValueError, match="exactly one"):
        divider_wall(DividerProfile(), lo, hi, [("red", np.array([-0.60, 0.20]), size)], 0.0)
    with pytest.raises(ValueError, match="no spawn region"):
        divider_wall(DividerProfile(clearance_m=0.2), lo, hi, below, 0.0)
    with pytest.raises(ValueError, match="half a drop zone"):
        divider_wall(DividerProfile(clearance_m=0.02), lo, hi, below, 0.0)


def test_placements_start_again_when_the_last_block_has_no_room():
    from fable_robot.simulation.randomizer import sample_placements

    lo, hi = np.array([-0.46, -0.20]), np.array([-0.34, -0.033])  # vùng sinh UR3e bên tường ngăn: 120 x 167 mm

    def place(seed, rounds):
        return sample_placements(np.random.default_rng(seed), lo, hi, 3, 0.10, True, rounds=rounds)

    stuck = []
    for seed in range(40):
        try:
            first = place(seed, 1)
        except RuntimeError:
            stuck.append(seed)
            continue
        # vòng đầu là cách lấy mẫu cũ: seed đã xếp được thì bố trí không đổi
        assert all(np.array_equal(a, b) and ya == yb for (a, ya), (b, yb) in zip(first, place(seed, 20), strict=True))
    assert stuck
    for seed in stuck:
        points = [p for p, _ in place(seed, 20)]
        assert all(np.linalg.norm(a - b) >= 0.10 for i, a in enumerate(points) for b in points[:i])


@pytest.mark.parametrize("robot", ROBOTS)
def test_depth_is_registered_to_the_colour_image(make_env, robot):
    import mujoco

    env = make_env(robot, scene="rgb_sorting_table")
    m, d = env.sim.model, env.sim.data
    cam = env.sim.id_of(mujoco.mjtObj.mjOBJ_CAMERA, "eih")
    assert m.cam_fovy[cam] == m.cam_fovy[env.sim.id_of(mujoco.mjtObj.mjOBJ_CAMERA, "eih_depth")]  # cùng FOV
    hits = 0
    for seed in range(6):
        env.reset(seed)
        frames = env.cameras.capture()
        h, w = frames.images["eih"].shape[:2]
        assert frames.depth["eih"].shape == (h, w)  # cùng lưới pixel
        f = 0.5 * h / np.tan(np.deg2rad(m.cam_fovy[cam]) / 2)
        for i in range(3):  # khối trong khung: tâm của nó là cùng một pixel ở cả hai luồng
            p = d.cam_xmat[cam].reshape(3, 3).T @ (env.task.object_pose(i).pos - d.cam_xpos[cam])
            u, v = int(round(w / 2 + f * p[0] / -p[2])), int(round(h / 2 - f * p[1] / -p[2]))
            if p[2] >= 0 or not (8 <= u < w - 8 and 8 <= v < h - 8) or frames.depth["eih"][v, u] == 0:
                continue
            assert abs(frames.depth["eih"][v, u] * 1e-3 - (-p[2])) < 0.04  # bề mặt khối trong khoảng nửa kích thước
            colour = m.geom_rgba[env.task._geoms[i]][:3]
            assert int(np.argmax(frames.images["eih"][v, u])) == int(np.argmax(colour))  # và đúng màu của khối đó
            hits += 1
    assert hits >= 3



