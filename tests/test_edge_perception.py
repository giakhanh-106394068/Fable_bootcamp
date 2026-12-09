"""Block localisation (edge/perception.py) against the simulator's true poses, plus its geometry on synthetic data.

Measured on seeds 0-99 of rgb_sorting_table (eih at home, 1 % depth noise): 300/300 blocks found with the right
colour, xy error mean 1.8 mm / max 3.4 mm, |z| error <= 0.6 mm, yaw error modulo 90° p95 5.0° / max 6.6°, and 10/300
blocks that swap the 35 mm and 40 mm sides (90°). The thresholds below leave margin over those numbers, not over a wish."""
import numpy as np
import pytest

from edge.perception import CameraModel, classify, components, detect_blocks, footprint


def wrap(angle: float, period: float) -> float:
    return (angle + period / 2) % period - period / 2


def test_footprint_of_a_rotated_rectangle():
    rng = np.random.default_rng(0)
    yaw = np.deg2rad(30.0)
    local = rng.uniform([-0.0175, -0.02], [0.0175, 0.02], size=(2000, 2))  # cạnh ngắn 35 mm theo trục x khối
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    centre, est, ext = footprint(local @ rot.T + [-0.4, 0.1])
    np.testing.assert_allclose(centre, [-0.4, 0.1], atol=1e-3)
    # cắt 2 % hai đầu làm lệch góc vài độ trên điểm đều (đo: trung bình 2,5°, tối đa 5,7° trên 20 góc ngẫu nhiên);
    # cắt ít hơn thì trên ảnh mô phỏng có nhiễu depth lại nhầm cạnh 35/40 mm nhiều gấp ba
    assert abs(np.degrees(wrap(est - yaw, np.pi))) < 6
    np.testing.assert_allclose(ext, [0.035, 0.040], atol=2e-3)


def test_colour_labels_and_blobs():
    rgb = np.array([[[217, 38, 38], [38, 179, 51], [38, 89, 217], [140, 107, 76], [15, 15, 15]]], dtype=np.uint8)
    np.testing.assert_array_equal(classify(rgb, ["red", "green", "blue"]), [[0, 1, 2, -1, -1]])
    np.testing.assert_array_equal(classify(rgb, ["red", "black"]), [[0, -1, -1, -1, 1]])
    mask = np.zeros((6, 6), bool)
    mask[0:2, 0:2] = mask[3, 3] = mask[4, 4] = mask[5, 0] = True
    assert sorted(len(b) for b in components(mask)) == [1, 2, 4]  # (3,3)-(4,4) nối chéo: 8 lân cận


def test_rejects_misaligned_frames():
    cam = CameraModel(300.0, 300.0, 160.0, 120.0, 0.001, np.eye(4))
    with pytest.raises(ValueError):
        detect_blocks(np.zeros((240, 320, 3), np.uint8), np.zeros((120, 160), np.uint16), cam, colors=["red"],
                      block_size_m=[0.035, 0.04, 0.035], surface_z_m=0.0)


def test_blocks_localised_from_the_wrist_camera(make_env):
    env = make_env(task="pick_place", scene="rgb_sorting_table", planner="bidirectional_rrt")
    cfg, task = env.cfg, env.task
    d = env.cameras.describe()["eih"]["depth"]
    flips = 0
    for seed in range(5):
        env.reset(seed)
        frames = env.cameras.capture(depth=True)
        cam = CameraModel(d["fx"], d["fy"], d["cx"], d["cy"], d["unit_m"], env.cameras.optical_pose("eih", "depth"))
        found = detect_blocks(frames.images["eih"], frames.depth["eih"], cam, colors=list(cfg.scene.colors),
                              block_size_m=cfg.scene.object_size_m, surface_z_m=cfg.robot.workspace.surface_height_m)
        assert sorted(f.color for f in found) == sorted(task.object_colors), f"seed {seed}"
        for f in found:
            truth = task.object_pose(task.object_colors.index(f.color))
            error = f.position_m - truth.pos
            assert np.linalg.norm(error[:2]) < 0.005 and abs(error[2]) < 0.003, f"seed {seed} {f.color} {error}"
            # chỗ đánh số cho VLM: tâm mặt trên thật chiếu vào ảnh (hình học camera mô phỏng là chính xác)
            top = np.linalg.inv(cam.world_T_cam) @ np.r_[truth.pos + [0, 0, cfg.scene.object_size_m[2] / 2], 1.0]
            uv = [cam.fx * top[0] / top[2] + cam.cx, cam.fy * top[1] / top[2] + cam.cy]
            assert np.linalg.norm(f.pixel_uv - uv) < 3.0, f"seed {seed} {f.color} {f.pixel_uv} {uv}"
            yaw_error = wrap(f.yaw_rad - np.arctan2(truth.rot[1, 0], truth.rot[0, 0]), np.pi)
            assert abs(np.degrees(wrap(yaw_error, np.pi / 2))) < 10, f"seed {seed} {f.color}"
            flips += abs(yaw_error) > np.pi / 4  # nhầm cạnh 35/40 mm: đã đo ~3 %, chỉ chặn khi thành phổ biến
    assert flips <= 2
