"""Image the edge VLM sees (edge/marks.py): quarter turns that put the robot at the bottom and the number marks."""
import numpy as np
import pytest

from edge.marks import DIGIT_SCALE, MARK_RADIUS_PX, turn_point, upright_turns, vlm_image


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_turned_points_follow_np_rot90(turns):
    image = np.zeros((24, 32), dtype=int)
    image[5, 20] = 1  # hàng 5, cột 20: tâm pixel ở (20,5; 5,5)
    turned = np.rot90(image, turns)
    row, col = np.argwhere(turned == 1)[0]
    np.testing.assert_allclose(turn_point(np.array([20.5, 5.5]), turns, 32, 24), [col + 0.5, row + 0.5])


def test_the_wrist_camera_at_home_is_turned_half_a_turn(make_env):
    # eih ở home: robot ở cạnh trên của ảnh gốc (ngón kẹp ở hai góc trên), nên xoay 180° để robot ở cạnh dưới
    env = make_env(task="pick_place", scene="rgb_sorting_pairs", planner="bidirectional_rrt")
    env.reset(1)
    assert upright_turns(env.cameras.optical_pose("eih", "depth"), env.cfg.robot.workspace.surface_height_m) == 2
    looking_up = np.eye(4)  # trục quang học hướng lên: không nhìn xuống bàn
    with pytest.raises(ValueError, match="does not look down"):
        upright_turns(looking_up, 0.0)


def test_marks_are_drawn_where_the_blocks_are_after_the_turn():
    rgb = np.full((240, 320, 3), 128, dtype=np.uint8)
    out = vlm_image(rgb, [(1, np.array([60.0, 50.0])), (12, np.array([300.0, 230.0]))], 2)
    assert out.shape == (240, 320, 3) and rgb[0, 0, 0] == 128  # ảnh gốc không bị sửa
    x, y = 320 - 60.0, 240 - 50.0  # xoay 180°: (u, v) -> (W - u, H - v)
    rows, cols = np.mgrid[0:240, 0:320] + 0.5
    disc = np.hypot(cols - x, rows - y) <= MARK_RADIUS_PX - 1
    colours = {tuple(c) for c in out[disc]}
    assert colours <= {(255, 255, 255), (0, 0, 0)} and (0, 0, 0) in colours  # đĩa trắng, chữ số đen
    assert (out[~(np.hypot(cols - x, rows - y) <= MARK_RADIUS_PX + 1)] != 255).any()
    # số hai chữ số ở sát mép ảnh: phần ngoài ảnh bị cắt, không lỗi
    assert (out[0:12, 0:30] == 0).any()
    np.testing.assert_array_equal(out, vlm_image(rgb, [(1, np.array([60.0, 50.0])), (12, np.array([300.0, 230.0]))],
                                                 2))  # tất định: board và PC vẽ cùng một ảnh
    assert DIGIT_SCALE * 7 < 2 * MARK_RADIUS_PX
    with pytest.raises(ValueError):
        vlm_image(rgb[..., 0], [], 0)
