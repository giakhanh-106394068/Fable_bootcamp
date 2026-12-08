"""The generated UR3e MJCF must reproduce the manufacturer's kinematics (world = controller base frame)."""
import mujoco
import numpy as np
import pytest

from fable_robot.config import resolve_path

# Tham số DH công bố (d, a); alpha = [pi/2, 0, 0, pi/2, -pi/2, 0].
DH = {
    "ur3e": ([0.15185, 0, 0, 0.13105, 0.08535, 0.0921], [0, -0.24355, -0.2132, 0, 0, 0], 1e-6),
}
ALPHA = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]


def dh_flange(q, d, a):
    t = np.eye(4)
    for qi, di, ai, al in zip(q, d, a, ALPHA):
        ct, st, ca, sa = np.cos(qi), np.sin(qi), np.cos(al), np.sin(al)
        t = t @ np.array([[ct, -st * ca, st * sa, ai * ct], [st, ct * ca, -ct * sa, ai * st],
                          [0, sa, ca, di], [0, 0, 0, 1]])
    return t


@pytest.mark.parametrize("robot", list(DH))
def test_flange_matches_manufacturer_dh(robot):
    d, a, tol = DH[robot]
    m = mujoco.MjModel.from_xml_path(str(resolve_path(f"assets/robots/{robot}/robot.xml")))
    data = mujoco.MjData(m)
    flange = m.body("flange").id
    for q in np.random.default_rng(0).uniform(-np.pi, np.pi, (50, 6)):
        data.qpos[:6] = q
        mujoco.mj_kinematics(m, data)
        t = dh_flange(q, d, a)
        assert np.linalg.norm(data.xpos[flange] - t[:3, 3]) < tol
        # so cả ba trục flange với hệ 6 DH để bắt lệch góc 0 của J6
        assert np.linalg.norm(data.xmat[flange].reshape(3, 3) - t[:3, :3]) < 1e-4


@pytest.mark.parametrize("robot", DH)
def test_model_metadata_matches_files_and_profile(robot):
    import hashlib

    import yaml

    from fable_robot.config import load_profile

    d = resolve_path(f"assets/robots/{robot}")
    meta = yaml.safe_load((d / "metadata.yaml").read_text())
    for field in ("variant", "license", "base_frame", "flange_frame", "conversion"):
        assert meta[field], field
    assert len(meta["source"]["revision"]) == 40 and meta["source"]["repo"].startswith("https://")
    # sửa tay robot.xml (hoặc đổi URDF) mà không sinh lại sẽ bị bắt ở đây
    assert hashlib.sha256((d / meta["source"]["urdf"]).read_bytes()).hexdigest() == meta["urdf_sha256"]
    assert hashlib.sha256((d / "robot.xml").read_bytes()).hexdigest() == meta["robot_xml_sha256"]
    profile = load_profile("robot", robot)
    assert meta["joint_order"] == profile.joint_names and meta["actuator_order"] == profile.actuator_names
