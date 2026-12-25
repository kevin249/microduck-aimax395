"""重力补偿的符号、参考隔离和检查点兼容性。"""
import os
from pathlib import Path

import numpy as np
import pytest

mj = pytest.importorskip("mujoco")
pytest.importorskip("torch")
from tiny_sonic.mozi_gravity import configured, prepare_gravity, settings, support
from tiny_sonic.mozi_mocap_train import Clip, LocalEpisode, Scene, LIMIT, build_local_commands


def test_control_settings():
    assert settings({}) == (False, 1.)
    state = dict(training_actuator=dict(gravity_compensation=True, residual_scale=.2))
    assert settings(state) == (True, .2)
    with pytest.raises(ValueError):
        settings(state, scale=1.)
    for bad in [0., -1., 1.01, np.nan]:
        with pytest.raises(ValueError):
            settings(scale=bad)


def test_support_projection():
    feet = np.array([[0., -.05], [0., .05]])
    front = np.array([[1., 0.], [1., 0.]])
    shares, points = support(np.ones(2, bool), feet, np.array([.01, -.025]), front)
    np.testing.assert_allclose(shares, [.75, .25])
    np.testing.assert_allclose(shares @ points, [.01, -.025])
    shares, points = support(np.array([0, 1], bool), feet, np.array([.10, -.05]), front)
    np.testing.assert_allclose(shares, [0, 1])
    np.testing.assert_allclose(points[1], [.04, .032])
    with pytest.raises(ValueError):
        support(np.zeros(2, bool), feet, np.zeros(2), front)


def test_bam_compensation_and_history():
    up = Path(os.environ.get("MOZI_UPSTREAM", ".upstream/mozi_rl")).resolve()
    if not (up / "model/mjcf/robot_moziv1.1.xml").exists():
        pytest.skip("需要固定版本 MOZI 模型")
    scene = Scene(up, actuator="bam", leg_command_speed=11.)
    m = scene.model
    q = np.tile(m.qpos0, (4, 1))
    q[:, 2] = .205
    for side in ["right", "left"]:
        for joint, value in [("hip_pitch", -.25), ("knee", .5), ("ankle_pitch", -.25)]:
            q[:, m.joint(side+"_"+joint).qposadr.item()] = value
    st = np.array([[1, 1], [1, 0], [0, 1], [1, 1]], bool)
    c = Clip("stance", q, np.zeros((4, m.nv)), np.tile([0., 0., 1.], (4, 1)), np.zeros(4,bool), st, ())
    c.control_pose = q.copy()
    c.local_command = build_local_commands(scene, c)
    prepare_gravity(scene, [c], LIMIT)
    enabled = configured(c, (True,.2))
    disabled = configured(c, (False,1.))
    assert disabled.gravity_offset is None and enabled.gravity_offset is not None
    np.testing.assert_array_equal(c.control_pose, q)
    b = LocalEpisode(scene)
    a = LocalEpisode(scene)
    np.testing.assert_array_equal(a.reset(disabled, 0), b.reset(enabled, 0))
    offset = c.gravity_offset[1]
    # 支撑右脚时，支撑反力对膝关节的贡献必须与关节位置雅可比方向相反。
    jac = np.zeros((3,m.nv))
    foot = scene.sites[0]
    point = b.data.site_xpos[foot].copy()
    point[:2] = support(st[1], b.data.site_xpos[scene.sites,:2], b.data.subtree_com[0,:2],
                        b.data.site_xmat[scene.sites].reshape(2,3,3)[:,:2,0])[1][0]
    mj.mj_jac(m,b.data,jac,None,point,m.site_bodyid[foot])
    idx = m.actuator("right_knee").id
    assert (offset[idx]-c.gravity_offset[2,idx])*jac[2,scene.dids[idx]] < 0
    action = np.full(m.nu,.01)
    b.step(action)
    expected = np.clip(q[1,scene.qids]+offset+.002,scene.lower,scene.upper)
    np.testing.assert_allclose(b.target,expected)
    np.testing.assert_allclose(b.previous, .002, atol=1e-8)
    np.testing.assert_array_equal(c.control_pose,q)
    assert not b.data.xfrc_applied.any()
