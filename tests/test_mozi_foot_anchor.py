"""平地支撑脚的方向、角度环绕、静止与换脚约束。"""
import numpy as np
import pytest
from tiny_sonic.mozi_foot_anchor import _contact_offsets, anchor_targets


def test_contact_axes_and_yaw_wrap():
    pos = np.array([[0., 0.], [.018, .012], [.08, 0.], [.16, 0.], [.17, 0.]])
    yaw = np.array([3.13, -3.13, 0., 1., 1.])
    mask = np.array([True, True, False, True, True])
    delta = _contact_offsets(pos, yaw, np.full(5, np.pi / 2), mask, [1., 0., 1.])
    np.testing.assert_allclose(delta[:, 0], 0., atol=1.e-12)
    np.testing.assert_allclose(delta[:, 1], [.006, -.006, 0., 0., 0.], atol=1.e-12)
    np.testing.assert_allclose(delta[:, 2], [np.pi - 3.13, 3.13 - np.pi, 0., 0., 0.])


def test_drift_reduced_with_heading_and_quiet_unchanged():
    import os
    from pathlib import Path
    import mujoco as mj
    from tiny_sonic.mozi_mocap_train import Scene
    from tiny_sonic.mozi_contact_reset import sole_jacobian
    from tiny_sonic.upstream import pinned, ROOT
    from tiny_sonic.mozi_foot_anchor import project_anchored
    up = Path(os.environ.get("MOZI_UPSTREAM", ROOT / ".upstream/mozi_rl"))
    if not up.exists():
        pytest.skip("未安装 MOZI 模型")
    scene = Scene(pinned("mozi_rl", up), actuator="bam")
    model = scene.model
    data = mj.MjData(model)
    q = np.tile(model.qpos0, (80, 1))
    q[:, 2] -= sole_jacobian(scene, data)[0].min() + .0003
    q[:, 3:7] = [np.cos(.6), 0., 0., np.sin(.6)]
    v = np.zeros((len(q), model.nv))
    v[30:, :2] = .05 * np.array([np.cos(1.2), np.sin(1.2)])
    q[:, :2] += np.cumsum(v[:, :2], axis=0) / 50
    feet = np.ones((len(q), 2), dtype=bool)
    original = q.copy()
    opts = dict(forward=.85, lateral=.5, yaw=.5)
    r = anchor_targets(scene, q, v, feet, **opts)
    np.testing.assert_array_equal(q, original)
    np.testing.assert_array_equal(q[:30], r[:30])
    np.testing.assert_array_equal(q[:, :7], r[:, :7])
    def drift(poses):
        sites = []
        for pose in poses[45:75]:
            data.qpos[:] = pose
            mj.mj_kinematics(model, data)
            sites.append(data.site_xpos[scene.sites, :2].copy())
        return np.linalg.norm(np.diff(sites, axis=0), axis=2).mean()
    assert drift(r) < .45 * drift(q)
    result, stats = project_anchored(scene, q, v, feet, **opts)
    assert drift(result) < .6 * drift(q)
    assert not stats["stance"] and stats["max_speed"] <= 9.00001
    feet[0] = False
    with pytest.raises(ValueError):
        anchor_targets(scene, q, v, feet, **opts)
    with pytest.raises(ValueError):
        anchor_targets(scene, q, v, ~feet, forward=np.nan, lateral=0., yaw=0.)
