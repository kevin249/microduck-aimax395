"""验证换脚预览不改变原始评分、端点和非速度指令。"""
from types import SimpleNamespace

import numpy as np
import pytest

from tiny_sonic.mozi_transfer_preview import preview_command, reward_trajectory, transfer_path


def example():
    xy = np.zeros((40, 2))
    xy[11:] = [.03, -.01]
    xy[14:] += [.02, .01]
    stance = np.ones_like(xy, dtype=bool)
    stance[:11, 0] = False
    stance[14:, 1] = False
    return xy, stance


def test_spread_two_switches():
    xy, st = example()
    path = transfer_path(xy, st, 4)
    assert np.max(np.linalg.norm(np.diff(path, axis=0), axis=1)) < .015
    np.testing.assert_array_equal(path[:7], xy[:7])
    np.testing.assert_array_equal(path[18:], xy[18:])
    np.testing.assert_allclose(np.diff(path, axis=0).sum(0), [.05, 0.], atol=1.e-12)
    np.testing.assert_allclose(transfer_path(xy[::-1], st[::-1], 4), path[::-1], atol=1.e-12)


def test_unchanged_motion_and_boundaries():
    xy, st = example()
    np.testing.assert_array_equal(transfer_path(xy, np.ones_like(st)), xy)
    uniform = np.arange(40)[:, None] * np.array([[.02, .01]])
    np.testing.assert_allclose(transfer_path(uniform, st), uniform, atol=1.e-14)
    st[0] = st[-1] = [True, True]
    xy[0] = [-.01, .0]
    xy[-1] = [.06, 0.]
    np.testing.assert_array_equal(transfer_path(xy, st)[[0, -1]], xy[[0, -1]])


def test_lateral_direction_and_frozen_score():
    xy, st = example()
    poses = np.zeros((40, 26))
    poses[:, :2] = xy
    poses[:, [3, 6]] = np.sqrt(.5)
    command = np.zeros((40, 34), dtype=np.float32)
    clip = SimpleNamespace(control_pose=poses, control_command=command, stance=st)
    out = preview_command(clip, 4)
    d = np.gradient(transfer_path(xy, st, 4) - xy, .02, axis=0)
    np.testing.assert_allclose(out[:, 19:21], np.c_[d[:, 1], -d[:, 0]], atol=1.e-7)
    assert not command.any() and not out[:, :19].any() and not out[:, 21:].any()
    np.testing.assert_array_equal(poses[:, :2], xy)


def test_bad_input():
    xy, st = example()
    with pytest.raises(ValueError):
        transfer_path(xy, st, 0)
    st[2] = False
    with pytest.raises(ValueError):
        transfer_path(xy, st)


def test_training_path_and_preview_use_same_velocity_without_editing_reset():
    xy, st = example()
    q = np.zeros((len(st), 26))
    q[:, :2] = xy
    q[:, 3] = 1.
    v = np.gradient(xy, .02, axis=0)
    cmd = np.zeros((len(st), 34))
    cmd[:, 19:21] = v
    clip = SimpleNamespace(qpos=q, qvel=v, control_pose=q.copy(), control_command=cmd,
                           local_command=cmd, stance=st)
    clip.control_command = preview_command(clip, 4)
    pose = reward_trajectory(clip, 4)
    np.testing.assert_allclose(np.gradient(pose[:, :2], .02, axis=0),
                               clip.control_command[:, 19:21], atol=1.e-12)
    np.testing.assert_array_equal(clip.qpos[:, :2], xy)
    np.testing.assert_array_equal(clip.qvel, np.gradient(xy, .02, axis=0))
    np.testing.assert_array_equal(clip.local_command[:, 19:21], v)
    np.testing.assert_array_equal(pose[:, 2:], q[:, 2:7])
    assert not np.shares_memory(pose, q)
    clip.control_pose[0, 0] += .01
    with pytest.raises(ValueError):
        reward_trajectory(clip, 4)


def test_held_out_scoring_ignores_training_path():
    from tiny_sonic.mozi_mocap_train import Clip, LocalEpisode
    q = np.zeros((3, 26))
    clip = Clip("test", q, None, None, None, None, ())
    clip.local_command = np.zeros((3, 34))
    clip.control_command = clip.local_command.copy()
    clip.control_command[:, 19] = .25
    assert np.shares_memory(clip.progress_target(1), q)
    clip.reward_pose = q[:, :7].copy()
    clip.reward_pose[:, 0] = .03
    scene = SimpleNamespace(trunk=0, sites=[0, 1])
    data = SimpleNamespace(xmat=np.eye(3).reshape(1, 9), qvel=np.zeros(6), qpos=q[1], site_xpos=np.zeros((2, 3)))
    body = SimpleNamespace(scene=scene, data=data, clip=clip, tick=1)
    assert LocalEpisode.local_errors(body, training=True) == (.25, 0., 0.)
    assert LocalEpisode.local_errors(body) == (0., 0., 0.)
    assert clip.progress_target(1)[0] == .03 and q[1, 0] == 0.
