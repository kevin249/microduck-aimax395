"""摆动期奖励的接触边界与物理隔离。"""
import os
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from tiny_sonic.mozi_swing_reward import SwingEpisode, clearance_term, spacing_term, swing_weights
from tiny_sonic.mozi_swing_reward import inward_cost, posture_term, prepare_posture
from tiny_sonic.mozi_transfer_reward import TransferEpisode, load_targets
from tiny_sonic.mozi_mocap_train import Clip, Scene, build_local_commands
from tiny_sonic.mozi_contact_reset import sole_jacobian
from tiny_sonic.upstream import pinned, ROOT


def test_posture_limits():
    assert inward_cost([2., 3.]) == inward_cost([-7., -5.]) == 0.
    assert inward_cost([6., -6.]) == inward_cost([-6., 6.]) > 0.
    assert posture_term(0., True) > posture_term(.012, True) == posture_term(-.012, True)
    assert posture_term(0., True, np.zeros(3)) > posture_term(0., True, np.array([.15, 0., 0.]))
    assert posture_term(0., False, np.zeros(3)) < 0.


def test_phase_and_direction():
    st = np.ones((50, 2), dtype=bool)
    assert not swing_weights(st).any()
    st[10:30, 1] = False
    w = swing_weights(st)
    assert not w[:, 0].any() and w[20, 1, 0] == 1 and w[30, 1, 0] == 0
    assert w[30, 1, 1] == 1 and w[29, 1, 1] == w[31, 1, 1]
    np.testing.assert_array_equal(w[:, ::-1], swing_weights(st[:, ::-1]))
    assert clearance_term(.012, False, True) == clearance_term(.08, False, True)
    assert clearance_term(.006, False, True) > clearance_term(0, True, True)
    assert clearance_term(.02, False, False) < 0
    assert spacing_term(-.1, -.1) > spacing_term(.1, -.1)
    st[13, 0] = False
    with pytest.raises(ValueError):
        swing_weights(st)


@pytest.mark.parametrize("training", [True, False])
def test_swing_reward_is_training_only(training):
    up = Path(os.environ.get("MOZI_UPSTREAM", ROOT / ".upstream/mozi_rl"))
    if not up.exists():
        pytest.skip("未安装 MOZI 模型")
    scene = Scene(pinned("mozi_rl", up), actuator="bam", contact_reset=True, leg_command_speed=11.)
    q = np.tile(scene.model.qpos0, (42, 1))
    q[:, 2] -= sole_jacobian(scene, mj.MjData(scene.model))[0].min() + .0003
    st = np.ones((len(q), 2), dtype=bool)
    st[3:15, 0] = False
    clip = Clip("swing", q, np.zeros((len(q), scene.model.nv)), np.tile([0., 0., 1.], (len(q), 1)),
                np.zeros(len(q), bool), st, ())
    clip.local_command = build_local_commands(scene, clip)
    clip.transfer_targets = load_targets(st)
    clip.swing_weights = swing_weights(st)
    agents = [TransferEpisode(scene), SwingEpisode(scene), SwingEpisode(scene, stride=True)]
    with pytest.raises(ValueError):
        prepare_posture(clip)
    clip.control_pose = q.copy()
    prepare_posture(clip)
    assert not clip.still[9] and clip.still[-1]
    agents.extend(SwingEpisode(scene, posture=k) for k in ("height", "support"))
    initial = [e.reset(clip, 0) for e in agents]
    np.testing.assert_array_equal(initial[0], initial[2])
    rewards = []
    for _ in range(20):
        steps = [e.step(np.zeros(19), training=training) for e in agents]
        assert all(s[1:] == steps[0][1:] for s in steps)
        obs = [e.observation() for e in agents]
        for k in range(1, len(agents)):
            np.testing.assert_array_equal(obs[0], obs[k])
            np.testing.assert_array_equal(agents[0].data.qpos, agents[k].data.qpos)
        rewards.append([x[0] for x in steps])
    a, b, c, d, e = np.array(rewards).T
    assert bool(np.any(c != d)) == training
    assert bool(np.any(d != e)) == training
    assert bool(np.any(a != b)) == training
    assert bool(np.any(b != c)) == training
