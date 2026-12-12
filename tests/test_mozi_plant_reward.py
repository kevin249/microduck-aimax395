"""验证承重脚约束和步幅奖励，确认控制回放不随训练打分改变。"""
import os
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from tiny_sonic.mozi_contact_reset import sole_jacobian
from tiny_sonic.mozi_mocap_train import Clip, Scene, build_local_commands
from tiny_sonic.mozi_plant_reward import PlantEpisode, plant_term
from tiny_sonic.mozi_swing_reward import SwingEpisode, swing_weights
from tiny_sonic.mozi_transfer_reward import load_targets
from tiny_sonic.upstream import ROOT, pinned


def test_loaded_spin():
    target = (.2, 0., 0.)
    def score(actual, spin, load):
        return plant_term(actual, target, spin, load)
    good = score(target, [0., 4.], [1., 0.])
    assert good == score(target, [4., 0.], [0., 1.])
    assert good > score(target, [4., 0.], [1., 0.])
    assert good > score(target, [0., 0.], [0., 0.])
    assert good > score((0., 0., 0.), [0., 0.], [.5, .5])
    assert good > score((.2, 0., 1.3), [0., 0.], [.5, .5])
    assert good > score((1., 0., 0.), [0., 0.], [.5, .5])
    assert plant_term(target, (0., 0., 0.), [0., 0.], [.5, .5]) == 0.
    assert plant_term(target, (.2, 0., -2.), [1., 1.], [.5, .5]) == 0.


@pytest.mark.parametrize("training", [True, False])
def test_only_training_score_changes(training):
    path = Path(os.environ.get("MOZI_UPSTREAM", ROOT / ".upstream/mozi_rl"))
    if not path.exists():
        pytest.skip("未安装 MOZI 模型")
    scene = Scene(pinned("mozi_rl", path), actuator="bam", contact_reset=True, leg_command_speed=11.)
    q = np.tile(scene.model.qpos0, (42, 1))
    q[:, 2] -= sole_jacobian(scene, mj.MjData(scene.model))[0].min() + .0003
    q[:, 0] += np.arange(len(q)) * .004
    st = np.ones((len(q), 2), dtype=bool)
    clip = Clip("walk", q, np.zeros((len(q), scene.model.nv)), np.tile([0., 0., 1.], (len(q), 1)),
                np.zeros(len(q), bool), st, ())
    clip.local_command = build_local_commands(scene, clip)
    clip.transfer_targets = load_targets(st)
    clip.swing_weights = swing_weights(st)
    base, trial = [cls(scene, stride=True) for cls in (SwingEpisode, PlantEpisode)]
    for start in [0, 16]:
        np.testing.assert_array_equal(base.reset(clip, start), trial.reset(clip, start))
        different = []
        for _ in range(8):
            a, b = [body.step(np.zeros(19), training=training) for body in (base, trial)]
            assert a[1:] == b[1:]
            np.testing.assert_array_equal(base.observation(), trial.observation())
            np.testing.assert_array_equal(base.data.qpos, trial.data.qpos)
            different.append(a[0] != b[0])
        assert not any(different[:4])
        assert any(different[4:]) == training
