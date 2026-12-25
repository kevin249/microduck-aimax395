"""载荷回归与动态前馈的控制契约和换脚回归测试。"""
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("torch")
from tiny_sonic.mozi_gravity import LoadBlend, DynamicGravity, checkpoint_load_model, configured, dynamic_gain
from tiny_sonic.mozi_mocap_train import Clip, Scene, LocalEpisode, build_local_commands
from tiny_sonic.mozi_virtual_contact import (ContactModel, LoadModel, MODEL_SHAPES,
                                            JOINT_NAMES, HISTORY_LAGS)


def test_transition_is_continuous_and_unloading_fades():
    filt = LoadBlend()
    history = np.array([filt.step(np.array(loads)) for loads in [[1.,0.]]*12+[[0.,1.]]*12])
    np.testing.assert_allclose(history.sum(axis=1), 1.)
    assert np.max(abs(np.diff(history, axis=0))) <= .200001
    assert history[11,0] > .99 and history[-1,1] > .99
    for _ in range(6):
        filt.step(np.zeros(2))
    assert filt.strength == 0.
    assert np.isfinite(filt.step(np.array([np.nan,0.]))).all()


@pytest.fixture()
def model(tmp_path):
    path = tmp_path/"load.npz"
    width = MODEL_SHAPES[0][0]
    weights = {}
    for i,(a,b) in enumerate(MODEL_SHAPES):
        weights[f"weight_{i}"] = np.zeros((a,b))
        weights[f"bias_{i}"] = np.zeros(b)
    weights["bias_2"] = np.array([0.,-20.])
    np.savez(path, schema=2, joint_names=JOINT_NAMES, history_lags=HISTORY_LAGS,
             center=np.zeros(width), scale=np.ones(width), **weights)
    with pytest.raises(ValueError):
        ContactModel.load(path)
    return LoadModel.load(path)


def test_model_identity_and_residual(model):
    state = {"training_actuator": {"dynamic_gain": .25}}
    assert dynamic_gain(state) == .25
    assert dynamic_gain({}) == 1.
    for gain in (np.nan, 0., -1., 1.1, 1.):
        with pytest.raises(ValueError):
            dynamic_gain(state, gain)
    assert checkpoint_load_model({}, model) is None
    cfg = dict(dynamic_gravity=True, load_model_sha256=model.digest, gravity_compensation=True,
               contact_observation="virtual", residual_scale=1.)
    assert checkpoint_load_model(dict(training_actuator=cfg), model) is model
    for bad in [dict(load_model_sha256="bad"), dict(residual_scale=.2), dict(contact_observation="truth")]:
        with pytest.raises(ValueError):
            checkpoint_load_model(dict(training_actuator=cfg | bad), model)
    with pytest.raises(ValueError):
        configured(None, (True,.2), model)


def test_dynamic_command_is_causal_and_resets(model):
    up = Path(os.environ.get("MOZI_UPSTREAM", ".upstream/mozi_rl")).resolve()
    if not (up/"model/mjcf/robot_moziv1.1.xml").exists():
        pytest.skip("需要固定版本 MOZI 模型")
    scene = Scene(up, actuator="bam-random", leg_command_speed=11.)
    m = scene.model
    q = np.tile(m.qpos0, (10,1))
    q[:,2] = .205
    for side in ["right","left"]:
        for name,v in [("hip_pitch",-.25),("knee",.5),("ankle_pitch",-.25)]:
            q[:,m.joint(side+"_"+name).qposadr.item()] = v
    stance = np.tile([False,True], (10,1))
    c = Clip("站立", q, np.zeros((10,m.nv)),np.tile([0.,0.,1.],(10,1)),np.zeros(10,bool),stance,())
    c.local_command = build_local_commands(scene,c)
    c.gravity_offset = np.ones((len(q),m.nu))
    clip = configured(c, (True,1.), model)
    assert clip.gravity_offset is None
    b = LocalEpisode(scene)
    b.reset(clip,0)
    ctl = b.dynamic_gravity
    gain = ctl.gain.copy()
    delta = ctl.step(b, q[1]).copy()
    first = delta.copy()
    assert .5 < ctl.shares[0] <= .701
    assert 0. < abs(delta).max() <= DynamicGravity.max_step
    np.testing.assert_array_equal(ctl.step(b,q[1]),delta)
    action = np.full(m.nu,.015)
    b.step(action)
    np.testing.assert_allclose(b.target, np.clip(q[1,scene.qids]+delta+action,scene.lower,scene.upper))
    np.testing.assert_allclose(b.previous, action)
    for _ in range(5):
        b.step(action)
        assert np.max(abs(ctl.offset-delta)) <= DynamicGravity.max_step+1.e-8
        delta = ctl.offset.copy()
    assert ctl.shares[0]>.97
    b.reset(configured(c,(True,1.),model,.25),0)
    assert b.dynamic_gravity.strength == .25
    limited = b.dynamic_gravity.step(b, q[1]).copy()
    assert abs(limited).max() <= .025
    free = abs(first) < .025
    np.testing.assert_allclose(limited[free], first[free]*.25, atol=1.e-9)
    b.reset(clip,0)
    assert not b.dynamic_gravity.offset.any() and b.dynamic_gravity.tick is None
    np.testing.assert_array_equal(b.dynamic_gravity.gain, gain)
    b.reset(configured(c,(False,1.)),0)
    assert b.dynamic_gravity is None
