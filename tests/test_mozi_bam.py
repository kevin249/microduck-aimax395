"""核对 MOZI 官方回放控制器、延迟队列及并行状态隔离。"""
from collections import deque
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

mj = pytest.importorskip("mujoco")
pytest.importorskip("torch")
pytest.importorskip("scipy")

from tiny_sonic.mozi_bam import calibration
from tiny_sonic.mozi_mocap_train import LocalEpisode, Scene
from tiny_sonic.upstream import ROOT, pinned


@pytest.fixture(scope="module")
def upstream():
    root = Path(os.environ.get("MOZI_UPSTREAM", ROOT / ".upstream/mozi_rl"))
    if not root.is_dir():
        pytest.skip("需要固定版本的 MOZI 模型")
    return pinned("mozi_rl", root)


def reset(body):
    q = np.tile(body.scene.model.qpos0, (15, 1))
    q[:, 2] = .30
    clip = SimpleNamespace(qpos=q, qvel=np.zeros((15, 25)), local_command=np.zeros((15, 34)), control_command=None)
    body.reset(clip, 0)


@pytest.mark.parametrize("count", [1, 2, 4, 8])
def test_bam_integration_clock(upstream, count):
    scene = Scene(upstream, actuator="bam", integration_steps=count)
    body = LocalEpisode(scene)
    reset(body)
    assert scene.model.opt.timestep == pytest.approx(.004 / count)
    assert body.drive.dt == pytest.approx(.004)
    for _ in range(5):
        body._step_physics()
    assert body.data.time == pytest.approx(.1)
    assert body.drive.metrics()["samples"] == 25
    assert body.drive.metrics()["mean_delay_ms"] == pytest.approx(24.)
    assert np.isfinite(body.data.qpos).all()


def test_invalid_integration_clock(upstream):
    for count in (0, -1, 3, 2.5, True):
        with pytest.raises(ValueError):
            Scene(upstream, actuator="bam", integration_steps=count)
    with pytest.raises(ValueError):
        Scene(upstream, actuator="position", integration_steps=2)


@pytest.mark.parametrize("mode,lag", [("bam", 6), ("bam-no-delay", 0)])
def test_bam_against_upstream(upstream, mode, lag):
    c = calibration(upstream)
    scene = Scene(upstream, actuator=mode)
    body = LocalEpisode(scene)
    reset(body)
    model, data = c.sim["build_mozi_model"](c.xml, c.params, c.names)
    motor = c.sim["BamM6Hd1910MController"](c.params, c.names, model, data, kp_fw=c.gains,
                                            vin=8., vin_drop_gain=.12, vin_min=7.)
    data.qpos[:] = body.data.qpos
    mj.mj_forward(model, data)
    q = data.qpos[motor.qpos_ids].copy()
    motor.reset(q)
    assert tuple(c.gains) == (8.,) + (10., 10., 10., 16., 20., 14., 16., 14., 14.) * 2
    np.testing.assert_array_equal(scene.lower, model.jnt_range[motor.jnt_ids, 0])
    queue = deque([q] * (lag + 1), maxlen=lag + 1)
    for i in range(12):
        target = np.clip(.15 * np.sin(np.arange(19) + i), scene.lower, scene.upper)
        body.target = target
        body._step_physics()
        for _ in range(5):
            queue.append(target)
            motor.q_target[:] = queue[0]
            motor.update(.004)
            mj.mj_step(model, data)
        np.testing.assert_allclose(body.data.qpos, data.qpos, atol=1e-12, rtol=0.)
        np.testing.assert_allclose(body.data.actuator_force, data.actuator_force, atol=1e-12, rtol=0.)
        np.testing.assert_allclose(body.scene.model.dof_frictionloss, model.dof_frictionloss, atol=1e-12)
    assert body.drive.metrics()["mean_delay_ms"] == pytest.approx(lag * 4)
    assert body.drive.metrics()["samples"] == 60
    assert body.drive.metrics()["min_voltage"] < 8.
    assert not scene.model.dof_frictionloss[scene.dids].any()
    reset(body)
    assert not body.drive.metrics()["samples"]
    assert not body.data.ctrl.any() and not body.scene.model.dof_frictionloss[scene.dids].any()
    assert all(np.array_equal(x, q) for x in body.drive.queue)


def test_bam_flex_independent_environments(upstream):
    scene = Scene(upstream, actuator="bam-random")
    a, b = [LocalEpisode(scene, plastic_flex="soft", flex_seed=17) for _ in range(2)]
    reset(a)
    reset(b)
    assert not np.shares_memory(a.scene.model.dof_frictionloss, b.scene.model.dof_frictionloss)
    for i in range(18):
        a.target = b.target = np.full(19, .1 * np.sin(i))
        a._step_physics()
        if not i:
            assert not b.scene.model.dof_frictionloss[b.scene.dids].any()
        b._step_physics()
        np.testing.assert_array_equal(a.data.qpos, b.data.qpos)
    assert a.drive.metrics() == b.drive.metrics()
    assert 16 <= a.drive.metrics()["mean_delay_ms"] <= 48
    assert a.flex.metrics()["rms_deg"] > 0
    assert a.flex.count == 18 * 5 * 12


def test_start_contact_is_local_and_repeatable(upstream):
    scene = Scene(upstream, actuator="bam", contact_reset=True)
    body = LocalEpisode(scene)
    q = np.tile(scene.model.qpos0, (15, 1))
    q[:, 2] = .18
    clip = SimpleNamespace(qpos=q, qvel=np.zeros((15, 25)), local_command=np.zeros((15, 34)),
                           stance=np.tile([True, True], (15, 1)), control_command=None)
    from tiny_sonic.mozi_contact_reset import sole_jacobian
    body.data.qpos[:] = q[0]
    z, _ = sole_jacobian(body.scene, body.data)
    q[:, 2] += .001 - z.min()
    ref = q.copy()
    for _ in range(2):
        body.reset(clip, 0)
        assert body.reset_metrics["matched"] and body.reset_metrics["contact_match"]
        np.testing.assert_allclose(body.reset_metrics["after_mm"], [-.3, -.3], atol=.05)
        np.testing.assert_array_equal(body.data.qpos[:2], q[0, :2])
        np.testing.assert_array_equal(body.drive.controller.q_target, body.data.qpos[scene.qids])
        np.testing.assert_array_equal(q, ref)
    clip.stance[:] = False
    with pytest.raises(ValueError):
        body.reset(clip, 0)


@pytest.mark.parametrize("actuator,flex", [("bam", "rigid"), ("bam-random", "soft")])
def test_branch_replays_solver_and_queue(upstream, actuator, flex):
    from tiny_sonic.mozi_bam_teacher import fork_episode, balance_candidates, choose_offset, tracking_cost
    from tiny_sonic.mozi_stride_feedback import StrideFeedback

    scene = Scene(upstream, actuator=actuator, leg_command_speed=11.)
    body = LocalEpisode(scene, plastic_flex=flex, flex_seed=311)
    reset(body)
    clip = body.clip
    clip.control_pose = None
    clip.stance = np.ones((15, 2), dtype=bool)
    clip.soft_floor = np.zeros(15, dtype=bool)
    clip.up = np.tile([0., 0., 1.], (15, 1))
    legs = np.array([[scene.model.actuator(f"{side}_{name}").id for name in
                      ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
                     for side in ("right", "left")])
    clip.stance_control = (legs, np.ones(15), np.zeros(15), None)
    clip.braking_weight = np.zeros(15)
    clip.stride_profile = np.tile([.13, .16, 1., .23], (15, 1))
    body.stride_feedback = StrideFeedback()
    for i in range(5):
        body.step(.1 * np.sin(np.arange(19) + i))
        obs = body.observation()
    branch = fork_episode(body)
    assert branch.stride_feedback == body.stride_feedback
    assert branch.stride_feedback is not body.stride_feedback
    assert not np.shares_memory(branch.data.qpos, body.data.qpos)
    assert not np.shares_memory(branch.scene.model.dof_frictionloss, body.scene.model.dof_frictionloss)
    offsets = balance_candidates(body, np.zeros(19))
    assert offsets.shape == (10, 19)
    scores = []
    for action in offsets:
        trial = fork_episode(body)
        score = 0.
        for i in range(4):
            trial.step(action)
            score += (i + 1) * tracking_cost(trial)
        scores.append(score)
    selected = choose_offset(body, obs, lambda x: np.zeros(19), offsets, 4)
    np.testing.assert_array_equal(selected, offsets[np.argmin(scores)])
    for i in range(8):
        command = .12 * np.cos(np.arange(19) + i)
        assert body.step(command) == branch.step(command)
        np.testing.assert_array_equal(body.observation(), branch.observation())
        np.testing.assert_array_equal(body.data.qpos, branch.data.qpos)
        np.testing.assert_array_equal(body.data.qvel, branch.data.qvel)
        np.testing.assert_array_equal(body.drive.queue, branch.drive.queue)
        assert body.drive.metrics() == branch.drive.metrics()
        if body.flex:
            assert body.flex.metrics() == branch.flex.metrics()


def test_clear_start_keeps_input_and_floor_support(upstream):
    from tiny_sonic.mozi_clear_start import body_contacts, clear_start
    from tiny_sonic.mozi_contact_reset import align_start

    scene = Scene(upstream, actuator="bam", contact_reset=True)
    model = scene.model
    data = mj.MjData(model)
    support = np.ones(2, dtype=bool)
    mj.mj_forward(model, data)
    axes = data.xaxis.copy()
    for angle in (.12, .18, .24, .30):
        data.qpos[:] = model.qpos0
        for side, sign in (("right", 1.), ("left", -1.)):
            j = model.joint(f"{side}_hip_roll").id
            data.qpos[model.jnt_qposadr[j]] = np.clip(sign * np.sign(axes[j, 0]) * angle, *model.jnt_range[j])
        from tiny_sonic.mozi_contact_reset import sole_jacobian
        data.qpos[2] -= sole_jacobian(scene, data)[0].min()
        align_start(scene, data, support)
        mj.mj_forward(model, data)
        if body_contacts(scene, data):
            break
    assert body_contacts(scene, data)
    original = data.qpos.copy()
    result, change = clear_start(scene, data, support)
    np.testing.assert_array_equal(data.qpos, original)
    assert change > 0.
    data.qpos[:] = result
    mj.mj_forward(model, data)
    assert not body_contacts(scene, data)
    assert np.all(np.abs(sole_jacobian(scene, data)[0]) < .001)
    assert clear_start(scene, data, support)[1] == 0.


def test_transfer_curve_preloads_without_changing_stance():
    from tiny_sonic.mozi_step_transfer import transfer_curve

    feet = np.ones((120, 2), dtype=bool)
    feet[30:65, 1] = False
    source = feet.copy()
    curve = transfer_curve(feet)
    assert 0 < curve[25] < curve[30] < curve[45] <= 1.
    assert curve[65] > curve[70] > 0.
    np.testing.assert_allclose(transfer_curve(feet[:, ::-1]), -curve)
    np.testing.assert_array_equal(feet, source)
    feet[32] = False
    with pytest.raises(ValueError):
        transfer_curve(feet)


def test_walk_targets_preserve_scoring_and_flat_support(upstream):
    from tiny_sonic.mozi_stance_heading import leg_axes
    from tiny_sonic.mozi_step_transfer import project_walk, walk_targets

    scene = Scene(upstream, actuator="bam")
    model, data = scene.model, mj.MjData(scene.model)
    q = np.tile(model.qpos0, (120, 1))
    q[:, 3:7] = [np.cos(.5), 0., 0., np.sin(.5)]
    legs = leg_axes(model)
    q[:, legs[:, 5]] = [-.18, .18]
    raw = q.copy()
    v = np.zeros((len(q), model.nv))
    feet = np.ones((len(q), 2), dtype=bool)
    np.testing.assert_array_equal(walk_targets(model, q, v, feet), q)
    feet[30:65, 1] = False
    v[20:75, 0] = .1
    r = walk_targets(model, q, v, feet)
    np.testing.assert_array_equal(raw, q)
    upper = np.setdiff1d(np.arange(model.nq), legs.ravel())
    np.testing.assert_array_equal(r[:, upper], q[:, upper])
    np.testing.assert_array_equal(r[75:], q[75:])
    assert r[45, legs[0, 1]] > 0. and r[45, legs[1, 3]] > r[45, legs[0, 3]]
    data.qpos[:] = r[45]
    mj.mj_forward(model, data)
    np.testing.assert_allclose(data.site_xmat[scene.sites, 8], 1., atol=1e-6)
    with pytest.raises(ValueError):
        walk_targets(model, q, v, feet, shift=np.nan)
    with pytest.raises(ValueError):
        project_walk(scene, q, v, feet, blend=-.01)


def test_project_walk_limits_and_stance(upstream):
    from tiny_sonic.mozi_contact_reset import sole_jacobian
    from tiny_sonic.mozi_step_transfer import project_walk

    scene = Scene(upstream, actuator="bam")
    model = scene.model
    q = np.tile(model.qpos0, (80, 1))
    q[:, 2] -= sole_jacobian(scene, mj.MjData(model))[0].min() + .0003
    raw = q.copy()
    v = np.zeros((len(q), model.nv))
    v[:, 0] = .12
    stance = np.ones((len(q), 2), dtype=bool)
    stance[24:55, 1] = False
    result, stats = project_walk(scene, q, v, stance)
    np.testing.assert_array_equal(raw, q)
    assert stats["max_speed"] <= 9.00001 and not stats["stance"] and not stats["swing"]
    assert stats["history"][-1][0] == 0
    np.testing.assert_array_equal(result[:, [0, 1, 3, 4, 5, 6]], raw[:, [0, 1, 3, 4, 5, 6]])
    assert result[40, model.joint("right_hip_roll").qposadr.item()] > .1


def test_stance_heading_is_relative_and_motion_is_preserved(upstream):
    from tiny_sonic.mozi_contact_reset import sole_jacobian
    from tiny_sonic.mozi_stance_heading import foot_inward, project_standing, still_frames

    scene = Scene(upstream, actuator="bam")
    model, data = scene.model, mj.MjData(scene.model)
    q = np.tile(model.qpos0, (110, 1))
    q[:, 2] -= sole_jacobian(scene, data)[0].min() + .0003
    q[:, 3:7] = [np.cos(1.55), 0., 0., np.sin(1.55)]
    for side, sign in (("right", 1.), ("left", -1.)):
        q[:, model.joint(side + "_hip_yaw").qposadr.item()] = sign * .2
    original = q.copy()
    v = np.zeros((len(q), model.nv))
    v[40:80, 0] = .12
    v[80:, 5] = .5
    stance = np.ones((len(q), 2), dtype=bool)
    data.qpos[:] = q[0]
    mj.mj_forward(model, data)
    np.testing.assert_allclose(foot_inward(data, scene.trunk, scene.sites), np.degrees(.2), atol=.01)
    out, mask = project_standing(scene, q, v, stance)
    np.testing.assert_array_equal(mask, np.arange(len(q)) < 40)
    np.testing.assert_array_equal(q, original)
    np.testing.assert_array_equal(out[70:], original[70:])
    np.testing.assert_array_equal(q[:, [0, 1, 3, 4, 5, 6]], out[:, [0, 1, 3, 4, 5, 6]])
    data.qpos[:] = out[15]
    mj.mj_forward(model, data)
    assert np.max(np.abs(foot_inward(data, scene.trunk, scene.sites))) < 1.
    stance[20, 0] = False
    assert not still_frames(v, stance).any()


def test_transfer_targets_and_loaded_knee():
    from tiny_sonic.mozi_transfer_reward import load_targets, transfer_terms

    feet = np.array([[1, 0], [1, 1], [1, 1], [0, 1], [1, 0], [1, 1]], dtype=bool)
    target = load_targets(feet)
    np.testing.assert_allclose(target.sum(axis=1), 1.)
    np.testing.assert_allclose(target[[0, 3, 4, 5]], [[1, 0], [0, 1], [1, 0], [.5, .5]])
    assert .5 < target[1, 1] < target[2, 1] < 1.
    with pytest.raises(ValueError):
        load_targets([[0, 0]])
    load = np.array([0., 1.])
    steady = transfer_terms(load, load, np.zeros(2), 0.)
    assert steady == transfer_terms(load, load, np.array([.3, 0.]), 0.)
    assert steady > transfer_terms(load, load, np.array([0., .3]), 0.)
    assert steady > transfer_terms(load[::-1], load, np.zeros(2), 0.)
    assert steady > transfer_terms(load, load, np.zeros(2), .10)


def test_transfer_reward_cannot_change_rollout(upstream):
    from tiny_sonic.mozi_contact_reset import sole_jacobian
    from tiny_sonic.mozi_mocap_train import Clip, build_local_commands
    from tiny_sonic.mozi_transfer_reward import TransferEpisode, load_targets

    scene = Scene(upstream, actuator="bam-random", contact_reset=True, leg_command_speed=11.)
    q = np.tile(scene.model.qpos0, (31, 1))
    q[:, 2] -= sole_jacobian(scene, mj.MjData(scene.model))[0].min() + .0003
    clip = Clip("transfer", q, np.zeros((len(q), scene.model.nv)), np.tile([0., 0., 1.], (len(q), 1)),
                np.zeros(len(q), dtype=bool), np.ones((len(q), 2), dtype=bool), ())
    clip.local_command = build_local_commands(scene, clip)
    clip.transfer_targets = load_targets(clip.stance)
    bodies = [cls(scene, plastic_flex="soft") for cls in (LocalEpisode, TransferEpisode)]
    np.testing.assert_array_equal(*(body.reset(clip, 0) for body in bodies))
    for training in (False, True, True):
        a, b = (body.step(np.zeros(19), training=training) for body in bodies)
        assert a[1:] == b[1:] and a[1] is None
        assert (a[0] != b[0]) == training
        np.testing.assert_array_equal(*(body.observation() for body in bodies))
        np.testing.assert_array_equal(*(body.data.qpos for body in bodies))


def test_crouch_preserves_heading_and_source(upstream):
    from tiny_sonic.mozi_contact_reset import sole_jacobian
    from tiny_sonic.mozi_self_collision import prepare_crouch

    scene = Scene(upstream, actuator="bam")
    model = scene.model
    data = mj.MjData(model)
    q = np.tile(model.qpos0, (9, 1))
    knees = [model.joint(f"{side}_knee").qposadr.item() for side in ("right", "left")]
    q[:, knees] = 2.2
    original = q.copy()
    stance = np.ones((len(q), 2), dtype=bool)
    targets = prepare_crouch(scene, q, stance)
    np.testing.assert_array_equal(q, original)
    np.testing.assert_array_equal(targets[:, [0, 1, 3, 4, 5, 6]], original[:, [0, 1, 3, 4, 5, 6]])
    np.testing.assert_allclose(targets[:, knees], 1.9)
    data.qpos[:] = targets[0]
    np.testing.assert_allclose(sole_jacobian(scene, data)[0].mean(), -.0003, atol=1e-9)
    stance[0] = False
    with pytest.raises(ValueError):
        prepare_crouch(scene, q, stance)


def test_continuous_clearance_and_control_reset(upstream, tmp_path):
    from tiny_sonic.mozi_contact_reset import sole_jacobian
    from tiny_sonic.mozi_mocap_train import Clip, build_local_commands
    from tiny_sonic.mozi_self_collision import repair, scan
    from tiny_sonic.mozi_sole_targets import attach, digest

    scene = Scene(upstream, actuator="bam", contact_reset=True, leg_command_speed=11.)
    model = scene.model
    data = mj.MjData(model)
    q = np.tile(model.qpos0, (31, 1))
    q[:, 2] -= sole_jacobian(scene, data)[0].min()
    stance = np.ones((len(q), 2), dtype=bool)
    for side, sign in (("right", 1.), ("left", -1.)):
        q[8:21, model.joint(f"{side}_hip_roll").qposadr.item()] = sign * .26
    original = q.copy()
    assert scan(scene, q).max() > .001
    targets, stats = repair(scene, q, stance)
    assert not stats["swing"] and not stats["stance"] and stats["max_speed"] <= 9. + 1e-8
    assert scan(scene, targets).max() == 0
    np.testing.assert_array_equal(original, q)
    clip = Clip("test", q, np.zeros((len(q), 25)), np.tile([0., 0., 1.], (len(q), 1)),
                np.zeros(len(q), dtype=bool), stance, ())
    clip.local_command = build_local_commands(scene, clip)
    refs = tmp_path / "refs"
    refs.mkdir()
    src = refs / "test.npz"
    np.savez(src, qpos=q)
    np.savez(tmp_path / src.name, targets=targets, source=digest(src))
    attach(tmp_path, refs, [clip], scene, reset_from_targets=True)
    body = LocalEpisode(scene)
    for tick in (0, 8, 15, len(q) - 1):
        body.reset(clip, tick)
        np.testing.assert_array_equal(body.data.qpos, targets[tick])
        np.testing.assert_array_equal(body.feet_on_floor, stance[tick])
    np.testing.assert_array_equal(clip.qpos, original)
    targets[0, 0] += .1
    np.savez(tmp_path / src.name, targets=targets, source=digest(src))
    with pytest.raises(ValueError):
        attach(tmp_path, refs, [clip], scene, reset_from_targets=True)


def test_projected_control_does_not_change_scoring(upstream, tmp_path):
    from tiny_sonic.mozi_contact_reset import sole_jacobian
    from tiny_sonic.mozi_mocap_train import Clip, build_local_commands
    from tiny_sonic.mozi_sole_targets import project, attach, digest

    scene = Scene(upstream)
    poses = np.tile(scene.model.qpos0, (15, 1))
    data = mj.MjData(scene.model)
    data.qpos[:] = poses[0]
    h, _ = sole_jacobian(scene, data)
    poses[:, 2] += .001 - h.min()
    stance = np.tile([True, False], (15, 1))
    stance[6:9] = True
    stance[9:] = [False, True]
    original = poses.copy()
    clip = Clip("test", poses, np.zeros((15, 25)), np.tile([0., 0., 1.], (15, 1)),
                np.zeros(15, dtype=bool), stance, ())
    clip.local_command = build_local_commands(scene, clip)
    raw_command = clip.local_command.copy()
    projected, stats = project(scene, poses, stance)
    assert stats["after"]["swing_below_floor"] == 0
    refs = tmp_path / "refs"
    refs.mkdir()
    src = refs / "test.npz"
    np.savez(src, qpos=poses)
    np.savez(tmp_path / src.name, source=digest(src), targets=projected)
    attach(tmp_path, refs, [clip], scene)
    a = LocalEpisode(scene)
    a.reset(clip, 0)
    a.step(np.zeros(19))
    np.testing.assert_allclose(a.target, projected[1, scene.qids], atol=1e-7)
    np.testing.assert_array_equal(clip.qpos, original)
    np.testing.assert_array_equal(clip.local_command, raw_command)
    assert not np.array_equal(clip.control_command, raw_command)
    np.savez(src, qpos=poses + .001)
    with pytest.raises(ValueError):
        attach(tmp_path, refs, [clip], scene)

    # 扰动两个髋关节，令某一帧快于舵机上限，检查限速后仍满足足底接触。
    fast = original.copy()
    for name in ("right_hip_pitch", "left_hip_pitch"):
        joint = scene.model.joint(name)
        fast[5, joint.qposadr.item()] = joint.range.max()
    limited, stats = project(scene, fast, stance, leg_speed=9.)
    assert stats["input_leg_speed_max_rad_s"] > 9.
    assert stats["output_leg_speed_max_rad_s"] <= 9. + 1e-8
    assert stats["after"]["swing_below_floor"] == 0
    np.testing.assert_array_equal(limited[:, [0, 1, 3, 4, 5, 6]], fast[:, [0, 1, 3, 4, 5, 6]])

    capped = LocalEpisode(Scene(upstream, actuator="bam", leg_command_speed=11.))
    capped.reset(clip, 0)
    previous = capped.target.copy()
    _, _, metrics = capped.step(np.full(19, .6))
    assert metrics is not None
    assert capped.command_slew_samples > 0
    assert capped.command_speed_peak == pytest.approx(11.)
    assert np.max(np.abs(capped.target[capped.scene.leg_actuators] -
                         previous[capped.scene.leg_actuators])) <= 11. / 50 + 1e-8
