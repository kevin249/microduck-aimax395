"""Diagnose MOZI startup using matched reset, support timing, and servo interventions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from .mozi_mocap import _sole, _sole_height
from .mozi_mocap_reference import CONTROL_HZ
from .mozi_mocap_train import (LIMIT, LOCAL_LAYOUT, LOCAL_OBS, Agent, LocalEpisode, Scene, load_clips,
                               prepare_local_commands)
from .upstream import pinned


VARIANTS = ("original", "zero_root_velocity", "ground_pose", "delay_first_transfer", "double_torque", "faster_servo")
_state = None


def _init(upstream, clips, state):
    global _state
    actor = Agent(LOCAL_OBS).eval()
    actor.load_state_dict(state)
    _state = (Scene(upstream), {clip.name: clip for clip in clips}, actor)


def _delayed_transfer(clip, start, stop):
    changes = np.flatnonzero(np.any(clip.stance[start + 1:stop + 1]
                                   != clip.stance[start:stop], axis=1))
    if not len(changes):
        return clip, stop, None
    at = start + int(changes[0])
    count = 6
    indices = np.r_[np.arange(at + 1), np.full(count, at), np.arange(at + 1, len(clip.qpos))]
    updated = replace(clip, qpos=clip.qpos[indices], qvel=clip.qvel[indices], up=clip.up[indices],
                      soft_floor=clip.soft_floor[indices], stance=clip.stance[indices],
                      local_command=clip.local_command[indices])
    return updated, stop + count, at + 1 - start


def _normal_load(scene, body):
    data, model = body.data, scene.model
    loads = np.zeros(2)
    force = np.zeros(6)
    for i, c in enumerate(data.contact):
        if c.geom1 in scene.support_geoms:
            other = c.geom2
        elif c.geom2 in scene.support_geoms:
            other = c.geom1
        else:
            continue
        if other in scene.feet:
            mj.mj_contactForce(model, data, i, force)
            loads[scene.feet.index(other)] += abs(force[0] * c.frame[2])
    return loads


def _measure(scene, body, soles):
    data = body.data
    loaded = _normal_load(scene, body)
    stance = body.clip.stance[body.tick]
    act_limit = scene.model.actuator_forcerange[:, 1]
    return dict(stance=stance.tolist(), contact=body.feet_on_floor.tolist(),
                load_n=loaded.tolist(), sole_z_m=[_sole_height(data, (s,)) for s in soles],
                root_height_m=float(data.qpos[2]),
                root_speed_m_s=float(np.linalg.norm(data.qvel[:2])),
                tilt_deg=float(np.degrees(np.arccos(np.clip(data.xmat[scene.trunk, 8], -1., 1.)))),
                joint_cmd_mae_rad=float(np.mean(np.abs(data.ctrl - data.qpos[scene.qids]))),
                joint_cmd_max_rad=float(np.max(np.abs(data.ctrl - data.qpos[scene.qids]))),
                max_abs_torque_nm=float(np.max(np.abs(data.actuator_force))),
                capped_joints=int(np.count_nonzero(np.abs(data.actuator_force) >= .995 * act_limit)))


def _run(scene, clip, actor, start, stop, name, record=False, trace=False):
    model = scene.model
    torque = model.actuator_forcerange.copy()
    gain, bias = model.actuator_gainprm.copy(), model.actuator_biasprm.copy()
    delay_at = None
    if name == "delay_first_transfer":
        clip, stop, delay_at = _delayed_transfer(clip, start, stop)
    soles = tuple(_sole(model, side) for side in ("right", "left"))
    body = LocalEpisode(scene)
    try:
        if name == "double_torque":
            model.actuator_forcerange[:] = torque * 2.
        elif name == "faster_servo":
            model.actuator_gainprm[:, 0] *= 1.8
            model.actuator_biasprm[:, 1] *= 1.8
            model.actuator_biasprm[:, 2] *= 1.35
        obs = body.reset(clip, start)
        if name == "zero_root_velocity":
            body.data.qvel[:6] = 0.
        elif name == "ground_pose":
            heights = np.array([_sole_height(body.data, (sole,)) for sole in soles])
            target = np.min(heights[clip.stance[start]])
            body.data.qpos[2] += np.clip(-.0005 - target, -.012, .012)
        if name in ("zero_root_velocity", "ground_pose"):
            mj.mj_forward(model, body.data)
            body.feet_on_floor, _ = body.floor_contacts()
            body.history.clear()
            obs = body.observation()
        timeline = [_measure(scene, body, soles)]
        poses = [body.data.qpos.copy()]
        first_fall = first_route = None
        numeric = False
        while body.tick < stop:
            action = LIMIT * actor.actor(torch.from_numpy(obs)).tanh().numpy()
            _, reason, stats = body.step(action)
            elapsed = body.tick - start
            if stats is None:
                numeric = True
                break
            if first_fall is None and reason == "unexpected_fall":
                first_fall = elapsed
            if first_route is None and body.drift_streak >= 10:
                first_route = elapsed
            timeline.append(_measure(scene, body, soles))
            if record:
                poses.append(body.data.qpos.copy())
            obs = body.observation()
        # Use the first of the six down ticks as onset, instead of including
        # already-fallen samples in the torque and contact statistics.
        end = max(1, first_fall - 5) if first_fall is not None else len(timeline)
        early = timeline[:end]
        expected = np.array([row["stance"] for row in early])
        contacts = np.array([row["contact"] for row in early])
        loaded = np.array([row["load_n"] for row in early]) >= .05 * model.body_mass.sum() * 9.81
        desired = np.array([row["stance"] for row in timeline])
        actual_load = np.array([row["load_n"] for row in timeline])
        weight_threshold = .05 * model.body_mass.sum() * 9.81
        switch = None
        changes = [(int(t), int(f)) for t, f in np.argwhere(desired[1:] & ~desired[:-1])]
        if changes:
            when, foot = changes[0]
            when += 1
            loaded_frames = np.flatnonzero(actual_load[when:, foot] >= weight_threshold)
            switch = dict(foot=("right", "left")[foot], expected_s=when / CONTROL_HZ,
                          loaded_s=(when + int(loaded_frames[0])) / CONTROL_HZ if len(loaded_frames) else None,
                          loaded_before_fall=bool(len(loaded_frames) and when + loaded_frames[0] < end))
        result = dict(
            first_fall_s=first_fall / CONTROL_HZ if first_fall is not None else None,
            first_route_s=first_route / CONTROL_HZ if first_route is not None else None,
            # Map the fall back to source phase so the inserted hold earns no extra survival credit.
            source_fall_s=(first_fall - (min(6, max(0, first_fall - delay_at + 1))
                                          if delay_at is not None else 0)) / CONTROL_HZ
            if first_fall is not None else None,
            ran_seconds=(len(timeline) - 1) / CONTROL_HZ, numeric=numeric,
            initial=timeline[0], first_transfer=switch,
            prefall_stance_contact=float(np.sum(expected & contacts) / expected.sum()),
            prefall_stance_load=float(np.sum(expected & loaded) / expected.sum()),
            prefall_servo_mae=float(np.mean([row["joint_cmd_mae_rad"] for row in early])),
            prefall_servo_saturation_frames=float(np.mean([row["capped_joints"] > 0 for row in early])),
            prefall_peak_torque_nm=max(row["max_abs_torque_nm"] for row in early),
        )
        if record or trace:
            result["trace"] = timeline
        if record:
            result["poses"] = poses
        return result
    finally:
        model.actuator_forcerange[:] = torque
        model.actuator_gainprm[:] = gain
        model.actuator_biasprm[:] = bias


@torch.inference_mode()
def _diagnose(case, trace=False):
    scene, clips, actor = _state
    clip = clips[case["clip"]]
    runs = {v: _run(scene, clip, actor, case["start"], case["stop"], v,
                    trace=trace and case["phase"] == "walk") for v in VARIANTS}
    return dict(**case, diagnostics=runs)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("train_refs", type=Path)
    cli.add_argument("holdout_refs", type=Path)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("ab_report", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--upstream", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--walk-trace", action="store_true", help="include per-tick walking diagnostics")
    args = cli.parse_args()
    _, train_digest = load_clips(args.train_refs, 9)
    clips, holdout_digest = load_clips(args.holdout_refs, 3)
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    baseline = json.loads(args.ab_report.read_text(encoding="utf-8"))
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if (manifest["train_digest"], manifest["holdout_digest"], baseline["manifest_sha256"],
            state["clips_sha256"], state["layout"]) != (
                train_digest, holdout_digest, sha256(raw).hexdigest(), train_digest, LOCAL_LAYOUT):
        raise ValueError("checkpoints or evaluation data do not match the frozen study")
    upstream = pinned("mozi_rl", args.upstream)
    prepare_local_commands(upstream, clips)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                             initargs=(upstream, clips, state["agent"])) as pool:
        results = list(pool.map(_diagnose, manifest["windows"], [args.walk_trace] * len(manifest["windows"])))
    for observed, original in zip(results, baseline["windows"], strict=True):
        if observed["diagnostics"]["original"]["first_fall_s"] != original["modes"]["b"]["first_fall_s"]:
            raise RuntimeError("original controller falls at a different time from the frozen report")
    args.out.write_text(json.dumps(dict(windows=results), indent=2) + "\n", encoding="utf-8")
    for phase in ("walk", "stop", "turn", "all"):
        group = [r for r in results if phase == "all" or r["phase"] == phase]
        print(phase, {v: round(float(np.median([r["diagnostics"][v]["source_fall_s"]
                                                 or r["diagnostics"][v]["ran_seconds"] for r in group])), 3)
                      for v in VARIANTS}, flush=True)


if __name__ == "__main__":
    main()
