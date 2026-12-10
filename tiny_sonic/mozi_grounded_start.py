"""Build a contact-consistent slow start and replay it on the frozen study windows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .mozi_mocap import _sole, _sole_height
from .mozi_mocap_reference import CONTROL_HZ
from .mozi_mocap_train import (LIMIT, LocalEpisode, build_local_commands, load_clips,
                               prepare_local_commands)
from .mozi_start_study import _init, _measure, _normal_load
from .mozi_tracking_study import GATES
from .mozi_walk_reference import LEG_JOINTS
from .upstream import pinned


SIDES = ("right", "left")
BLEND_TICKS = 20


def grounded_pose(scene, pose, support):
    """Flatten the intended support foot, clear the swing foot and center the static COM."""
    model = scene.model
    data = mj.MjData(model)
    soles = tuple(_sole(model, side) for side in SIDES)
    data.qpos[:] = model.qpos0
    mj.mj_kinematics(model, data)
    floor_to_site = np.array([data.site_xpos[site, 2] - _sole_height(data, (sole,))
                              for site, sole in zip(scene.sites, soles, strict=True)])
    data.qpos[:] = pose
    mj.mj_kinematics(model, data)
    targets = data.site_xpos[scene.sites].copy()
    heading = data.xmat[scene.trunk].reshape(3, 3)[:, 0]
    yaw = float(np.arctan2(heading[1], heading[0]))
    upright = Rotation.from_euler("z", yaw)
    foot_axes = data.site_xmat[scene.sites].reshape(2, 3, 3)
    foot_yaw = np.arctan2(foot_axes[:, 1, 0], foot_axes[:, 0, 0])
    relative = np.arctan2(np.sin(foot_yaw - yaw), np.cos(foot_yaw - yaw))
    orientation = Rotation.from_euler("z", (yaw + np.clip(relative, -.40, .40))[:, None]).as_matrix()
    targets[:, 2] = floor_to_site + np.where(support, -.0007, .024)
    centers = np.array([data.geom_xpos[geom, :2] for geom in scene.feet])
    com_target = centers[support].mean(axis=0)

    qpos = pose.copy()
    qpos[3:7] = upright.as_quat(scalar_first=True)
    ids = [model.joint(f"{side}_{joint}").id for side in SIDES for joint in LEG_JOINTS]
    qids = np.r_[:3, model.jnt_qposadr[ids]]
    dofs = np.r_[:3, model.jnt_dofadr[ids]]
    limits = model.jnt_range[ids]
    lower = np.r_[[-np.inf, -np.inf, .145], limits[:, 0]]
    upper = np.r_[[np.inf, np.inf, .206], limits[:, 1]]
    prior = qpos[qids].copy()
    reg = np.r_[[.012, .012, .024], [.0007] * 12]
    jac = np.empty((14, len(dofs)))
    error = np.empty(14)
    linear = np.zeros((3, model.nv))
    angular = np.zeros((3, model.nv))
    cap = np.r_[[.02] * 3, [.24] * 12]
    for _ in range(30):
        data.qpos[:] = qpos
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        for i, site in enumerate(scene.sites):
            mj.mj_jacSite(model, data, linear, angular, site)
            actual = data.site_xmat[site].reshape(3, 3)
            align_error = .5 * np.cross(actual.T, orientation[i].T).sum(axis=0)
            xyz = slice(6 * i, 6 * i + 3)
            rot = slice(6 * i + 3, 6 * i + 6)
            weight = 1.7 if support[i] else .8
            jac[xyz], error[xyz] = weight * linear[:, dofs], weight * (targets[i] - data.site_xpos[site])
            jac[rot], error[rot] = .09 * angular[:, dofs], .09 * align_error
        mj.mj_jacSubtreeCom(model, data, linear, scene.trunk)
        jac[12:] = .75 * linear[:2, dofs]
        error[12:] = .75 * (com_target - data.subtree_com[scene.trunk, :2])
        change = np.linalg.solve(jac.T @ jac + np.diag(reg + .0005), jac.T @ error + reg * (prior - qpos[qids]))
        update = np.clip(qpos[qids] + np.clip(change, -cap, cap), lower, upper)
        if np.max(np.abs(update - qpos[qids])) < .0002:
            break
        qpos[qids] = update
    data.qpos[:] = qpos
    mj.mj_kinematics(model, data)
    height = min(_sole_height(data, (sole,)) for sole, chosen in zip(soles, support, strict=True) if chosen)
    qpos[2] += np.clip(-.0007 - height, -.012, .012)
    return qpos


def startup_reference(scene, clip, start):
    """Blend a feasible first pose into the existing reference at the original clock rate."""
    pose = grounded_pose(scene, clip.qpos[start], clip.stance[start])
    end = min(start + BLEND_TICKS + 1, len(clip.qpos))
    base = clip.qpos[start:end].astype(np.float64)
    target = base.copy()
    elapsed = np.arange(len(base)) / BLEND_TICKS
    fade = 1. - (3. - 2. * elapsed) * elapsed**2
    target[:, :3] += fade[:, None] * (pose[:3] - base[0, :3])
    ref = Rotation.from_quat(base[:, 3:7], scalar_first=True)
    offset = Rotation.from_quat(pose[3:7], scalar_first=True) * ref[0].inv()
    rot = Rotation.from_rotvec(fade[:, None] * offset.as_rotvec()) * ref
    target[:, 3:7] = rot.as_quat(scalar_first=True)
    target[:, 7:] = np.clip(base[:, 7:] + fade[:, None] * (pose[7:] - base[0, 7:]),
                            scene.model.jnt_range[1:, 0], scene.model.jnt_range[1:, 1])
    linear = np.gradient(target[:, np.r_[:3, 7:26]], 1 / CONTROL_HZ, axis=0)
    omega = (rot[:-1].inv() * rot[1:]).as_rotvec() * CONTROL_HZ
    vel_block = np.c_[linear[:, :3], np.vstack([omega, omega[-1]]), linear[:, 3:]]
    poses, vel, up, cmd = clip.qpos.copy(), clip.qvel.copy(), clip.up.copy(), clip.local_command.copy()
    poses[start:end], vel[start:end], up[start:end] = target, vel_block, rot.as_matrix()[:, 2, :]
    # Leave the first unmodified boundary derivative in place.
    vel[end - 1] = clip.qvel[end - 1]
    segment = replace(clip, qpos=poses[start:end], qvel=vel[start:end], up=up[start:end],
                      stance=clip.stance[start:end])
    cmd[start:end] = build_local_commands(scene, segment)
    return replace(clip, qpos=poses, qvel=vel, up=up, local_command=cmd)


def _reset_grounded(body, clip, start):
    body.reset(clip, start)
    body.data.qvel[:] = 0.
    mj.mj_forward(body.scene.model, body.data)
    body.feet_on_floor, _ = body.floor_contacts()
    body.history.clear()
    return body.observation()


def _score(scene, actor, original, case, repair, evidence, episode_cls=LocalEpisode, action_fn=None):
    start, stop = case["start"], case["stop"]
    clip = startup_reference(scene, original, start) if repair else original
    body = episode_cls(scene)
    obs = _reset_grounded(body, clip, start) if repair else body.reset(clip, start)
    soles = tuple(_sole(scene.model, side) for side in SIDES)
    initial = _measure(scene, body, soles)
    poses = [body.data.qpos.copy()]
    totals = np.zeros(5)
    stop_speed = []
    first_fall = first_route = None
    falls = drift = 0
    numeric = False
    loaded_feet = [_normal_load(scene, body)]
    for t in range(start + 1, stop + 1):
        action = (LIMIT * actor.actor(torch.from_numpy(obs)).tanh().numpy()
                  if action_fn is None else action_fn(body, obs))
        _, _, stats = body.step(action)
        if stats is None:
            numeric = True
            break
        loaded_feet.append(_normal_load(scene, body))
        # Score against the unmodified held-out reference, including the first 0.4 s.
        reference = original.qpos[t]
        distance = np.linalg.norm(body.data.qpos[:3] - reference[:3])
        q_error = np.mean((body.data.qpos[scene.qids] - reference[scene.qids]) ** 2)
        up = body.data.xmat[scene.trunk, 6:9]
        down = (stats[2] or body.data.qpos[2] < max(.09, reference[2] - .08)
                or (up[2] < .45 and original.up[t, 2] > .62))
        falls = falls + 1 if down else 0
        drift = drift + 1 if distance > .30 else 0
        if first_fall is None and falls >= 6:
            first_fall = (t - start) / CONTROL_HZ
        if first_route is None and drift >= 10:
            first_route = (t - start) / CONTROL_HZ
        body.clip = original
        totals += np.r_[body.local_errors(), distance, q_error]
        body.clip = clip
        if case["stop_interval"]:
            a, b = case["stop_interval"]
            if a <= t < b:
                stop_speed.append(np.linalg.norm(body.data.qvel[:2]))
        if evidence:
            poses.append(body.data.qpos.copy())
        obs = body.observation()
    steps = body.tick - start - int(numeric)
    means = totals / max(1, steps)
    safe = not numeric and first_fall is None
    target = original.local_command[start + 1:stop + 1]
    speed_gate, yaw_gate = GATES["speed_m_s"], GATES["yaw_rad_s"]
    if case["phase"] == "walk":
        desired = np.linalg.norm(target[:, 19:21], axis=1).mean()
        speed_gate = min(speed_gate, max(.045, GATES["relative_walk_speed"] * desired))
    elif case["phase"] == "turn":
        yaw_gate = min(yaw_gate, max(.22, GATES["relative_turn_yaw"] * np.abs(target[:, 21]).mean()))
    stop_pass = (case["phase"] != "stop" or
                 (stop_speed and np.mean(stop_speed) <= GATES["stop_speed_m_s"]))
    local_pass = (safe and means[0] <= speed_gate and means[1] <= yaw_gate and means[2] <= GATES["feet_m"]
                  and means[4] ** .5 <= GATES["joint_rad"] and stop_pass)
    route_pass = (safe and first_route is None and means[3] <= GATES["route_mean_m"]
                  and means[4] ** .5 <= GATES["joint_rad"])
    actual = np.asarray(loaded_feet) >= .05 * scene.model.body_mass.sum() * 9.81
    expected = original.stance[start:start + len(actual)]
    before_down = (max(1, round(first_fall * CONTROL_HZ) - 5) if first_fall is not None else len(actual))
    early = expected[:before_down]
    nominal_loaded = float(np.sum(early & actual[:before_down]) / early.sum())
    transfers = np.argwhere(expected[1:] & ~expected[:-1])
    first_transfer = None
    if len(transfers):
        tick, foot = map(int, transfers[0])
        tick += 1
        actual_ticks = np.flatnonzero(actual[tick:, foot])
        loaded_tick = tick + int(actual_ticks[0]) if len(actual_ticks) else None
        first_transfer = dict(expected_s=tick / CONTROL_HZ,
                              loaded_s=loaded_tick / CONTROL_HZ if loaded_tick is not None else None,
                              loaded_before_fall=(loaded_tick is not None and loaded_tick < before_down))
    result = dict(initial=initial, first_fall_s=first_fall, first_drift_s=first_route,
                  seconds=steps / CONTROL_HZ, numeric=numeric, no_fall=bool(safe),
                  local_pass=bool(local_pass), route_pass=bool(route_pass),
                  local_speed_mae=float(means[0]), yaw_rate_mae=float(means[1]),
                  feet_mae_m=float(means[2]), route_mae_m=float(means[3]),
                  joint_rmse_rad=float(means[4] ** .5), speed_gate_m_s=float(speed_gate),
                  yaw_gate_rad_s=float(yaw_gate), stop_speed_m_s=float(np.mean(stop_speed)) if stop_speed else None,
                  prefall_stance_load=nominal_loaded, first_transfer=first_transfer)
    return result, np.asarray(poses)


@torch.inference_mode()
def _evaluate(case):
    # Import the initialized worker state after ProcessPoolExecutor calls _init.
    from .mozi_start_study import _state
    scene, clips, actor = _state
    clip = clips[case["clip"]]
    before, old = _score(scene, actor, clip, case, False, True)
    # Only walking receives the change. Replay all other windows unchanged.
    after, new = _score(scene, actor, clip, case, case["phase"] == "walk", True)
    return dict(**case, before=before, after=after), (clip.qpos[case["start"]:case["stop"] + 1], old, new)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_refs", type=Path)
    parser.add_argument("holdout_refs", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("ab_report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    _, digest = load_clips(args.train_refs, 9)
    clips, held = load_clips(args.holdout_refs, 3)
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    original = json.loads(args.ab_report.read_text(encoding="utf-8"))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (digest, held, sha256(raw).hexdigest(), digest) != (
            manifest["train_digest"], manifest["holdout_digest"], original["manifest_sha256"],
            checkpoint["clips_sha256"]):
        raise ValueError("reference split, checkpoint or frozen evaluation protocol differs")
    upstream = pinned("mozi_rl", args.upstream)
    prepare_local_commands(upstream, clips)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                             initargs=(upstream, clips, checkpoint["agent"])) as pool:
        records = list(pool.map(_evaluate, manifest["windows"]))
    for (record, _), old in zip(records, original["windows"], strict=True):
        if record["before"]["first_fall_s"] != old["modes"]["b"]["first_fall_s"]:
            raise RuntimeError("unmodified replay did not match the frozen B evaluation")
    groups = {}
    for phase in ("walk", "stop", "turn", "all"):
        windows = [row for row, _ in records if phase in ("all", row["phase"])]
        groups[phase] = {key: dict(
            windows=len(windows), matches_at_start=sum(r[key]["initial"]["stance"] == r[key]["initial"]["contact"]
                                                     for r in windows),
            no_fall=sum(r[key]["no_fall"] for r in windows), local_pass=sum(r[key]["local_pass"] for r in windows),
            route_pass=sum(r[key]["route_pass"] for r in windows),
            median_first_fall_or_end=float(np.median([
                r[key]["first_fall_s"] if r[key]["first_fall_s"] is not None else r[key]["seconds"]
                for r in windows])),
        ) for key in ("before", "after")}
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(manifest_sha256=sha256(raw).hexdigest(), blend_s=BLEND_TICKS / CONTROL_HZ,
                  groups=groups, windows=[row for row, _ in records])
    (args.output / "startup-verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    walk = [(row, traces) for row, traces in records if row["phase"] == "walk"]
    ranked = sorted(walk, key=lambda item:
                    (item[0]["after"]["first_fall_s"] or item[0]["after"]["seconds"])
                    - (item[0]["before"]["first_fall_s"] or item[0]["before"]["seconds"]))
    arrays, events = {}, {}
    for row, traces in (ranked[-1], ranked[0]):
        name = f'{row["clip"]} {row["start"] / CONTROL_HZ:.2f}s'
        for label, trace in zip(("reference", "baseline", "policy"), traces, strict=True):
            arrays[f"{name}_{label}"] = trace
        events[name] = {label: dict(first_fall_s=row[key]["first_fall_s"],
                                    first=[row[key]["first_drift_s"], "tracking_loss"]
                                    if row[key]["first_drift_s"] is not None else None)
                        for label, key in (("baseline", "before"), ("policy", "after"))}
    np.savez_compressed(args.output / "review-traces.npz", **arrays)
    (args.output / "review-events.json").write_text(json.dumps(events, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(groups), flush=True)


if __name__ == "__main__":
    main()
