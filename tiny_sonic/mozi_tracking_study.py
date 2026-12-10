"""Freeze short held-out windows and compare MOZI controllers without root assistance."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from .mozi_mocap_reference import CONTROL_HZ
from .mozi_mocap_train import (CONTACT_OBS, LIMIT, LOCAL_LAYOUT, LOCAL_OBS, OBS, STANCE_LAYOUT,
                               Agent, Episode, LocalEpisode, Scene, load_clips, prepare_local_commands)
from .mozi_walk_reference import _spans
from .upstream import pinned


TICKS = 200
PHASES = ("walk", "stop", "turn")
GATES = dict(speed_m_s=.12, yaw_rad_s=.65, feet_m=.055, joint_rad=.35,
             route_mean_m=.12, relative_walk_speed=.55, relative_turn_yaw=.60,
             stop_speed_m_s=.08)


def choose_windows(clip):
    smooth = gaussian_filter1d(clip.qvel[:, :2], 10., axis=0)
    speed = np.linalg.norm(smooth, axis=1)
    yaw = gaussian_filter1d(clip.qvel[:, 5], 8.)
    pace = ((speed > .10) & (np.abs(yaw) < .45)).astype(float)
    # Inputs around phase transitions remain available to the policy from the original clip.
    usable = slice(None, len(speed) - TICKS)
    walk = np.convolve(pace, np.ones(TICKS), mode="valid")[usable] / TICKS
    turn = np.abs(np.convolve(yaw, np.ones(TICKS), mode="valid")[usable]) / CONTROL_HZ
    stop = np.zeros_like(walk)
    stop_eval_ticks = {}
    for first, end in _spans((speed < .045) & (np.abs(yaw) < .25)):
        start = int(first) - 60
        if start >= 0 and start < len(stop) and end - first >= 30:
            if np.max(speed[max(0, first - 60):first]) > .10:
                stop[start] = min(int(end), start + TICKS + 1) - int(first)
                stop_eval_ticks[start] = [int(first), min(int(end), start + TICKS + 1)]
    for phase, score, threshold in (("walk", walk, .6), ("stop", stop, 30.), ("turn", turn, .9)):
        chosen = []
        for start in np.argsort(-score, kind="stable"):
            if score[start] < threshold:
                break
            if all(abs(start - old) >= TICKS for old in chosen):
                chosen.append(int(start))
                yield dict(clip=clip.name, phase=phase, start=int(start), stop=int(start + TICKS),
                           stop_interval=stop_eval_ticks.get(int(start)) if phase == "stop" else None)
                if len(chosen) == 2:
                    break


def freeze(train_clips, holdout_clips, train_digest, holdout_digest, path):
    prefix = lambda clip: clip.name.partition("_")[0]
    training = {prefix(clip) for clip in train_clips}
    held = {prefix(clip) for clip in holdout_clips}
    if training & held:
        raise ValueError("training and holdout share motion takes")
    windows = [case for clip in holdout_clips for case in choose_windows(clip)]
    for phase in PHASES:
        if not any(case["phase"] == phase for case in windows):
            raise ValueError(f"holdout has no suitable {phase} windows")
    data = dict(train_digest=train_digest, holdout_digest=holdout_digest, seed=42, horizon_ticks=TICKS,
                train_clips=[c.name for c in train_clips], holdout_clips=[c.name for c in holdout_clips],
                gates=GATES, windows=windows)
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    with path.open("x", encoding="utf-8") as file:
        file.write(payload)
    print(json.dumps({phase: sum(w["phase"] == phase for w in windows) for phase in PHASES}), flush=True)


_state = None


def _init(upstream, clips, checkpoints):
    global _state
    agents = {}
    for name, checkpoint in checkpoints.items():
        local = checkpoint["layout"] == LOCAL_LAYOUT
        actor = Agent(LOCAL_OBS if local else OBS + CONTACT_OBS).eval()
        actor.load_state_dict(checkpoint["agent"])
        agents[name] = (actor, local)
    _state = (Scene(upstream), {clip.name: clip for clip in clips}, agents)


@torch.inference_mode()
def _rollout(case):
    scene, clips, agents = _state
    clip = clips[case["clip"]]
    start, stop, phase = case["start"], case["stop"], case["phase"]
    results = {}
    for name, (agent, local) in agents.items():
        body = LocalEpisode(scene) if local else Episode(scene)
        obs = body.reset(clip, start)
        first_fall = first_drift = None
        total = np.zeros(5)
        stop_speeds = []
        numeric = False
        while body.tick < stop:
            action = LIMIT * agent.actor(torch.from_numpy(obs)).tanh().numpy()
            _, error, stats = body.step(action)
            if stats is None:
                numeric = True
                break
            duration = (body.tick - start) / CONTROL_HZ
            if first_fall is None and error == "unexpected_fall":
                first_fall = duration
            if first_drift is None and body.drift_streak >= 10:
                first_drift = duration
            root, joint, _ = stats
            total += np.r_[body.local_errors(), root, joint]
            if case["stop_interval"] is not None:
                a, b = case["stop_interval"]
                if a <= body.tick < b:
                    stop_speeds.append(np.linalg.norm(body.data.qvel[:2]))
            obs = body.observation()
        steps = body.tick - start - int(numeric)
        means = total / max(1, steps)
        expected = clip.local_command[start + 1:stop + 1]
        speed_gate = GATES["speed_m_s"]
        yaw_gate = GATES["yaw_rad_s"]
        if phase == "walk":
            desired = np.linalg.norm(expected[:, 19:21], axis=1).mean()
            speed_gate = min(speed_gate, max(.045, GATES["relative_walk_speed"] * desired))
        elif phase == "turn":
            desired = np.abs(expected[:, 21]).mean()
            yaw_gate = min(yaw_gate, max(.22, GATES["relative_turn_yaw"] * desired))
        safe = not numeric and first_fall is None
        stop_speed = float(np.mean(stop_speeds)) if stop_speeds else None
        stop_pass = phase != "stop" or (stop_speed is not None and stop_speed <= GATES["stop_speed_m_s"])
        local_pass = (safe and means[0] <= speed_gate and means[1] <= yaw_gate and means[2] <= GATES["feet_m"]
                      and means[4] ** .5 <= GATES["joint_rad"] and stop_pass)
        route_pass = (safe and first_drift is None and means[3] <= GATES["route_mean_m"]
                      and means[4] ** .5 <= GATES["joint_rad"])
        results[name] = dict(no_fall=bool(safe), local_pass=bool(local_pass), route_pass=bool(route_pass),
                             numeric=numeric, first_fall_s=first_fall, first_drift_s=first_drift,
                             simulated_s=steps / CONTROL_HZ, local_speed_mae=float(means[0]),
                             yaw_rate_mae=float(means[1]), feet_mae_m=float(means[2]), route_mae_m=float(means[3]),
                             joint_rmse_rad=float(means[4] ** .5), stop_speed_mae=stop_speed)
    return dict(**case, modes=results)


def summarize(results, labels):
    groups = {}
    for phase in (*PHASES, "all"):
        windows = [row for row in results if phase == "all" or row["phase"] == phase]
        groups[phase] = dict(windows=len(windows), modes={})
        for label in labels:
            values = [r["modes"][label] for r in windows]
            groups[phase]["modes"][label] = dict(
                **{key: sum(v[key] for v in values) for key in ("no_fall", "local_pass", "route_pass", "numeric")},
                median_survival_s=float(np.median([v["first_fall_s"] if v["first_fall_s"] is not None
                                                   else v["simulated_s"] for v in values])),
                mean_local_speed_mae=float(np.mean([v["local_speed_mae"] for v in values])),
                mean_route_mae_m=float(np.mean([v["route_mae_m"] for v in values])),
            )
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "evaluate"))
    parser.add_argument("train_refs", type=Path)
    parser.add_argument("holdout_refs", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--checkpoint", type=Path, nargs="+")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    train_clips, train_digest = load_clips(args.train_refs, 9)
    clips, holdout_digest = load_clips(args.holdout_refs, 3)
    if args.mode == "freeze":
        freeze(train_clips, clips, train_digest, holdout_digest, args.manifest)
        return
    if args.upstream is None or not args.checkpoint or args.report is None:
        parser.error("evaluate requires --upstream, --checkpoint, and --report")
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    if (manifest["train_digest"], manifest["holdout_digest"], manifest["gates"]) != (
            train_digest, holdout_digest, GATES):
        raise ValueError("reference library or gates differ from the frozen study")
    pairs = {}
    for path in args.checkpoint:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["clips_sha256"] != train_digest or state["seed"] != manifest["seed"]
                or state["layout"] not in (STANCE_LAYOUT, LOCAL_LAYOUT)):
            raise ValueError(f"checkpoint not from the proposed training split and seed: {path}")
        pairs[path.stem] = state
    budgets = {name: state["envs"] * state["horizon"] * state["updates"] for name, state in pairs.items()}
    if len(set(budgets.values())) != 1:
        raise ValueError("checkpoints do not share a simulation sample budget")
    upstream = pinned("mozi_rl", args.upstream)
    prepare_local_commands(upstream, clips)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                             initargs=(upstream, clips, pairs)) as pool:
        results = list(pool.map(_rollout, manifest["windows"]))
    summary = summarize(results, pairs)
    report = dict(manifest_sha256=sha256(raw).hexdigest(), budgets=budgets, summary=summary, windows=results)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
