"""Train a contact-load-aware MOZI tracker and evaluate the original frozen windows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import traceback

import numpy as np
import torch

from .mozi_grounded_start import _reset_grounded, _score, startup_reference
from .mozi_mocap_train import (LIMIT, LOCAL_LAYOUT, LOCAL_OBS, Agent, LocalEpisode, ParallelEnv,
                               Scene, load_clips, prepare_local_commands)
from .mozi_start_study import _normal_load
from .mozi_tracking_study import GATES
from .train import train
from .upstream import pinned


LAYOUT = "mozi-lafan1-load-v1"
OBS = LOCAL_OBS + 12


class SupportRewardEpisode(LocalEpisode):
    """Use support forces for training while retaining the local actor observation."""

    def __init__(self, scene, **kwargs):
        super().__init__(scene, **kwargs)
        self.weight = scene.model.body_mass.sum() * abs(scene.model.opt.gravity[2])
        self.load_state = None

    def reset(self, clip, start, rng=None):
        self.load_state = None
        return super().reset(clip, start, rng)

    def _support_state(self):
        frame = self.data.xmat[self.scene.trunk].reshape(3, 3)
        com = self.data.subtree_com[self.scene.trunk]
        height = max(.09, float(com[2]))
        capture = com.copy()
        capture[:2] += self.data.qvel[:2] * np.sqrt(height / 9.81)
        # Capture point in each foot's axes. The policy sees whether the loaded
        # foot can still support the current horizontal velocity.
        offsets = self.data.site_xpos[self.scene.sites] - capture
        foot_frames = self.data.site_xmat[self.scene.sites].reshape(2, 3, 3)
        relative = np.einsum("fji,fj->fi", foot_frames, offsets)[:, :2]
        return _normal_load(self.scene, self) / self.weight, relative, frame, offsets[:, :2]

    def step(self, action, assistance=0., training=False):
        reward, failure, stats = super().step(action, assistance, training)
        if stats is None or failure is not None:
            return reward, failure, stats
        force, _, _, rel = self._support_state()
        support = self.clip.stance[self.tick]
        planned_force = float(force[support].sum())
        undesired_force = float(force[~support].sum())
        # Demand weight on the planned support without making two-foot
        # transfers a discontinuous equal-force constraint.
        support_reward = np.clip(planned_force, 0., .8) - .22 * min(undesired_force, 1.)
        # Keep the capture point near a loaded stance foot, or the line
        # between the two stance feet during double support.
        a, b = rel[support][0], rel[support][-1]
        segment = b - a
        u = np.clip(-a @ segment / max(segment @ segment, 1e-8), 0., 1.)
        capture_error = np.linalg.norm(a + u * segment)
        balance_reward = np.exp(-150 * max(0., capture_error - .035) ** 2)
        return float(reward + .58 * support_reward + .42 * balance_reward), failure, stats


class LoadEpisode(SupportRewardEpisode):
    def observation(self):
        local = super().observation()
        self.load_state = self._support_state()
        force, relative, frame, _ = self.load_state
        stance = self.clip.stance
        t = self.tick
        next_support = stance[min(t + 5, len(stance) - 1)]
        load = np.clip(force * 1.5, 0., 4.)
        center = (self.data.subtree_com[self.scene.trunk] - self.data.qpos[:3]) @ frame
        extra = np.r_[load, relative.ravel() / .10, next_support, center / .10,
                      np.clip(force.sum(), 0., 3.)]
        return np.r_[local, np.clip(extra, -8., 8.)].astype(np.float32)


def _crop(clip, start, stop):
    return replace(clip, qpos=clip.qpos[start:stop], qvel=clip.qvel[start:stop],
                   up=clip.up[start:stop], soft_floor=clip.soft_floor[start:stop],
                   stance=clip.stance[start:stop], local_command=clip.local_command[start:stop])


def _caches(upstream, clips, seed, episode_ticks):
    rng = np.random.default_rng(seed)
    scene = Scene(upstream)
    caches = []
    for clip in clips:
        step = min(episode_ticks + 13, len(clip.qpos))
        available = np.arange(len(clip.qpos) - step + 1)
        starts = set(int(x) for x in rng.choice(available, size=min(24, len(available)), replace=False))
        for phase in clip.phase_starts:
            usable = phase[phase < len(available)]
            if len(usable):
                for t in rng.choice(usable, size=min(20, len(usable)), replace=False):
                    starts.add(max(0, int(t) - int(rng.integers(0, 18))))
        cached = tuple(startup_reference(scene, _crop(clip, start, start + step), 0)
                       for start in sorted(starts))
        if not cached:
            raise ValueError(f"no grounded start candidates for {clip.name}")
        caches.append((clip, cached))
    return caches


def _worker(conn, upstream, caches, count, seed, episode_ticks, _local):
    try:
        rng = np.random.default_rng(seed)
        scene = Scene(upstream)
        bodies = [LoadEpisode(scene) for _ in range(count)]
        limits = np.zeros(count, dtype=int)
        order = iter(())

        def reset(i):
            nonlocal order
            index = next(order, None)
            if index is None:
                order = iter(rng.permutation(len(caches)))
                index = next(order)
            source, grounded = caches[index]
            if rng.random() < .85:
                clip = grounded[rng.integers(len(grounded))]
                limits[i] = min(len(clip.qpos) - 1, episode_ticks)
                obs = _reset_grounded(bodies[i], clip, 0)
            else:
                clip = source
                start = int(rng.integers(0, max(1, len(clip.qpos) - episode_ticks)))
                limits[i] = min(len(clip.qpos) - 1, start + episode_ticks)
                obs = bodies[i].reset(clip, start, rng)
            return obs

        conn.send(np.stack([reset(i) for i in range(count)]))
        while (packet := conn.recv()) is not None:
            actions, guidance = packet
            rows, rewards, done = [], [], []
            for i, body in enumerate(bodies):
                reward, failure, _ = body.step(actions[i], guidance, training=True)
                ended = failure is not None or body.tick >= limits[i]
                rows.append(reset(i) if ended else body.observation())
                rewards.append(reward)
                done.append(ended)
            conn.send((np.stack(rows), np.array(rewards, dtype=np.float32), np.array(done)))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        conn.send(traceback.format_exc())
    finally:
        conn.close()


def _bootstrap(source, digest, output):
    checkpoint = torch.load(source, weights_only=True, map_location="cpu")
    if (checkpoint["layout"], checkpoint["clips_sha256"]) != (LOCAL_LAYOUT, digest):
        raise ValueError("warm start must be the local tracker from the identical training library")
    state = dict(checkpoint["agent"])
    for name in ("actor.0.weight", "critic.0.weight"):
        tensor = state[name]
        if tensor.shape[1] != LOCAL_OBS:
            raise ValueError("unexpected source observation width")
        state[name] = torch.cat([tensor, tensor.new_zeros(tensor.shape[0], OBS - LOCAL_OBS)], dim=1)
    state["log_std"] = torch.maximum(state["log_std"], torch.full_like(state["log_std"], -1.85))
    torch.save(dict(layout=LAYOUT, clips_sha256=digest, agent=state), output)


_evaluation = None


def _eval_init(upstream, clips, before, candidate):
    global _evaluation
    a, c = Agent(LOCAL_OBS).eval(), Agent(OBS).eval()
    a.load_state_dict(before)
    c.load_state_dict(candidate)
    _evaluation = Scene(upstream), {clip.name: clip for clip in clips}, a, c


@torch.inference_mode()
def _eval(case):
    scene, clips, a, c = _evaluation
    clip = clips[case["clip"]]
    raw, _ = _score(scene, a, clip, case, False, False)
    before, old = _score(scene, a, clip, case, True, True)
    candidate, new = _score(scene, c, clip, case, True, True, episode_cls=LoadEpisode)
    return dict(**case, raw=raw, before=before, after=candidate), (clip.qpos[case["start"]:case["stop"] + 1], old, new)


def _summary(records):
    output = {}
    for phase in ("walk", "stop", "turn", "all"):
        rows = [row for row, _ in records if phase in ("all", row["phase"])]
        output[phase] = dict(windows=len(rows))
        for key in ("raw", "before", "after"):
            output[phase][key] = dict(
                contacts_at_start=sum(row[key]["initial"]["contact"] == row[key]["initial"]["stance"] for row in rows),
                no_fall=sum(row[key]["no_fall"] for row in rows),
                local_pass=sum(row[key]["local_pass"] for row in rows),
                route_pass=sum(row[key]["route_pass"] for row in rows),
                numerical=sum(row[key]["numeric"] for row in rows),
                median_survival_s=float(np.median([row[key]["first_fall_s"] or row[key]["seconds"] for row in rows])),
                median_planned_load=float(np.median([row[key]["prefall_stance_load"] for row in rows])),
            )
    return output


def _outputs(out, records, report):
    out.mkdir(parents=True, exist_ok=True)
    (out / "load-evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    def delta(item):
        row = item[0]
        return ((row["after"]["first_fall_s"] or row["after"]["seconds"])
                - (row["before"]["first_fall_s"] or row["before"]["seconds"]))
    ordered = sorted(records, key=delta)
    arrays, events = {}, {}
    for row, traces in (ordered[-1], ordered[0]):
        name = f'{row["clip"]} {row["start"] / 50:.2f}s'
        for label, trace in zip(("reference", "baseline", "policy"), traces, strict=True):
            arrays[f"{name}_{label}"] = trace
        events[name] = {key: dict(first_fall_s=row[stage]["first_fall_s"],
                                  first=[row[stage]["first_drift_s"], "tracking_loss"]
                                  if row[stage]["first_drift_s"] is not None else None)
                        for key, stage in (("baseline", "before"), ("policy", "after"))}
    np.savez_compressed(out / "review-traces.npz", **arrays)
    (out / "review-events.json").write_text(json.dumps(events, indent=2) + "\n", encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("train", "evaluate"))
    cli.add_argument("train_refs", type=Path)
    cli.add_argument("baseline", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--upstream", type=Path, required=True)
    cli.add_argument("--holdout-refs", type=Path)
    cli.add_argument("--manifest", type=Path)
    cli.add_argument("--ab-report", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--per-worker", type=int, default=8)
    cli.add_argument("--updates", type=int, default=360)
    cli.add_argument("--guide-updates", type=int, default=80)
    cli.add_argument("--horizon", type=int, default=48)
    cli.add_argument("--episode-ticks", type=int, default=250)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    upstream = pinned("mozi_rl", args.upstream)
    clips, digest = load_clips(args.train_refs, 9)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.mode == "train":
        if args.resume != args.checkpoint.exists() or not 0 <= args.guide_updates < args.updates:
            cli.error("use a new checkpoint or --resume; leave some updates without guidance")
        prepare_local_commands(upstream, clips)
        cached = _caches(upstream, clips, args.seed, args.episode_ticks)
        print(f"grounded starts={sum(len(rows) for _, rows in cached)}", flush=True)
        boot = args.checkpoint.with_suffix(".init.pt")
        if not args.resume:
            _bootstrap(args.baseline, digest, boot)
        env = ParallelEnv(upstream, cached, args.workers, args.per_worker, args.seed, args.episode_ticks,
                          args.guide_updates * args.horizon, local=True, worker_fn=_worker)
        try:
            train(env, (), args.checkpoint, updates=args.updates, horizon=args.horizon, minibatch=512,
                  lr=2e-4, seed=args.seed, agent_factory=partial(Agent, OBS), action_limit=LIMIT,
                  layout=LAYOUT, fingerprint=digest, init=None if args.resume else boot,
                  resume=args.checkpoint if args.resume else None)
        finally:
            env.close()
    else:
        if not all((args.holdout_refs, args.manifest, args.ab_report, args.output)):
            cli.error("evaluate requires --holdout-refs, --manifest, --ab-report and --output")
        clips, holdout = load_clips(args.holdout_refs, 3)
        raw = args.manifest.read_bytes()
        manifest = json.loads(raw)
        old_report = json.loads(args.ab_report.read_text(encoding="utf-8"))
        base, candidate = (torch.load(path, weights_only=True, map_location="cpu")
                           for path in (args.baseline, args.checkpoint))
        want = (digest, holdout, sha256(raw).hexdigest(), LOCAL_LAYOUT, LAYOUT, digest, digest, GATES)
        actual = (manifest["train_digest"], manifest["holdout_digest"], old_report["manifest_sha256"],
                  base["layout"], candidate["layout"], base["clips_sha256"], candidate["clips_sha256"],
                  manifest["gates"])
        if actual != want:
            raise ValueError("the dataset, baseline, evaluation gates or candidate layout differ")
        prepare_local_commands(upstream, clips)
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_eval_init,
                                 initargs=(upstream, clips, base["agent"], candidate["agent"])) as pool:
            evaluated = list(pool.map(_eval, manifest["windows"]))
        for (row, _), old in zip(evaluated, old_report["windows"], strict=True):
            if row["raw"]["first_fall_s"] != old["modes"]["b"]["first_fall_s"]:
                raise RuntimeError("unmodified baseline no longer reproduces the frozen report")
        summary = _summary(evaluated)
        report = dict(manifest_sha256=sha256(raw).hexdigest(), updates=candidate["updates"],
                      control_steps=candidate["updates"] * candidate["envs"] * candidate["horizon"],
                      summary=summary, windows=[row for row, _ in evaluated])
        _outputs(args.output, evaluated, report)
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
