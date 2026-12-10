"""Check whether bounded servo trajectories can satisfy the unchanged MOZI gates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import mujoco as mj
from mujoco.rollout import Rollout
import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from .mozi_grounded_start import _reset_grounded, _score, startup_reference
from .mozi_mocap_train import (LIMIT, LOCAL_LAYOUT, LOCAL_OBS, Agent, LocalEpisode,
                               load_clips, prepare_local_commands)
from .mozi_predictive_walk import FULL, FEET, Lookahead, _heading, _scene, _sensor, _up
from .mozi_tracking_study import GATES, choose_windows
from .upstream import pinned


class Search:
    def __init__(self, scene, body, original, case, seed):
        self.scene, self.model = scene, scene.model
        self.case, self.rng = case, np.random.default_rng(seed)
        self.start, self.stop = case["start"], case["stop"]
        self.length = self.stop - self.start
        self.substeps = scene.substeps
        self.body = body
        self.data = mj.MjData(scene.model)
        self.state = np.empty(mj.mj_stateSize(scene.model, FULL))
        mj.mj_getState(scene.model, body.data, self.state, FULL)
        self.warm = body.data.qacc_warmstart.copy()
        self.engine = Rollout(nthread=0)
        self.qgoal = original.qpos[self.start + 1:self.stop + 1]
        self.up = original.up[self.start + 1:self.stop + 1]
        self.command = original.local_command[self.start + 1:self.stop + 1]
        self.baseline = body.clip.qpos[self.start + 1:self.stop + 1, scene.qids]
        self.v = 1 + scene.model.nq
        self.feet = np.stack([_sensor(scene.model, f"predict_{name}") for name in FEET])
        self.active = np.flatnonzero([
            any(part in scene.model.actuator(i).name for part in ("hip", "knee", "ankle", "shoulder"))
            for i in range(scene.model.nu)])
        self.yaw_ids = np.array([scene.model.actuator(f"{side}_hip_yaw").id for side in ("right", "left")])
        self.qvelocity = original.qvel[self.start + 1:self.stop + 1]

    def close(self):
        self.engine.close()

    def clamp(self, controls):
        targets = np.clip(controls, self.baseline - LIMIT, self.baseline + LIMIT)
        return np.clip(targets, self.scene.lower, self.scene.upper)

    def roll(self, tapes):
        state, sense = self.engine.rollout(
            self.model, self.data, np.repeat(self.state[None], len(tapes), axis=0),
            np.ascontiguousarray(np.repeat(tapes, self.substeps, axis=1)),
            initial_warmstart=np.repeat(self.warm[None], len(tapes), axis=0),
        )
        return state[:, self.substeps - 1::self.substeps], sense[:, self.substeps - 1::self.substeps]

    def cost(self, tapes):
        rs, ss = self.roll(tapes)
        root, quat = rs[..., 1:4], rs[..., 4:8]
        vel = rs[..., self.v:self.v + 3]
        up = _up(quat)
        heading = _heading(quat)
        tangent = np.stack([-heading[..., 1], heading[..., 0]], axis=-1)
        local_v = np.stack([(vel[..., :2] * heading).sum(-1), (vel[..., :2] * tangent).sum(-1)], axis=-1)
        local_speed = np.linalg.norm(local_v - self.command[:, 19:21], axis=-1)
        rate = (rs[..., self.v + 3:self.v + 6] * up).sum(axis=-1)
        yaw = np.abs(rate - self.command[:, 21])
        foot_pos = ss[..., self.feet]
        offset = foot_pos - root[..., None, :]
        # Invert the predicted root quaternion to measure feet in its full local frame.
        axis = quat[..., None, 1:]
        crossed = 2. * np.cross(axis, offset)
        local_feet = offset - quat[..., None, :1] * crossed + np.cross(axis, crossed)
        foot_error = np.linalg.norm(local_feet - self.command[:, 25:31].reshape(-1, 2, 3), axis=-1).mean(axis=-1)
        route = np.linalg.norm(root - self.qgoal[:, :3], axis=-1)
        joint = np.mean((rs[..., 1 + self.scene.qids] - self.qgoal[:, self.scene.qids]) ** 2, axis=-1)
        speed_gate, yaw_gate = GATES["speed_m_s"], GATES["yaw_rad_s"]
        if self.case["phase"] == "walk":
            speed_gate = min(speed_gate, max(.045, .55 * np.linalg.norm(self.command[:, 19:21], axis=1).mean()))
        if self.case["phase"] == "turn":
            yaw_gate = min(yaw_gate, max(.22, .60 * np.abs(self.command[:, 21]).mean()))
        averaged = np.stack([local_speed.mean(1) / speed_gate, yaw.mean(1) / yaw_gate,
                             foot_error.mean(1) / GATES["feet_m"], route.mean(1) / GATES["route_mean_m"],
                             np.sqrt(joint.mean(1)) / GATES["joint_rad"]], axis=1)
        score = np.mean(averaged, axis=1) + .55 * np.maximum(averaged - 1., 0.).mean(axis=1)
        if self.case["stop_interval"] is not None:
            a, b = self.case["stop_interval"]
            stop_vel = np.linalg.norm(vel[:, a-self.start-1:b-self.start-1, :2], axis=-1).mean(axis=1)
            score += .23 * stop_vel / GATES["stop_speed_m_s"]
        down = (root[..., 2] < np.maximum(.09, self.qgoal[:, 2] - .08)) | (up[..., 2] < .51)
        risk = (.18 * np.maximum(.74 - up[..., 2], 0.) + 1.5 * np.maximum(.14 - root[..., 2], 0.)).mean(axis=1)
        delta = np.mean(np.diff(tapes, axis=1) ** 2, axis=(1, 2))
        score += (30. * down.any(axis=1) + 15. * down.mean(axis=1) + 4. * risk
                  + 5. * (route > .30).mean(axis=1) + .08 * delta)
        return np.where(np.isfinite(score), score, np.inf)

    def optimize(self, tape, rounds):
        variants = [tape] + [self.clamp(gaussian_filter1d(tape, w, axis=0)) for w in (1., 2., 3.5)]
        costs = self.cost(np.stack(variants))
        which = int(np.argmin(costs))
        best, best_cost = variants[which], float(costs[which])
        initial = float(costs[0])
        time = np.arange(self.length)
        for i in range(rounds):
            # Perturb a smooth section of the tape, then rerun the full physical
            # horizon. An apparent short-lived gain cannot hide a later fall.
            trials = np.broadcast_to(best, (12, *best.shape)).copy()
            location = np.linspace(6, self.length - 8, 11).astype(int)
            location += self.rng.integers(-7, 8, size=11)
            for j, center in enumerate(location, 1):
                width = self.rng.choice((3., 6., 11., 20.))
                envelope = np.exp(-.5 * ((time - center)/width)**2)
                dims = self.yaw_ids if j % 4 == 0 else self.active
                scale = .09 if i < rounds // 2 else .045
                change = self.rng.normal(0., scale, len(dims))
                trials[j][:, dims] += envelope[:, None] * change
            trials = self.clamp(trials)
            verdict = self.cost(trials)
            idx = int(np.argmin(verdict))
            if verdict[idx] < best_cost:
                best, best_cost = trials[idx], float(verdict[idx])
        return best, initial, best_cost

    def _set_start(self, data):
        mj.mj_resetData(self.model, data)
        mj.mj_setState(self.model, data, self.state, FULL)
        data.qacc_warmstart[:] = self.warm

    def _difference(self, out, q1, v1, q2, v2):
        # Free-root rotation lives on SO(3); use MuJoCo tangent coordinates
        # for both dynamics and tracking differences.
        n = self.model.nv
        mj.mj_differentiatePos(self.model, out[:n], 1., q1, q2)
        out[n:2*n] = v2 - v1

    def _linearize(self, tape):
        model = self.model
        n, u = 2 * model.nv, model.nu
        data = mj.MjData(model)
        self._set_start(data)
        A, B = np.empty((self.length, n, n)), np.empty((self.length, n, u))
        sub_a, sub_b = np.empty((n, n)), np.empty((n, u))
        q, v = [data.qpos.copy()], [data.qvel.copy()]
        for i, control in enumerate(tape):
            data.ctrl[:] = control
            aa, bb = np.eye(n), np.zeros((n, u))
            for _ in range(self.substeps):
                mj.mjd_transitionFD(model, data, 2e-5, False, sub_a, sub_b, None, None)
                aa, bb = sub_a @ aa, sub_a @ bb + sub_b
                mj.mj_step(model, data)
            A[i], B[i] = aa, bb
            q.append(data.qpos.copy())
            v.append(data.qvel.copy())
        return A, B, np.asarray(q), np.asarray(v)

    def _model_step(self, tape, damping):
        model = self.model
        A, B, q, v = self._linearize(tape)
        n, u = 2 * model.nv, model.nu
        Q = np.diag(np.r_[22., 22., 90., 2., 2., .8, np.full(model.nv - 6, .12),
                          7., 7., .60, .20, .20, .75, np.full(model.nv - 6, .006)])
        error = np.zeros((self.length + 1, n))
        for t in range(1, self.length + 1):
            self._difference(error[t], self.qgoal[t - 1], self.qvelocity[t - 1], q[t], v[t])
        S, g = 2. * Q, 2. * Q @ error[-1]
        feed = np.zeros((self.length, u))
        gain = np.zeros((self.length, u, n))
        for t in reversed(range(self.length)):
            a, b = A[t], B[t]
            h = b.T @ S @ b + damping * np.eye(u)
            cross = b.T @ S @ a
            rhs = np.column_stack([b.T @ g, cross])
            solved = np.linalg.solve(h, rhs)
            feed[t], gain[t] = -solved[:, 0], -solved[:, 1:]
            g = Q @ error[t] + a.T @ g - cross.T @ solved[:, 0]
            S = Q + a.T @ S @ a - cross.T @ solved[:, 1:]
            S = .5 * (S + S.T)
        return feed, gain, q, v

    def _feedback_tape(self, tape, feed, gain, q, v, fraction):
        model = self.model
        data = mj.MjData(model)
        self._set_start(data)
        result = np.empty_like(tape)
        error = np.empty(2 * model.nv)
        for t in range(self.length):
            self._difference(error, q[t], v[t], data.qpos, data.qvel)
            delta = np.clip(fraction * feed[t] + gain[t] @ error, -.25, .25)
            control = np.clip(tape[t] + delta, self.baseline[t] - LIMIT, self.baseline[t] + LIMIT)
            result[t] = np.clip(control, self.scene.lower, self.scene.upper)
            data.ctrl[:] = result[t]
            mj.mj_step(model, data, nstep=self.substeps)
        return result

    def optimize_linear(self, tape, rounds):
        initial = best_cost = float(self.cost(tape[None])[0])
        best = tape
        damping = .25
        for _ in range(rounds):
            feed, gain, q, v = self._model_step(best, damping)
            if not all(np.isfinite(x).all() for x in (feed, gain, q, v)):
                damping *= 4.
                continue
            variants = [self._feedback_tape(best, feed, gain, q, v, frac) for frac in (.8, .4, .2, .08)]
            costs = self.cost(np.stack(variants))
            idx = int(np.argmin(costs))
            if costs[idx] < best_cost:
                best, best_cost = variants[idx], float(costs[idx])
                damping = max(.04, damping * .5)
            else:
                damping *= 3.
        return best, initial, best_cost


_worker = None


def _init(upstream, clips, state, rounds, strategy):
    global _worker
    actor = Agent(LOCAL_OBS).eval()
    actor.load_state_dict(state)
    _worker = _scene(upstream), {c.name: c for c in clips}, actor, rounds, strategy


@torch.inference_mode()
def _trial(case):
    scene, clips, actor, rounds, strategy = _worker
    original = clips[case["clip"]]
    start = case["start"]
    fixed = startup_reference(scene, original, start)
    body = LocalEpisode(scene)
    _reset_grounded(body, fixed, start)
    nominal = Lookahead(scene, actor, seed=42, profile="balance")
    tape = []

    def collect(b, obs):
        action = nominal(b, obs)
        tape.append(np.clip(b.clip.qpos[b.tick + 1, scene.qids] + action, scene.lower, scene.upper))
        return action

    try:
        before, poses = _score(scene, actor, original, case, True, True, action_fn=collect)
    finally:
        nominal.close()
    if len(tape) != case["stop"] - start:
        raise RuntimeError("nominal controller did not produce a full control tape")
    search = Search(scene, body, original, case, 42)
    tape = np.asarray(tape)
    try:
        raw, _ = search.roll(tape[None])
        agreement = float(np.max(np.abs(raw[0, :, 1:4] - poses[1:, :3])))
        # Refuse to select an offline sequence when the simulator and replay do
        # not even reproduce the original controller's root path.
        if agreement > .003:
            raise RuntimeError(f"batched tape and stepped simulation disagree by {agreement:g} m")
        optimize = search.optimize_linear if strategy == "linear" else search.optimize
        improved, objective_before, objective_after = optimize(tape, rounds)
    finally:
        search.close()

    def replay(b, obs):
        return improved[b.tick - start] - b.clip.qpos[b.tick + 1, scene.qids]

    after, trace = _score(scene, actor, original, case, True, True, action_fn=replay)
    return dict(**case, before=before, after=after, predicted_nominal_agreement_m=agreement,
                objective_before=objective_before, objective_after=objective_after), (poses, trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_refs", type=Path)
    parser.add_argument("holdout_refs", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--strategy", choices=("sample", "linear"), default="sample")
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    train_clips, training = load_clips(args.train_refs, 9)
    clips, holdout = load_clips(args.holdout_refs, 3)
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    ckpt = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if (manifest["train_digest"], manifest["holdout_digest"], manifest["gates"],
            ckpt["clips_sha256"], ckpt["layout"]) != (training, holdout, GATES, training, LOCAL_LAYOUT):
        raise ValueError("training checkpoint or evaluation contract differs from the frozen study")
    if args.development:
        nominal = [w for clip in train_clips for w in choose_windows(clip)]
        windows = [next(w for w in nominal if w["phase"] == phase) for phase in ("walk", "stop", "turn")]
        clips = train_clips
    else:
        windows = manifest["windows"]
    needed = {w["clip"] for w in windows}
    clips = [c for c in clips if c.name in needed]
    upstream = pinned("mozi_rl", args.upstream)
    prepare_local_commands(upstream, clips)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                             initargs=(upstream, clips, ckpt["agent"], args.rounds, args.strategy)) as pool:
        results = []
        for row, _ in pool.map(_trial, windows):
            results.append(row)
            print(row["clip"], row["phase"], [row[k]["no_fall"] for k in ("before", "after")],
                  [row[k]["local_pass"] for k in ("before", "after")],
                  [round(row[k]["yaw_rate_mae"], 3) for k in ("before", "after")], flush=True)
    args.output.write_text(json.dumps(dict(manifest_sha256=sha256(raw).hexdigest(),
                                           split="development" if args.development else "holdout",
                                           rounds=args.rounds, strategy=args.strategy, windows=results),
                                       indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
