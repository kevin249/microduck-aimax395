"""Simulation-only lookahead controller for testing physically executable MOZI gait."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import mujoco as mj
from mujoco.rollout import Rollout
import numpy as np
import torch

from .mozi import position_scene
from .mozi_grounded_start import _score
from .mozi_mocap_train import (LIMIT, LOCAL_LAYOUT, LOCAL_OBS, Agent, Scene, load_clips,
                               prepare_local_commands)
from .mozi_tracking_study import choose_windows
from .mozi_walk_reference import LEG_JOINTS
from .upstream import pinned


FULL = mj.mjtState.mjSTATE_FULLPHYSICS
FEET = ("right_foot", "left_foot")


def _scene(upstream):
    spec = position_scene(upstream)
    for name in FEET:
        spec.add_sensor(name=f"predict_{name}", type=mj.mjtSensor.mjSENS_FRAMEPOS,
                        objtype=mj.mjtObj.mjOBJ_SITE, objname=name)
        spec.add_sensor(name=f"predict_axis_{name}", type=mj.mjtSensor.mjSENS_FRAMEZAXIS,
                        objtype=mj.mjtObj.mjOBJ_SITE, objname=name)
    spec.add_sensor(name="predict_com", type=mj.mjtSensor.mjSENS_SUBTREECOM,
                    objtype=mj.mjtObj.mjOBJ_BODY, objname="trunk")
    return Scene(upstream, spec.compile())


def _sensor(model, name):
    sensor = model.sensor(name)
    start = sensor.adr.item()
    return np.arange(start, start + sensor.dim.item())


def _up(quat):
    w, x, y, z = np.moveaxis(quat, -1, 0)
    return np.stack([2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)], axis=-1)


def _heading(quat):
    w, x, y, z = np.moveaxis(quat, -1, 0)
    planar = np.stack([1 - 2 * (y*y + z*z), 2 * (x*y + w*z)], axis=-1)
    return planar / np.maximum(np.linalg.norm(planar, axis=-1, keepdims=True), 1e-6)


class Lookahead:
    """Choose bounded servo setpoints by comparing short future physical rollouts."""
    def __init__(self, scene, actor, seed, profile):
        self.scene, self.actor = scene, actor
        self.rng = np.random.default_rng(seed)
        self.profile = profile
        self.blocks, self.block_ticks, self.rate, self.candidates = (
            (5, 4, 3, 32) if profile == "tracking" else (4, 3, 2, 20))
        self.ticks = self.blocks * self.block_ticks
        model = scene.model
        self.legs = np.array([model.actuator(f"{side}_{name}").id for side in ("right", "left")
                              for name in LEG_JOINTS])
        self.feet = np.stack([_sensor(model, f"predict_{n}") for n in FEET])
        self.foot_up = np.stack([_sensor(model, f"predict_axis_{n}") for n in FEET])
        self.com = _sensor(model, "predict_com")
        self.vel = 1 + model.nq
        self.data = mj.MjData(model)
        self.targets = mj.MjData(model)
        self.engine = Rollout(nthread=0)
        self.state = np.empty(mj.mj_stateSize(model, FULL))
        self.previous = None
        self.next_tick = -1
        self.pending = np.zeros((self.ticks, model.nu))
        self.anchors = np.zeros((2, 3))
        self.anchor_yaw = np.zeros(2)
        self.anchored = np.zeros(2, dtype=bool)
        ids = model.actuator_trnid[self.legs, 0]
        self.leg_dofs = model.jnt_dofadr[ids]
        self.leg_qpos = model.jnt_qposadr[ids]
        self.jac_pos = np.zeros((3, model.nv))
        self.jac_rot = np.zeros((3, model.nv))

    def close(self):
        self.engine.close()

    def _smooth_targets(self, control, reference, previous, blend):
        if blend is None:
            return control
        output = np.empty_like(control)
        applied = previous
        for j in range(control.shape[-2]):
            applied = (1. - blend[j]) * applied + blend[j] * control[..., j, :]
            applied = np.clip(applied, reference[j] - LIMIT, reference[j] + LIMIT)
            applied = np.clip(applied, self.scene.lower, self.scene.upper)
            output[..., j, :] = applied
        return output

    def _contact_prior(self, body, reference, support, base):
        scene, model, data = self.scene, self.scene.model, self.targets
        self.anchored &= body.clip.stance[body.tick]
        for side, site in enumerate(scene.sites):
            if not self.anchored[side] and body.feet_on_floor[side] and body.clip.stance[body.tick, side]:
                self.anchored[side] = True
                self.anchors[side] = body.data.site_xpos[site]
                frame = body.data.site_xmat[site].reshape(3, 3)
                self.anchor_yaw[side] = np.arctan2(frame[1, 0], frame[0, 0])
        keep = np.logical_and.accumulate(support & self.anchored, axis=0)
        offsets = np.zeros((self.blocks, len(self.legs)))
        for i in range(self.blocks):
            tick = i * self.block_ticks
            indices = np.flatnonzero(keep[tick])
            if not len(indices):
                continue
            yaw = self.anchor_yaw[indices]
            target_rot = np.zeros((len(indices), 3, 3))
            target_rot[:, 0, 0] = target_rot[:, 1, 1] = np.cos(yaw)
            target_rot[:, 1, 0] = np.sin(yaw)
            target_rot[:, 0, 1] = -np.sin(yaw)
            target_rot[:, 2, 2] = 1.
            data.qpos[:] = reference[tick]
            data.qpos[scene.qids] = np.clip(base[tick], scene.lower, scene.upper)
            # Stay close enough to the measured root for the anchored foot to be reachable.
            data.qpos[:2] = body.data.qpos[:2] + np.clip(
                data.qpos[:2] - body.data.qpos[:2], -.045, .045)
            original = data.qpos[self.leg_qpos].copy()
            angles = original.copy()
            jac = np.zeros((6 * len(indices), len(angles)))
            error = np.zeros(6 * len(indices))
            for _ in range(5):
                data.qpos[self.leg_qpos] = angles
                mj.mj_kinematics(model, data)
                mj.mj_comPos(model, data)
                for j, side in enumerate(indices):
                    site = scene.sites[side]
                    mj.mj_jacSite(model, data, self.jac_pos, self.jac_rot, site)
                    foot_frame = data.site_xmat[site].reshape(3, 3)
                    xyz, rot = slice(6*j, 6*j+3), slice(6*j+3, 6*j+6)
                    jac[xyz] = self.jac_pos[:, self.leg_dofs]
                    jac[rot] = .075 * self.jac_rot[:, self.leg_dofs]
                    error[xyz] = self.anchors[side] - data.site_xpos[site]
                    error[rot] = .0375 * np.cross(foot_frame.T, target_rot[j].T).sum(axis=0)
                change = np.linalg.solve(jac.T @ jac + .0018 * np.eye(len(angles)),
                                         jac.T @ error + .001 * (original - angles))
                angles = np.clip(angles + np.clip(change, -.13, .13), scene.lower[self.legs],
                                 scene.upper[self.legs])
            offsets[i] = np.clip(angles - base[tick, self.legs], -.30, .30)
        return offsets, keep

    def _rollout_cost(self, body, planned, qgoal, vgoal, up_goal, foot_goal, support, locked=None):
        scene, substeps = self.scene, self.scene.substeps
        controls = np.ascontiguousarray(np.repeat(planned, substeps, axis=1))
        state, sensors = self.engine.rollout(scene.model, self.data,
                                             np.repeat(self.state[None], len(controls), axis=0), controls,
                                             initial_warmstart=np.repeat(body.data.qacc_warmstart[None],
                                                                         len(controls), axis=0))
        rs, ss = state[:, substeps - 1::substeps], sensors[:, substeps - 1::substeps]
        pos, rot = rs[..., 1:4], rs[..., 4:8]
        v = rs[..., self.vel:self.vel + 3]
        up = _up(rot)
        feet, axes, com = ss[..., self.feet], ss[..., self.foot_up], ss[..., self.com]
        velocity = np.sum((v[..., :2] - vgoal[:, :2]) ** 2, axis=-1)
        route = np.sum((pos[..., :2] - qgoal[:, :2]) ** 2, axis=-1)
        height = (pos[..., 2] - qgoal[:, 2]) ** 2
        tilt = np.sum((up - up_goal) ** 2, axis=-1)
        heading = 1. - (_heading(rot) * _heading(qgoal[:, 3:7])).sum(axis=-1)
        joints = np.mean((rs[..., 1 + scene.qids] - qgoal[:, scene.qids]) ** 2, axis=-1)
        foot_error = np.sum((feet - foot_goal) ** 2, axis=-1)
        foot_weight = np.where(support, 1.6, .9)
        foot_tilt = ((1. - axes[..., 2]) * support).sum(axis=-1)
        floor = np.maximum(.12 - pos[..., 2], 0.) ** 2
        capture = com[..., :2] + v[..., :2] * np.sqrt(np.maximum(com[..., 2:], .09) / 9.81)
        d0, d1 = feet[..., 0, :2], feet[..., 1, :2]
        both = support.all(axis=-1)[None, :, None]
        a = np.where(support[None, :, :1], d0, d1)
        b = np.where(both, d1, a)
        edge = b - a
        frac = np.clip(np.sum((capture-a) * edge, axis=-1) / np.maximum(np.sum(edge**2, axis=-1), 1e-8), 0., 1.)
        capture_error = np.maximum(np.linalg.norm(capture - (a + frac[..., None]*edge), axis=-1) - .035, 0.)
        change = np.mean(np.diff(planned, axis=1, prepend=body.data.ctrl[None, None, :]
                                 + np.zeros((len(planned), 1, 1))) ** 2, axis=-1)
        cost = (1.8 * velocity + 20 * route + 80 * height + 1.5 * tilt + .35 * heading
                + .18 * joints + 20 * (foot_error * foot_weight).sum(axis=-1) + .16 * foot_tilt
                + 110 * floor + 43 * capture_error**2 + .24 * change)
        if self.profile in ("smooth", "adaptive"):
            yaw_rate = (rs[..., self.vel + 3:self.vel + 6] * up).sum(axis=-1)
            yaw_goal = (vgoal[..., 3:6] * up_goal).sum(axis=-1)
            fluctuation = np.zeros_like(yaw_rate)
            fluctuation[:, 1:] = np.diff(yaw_rate - yaw_goal, axis=1)**2
            cost += (.08 if self.profile == "smooth" else .035) * fluctuation
        if locked is not None:
            anchored_error = np.sum((feet - self.anchors) ** 2, axis=-1)
            yaw_rate = (rs[..., self.vel + 3:self.vel + 6] * up).sum(axis=-1)
            yaw_goal = (vgoal[..., 3:6] * up_goal).sum(axis=-1)
            cost += 16. * (anchored_error * locked).sum(axis=-1) + .035 * (yaw_rate - yaw_goal)**2
        track_cost = np.zeros_like(route)
        if self.profile in ("tracking", "guarded"):
            omega = rs[..., self.vel + 3:self.vel + 6]
            yaw_rate = (omega * up).sum(axis=-1)
            yaw_goal = (vgoal[..., 3:6] * up_goal).sum(axis=-1)
            head, head_goal = _heading(rot), _heading(qgoal[:, 3:7])
            tangent = np.stack([-head[..., 1], head[..., 0]], axis=-1)
            tangent_goal = np.stack([-head_goal[..., 1], head_goal[..., 0]], axis=-1)
            v_local = np.stack([(v[..., :2] * head).sum(-1), (v[..., :2] * tangent).sum(-1)], axis=-1)
            v_goal_local = np.stack([(vgoal[..., :2] * head_goal).sum(-1),
                                     (vgoal[..., :2] * tangent_goal).sum(-1)], axis=-1)
            rate_cost = np.sum((v_local-v_goal_local)**2, axis=-1)
            angular_cost = np.sum((omega[..., :2] - vgoal[..., 3:5]) ** 2, axis=-1)
            slip_stage = np.zeros_like(route)
            slip_stage[:, 1:] = (np.sum(np.diff(feet[..., :2], axis=1) ** 2, axis=-1)
                                 * (support[1:] & support[:-1])).sum(axis=-1) * 50.**2
            track_cost = (4.2 * velocity + 2.5 * rate_cost + .45 * (yaw_rate - yaw_goal)**2
                          + .10 * angular_cost + .10 * slip_stage + .60 * change)
            if self.profile == "tracking":
                cost += track_cost
        out = cost.mean(axis=1) + .45 * cost[:, -1]
        risk = .80 * tilt + 155 * floor + 65 * capture_error**2 + .14 * foot_tilt
        envelope = risk.mean(axis=1) + .60 * risk[:, -1]
        track = track_cost.mean(axis=1) + .35 * track_cost[:, -1]
        return np.where(np.isfinite(out), out, np.inf), envelope, track

    def __call__(self, body, obs):
        t = body.tick
        if t < self.next_tick:
            return self.pending[t - self.next_tick + self.rate]
        scene, model = self.scene, self.scene.model
        clip = body.clip
        indices = np.minimum(t + 1 + np.arange(self.ticks), len(clip.qpos) - 1)
        q, v, up, support = clip.qpos[indices], clip.qvel[indices], clip.up[indices], clip.stance[indices]
        blend = None
        if self.profile == "smooth":
            blend = np.full(self.ticks, .50)
        elif self.profile == "adaptive":
            stable = (body.data.xmat[scene.trunk, 8] > .96
                      and np.any(body.feet_on_floor & clip.stance[t]))
            if stable:
                blend = np.where(support.all(axis=1), .55, .82)
                # The incoming foot can need a fast correction during transfer.
                changing = np.any(support != clip.stance[np.maximum(indices - 1, 0)], axis=1)
                blend[changing] = 1.
        goals = []
        for target in q:
            self.targets.qpos[:] = target
            mj.mj_kinematics(model, self.targets)
            goals.append(self.targets.site_xpos[scene.sites].copy())
        root_residual = LIMIT * self.actor.actor(torch.from_numpy(obs)).tanh().numpy()
        base = q[:, scene.qids] + root_residual
        stance_prior, locked = self._contact_prior(body, q, support, base) if self.profile == "anchored" else (None, None)
        if self.previous is None:
            mean = np.zeros((self.blocks, len(self.legs)))
        else:
            shift = np.minimum(np.arange(self.blocks) * self.block_ticks + self.rate, self.ticks - 1)
            mean = self.previous[shift]
        sigma = np.full_like(mean, .16)
        mj.mj_getState(model, body.data, self.state, FULL)
        best, best_cost = mean.copy(), np.inf
        evaluated = []
        for _ in range(2):
            points = self.rng.normal(size=(self.candidates, *mean.shape)) * sigma + mean
            points[0], points[1], points[2] = mean, 0., best
            # Include the previous solution and isolated variations of the first
            # three control ticks before sampling changes to later foot placement.
            points[3:8, 1:] = mean[1:]
            if stance_prior is not None:
                points[3], points[4] = stance_prior, .50 * stance_prior + .50 * mean
                points[5, 0] = stance_prior[0]
            trial = base[None] + np.zeros((self.candidates, 1, 1))
            trial[:, :, self.legs] += np.repeat(points, self.block_ticks, axis=1)
            trial = np.clip(trial, q[None, :, scene.qids] - LIMIT, q[None, :, scene.qids] + LIMIT)
            trial = np.clip(trial, scene.lower, scene.upper)
            trial = self._smooth_targets(trial, q[:, scene.qids], body.data.ctrl, blend)
            costs, risks, tracking = self._rollout_cost(body, trial, q, v, up, np.asarray(goals), support, locked)
            if self.profile == "guarded":
                evaluated.append((points.copy(), costs, risks, tracking))
            order = np.argsort(costs)[:4]
            if costs[order[0]] < best_cost:
                best, best_cost = points[order[0]].copy(), costs[order[0]]
            elite = points[order]
            mean, sigma = elite.mean(axis=0), np.maximum(elite.std(axis=0) * .9, .045)
        if evaluated:
            points, costs, risks, track = (np.concatenate(arrays, axis=0) for arrays in zip(*evaluated, strict=True))
            baseline = int(np.argmin(costs))
            # Stay inside the balance solution's predicted stability reserve.
            # Small orientation or velocity gains never override a poor support prediction.
            safe = ((risks <= risks[baseline] + .013) & (costs <= costs[baseline] + .050)
                    & np.isfinite(track))
            if safe.any():
                objective = np.where(safe, costs + .25 * track, np.inf)
                best = points[int(np.argmin(objective))]
        self.previous = np.repeat(best, self.block_ticks, axis=0)
        targets = np.clip(base + np.eye(model.nu)[self.legs].T.dot(self.previous.T).T,
                          q[:, scene.qids] - LIMIT, q[:, scene.qids] + LIMIT)
        targets = np.clip(targets, scene.lower, scene.upper)
        self.pending = self._smooth_targets(targets, q[:, scene.qids], body.data.ctrl, blend) - q[:, scene.qids]
        self.next_tick = t + self.rate
        return self.pending[0]


_evaluation = None


def _init(upstream, clips, state, evidence, profile):
    global _evaluation
    actor = Agent(LOCAL_OBS).eval()
    actor.load_state_dict(state)
    _evaluation = _scene(upstream), {c.name: c for c in clips}, actor, evidence, profile


@torch.inference_mode()
def _evaluate(case):
    scene, clips, actor, evidence, profile = _evaluation
    clip = clips[case["clip"]]
    controller = Lookahead(scene, actor, seed=42, profile=profile)
    try:
        before, old = _score(scene, actor, clip, case, True, evidence)
        after, new = _score(scene, actor, clip, case, True, evidence, action_fn=controller)
    finally:
        controller.close()
    traces = (clip.qpos[case["start"]:case["stop"] + 1], old, new) if evidence else None
    return dict(**case, before=before, predictive=after), traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_refs", type=Path)
    parser.add_argument("holdout_refs", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--windows", nargs="+", type=int)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--profile", choices=("balance", "tracking", "guarded", "smooth", "adaptive", "anchored"),
                        default="balance")
    parser.add_argument("--development", action="store_true",
                        help="evaluate one window for each phase from the training library")
    args = parser.parse_args()
    training, train_digest = load_clips(args.train_refs, 9)
    clips, holdout_digest = load_clips(args.holdout_refs, 3)
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    ckpt = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if (manifest["train_digest"], manifest["holdout_digest"], ckpt["clips_sha256"], ckpt["layout"]) != (
            train_digest, holdout_digest, train_digest, LOCAL_LAYOUT):
        raise ValueError("frozen evaluation and the servo action prior do not match")
    if args.development:
        if args.windows:
            parser.error("choose --development or --windows")
        phase_cases = [row for c in training for row in choose_windows(c)]
        cases = [next(r for r in phase_cases if r["phase"] == phase) for phase in ("walk", "stop", "turn")]
        clips = training
    else:
        cases = [manifest["windows"][i] for i in args.windows] if args.windows else manifest["windows"]
    needed = {row["clip"] for row in cases}
    clips = [c for c in clips if c.name in needed]
    upstream = pinned("mozi_rl", args.upstream)
    prepare_local_commands(upstream, clips)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                                 initargs=(upstream, clips, ckpt["agent"], args.evidence is not None,
                                           args.profile)) as pool:
        results = []
        arrays, events = {}, {}
        for row, traces in pool.map(_evaluate, cases):
            results.append(row)
            if traces is not None:
                name = f'{row["clip"]} {row["start"] / 50.:.2f}s'
                for label, trace in zip(("reference", "baseline", "policy"), traces, strict=True):
                    arrays[f"{name}_{label}"] = trace
                events[name] = {label: dict(first_fall_s=row[key]["first_fall_s"],
                                            first=[row[key]["first_drift_s"], "tracking_loss"]
                                            if row[key]["first_drift_s"] is not None else None)
                                for label, key in (("baseline", "before"), ("policy", "predictive"))}
            print(row["clip"], row["phase"], row["before"]["first_fall_s"],
                  row["predictive"]["first_fall_s"], row["predictive"]["local_pass"], flush=True)
    report = dict(windows=results, manifest_sha256=sha256(raw).hexdigest(), profile=args.profile,
                  split="development" if args.development else "holdout",
                  no_assistance=True, local_pass=sum(r["predictive"]["local_pass"] for r in results),
                  route_pass=sum(r["predictive"]["route_pass"] for r in results))
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.evidence is not None:
        args.evidence.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.evidence / "review-traces.npz", **arrays)
        (args.evidence / "review-events.json").write_text(json.dumps(events, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
