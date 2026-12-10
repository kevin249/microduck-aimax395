"""Train and evaluate a shared MOZI reference tracking policy in CPU MuJoCo."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import partial
from hashlib import file_digest, sha256
import json
import multiprocessing as mp
from pathlib import Path
import traceback

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch
from torch import nn
from torch.distributions import Normal

from .mozi import JOINT_COUNT, position_scene
from .mozi_mocap_reference import CONTROL_HZ
from .train import mlp, train
from .upstream import pinned


LAYOUT = "mozi-lafan1-residual-v1"
STANCE_LAYOUT = "mozi-lafan1-stance-v2"
LOCAL_LAYOUT = "mozi-lafan1-local-v1"
OBS = 19 + JOINT_COUNT * 5
CONTACT_OBS = 4
HISTORY_OFFSETS = (8, 5, 3, 1, 0)
REFERENCE_OFFSETS = (0, 1, 4, 8, 12)
LOCAL_FRAME = 11 + 3 * JOINT_COUNT
LOCAL_GOAL = 15 + JOINT_COUNT
LOCAL_OBS = LOCAL_FRAME * len(HISTORY_OFFSETS) + LOCAL_GOAL * len(REFERENCE_OFFSETS)
LIMIT = .65
MAX_MEAN_ROOT_M = .12
MAX_RMS_JOINT_RAD = .35


@dataclass
class Clip:
    name: str
    qpos: np.ndarray
    qvel: np.ndarray
    up: np.ndarray
    soft_floor: np.ndarray
    stance: np.ndarray | None
    phase_starts: tuple
    local_command: np.ndarray | None = None


def load_clips(folder, expected):
    files = sorted(folder.glob("*.npz"))
    if len(files) != expected:
        raise ValueError(f"expected {expected} reference files, found {len(files)}")
    clips = []
    fingerprint = sha256()
    for path in files:
        with path.open("rb") as data:
            fingerprint.update(path.name.encode("utf-8"))
            fingerprint.update(file_digest(data, "sha256").digest())
        with np.load(path, allow_pickle=False) as data:
            qpos, qvel, up, mask = (data[key] for key in ("qpos", "qvel", "up", "soft_floor"))
            stance = data["stance"].astype(bool) if "stance" in data else None
        if (len(qpos) < 3 or qpos.shape != (len(qpos), 26) or qvel.shape != (len(qpos), 25)
                or up.shape != (len(qpos), 3) or mask.shape != (len(qpos),)
                or (stance is not None and (stance.shape != (len(qpos), 2) or not stance.any(axis=1).all()))
                or not all(np.isfinite(x).all() for x in (qpos, qvel, up))):
            raise ValueError(f"invalid reference: {path}")
        phases = ()
        if stance is not None:
            speed = np.linalg.norm(gaussian_filter1d(qvel[:, :2], 10., axis=0), axis=1)
            turn = np.abs(gaussian_filter1d(qvel[:, 5], 8.))
            phases = tuple(np.flatnonzero(phase[:-45]) for phase in
                           ((speed > .10) & (turn < .45), (speed < .045) & (turn < .25), turn > .55))
        clips.append(Clip(path.stem, qpos, qvel, up, mask, stance, phases))
    if len({clip.stance is None for clip in clips}) != 1:
        raise ValueError("do not mix contact-annotated and unannotated references")
    return clips, fingerprint.hexdigest()


class Scene:
    def __init__(self, upstream, model=None):
        self.model = position_scene(upstream).compile() if model is None else model
        model = self.model
        joint_ids = model.actuator_trnid[:, 0]
        self.qids = model.jnt_qposadr[joint_ids]
        self.dids = model.jnt_dofadr[joint_ids]
        self.lower, self.upper = model.actuator_ctrlrange.T
        self.trunk = model.body("trunk").id
        self.floor = model.geom("floor").id
        self.feet = [model.geom(f"{side}_foot_collision_1").id for side in ("right", "left")]
        self.sites = [model.site(f"{side}_foot").id for side in ("right", "left")]
        self.substeps = round(1 / (CONTROL_HZ * model.opt.timestep))
        if (model.nu != JOINT_COUNT or model.joint("trunk_freejoint").qposadr.item() != 0
                or abs(self.substeps * CONTROL_HZ * model.opt.timestep - 1.) > 1e-8):
            raise ValueError("unexpected MOZI control layout or rate")


def _planar_velocity(frame, velocity):
    heading = frame[:2, 0]
    heading = heading / max(float(np.linalg.norm(heading)), 1e-8)
    return np.array([heading @ velocity[:2], -heading[1] * velocity[0] + heading[0] * velocity[1]])


def _feet_local(scene, data, frame):
    return ((data.site_xpos[scene.sites] - data.qpos[:3]) @ frame).ravel()


def build_local_commands(scene, clip):
    if clip.stance is None:
        raise ValueError("local tracking requires contact-annotated references")
    data = mj.MjData(scene.model)
    commands = np.empty((len(clip.qpos), LOCAL_GOAL), dtype=np.float32)
    for i, (pose, speed) in enumerate(zip(clip.qpos, clip.qvel, strict=True)):
        data.qpos[:] = pose
        mj.mj_kinematics(scene.model, data)
        frame = data.xmat[scene.trunk].reshape(3, 3)
        commands[i] = np.r_[pose[scene.qids], _planar_velocity(frame, speed[:3]),
                            frame[2] @ speed[3:6], clip.up[i],
                            _feet_local(scene, data, frame), clip.stance[i], pose[2]]
    return commands


def prepare_local_commands(upstream, clips):
    scene = Scene(upstream)
    for clip in clips:
        clip.local_command = build_local_commands(scene, clip)


class Episode:
    local = False

    def __init__(self, scene):
        self.scene = scene
        self.data = mj.MjData(scene.model)
        self.inverse = np.empty(4)
        self.relative = np.empty(4)

    def reset(self, clip, start, rng=None):
        scene, data = self.scene, self.data
        self.clip = clip
        self.tick = start
        self.previous = np.zeros(JOINT_COUNT)
        self.contact_streak = self.drift_streak = 0
        mj.mj_resetData(scene.model, data)
        data.qpos[:] = clip.qpos[start]
        data.qvel[:6] = np.clip(clip.qvel[start, :6], -5., 5.)
        data.qvel[6:] = np.clip(clip.qvel[start, 6:], -12., 12.)
        if rng is not None:
            data.qvel[:3] += rng.normal(0., .035, 3)
            data.qvel[3:6] += rng.normal(0., .10, 3)
        data.ctrl[:] = data.qpos[scene.qids]
        mj.mj_forward(scene.model, data)
        self.previous_feet = data.site_xpos[scene.sites, :2].copy()
        self.feet_on_floor, _ = self.floor_contacts()
        return self.observation()

    def floor_contacts(self):
        scene, data = self.scene, self.data
        contact = data.contact.geom[:data.ncon]
        on_floor = (contact == scene.floor).any(axis=1)
        floor_contacts = contact[on_floor]
        support = (floor_contacts[:, :, None] == scene.feet).any(axis=(0, 1))
        return support, bool(np.any(~np.isin(floor_contacts, [scene.floor, *scene.feet]).all(axis=1)))

    def observation(self):
        scene, data, t = self.scene, self.data, self.tick
        clip = self.clip
        pose, velocity = clip.qpos[t], clip.qvel[t]
        current = data.qpos[scene.qids]
        frame = data.xmat[scene.trunk].reshape(3, 3)
        mj.mju_negQuat(self.inverse, data.qpos[3:7])
        mj.mju_mulQuat(self.relative, self.inverse, pose[3:7].astype(np.float64))
        future = clip.qpos[min(t + 5, len(clip.qpos) - 1), scene.qids]
        support = np.r_[clip.stance[t], self.feet_on_floor] if clip.stance is not None else []
        return np.clip(np.r_[frame.T @ (pose[:3] - data.qpos[:3]) / .25,
                             2 * self.relative[1:] * (1 if self.relative[0] >= 0 else -1),
                             frame[2], frame.T @ data.qvel[:3] / 2, data.qvel[3:6] / 8,
                             pose[scene.qids], pose[scene.qids] - current, data.qvel[scene.dids] / 10,
                             future - pose[scene.qids], self.previous / LIMIT,
                             frame.T @ (velocity[:3] - data.qvel[:3]) / 2,
                             float(clip.soft_floor[t]), support], -8., 8.).astype(np.float32)

    def step(self, action, assistance=0., training=False):
        scene, data, clip = self.scene, self.data, self.clip
        self.tick += 1
        t = self.tick
        pose, velocity = clip.qpos[t], clip.qvel[t]
        data.ctrl[:] = np.clip(pose[scene.qids] + action, scene.lower, scene.upper)
        if assistance > 0.:
            frame = data.xmat[scene.trunk].reshape(3, 3)
            mj.mju_negQuat(self.inverse, data.qpos[3:7])
            mj.mju_mulQuat(self.relative, self.inverse, pose[3:7].astype(np.float64))
            if self.relative[0] < 0:
                self.relative *= -1.
            force = 65. * (pose[:3] - data.qpos[:3]) + 6. * (velocity[:3] - data.qvel[:3])
            torque = frame @ (.70 * self.relative[1:] + .035 * (velocity[3:6] - data.qvel[3:6]))
            data.xfrc_applied[scene.trunk, :3] = assistance * np.clip(force, -7., 7.)
            data.xfrc_applied[scene.trunk, 3:] = assistance * np.clip(torque, -.35, .35)
        mj.mj_step(scene.model, data, nstep=scene.substeps)
        data.xfrc_applied[scene.trunk] = 0.
        mj.mj_forward(scene.model, data)
        if data.warning.number.any() or not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            return -4., "numerical", None
        self.feet_on_floor, body_contact = self.floor_contacts()
        up = data.xmat[scene.trunk, 6:9]
        position_error = data.qpos[:3] - pose[:3]
        root_dist = float(np.linalg.norm(position_error))
        joint_sq = float(np.mean((data.qpos[scene.qids] - pose[scene.qids]) ** 2))
        ambiguous = any(clip.soft_floor[max(0, t - 3):t + 4])
        down = (body_contact or data.qpos[2] < max(.09, pose[2] - .08)
                or (up[2] < .45 and clip.up[t, 2] > .62))
        self.contact_streak = self.contact_streak + 1 if down and not ambiguous else 0
        self.drift_streak = self.drift_streak + 1 if root_dist > .30 else 0
        failure = ("unexpected_fall" if self.contact_streak >= 6 else
                   "tracking_loss" if self.drift_streak >= 10 and not (training and self.local) else None)
        speed = np.mean((data.qvel[:3] - velocity[:3]) ** 2)
        tilt = np.sum((up - clip.up[t]) ** 2)
        smooth = np.mean(((action - self.previous) / LIMIT) ** 2)
        self.previous = action.copy()
        if self.local:
            xy_error, yaw_error, foot_error = self.local_errors()
            height_error = position_error[2]
            reward = (.25 + .45 * np.exp(-5 * joint_sq) + .75 * np.exp(-10 * xy_error**2)
                      + .40 * np.exp(-1.1 * yaw_error**2) + .55 * np.exp(-100 * foot_error**2)
                      + .55 * np.exp(-2.5 * tilt) + .25 * np.exp(-70 * height_error**2))
        else:
            reward = (.25 + .75 * np.exp(-5 * joint_sq) + .95 * np.exp(-28 * root_dist**2)
                      + .65 * np.exp(-2.5 * tilt) + .30 * np.exp(-3 * speed))
        reward -= .12 * (down and not ambiguous) + .06 * smooth + .035 * np.mean((action / LIMIT) ** 2)
        if clip.stance is not None:
            support = clip.stance[t]
            position = data.site_xpos[scene.sites, :2]
            stance_slip = CONTROL_HZ * np.linalg.norm(position - self.previous_feet, axis=1)
            steady_support = support & clip.stance[t - 1]
            confidence = steady_support & self.feet_on_floor
            reward += (.18 * np.mean(self.feet_on_floor == support)
                       - .22 * np.mean(steady_support & ~self.feet_on_floor)
                       - .12 * np.mean(np.minimum(stance_slip, 2.) * confidence))
            self.previous_feet = position.copy()
        return (-3. if failure else float(reward)), failure, (root_dist, joint_sq, body_contact)


    def local_errors(self):
        scene, data = self.scene, self.data
        target = self.clip.local_command[self.tick]
        frame = data.xmat[scene.trunk].reshape(3, 3)
        xy_error = np.linalg.norm(_planar_velocity(frame, data.qvel[:3]) - target[JOINT_COUNT:JOINT_COUNT + 2])
        yaw_error = abs(frame[2] @ data.qvel[3:6] - target[JOINT_COUNT + 2])
        feet = (_feet_local(scene, data, frame) - target[JOINT_COUNT + 6:JOINT_COUNT + 12]).reshape(2, 3)
        return float(xy_error), float(yaw_error), float(np.linalg.norm(feet, axis=1).mean())


class LocalEpisode(Episode):
    local = True

    def reset(self, clip, start, rng=None):
        self.history = deque(maxlen=max(HISTORY_OFFSETS) + 1)
        return super().reset(clip, start, rng)

    def observation(self):
        scene, data = self.scene, self.data
        frame = data.xmat[scene.trunk].reshape(3, 3)
        current = np.r_[frame[2], _planar_velocity(frame, data.qvel[:3]) / .5,
                        data.qvel[3:6] / 5, data.qpos[scene.qids], data.qvel[scene.dids] / 10,
                        self.previous / LIMIT, self.feet_on_floor, data.qpos[2] / .2]
        if not self.history:
            self.history.extend([current] * self.history.maxlen)
        else:
            self.history.append(current)
        command = self.clip.local_command
        indices = np.minimum(self.tick + np.array(REFERENCE_OFFSETS), len(command) - 1)
        targets = command[indices].copy()
        targets[:, JOINT_COUNT:JOINT_COUNT + 3] /= [.5, .5, 2.]
        targets[:, JOINT_COUNT + 6:JOINT_COUNT + 12] /= .2
        targets[:, -1] = (targets[:, -1] - data.qpos[2]) / .1
        return np.clip(np.r_[np.concatenate([self.history[-1 - offset] for offset in HISTORY_OFFSETS]),
                             targets.ravel()], -8., 8.).astype(np.float32)


def _worker(conn, upstream, clips, count, seed, episode_ticks, local):
    try:
        rng = np.random.default_rng(seed)
        scene = Scene(upstream)
        episode_class = LocalEpisode if local else Episode
        bodies = [episode_class(scene) for _ in range(count)]
        limits = np.zeros(count, dtype=int)
        order = rng.permutation(len(clips))
        cursor = 0

        def reset(i):
            nonlocal cursor, order
            if cursor == len(order):
                cursor = 0
                order = rng.permutation(len(clips))
            clip = clips[order[cursor]]
            cursor += 1
            start = int(rng.integers(0, max(1, len(clip.qpos) - 45)))
            phases = [phase for phase in clip.phase_starts if len(phase)]
            if phases and rng.random() < .75:
                frame = int(rng.choice(phases[rng.integers(len(phases))]))
                start = max(0, frame - int(rng.integers(0, 25)))
            limits[i] = min(len(clip.qpos) - 1, start + episode_ticks)
            return bodies[i].reset(clip, start, rng)

        conn.send(np.stack([reset(i) for i in range(count)]))
        while (packet := conn.recv()) is not None:
            actions, assistance = packet
            obs, rewards, dones = [], [], []
            for i, body in enumerate(bodies):
                reward, failure, _ = body.step(actions[i], assistance, training=True)
                done = failure is not None or body.tick >= limits[i]
                rewards.append(reward)
                dones.append(done)
                obs.append(reset(i) if done else body.observation())
            conn.send((np.stack(obs), np.array(rewards, dtype=np.float32), np.array(dones)))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        conn.send(traceback.format_exc())
    finally:
        conn.close()


class ParallelEnv:
    device = torch.device("cpu")

    def __init__(self, upstream, clips, workers, per_worker, seed, episode_ticks, assistance_steps, local=False,
                 worker_fn=_worker):
        self.count = workers * per_worker
        self.per_worker = per_worker
        self.rollout_steps = 0
        self.assistance_steps = assistance_steps
        ctx = mp.get_context("fork")
        self.children = []
        try:
            for i in range(workers):
                parent, child = ctx.Pipe()
                process = ctx.Process(target=worker_fn, args=(child, upstream, clips, per_worker, seed + i,
                                                              episode_ticks, local), daemon=True)
                process.start()
                child.close()
                self.children.append((parent, process))
            self.x = torch.from_numpy(np.concatenate(self.receive()))
        except BaseException:
            self.close()
            raise

    def receive(self):
        messages = []
        for conn, process in self.children:
            if not conn.poll(30):
                raise RuntimeError(f"simulation worker did not respond: {process.pid}")
            result = conn.recv()
            if isinstance(result, str):
                raise RuntimeError(result)
            messages.append(result)
        return messages

    def obs(self):
        return self.x

    def critic(self):
        return self.x

    def step(self, actions):
        assistance = (max(0., 1. - self.rollout_steps / self.assistance_steps)
                      if self.assistance_steps else 0.)
        self.rollout_steps += 1
        for i, (conn, _) in enumerate(self.children):
            conn.send((actions[i * self.per_worker:(i + 1) * self.per_worker].numpy(), assistance))
        x, reward, done = zip(*self.receive(), strict=True)
        self.x = torch.from_numpy(np.concatenate(x))
        return torch.from_numpy(np.concatenate(reward)), torch.from_numpy(np.concatenate(done))

    def close(self):
        for conn, process in self.children:
            if process.is_alive():
                try:
                    conn.send(None)
                except (BrokenPipeError, OSError):
                    pass
            conn.close()
        for _, process in self.children:
            process.join(2)
            if process.is_alive():
                process.terminate()
                process.join()


class Agent(nn.Module):
    def __init__(self, obs_size=OBS):
        super().__init__()
        self.actor = mlp(obs_size, 128, 96, JOINT_COUNT)
        self.critic = mlp(obs_size, 128, 96, 1)
        self.log_std = nn.Parameter(torch.full((JOINT_COUNT,), -1.8))
        nn.init.uniform_(self.actor[-1].weight, -.001, .001)
        nn.init.zeros_(self.actor[-1].bias)

    def distribution(self, x):
        return Normal(self.actor(x), self.log_std.clamp(-3., -.75).exp())

    def value(self, x):
        return self.critic(x).squeeze(-1)


_evaluation = None


def _init_evaluation(upstream, clips, state, obs_size, full_rollout, local=False):
    global _evaluation
    agent = Agent(obs_size).eval()
    agent.load_state_dict(state)
    _evaluation = (Scene(upstream), clips, agent, full_rollout, local)


@torch.inference_mode()
def _evaluate(index):
    scene, clips, agent, full_rollout, local = _evaluation
    clip = clips[index]
    output = {}
    for name in ("baseline", "policy"):
        episode = LocalEpisode(scene) if local and name == "policy" else Episode(scene)
        obs = episode.reset(clip, 0)
        failure = None
        first_failure_tick = None
        first_fall_tick = None
        root_total = joint_total = 0.
        contacts = measured = 0
        while episode.tick < len(clip.qpos) - 1:
            action = (np.zeros(JOINT_COUNT) if name == "baseline" else
                      LIMIT * agent.actor(torch.from_numpy(obs)).tanh().numpy())
            _, reason, stats = episode.step(action)
            if stats is not None:
                root, joint, contact = stats
                root_total += root
                joint_total += joint
                contacts += contact
                measured += 1
            if reason is not None and failure is None:
                failure, first_failure_tick = reason, episode.tick
            if reason == "unexpected_fall" and first_fall_tick is None:
                first_fall_tick = episode.tick
            if reason == "numerical" or (reason is not None and not full_rollout):
                break
            if name == "policy":
                obs = episode.observation()
        reached_end = episode.tick == len(clip.qpos) - 1 and reason != "numerical"
        root_error = root_total / measured if measured else None
        joint_error = (joint_total / measured) ** .5 if measured else None
        if reached_end and failure is None and (root_error > MAX_MEAN_ROOT_M or joint_error > MAX_RMS_JOINT_RAD):
            failure = "tracking_quality"
        output[name] = dict(completed=reached_end and failure is None, reached_end=reached_end,
                            failure=failure, seconds=(first_failure_tick or episode.tick) / CONTROL_HZ,
                            first_unexpected_fall_s=(first_fall_tick / CONTROL_HZ
                                                      if first_fall_tick is not None else None),
                            simulated_seconds=episode.tick / CONTROL_HZ,
                            expected_seconds=(len(clip.qpos) - 1) / CONTROL_HZ,
                            root_mae_m=root_error, joint_rmse_rad=joint_error, body_contact_steps=contacts)
    return clip.name, output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("train", "evaluate"))
    cli.add_argument("refs", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--upstream", type=Path, required=True)
    cli.add_argument("--report", type=Path)
    cli.add_argument("--follow", choices=("world", "local"), default="world")
    cli.add_argument("--full-rollout", action="store_true",
                     help="keep simulating after a fall and report the first failure time")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--expected", type=int, default=77)
    cli.add_argument("--workers", type=int, default=12)
    cli.add_argument("--per-worker", type=int, default=6)
    cli.add_argument("--updates", type=int, default=100)
    cli.add_argument("--horizon", type=int, default=48)
    cli.add_argument("--episode-ticks", type=int, default=160)
    cli.add_argument("--assistance-updates", type=int, default=0,
                     help="fade the training-only root assistance over this many PPO updates")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if min(args.workers, args.per_worker, args.episode_ticks) < 1:
        cli.error("worker counts and episode length must be positive")
    if not 0 <= args.assistance_updates < args.updates:
        cli.error("assistance must leave at least one completely unassisted training update")
    upstream = pinned("mozi_rl", args.upstream)
    clips, digest = load_clips(args.refs, args.expected)
    has_stance = clips[0].stance is not None
    obs_size = OBS + CONTACT_OBS if has_stance else OBS
    layout = STANCE_LAYOUT if has_stance else LAYOUT
    local = args.follow == "local"
    if local:
        prepare_local_commands(upstream, clips)
        layout, obs_size = LOCAL_LAYOUT, LOCAL_OBS
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.mode == "train":
        if args.checkpoint.exists() and not args.resume:
            cli.error("existing checkpoint: use --resume or a fresh output")
        print(f"clips={len(clips)} workers={args.workers} simulation_envs={args.workers * args.per_worker} "
              f"assistance_updates={args.assistance_updates} horizon={args.horizon} follow={args.follow}", flush=True)
        env = ParallelEnv(upstream, clips, args.workers, args.per_worker, args.seed, args.episode_ticks,
                          args.assistance_updates * args.horizon, local=local)
        try:
            train(env, (), args.checkpoint, updates=args.updates, horizon=args.horizon,
                  minibatch=512, seed=args.seed, lr=3e-4, agent_factory=partial(Agent, obs_size),
                  action_limit=LIMIT, layout=layout, fingerprint=digest,
                  resume=args.checkpoint if args.resume else None)
        finally:
            env.close()
    else:
        if args.report is None:
            cli.error("evaluate requires --report")
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if (checkpoint["layout"], checkpoint["clips_sha256"]) != (layout, digest):
            raise ValueError("checkpoint does not match the reference library")
        results = {}
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_evaluation,
                                 initargs=(upstream, clips, checkpoint["agent"], obs_size, args.full_rollout, local)) as pool:
            jobs = [pool.submit(_evaluate, i) for i in range(len(clips))]
            for future in as_completed(jobs):
                name, result = future.result()
                results[name] = result
                print(name, *(f"{k}={v['seconds']:.2f}s:{v['failure'] or 'complete'}"
                              for k, v in result.items()), flush=True)
        metrics = {}
        for name in ("baseline", "policy"):
            records = [pair[name] for pair in results.values()]
            metrics[name] = dict(completed=sum(row["completed"] for row in records),
                                 reached_end=sum(row["reached_end"] for row in records),
                                 unexpected_fall_clips=sum(row["first_unexpected_fall_s"] is not None
                                                           for row in records),
                                 failures=dict(Counter(row["failure"] for row in records if row["failure"])),
                                 median_seconds=float(np.median([row["seconds"] for row in records])),
                                 simulated_seconds=sum(row["simulated_seconds"] for row in records),
                                 total_seconds=sum(row["seconds"] for row in records))
        report = dict(layout=layout, clips_sha256=digest, updates=checkpoint["updates"],
                      clips=len(results), max_mean_root_m=MAX_MEAN_ROOT_M,
                      full_rollout=args.full_rollout,
                      max_rms_joint_rad=MAX_RMS_JOINT_RAD, metrics=metrics,
                      results=dict(sorted(results.items())))
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report["metrics"]), flush=True)


if __name__ == "__main__":
    main()
