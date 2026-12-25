"""Train and evaluate a shared MOZI reference tracking policy in CPU MuJoCo."""
import argparse
from collections import Counter, deque
from copy import copy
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

from .mozi_contact_reset import align_start
from .mozi import JOINT_COUNT, position_scene
from .mozi_bam import ACTUATORS, BamDrive, bam_model, calibration, describe_actuator
from .mozi_robot import check_resume, VARIANT
from .mozi_flex import LEG_JOINTS, MODES, LegFlex, case_seed, describe_flex
from .mozi_mocap_reference import CONTROL_HZ
from .mozi_gravity import DynamicGravity, checkpoint_load_model, configured, dynamic_gain, prepare_gravity, settings
from .mozi_virtual_contact import LoadModel
from .mozi_virtual_contact import (CONTACT_MODES, ContactModel, ContactObserver, check_contact_model,
                                   checkpoint_contact_mode)
from .train import DualEncoder, mlp, train
from .upstream import pinned


LAYOUT = "mozi-lafan1-residual-v1"
STANCE_LAYOUT = "mozi-lafan1-stance-v2"
LOCAL_LAYOUT = "mozi-lafan1-local-v1"
TINY_SONIC_LAYOUT = "mozi-tiny-sonic-local-v1"
FOOT_ERROR_LAYOUT = "mozi-tiny-sonic-local-foot-error-v1"
ROUTE_ERROR_LAYOUT = "mozi-tiny-sonic-local-route-error-v1"
WIDE_ROUTE_ERROR_LAYOUT = "mozi-tiny-sonic-local-route-error-wide-v1"
ROUTE_ERROR_LAYOUTS = (ROUTE_ERROR_LAYOUT, WIDE_ROUTE_ERROR_LAYOUT)
OBS = 19 + JOINT_COUNT * 5
CONTACT_OBS = 4
HISTORY_OFFSETS = (8, 5, 3, 1, 0)
REFERENCE_OFFSETS = (0, 1, 4, 8, 12)
LOCAL_FRAME = 11 + 3 * JOINT_COUNT
LOCAL_GOAL = 15 + JOINT_COUNT
LOCAL_PROPRIO = LOCAL_FRAME * len(HISTORY_OFFSETS)
LOCAL_OBS = LOCAL_PROPRIO + LOCAL_GOAL * len(REFERENCE_OFFSETS)
FOOT_ERROR_DIM = 6
ROUTE_ERROR_DIM = 4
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
    ground_contact_names: tuple[str, ...] = ()
    ground_contacts: np.ndarray | None = None
    control_pose: np.ndarray | None = None
    control_command: np.ndarray | None = None
    reset_from_targets: bool = False
    transfer_targets: np.ndarray | None = None
    swing_weights: np.ndarray | None = None
    control_up: np.ndarray | None = None
    still: np.ndarray | None = None
    stance_control: tuple | None = None
    yaw_offset: np.ndarray | None = None
    ankle_command: np.ndarray | None = None
    heading_mask: np.ndarray | None = None
    ankle_roll_weight: np.ndarray | None = None
    reward_pose: np.ndarray | None = None
    swing_roll: np.ndarray | None = None
    phase_offsets: np.ndarray | None = None
    gravity_offset: np.ndarray | None = None
    residual_scale: float = 1.
    load_model: LoadModel | None = None
    dynamic_gain: float = 1.
    step_turn: object | None = None

    def progress_target(self, tick):
        return (self.qpos if self.reward_pose is None else self.reward_pose)[tick]


def load_clips(folder, expected, *, allow_flight=False):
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
            contact_names = tuple(data["ground_contact_names"].tolist()) if "ground_contact_names" in data else ()
            ground_contacts = data["ground_contacts"] if "ground_contacts" in data else None
        if (len(qpos) < 3 or qpos.shape != (len(qpos), 26) or qvel.shape != (len(qpos), 25)
                or up.shape != (len(qpos), 3) or mask.shape != (len(qpos),)
                or (stance is not None and (stance.shape != (len(qpos), 2)
                                            or (not allow_flight and not stance.any(axis=1).all())))
                or not all(np.isfinite(x).all() for x in (qpos, qvel, up))):
            raise ValueError(f"invalid reference: {path}")
        if (bool(contact_names) != (ground_contacts is not None) or
                (ground_contacts is not None and (not allow_flight or ground_contacts.dtype != np.bool_
                    or ground_contacts.shape != (len(qpos), len(contact_names))
                    or not all(isinstance(name, str) for name in contact_names)
                    or len(set(contact_names)) != len(contact_names)))):
            raise ValueError(f"invalid planned body contacts: {path}")
        phases = ()
        if stance is not None:
            speed = np.linalg.norm(gaussian_filter1d(qvel[:, :2], 10., axis=0), axis=1)
            turn = np.abs(gaussian_filter1d(qvel[:, 5], 8.))
            phases = tuple(np.flatnonzero(phase[:-45]) for phase in
                           ((speed > .10) & (turn < .45), (speed < .045) & (turn < .25), turn > .55))
        clips.append(Clip(path.stem, qpos, qvel, up, mask, stance, phases,
                          ground_contact_names=contact_names, ground_contacts=ground_contacts))
    if len({clip.stance is None for clip in clips}) != 1:
        raise ValueError("do not mix contact-annotated and unannotated references")
    return clips, fingerprint.hexdigest()


class Scene:
    def __init__(self, upstream, model=None, *, actuator="position", contact_reset=False, leg_command_speed=None,
                 integration_steps=1):
        if (type(integration_steps) is not int or integration_steps not in (1, 2, 4, 8)
                or (integration_steps != 1 and actuator != "bam")):
            raise ValueError("积分步长对照仅用于标称 BAM 模型，细分数为 1、2、4 或 8")
        self.integration_steps = integration_steps
        self.contact_reset = contact_reset
        self.leg_command_speed = leg_command_speed
        if actuator not in ACTUATORS or (model is not None and actuator != "position"):
            raise ValueError("incompatible actuator or custom scene")
        self.actuator = actuator
        self.profile = None if actuator == "position" else calibration(upstream)
        if self.profile is not None:
            model = bam_model(self.profile)
        self.model = position_scene(upstream).compile() if model is None else model
        model = self.model
        joint_ids = model.actuator_trnid[:, 0]
        self.leg_actuators = None
        if leg_command_speed is not None:
            if not np.isfinite(leg_command_speed) or leg_command_speed <= 0:
                raise ValueError("腿关节指令转速上限须为有限正数")
            self.leg_actuators = np.array([model.actuator(f"{side}_{name}").id
                                           for side in ("right", "left") for name in LEG_JOINTS])
        self.qids = model.jnt_qposadr[joint_ids]
        self.dids = model.jnt_dofadr[joint_ids]
        self.lower, self.upper = (model.actuator_ctrlrange if self.profile is None else model.jnt_range[joint_ids]).T
        self.trunk = model.body("trunk").id
        self.floor = model.geom("floor").id
        self.support_geoms = [self.floor, *(i for i in range(model.ngeom)
                                           if model.geom(i).name.startswith("terrain_step_"))]
        sole = "foot_collision_1" if self.profile is None else "sole_collision"
        self.feet = [model.geom(f"{side}_{sole}").id for side in ("right", "left")]
        self.sites = [model.site(f"{side}_foot").id for side in ("right", "left")]
        self.substeps = round(1 / (CONTROL_HZ * model.opt.timestep))
        if (model.nu != JOINT_COUNT or model.joint("trunk_freejoint").qposadr.item() != 0
                or abs(self.substeps * CONTROL_HZ * model.opt.timestep - 1.) > 1e-8):
            raise ValueError("unexpected MOZI control layout or rate")
        # substeps 仍表示每个控制周期内的舵机更新次数，额外积分不推进通信队列。
        if integration_steps != 1:
            model.opt.timestep /= integration_steps


def _planar_velocity(frame, velocity):
    heading = frame[:2, 0]
    heading = heading / max(float(np.linalg.norm(heading)), 1e-8)
    return np.array([heading @ velocity[:2], -heading[1] * velocity[0] + heading[0] * velocity[1]])


def _route_observation(frame, position, reference):
    """将同拍路线误差转为机身前向、侧向和连续的航向误差。"""
    w, x, y, z = reference[3:7]
    target_yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    heading_error = target_yaw - np.arctan2(frame[1, 0], frame[0, 0])
    translation = _planar_velocity(frame, reference[:2] - position[:2]) / .30
    return np.r_[translation, np.sin(heading_error), np.cos(heading_error)]


def _route_recovery_reward(error):
    """惩罚同拍累计路线与航向偏差，限制大偏差时的惩罚幅度。"""
    distance = min(float(np.linalg.norm(error[:2])), 2.)
    angle = abs(np.arctan2(error[2], error[3])) / np.pi
    return -.50 * distance - .40 * angle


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


def planned_ground_mask(scene, clip):
    if clip.ground_contacts is None:
        return None
    geoms = [scene.model.geom(name).id for name in clip.ground_contact_names]
    allowed = np.zeros((len(clip.qpos), scene.model.ngeom), dtype=bool)
    allowed[:, geoms] = clip.ground_contacts
    return allowed


class Episode:
    local = False
    route_recovery_reward = False

    @property
    def command_phase(self):
        return self.tick

    @property
    def next_command_phase(self):
        return self.command_phase + 1

    def control_pose_at(self, phase):
        plan = getattr(self.clip, "step_turn", None)
        if plan is not None:
            if phase == self.tick+1 and self.turn_gate.last == self.tick and self.turn_gate.factor < 1.:
                j = int(np.argmax(plan.swing[phase]))
                ids = self.scene.qids[self.scene.leg_actuators.reshape(2, 6)[j]]
                pose = plan.pose[phase].copy()
                prev = plan.pose[self.turn_gate.start, ids]
                pose[ids] = prev + self.turn_gate.factor*(pose[ids]-prev)
                return pose
            return plan.pose[phase]
        poses = self.clip.qpos if self.clip.control_pose is None else self.clip.control_pose
        return poses[phase]

    def __init__(self, scene, rate_tracking_reward=False, *, plastic_flex="rigid", flex_seed=42):
        if scene.profile is not None:
            # BAM updates model friction after each substep. Never share it between environments.
            scene = copy(scene)
            scene.model = copy(scene.model)
        self.flex = None if plastic_flex == "rigid" else LegFlex(scene.model, plastic_flex, flex_seed)
        self.scene = scene
        self.rate_tracking_reward = rate_tracking_reward
        self.data = mj.MjData(scene.model)
        self.drive = None
        if scene.profile is not None:
            seed = flex_seed if isinstance(flex_seed, np.random.SeedSequence) else np.random.SeedSequence(flex_seed)
            self.drive = BamDrive(scene, self.data, np.random.SeedSequence(seed.entropy, spawn_key=(*seed.spawn_key, 1)))
        self.inverse = np.empty(4)
        self.relative = np.empty(4)

    def reset(self, clip, start, rng=None):
        scene, data = self.scene, self.data
        self.clip = clip
        self.dynamic_gravity = None
        if getattr(clip, "load_model", None) is not None:
            if self.drive is None or clip.residual_scale != 1. or clip.gravity_offset is not None:
                raise ValueError("动态补偿需要 BAM 和完整残差，不能重复叠加静态补偿")
            self.dynamic_gravity = DynamicGravity(scene, self.drive.controller, clip.load_model, LIMIT, clip.dynamic_gain)
        if self.flex is not None:
            self.flex.reset()
        self.tick = start
        if getattr(clip, "step_turn", None) is not None:
            from .mozi_step_turn import TransferGate
            if self.dynamic_gravity is None or scene.leg_actuators is None:
                raise ValueError("分步转身要求虚拟载荷和腿关节限速")
            self.turn_gate = TransferGate()
        self.previous = np.zeros(JOINT_COUNT)
        self.contact_streak = self.drift_streak = 0
        mj.mj_resetData(scene.model, data)
        use_targets = getattr(clip, "reset_from_targets", False)
        if use_targets and (clip.control_pose is None or not scene.contact_reset):
            raise ValueError("从控制目标起步需要接触校正和独立控制轨迹")
        data.qpos[:] = clip.control_pose[start] if use_targets else clip.qpos[start]
        data.qvel[:6] = np.clip(clip.qvel[start, :6], -5., 5.)
        data.qvel[6:] = np.clip(clip.qvel[start, 6:], -12., 12.)
        if use_targets:
            lo, hi = max(0, start - 1), min(len(clip.qpos) - 1, start + 1)
            delta = (clip.control_pose[hi] - clip.control_pose[lo]) * (CONTROL_HZ / (hi - lo))
            data.qvel[2] = np.clip(delta[2], -.6, .6)
            data.qvel[scene.dids] = np.clip(delta[scene.qids], -12., 12.)
        if rng is not None:
            data.qvel[:3] += rng.normal(0., .035, 3)
            data.qvel[3:6] += rng.normal(0., .10, 3)
        self.reset_metrics = None
        if scene.contact_reset:
            if clip.stance is None:
                raise ValueError("contact reset requires a stance reference")
            self.reset_metrics = align_start(scene, data, clip.stance[start], keep_pose=use_targets)
        self.target = data.qpos[scene.qids].copy()
        if scene.leg_actuators is not None:
            self.target = np.clip(self.target, scene.lower, scene.upper)
        self.command_speed_peak = 0.
        self.command_slew_samples = 0
        if self.drive is None:
            data.ctrl[:] = self.target
        else:
            self.drive.reset()
        mj.mj_forward(scene.model, data)
        self.previous_feet = data.site_xpos[scene.sites, :2].copy()
        self.feet_on_floor, _ = self.floor_contacts()
        if self.reset_metrics is not None:
            self.reset_metrics["contact_match"] = bool(np.array_equal(self.feet_on_floor, clip.stance[start]))
        return self.observation()

    def floor_contacts(self):
        scene, data = self.scene, self.data
        contact = data.contact.geom[:data.ncon]
        on_floor = np.isin(contact, scene.support_geoms).any(axis=1)
        floor_contacts = contact[on_floor]
        support = (floor_contacts[:, :, None] == scene.feet).any(axis=(0, 1))
        return support, bool(np.any(~np.isin(floor_contacts, [*scene.support_geoms, *scene.feet]).all(axis=1)))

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

    def _step_physics(self):
        if self.drive is not None:
            self.drive.step(self.scene, self.target, self.flex)
        elif self.flex is None:
            mj.mj_step(self.scene.model, self.data, nstep=self.scene.substeps)
        else:
            self.flex.step(self.scene, self.data)

    def step(self, action, assistance=0., training=False):
        scene, data, clip = self.scene, self.data, self.clip
        phase = self.next_command_phase
        if getattr(clip, "step_turn", None) is not None:
            loads = self.dynamic_gravity.observer.predict(self)
            self.turn_gate.update(self.tick, clip.step_turn.swing[phase], loads)
        control = self.control_pose_at(phase)
        base = control[scene.qids]
        if self.dynamic_gravity is not None:
            base = base + self.dynamic_gravity.step(self, control)
        elif getattr(clip, "gravity_offset", None) is not None:
            base = base + clip.gravity_offset[phase]
        self.tick += 1
        t = self.tick
        pose, velocity = clip.qpos[t], clip.qvel[t]
        target = np.clip(base + action, scene.lower, scene.upper)
        legs = scene.leg_actuators
        if legs is not None:
            previous = self.target[legs]
            step = scene.leg_command_speed / CONTROL_HZ
            limited = np.clip(target[legs], previous - step, previous + step)
            self.command_slew_samples += int(np.count_nonzero(limited != target[legs]))
            self.command_speed_peak = max(self.command_speed_peak, float(np.abs(limited - previous).max() * CONTROL_HZ))
            target[legs] = limited
            action = action.copy()
            action[legs] = limited - base[legs]
        self.target = target
        if self.drive is None:
            data.ctrl[:] = self.target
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
        self._step_physics()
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
            xy_error, yaw_error, foot_error = self.local_errors(training=training)
            height_error = position_error[2]
            reward = (.25 + .45 * np.exp(-5 * joint_sq) + .75 * np.exp(-10 * xy_error**2)
                      + .40 * np.exp(-1.1 * yaw_error**2) + .55 * np.exp(-100 * foot_error**2)
                      + .55 * np.exp(-2.5 * tilt) + .25 * np.exp(-70 * height_error**2))
            if self.rate_tracking_reward:
                # Preserve pressure near the acceptance thresholds where
                # the existing exponential reward changes only slightly.
                reward -= .45 * min(xy_error / .12, 2.5) + .16 * min(yaw_error / .65, 2.5)
            if training and self.route_recovery_reward:
                frame = data.xmat[scene.trunk].reshape(3, 3)
                reward += _route_recovery_reward(_route_observation(frame, data.qpos, pose))
        else:
            reward = (.25 + .75 * np.exp(-5 * joint_sq) + .95 * np.exp(-28 * root_dist**2)
                      + .65 * np.exp(-2.5 * tilt) + .30 * np.exp(-3 * speed))
        reward -= .12 * (down and not ambiguous) + .06 * smooth + .035 * np.mean((action / LIMIT) ** 2)
        if clip.stance is not None:
            plan = getattr(clip, "step_turn", None)
            stance = plan.stance if training and plan is not None else clip.stance
            support = stance[t]
            position = data.site_xpos[scene.sites, :2]
            stance_slip = CONTROL_HZ * np.linalg.norm(position - self.previous_feet, axis=1)
            steady_support = support & stance[t - 1]
            confidence = steady_support & self.feet_on_floor
            reward += (.18 * np.mean(self.feet_on_floor == support)
                       - .22 * np.mean(steady_support & ~self.feet_on_floor)
                       - .12 * np.mean(np.minimum(stance_slip, 2.) * confidence))
            self.previous_feet = position.copy()
        return (-3. if failure else float(reward)), failure, (root_dist, joint_sq, body_contact)


    def local_errors(self, *, training=False):
        scene, data = self.scene, self.data
        target = self.clip.local_command[self.tick]
        if training and getattr(self.clip, "step_turn", None) is not None and self.clip.step_turn.active[self.tick]:
            target = self.clip.step_turn.command[self.tick]
        frame = data.xmat[scene.trunk].reshape(3, 3)
        speed = target[JOINT_COUNT:JOINT_COUNT + 2]
        if training and self.clip.reward_pose is not None:
            speed = self.clip.control_command[self.tick, JOINT_COUNT:JOINT_COUNT + 2]
        xy_error = np.linalg.norm(_planar_velocity(frame, data.qvel[:3]) - speed)
        yaw_error = abs(frame[2] @ data.qvel[3:6] - target[JOINT_COUNT + 2])
        feet = (_feet_local(scene, data, frame) - target[JOINT_COUNT + 6:JOINT_COUNT + 12]).reshape(2, 3)
        return float(xy_error), float(yaw_error), float(np.linalg.norm(feet, axis=1).mean())


class LocalEpisode(Episode):
    local = True
    observe_foot_error = False
    observe_route_error = False
    contact_observation = "truth"
    contact_model = None
    clock_holding = False

    def step(self, action, assistance=0., training=False):
        phase, next_phase = self.command_phase, self.next_command_phase
        scale = getattr(self.clip, "residual_scale", 1.)
        if scale != 1.:
            action = action * scale
        schedule = getattr(self.clip, "stance_control", None)
        if schedule is not None:
            from .mozi_stance_control import apply_stance_control
            braking = getattr(self.clip, "braking_weight", None)
            if self.phase_lead is not None:
                action = self.phase_lead.step(
                    action, schedule[0], self.clip.phase_offsets[next_phase],
                    self.data.xmat[self.scene.trunk].reshape(3, 3), self.data.qvel[3:6], LIMIT)
            if self.speed_recovery is not None:
                action = self.speed_recovery.step(
                    action, schedule[0], self.data.xmat[self.scene.trunk].reshape(3, 3),
                    self.data.qvel, self.clip.stance[phase], schedule[1][next_phase],
                    braking[next_phase], LIMIT)
            if self.stride_feedback is not None:
                action = self.stride_feedback.step(
                    action, schedule[0], self.clip.stride_profile, phase,
                    self.data.xmat[self.scene.trunk].reshape(3, 3), self.data.qvel,
                    schedule[1][next_phase], braking[next_phase], LIMIT)
            if getattr(self.clip, "tilt_recovery", False):
                from .mozi_stance_control import pitch_recovery, step_recovery, tilt_recovery
                recover = {"step": step_recovery, "pitch": pitch_recovery}.get(
                    self.clip.tilt_recovery, tilt_recovery)
                t = next_phase
                action, self.tilt_risk = recover(
                    action, schedule[0], self.clip.control_command[t, schedule[0]],
                    self.data.xmat[self.scene.trunk, 6:8], self.data.qvel[3:5], self.tilt_risk,
                    schedule[1][t], braking[t], LIMIT)
            profile = getattr(self.clip, "swing_roll", None)
            if profile is not None:
                from .mozi_stance_control import swing_roll_feedback
                t = phase
                error = (self.data.xmat[self.scene.trunk, 7] - self.clip.up[t, 1]
                         + .06 * (self.data.qvel[3] - self.clip.qvel[t, 3]))
                action = swing_roll_feedback(action, schedule[0], profile[min(t + 3, len(profile) - 1)],
                                             error, braking[t + 1], LIMIT)
            if braking is not None and braking[next_phase] <= 0.:
                self.braking_error = 0.
            elif braking is not None:
                from .mozi_stance_control import braking_feedback
                if self.clip.brake_speed:
                    from .mozi_stance_control import braking_speed
                    frame = self.data.xmat[self.scene.trunk].reshape(3, 3)
                    measured = _planar_velocity(frame, self.data.qvel[:3])[0]
                    action, self.braking_error = braking_speed(
                        action, schedule[0], self.braking_error, self.clip.control_command[phase, 19],
                        measured, braking[next_phase], LIMIT)
                action = braking_feedback(
                    action, schedule[0], self.data.xmat[self.scene.trunk, 6:8],
                    self.clip.up[phase, :2], self.data.qvel[3:5],
                    self.clip.qvel[phase, 3:5], braking[next_phase], LIMIT)
            weights = getattr(self.clip, "ankle_roll_weight", None)
            if weights is not None:
                from .mozi_stance_control import reduce_ankle_roll
                action = reduce_ankle_roll(action, schedule[0][:, 5], weights[next_phase], LIMIT)
            ankle = getattr(self.clip, "ankle_command", None)
            if ankle is not None:
                from .mozi_stance_control import ankle_feedback
                forward = self.data.xmat[self.scene.trunk, [0, 3]]
                speed = self.data.qvel[:2] @ forward / max(np.linalg.norm(forward), 1.e-8)
                self.ankle_error, delta = ankle_feedback(self.ankle_error, ankle[next_phase], speed)
                if delta:
                    idx = schedule[0][:, 4]
                    action = action.copy()
                    action[idx] = np.clip(action[idx] + delta, -LIMIT, LIMIT)
            offsets = getattr(self.clip, "yaw_offset", None)
            if offsets is not None and offsets[next_phase]:
                yaw = schedule[0][:, 2]
                action = action.copy()
                action[yaw] = np.clip(action[yaw] + offsets[next_phase], -LIMIT, LIMIT)
            action = apply_stance_control(action, schedule, next_phase, LIMIT)
            mask = getattr(self.clip, "heading_mask", None)
            if mask is not None and mask[next_phase]:
                from .mozi_stance_control import still_heading_feedback
                forward = self.data.xmat[self.scene.trunk, [0, 3]]
                feet = self.data.site_xmat[self.scene.sites][:, [0, 3]]
                action, self.previous_heading = still_heading_feedback(
                    action, schedule[0][:, 2], forward, feet, LIMIT, self.previous_heading)
            else:
                self.previous_heading = None
        return super().step(action, assistance, training)

    def reset(self, clip, start, rng=None):
        self.history = deque(maxlen=max(HISTORY_OFFSETS) + 1)
        if self.contact_observation == "virtual":
            if not hasattr(self, "contact_observer"):
                self.contact_observer = ContactObserver(self.scene, self.contact_model)
            self.contact_observer.reset()
        self.tilt_risk = 0.
        self.phase_lead = None
        if getattr(clip, "phase_offsets", None) is not None:
            from .mozi_phase_lead import PhaseLead
            self.phase_lead = PhaseLead()
        self.speed_recovery = None
        if getattr(clip, "speed_recovery", False):
            from .mozi_stride_feedback import SpeedRecovery
            self.speed_recovery = SpeedRecovery()
        self.stride_feedback = None
        if getattr(clip, "stride_profile", None) is not None:
            from .mozi_stride_feedback import StrideFeedback
            self.stride_feedback = StrideFeedback()
        self.ankle_error = 0.
        self.braking_error = 0.
        self.previous_heading = None
        return super().reset(clip, start, rng)

    def observation(self):
        scene, data = self.scene, self.data
        frame = data.xmat[scene.trunk].reshape(3, 3)
        contacts = self.feet_on_floor
        if self.contact_observation == "masked":
            contacts = (.5, .5)
        elif self.contact_observation == "virtual":
            contacts = self.contact_observer.predict(self)
        current = np.r_[frame[2], _planar_velocity(frame, data.qvel[:3]) / .5,
                        data.qvel[3:6] / 5, data.qpos[scene.qids], data.qvel[scene.dids] / 10,
                        self.previous / LIMIT, contacts, data.qpos[2] / .2]
        if not self.history:
            self.history.extend([current] * self.history.maxlen)
        else:
            self.history.append(current)
        command = self.clip.control_command
        if getattr(self.clip, "step_turn", None) is not None:
            command = self.clip.step_turn.command
        if command is None:
            command = self.clip.local_command
        phase = self.command_phase
        offsets = np.zeros(len(REFERENCE_OFFSETS), dtype=int) if self.clock_holding else np.array(REFERENCE_OFFSETS)
        indices = np.minimum(phase + offsets, len(command) - 1)
        targets = command[indices].copy()
        if self.clock_holding:
            targets[:, :JOINT_COUNT] = self.control_pose_at(phase)[scene.qids]
            targets[:, JOINT_COUNT:JOINT_COUNT + 3] = 0.
        targets[:, JOINT_COUNT:JOINT_COUNT + 3] /= [.5, .5, 2.]
        targets[:, JOINT_COUNT + 6:JOINT_COUNT + 12] /= .2
        targets[:, -1] = (targets[:, -1] - data.qpos[2]) / .1
        history = np.concatenate([self.history[-1 - offset] for offset in HISTORY_OFFSETS])
        if self.observe_foot_error:
            desired_feet = command[phase, JOINT_COUNT + 6:JOINT_COUNT + 12]
            error = (desired_feet - _feet_local(scene, data, frame)) / .05
            history = np.concatenate((history, error))
        if self.observe_route_error:
            error = _route_observation(frame, data.qpos, self.clip.qpos[phase])
            history = np.concatenate((history, error))
        return np.clip(np.concatenate((history, targets.ravel())), -8., 8.).astype(np.float32)


def _worker(conn, upstream, clips, count, seed, episode_ticks, local, rate_tracking_reward=False,
            adaptive_reference_sampling=False, plastic_flex="rigid", flex_seed=42, actuator="position", contact_reset=False,
            leg_command_speed=None, support_reward=False, transfer_reward=False, swing_reward="off",
            progress_reward=False, turning_reward=False, switch_start_ratio=0., switch_speed_ticks=0,
            observation_layout=None, contact_observation="truth", contact_model=None,
            route_recovery_reward=False, tracking_loss_sampling=False, foot_loading_reward="off",
            tracking_loss_bank=None):
    difficulty = []
    visits = []
    restarted_from_difficulty = 0
    switch_restarts = switch_leads = 0
    collected = 0
    speed_stats = []
    restarts = 0
    loss_sampler = foot_reward = None
    try:
        rng = np.random.default_rng(seed)
        scene = Scene(upstream, actuator=actuator, contact_reset=contact_reset,
                      leg_command_speed=leg_command_speed)
        episode_class = LocalEpisode if local else Episode
        if support_reward:
            from .mozi_load_train import SupportRewardEpisode
            episode_class = SupportRewardEpisode
        if transfer_reward:
            from .mozi_transfer_reward import TransferEpisode, load_targets
            for clip in clips:
                clip.transfer_targets = load_targets(clip.step_turn.stance if clip.step_turn else clip.stance)
            episode_class = TransferEpisode
            if swing_reward != "off":
                from .mozi_swing_reward import SwingEpisode, swing_weights, prepare_posture
                posture = swing_reward if swing_reward in ("height", "support") else None
                for clip in clips:
                    clip.swing_weights = swing_weights(clip.step_turn.stance if clip.step_turn else clip.stance)
                    if posture:
                        prepare_posture(clip)
                if swing_reward == "plant":
                    from .mozi_plant_reward import PlantEpisode
                    episode_class = partial(PlantEpisode, stride=True)
                elif swing_reward == "sweep":
                    from .mozi_sweep_reward import SweepEpisode
                    episode_class = partial(SweepEpisode, stride=True)
                else:
                    episode_class = partial(SwingEpisode, stride=swing_reward == "stride", posture=posture)
        bodies = [episode_class(scene, rate_tracking_reward=rate_tracking_reward, plastic_flex=plastic_flex,
                                flex_seed=np.random.SeedSequence([flex_seed, seed, i])) for i in range(count)]
        for body in bodies:
            body.observe_foot_error = observation_layout == FOOT_ERROR_LAYOUT
            body.observe_route_error = observation_layout in ROUTE_ERROR_LAYOUTS
            body.contact_observation = contact_observation
            body.contact_model = contact_model
            body.route_recovery_reward = route_recovery_reward
        limits = np.zeros(count, dtype=int)
        if progress_reward or turning_reward:
            from .mozi_progress_reward import ProgressReward, TurningReward
            reward_type = TurningReward if turning_reward else ProgressReward
            progress = [reward_type() for _ in bodies]
        if adaptive_reference_sampling:
            difficulty = [np.zeros((len(clip.qpos) + CONTROL_HZ - 1) // CONTROL_HZ) for clip in clips]
            visits = [np.zeros_like(buckets, dtype=int) for buckets in difficulty]
            initial_frame = np.zeros(count, dtype=int)
        if adaptive_reference_sampling or tracking_loss_sampling:
            using_clip = np.zeros(count, dtype=int)
        if tracking_loss_sampling:
            from .mozi_failure_sampling import TrackingLossSampler
            loss_sampler = TrackingLossSampler(clips, count, tracking_loss_bank)
        if foot_loading_reward != "off":
            from .mozi_foot_loading import LOAD_TICKS, FootLoadingReward
            foot_reward = FootLoadingReward(scene, clips, foot_loading_reward)
            loading_streak = np.zeros((count, 2), dtype=int)
        if switch_start_ratio:
            from .mozi_switch_sampling import switch_frames, switch_start
            candidates = [switch_frames(c.stance, c.local_command, c.control_command, episode_ticks)
                          for c in clips]
            if switch_speed_ticks:
                from .mozi_switch_sampling import SPEED_CAPS, curriculum_start, speed_pools, speed_stage
                pools = [speed_pools(ids, c.qvel) for ids, c in zip(candidates, clips, strict=True)]
                speed_stats = [dict(count=0, peak=0., total=0.) for _ in SPEED_CAPS]
            if not any(map(len, candidates)):
                raise ValueError("没有可供训练的换脚速度突变片段")
        order = rng.permutation(len(clips))
        cursor = 0

        def reset(i):
            nonlocal cursor, order, restarts, restarted_from_difficulty
            nonlocal switch_restarts, switch_leads
            if cursor == len(order):
                cursor = 0
                order = rng.permutation(len(clips))
            clip_id = order[cursor]
            clip = clips[clip_id]
            cursor += 1
            start = int(rng.integers(0, max(1, len(clip.qpos) - 45)))
            phases = [phase for phase in clip.phase_starts if len(phase)]
            if phases and rng.random() < .75:
                frame = int(rng.choice(phases[rng.integers(len(phases))]))
                start = max(0, frame - int(rng.integers(0, 25)))
            restarts += 1
            if switch_speed_ticks:
                stage = speed_stage(collected, switch_speed_ticks)
                choice = curriculum_start(pools[clip_id], stage, switch_start_ratio, rng)
            else:
                choice = switch_start(candidates[clip_id], switch_start_ratio, rng) if switch_start_ratio else None
            if choice is not None:
                start, lead = choice
                if switch_speed_ticks:
                    stat = speed_stats[stage]
                    speed = float(np.linalg.norm(clip.qvel[start, :2]))
                    stat["count"] += 1
                    stat["total"] += speed
                    stat["peak"] = max(stat["peak"], speed)
                switch_restarts += 1
                switch_leads += int(lead > 0)
            elif adaptive_reference_sampling:
                priority = np.maximum(difficulty[clip_id] - 1., 0.)**2
                priority[visits[clip_id] < 4] = 0.
                total = priority.sum()
                if total > 0. and rng.random() < .35:
                    bucket = rng.choice(len(priority), p=priority / total)
                    # Start shortly before the difficult section so the policy
                    # first experiences the transition into that section.
                    start = int(np.clip(bucket * CONTROL_HZ - rng.integers(12, 25),
                                        0, max(0, len(clip.qpos) - 45)))
                    restarted_from_difficulty += 1
            if loss_sampler is not None:
                start = loss_sampler.start(i, clip_id, start, rng)
            if adaptive_reference_sampling or loss_sampler is not None:
                using_clip[i] = clip_id
            if adaptive_reference_sampling:
                initial_frame[i] = start
            limits[i] = min(len(clip.qpos) - 1, start + episode_ticks)
            initial = bodies[i].reset(clip, start, rng)
            if foot_reward is not None:
                loading_streak[i] = LOAD_TICKS * bodies[i].feet_on_floor
            if progress_reward or turning_reward:
                progress[i].reset(bodies[i].data.qpos, clip.progress_target(start))
            return initial

        conn.send(np.stack([reset(i) for i in range(count)]))
        while (packet := conn.recv()) is not None:
            actions, assistance = packet
            collected += 1
            obs, rewards, dones = [], [], []
            for i, body in enumerate(bodies):
                reward, failure, stats = body.step(actions[i], assistance, training=True)
                if loss_sampler is not None and assistance == 0. and failure is None:
                    loss_sampler.observe(i, using_clip[i], body.tick, body.drift_streak)
                if foot_reward is not None and failure is None and stats is not None:
                    reward += foot_reward.step(body, loading_streak[i])
                if (progress_reward or turning_reward) and not failure and stats is not None:
                    reward += progress[i].step(body.data.qpos, body.clip.progress_target(body.tick))
                if (adaptive_reference_sampling and assistance == 0.
                        and (failure is not None or body.tick - initial_frame[i] >= 12)):
                    if failure or stats is None:
                        error = 3.
                    else:
                        xy, yaw, _ = body.local_errors()
                        error = min(3., max(xy / .12, yaw / .65))
                    clip_id = using_clip[i]
                    bucket = body.tick // CONTROL_HZ
                    visits[clip_id][bucket] += 1
                    gain = max(.04, 1. / visits[clip_id][bucket])
                    difficulty[clip_id][bucket] += gain * (error - difficulty[clip_id][bucket])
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
        if adaptive_reference_sampling or switch_start_ratio or loss_sampler is not None or foot_reward is not None:
            # 多个进程共享日志，换行符与记录一起写入，避免两条统计粘在同一行。
            print(json.dumps(dict(sampling_worker_seed=seed, restarts=restarts,
                                  switch_restarts=switch_restarts, switch_leads=switch_leads,
                                  speed_stages=speed_stats, collected=collected,
                                  prioritized_restarts=restarted_from_difficulty,
                                  visited_one_second_buckets=sum(int(np.count_nonzero(n)) for n in visits),
                                  **(loss_sampler.summary() if loss_sampler is not None else {}),
                                  **(dict(foot_reward_frames=foot_reward.reward_frames,
                                          weighted_landing_events=foot_reward.events)
                                     if foot_reward is not None else {})),
                             separators=(",", ":")) + "\n", end="", flush=True)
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


class TinySonicAgent(nn.Module):
    """MOZI 在环境内叠加下一拍参考角，策略只输出残差，避免重复叠加。"""

    def __init__(self, foot_error=False, *, route_error=False, wider=False):
        super().__init__()
        extra = FOOT_ERROR_DIM * foot_error + ROUTE_ERROR_DIM * route_error
        self.actor = DualEncoder(LOCAL_PROPRIO + extra, LOCAL_GOAL * len(REFERENCE_OFFSETS), JOINT_COUNT, wider=wider)
        self.critic = mlp(LOCAL_OBS + extra, 256, 128, 1)
        self.log_std = nn.Parameter(torch.full((JOINT_COUNT,), -2.2))

    def distribution(self, x):
        return Normal(self.actor(x), self.log_std.clamp(-4., .4).exp())

    def value(self, x):
        return self.critic(x).squeeze(-1)


def agent_factory(layout, obs_size):
    if layout in ROUTE_ERROR_LAYOUTS:
        if obs_size != LOCAL_OBS + ROUTE_ERROR_DIM:
            raise ValueError("路线误差策略的观测维度不匹配")
        return partial(TinySonicAgent, route_error=True, wider=layout == WIDE_ROUTE_ERROR_LAYOUT)
    if layout == FOOT_ERROR_LAYOUT:
        if obs_size != LOCAL_OBS + FOOT_ERROR_DIM:
            raise ValueError("足端误差策略的观测维度不匹配")
        return partial(TinySonicAgent, foot_error=True)
    if layout == TINY_SONIC_LAYOUT:
        if obs_size != LOCAL_OBS:
            raise ValueError("Tiny SONIC 需要 MOZI 的局部状态与动作参考")
        return TinySonicAgent
    return partial(Agent, obs_size)


_evaluation = None


def _init_evaluation(upstream, clips, state, obs_size, full_rollout, local=False, layout=None,
                     plastic_flex="rigid", flex_seed=42, actuator="position", contact_reset=False,
                     leg_command_speed=None, contact_observation="truth", contact_model=None):
    global _evaluation
    agent = agent_factory(layout, obs_size)().eval()
    agent.load_state_dict(state)
    _evaluation = (Scene(upstream, actuator=actuator, contact_reset=contact_reset,
                         leg_command_speed=leg_command_speed), clips, agent,
                   full_rollout, local, plastic_flex, flex_seed, layout, contact_observation, contact_model)


@torch.inference_mode()
def _evaluate(index):
    scene, clips, agent, full_rollout, local, plastic_flex, flex_seed, layout, contact_observation, contact_model = _evaluation
    clip = clips[index]
    output = {}
    for name in ("baseline", "policy"):
        cls = LocalEpisode if local and name == "policy" else Episode
        episode = cls(scene, plastic_flex=plastic_flex, flex_seed=case_seed(flex_seed, clip.name, 0))
        episode.observe_foot_error = name == "policy" and layout == FOOT_ERROR_LAYOUT
        episode.observe_route_error = name == "policy" and layout in ROUTE_ERROR_LAYOUTS
        if name == "policy":
            episode.contact_observation = contact_observation
            episode.contact_model = contact_model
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
        if scene.leg_actuators is not None:
            output[name]["command_slew"] = dict(peak_rad_s=episode.command_speed_peak, clipped=episode.command_slew_samples)
        if episode.reset_metrics is not None:
            output[name]["contact_reset"] = episode.reset_metrics
        if episode.drive is not None:
            output[name]["actuator"] = episode.drive.metrics()
        if episode.flex is not None:
            output[name]["flex"] = episode.flex.metrics()
    return clip.name, output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("train", "evaluate"))
    cli.add_argument("refs", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--upstream", type=Path, required=True)
    cli.add_argument("--report", type=Path)
    cli.add_argument("--gravity-compensation", action=argparse.BooleanOptionalAction, default=None,
                     help="在 BAM 局部跟踪中加入基于计划支撑的重力前馈")
    cli.add_argument("--residual-scale", type=float, help="支撑修正前的网络残差比例，默认 1")
    cli.add_argument("--dynamic-gravity", action="store_true", help="按当前虚拟竖直载荷渐变分配重力前馈")
    cli.add_argument("--load-model", type=Path, help="连续载荷回归器，区别于虚拟触地分类器")
    cli.add_argument("--dynamic-gain", type=float, help="新开动态补偿训练默认 0.25，网络残差始终为原幅度")
    cli.add_argument("--contact-observation", choices=CONTACT_MODES, default="truth",
                     help="训练时选择足底接触真值、屏蔽或虚拟触地概率")
    cli.add_argument("--contact-model", type=Path, help="虚拟触地估计器权重")
    cli.add_argument("--follow", choices=("world", "local"), default="world")
    cli.add_argument("--policy", choices=("mlp", "tiny-sonic", "tiny-sonic-foot-error", "tiny-sonic-route-error",
                                         "tiny-sonic-wide-route-error"),
                     default="mlp",
                     help="选择 MOZI 单路基线或 Tiny SONIC 双编码器")
    cli.add_argument("--snapshot-every", type=int, default=0,
                     help="每隔指定轮数单独保留权重，包括初始和末轮。0 表示关闭")
    cli.add_argument("--full-rollout", action="store_true",
                     help="keep simulating after a fall and report the first failure time")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--expected", type=int, default=77)
    cli.add_argument("--workers", type=int, default=12)
    cli.add_argument("--per-worker", type=int, default=6)
    cli.add_argument("--updates", type=int, default=100)
    cli.add_argument("--step-turn", action="store_true", help="急转分步并按虚拟载荷渐放摆动腿")
    cli.add_argument("--horizon", type=int, default=48)
    cli.add_argument("--episode-ticks", type=int, default=160)
    cli.add_argument("--assistance-updates", type=int, default=0,
                     help="fade the training-only root assistance over this many PPO updates")
    initialization = cli.add_mutually_exclusive_group()
    initialization.add_argument("--resume", action="store_true")
    initialization.add_argument("--init", type=Path, help="start a new PPO run from compatible policy weights")
    cli.add_argument("--lr", type=float, default=3e-4)
    support = cli.add_mutually_exclusive_group()
    support.add_argument("--transfer-reward", action="store_true",
                         help="训练时按未来支撑脚分配载荷，约束质心运动和承重膝偏差")
    support.add_argument("--support-reward", action="store_true",
                     help="reward weight transfer and capture point proximity during local training")
    cli.add_argument("--swing-reward", choices=("off", "clearance", "stride", "height", "support", "plant", "sweep"),
                     default="off", help="plant 评估承重脚扭转，sweep 奖励单支撑时机身越过承重脚")
    cli.add_argument("--rate-tracking-reward", action="store_true",
                     help="penalize local planar and yaw rate errors near the acceptance thresholds during training")
    cli.add_argument("--route-recovery-reward", action="store_true",
                     help="训练时惩罚累计路线和航向误差")
    cli.add_argument("--adaptive-reference-sampling", action="store_true",
                     help="revisit measured difficult one-second intervals from the training clips")
    cli.add_argument("--tracking-loss-sampling", action="store_true",
                     help="从训练片段首次失跟前复位，失跟时继续训练恢复")
    cli.add_argument("--tracking-loss-bank", type=Path,
                     help="所有 worker 共享的训练集首次失跟样本文件")
    cli.add_argument("--foot-loading-reward", choices=("off", "landing", "support"), default="off",
                     help="使用仿真反力训练承重落点或支撑防滑")
    cli.add_argument("--switch-start-ratio", type=float, default=0.,
                     help="从换脚速度突变附近起步的概率，仅改变训练采样")
    cli.add_argument("--switch-speed-curriculum", action="store_true",
                     help="仅训练时分四阶段放宽换脚采样初速，其他采样与验收保留原速度")
    cli.add_argument("--leg-command-speed", type=float)
    cli.add_argument("--progress-reward", action="store_true", help="训练时跟踪最近半秒的局部位移和转向")
    cli.add_argument("--turning-reward", action="store_true", help="训练时联合跟踪八帧转向和位移")
    cli.add_argument("--sole-targets", type=Path)
    cli.add_argument("--reset-from-targets", action="store_true")
    cli.add_argument("--quiet-legs", action="store_true", help="静站时平滑减小腿部动作残差")
    cli.add_argument("--stop-preview", action="store_true", help="在双脚支撑的停步过渡期预览髋部偏航")
    cli.add_argument("--yaw-compensation", action="store_true", help="慢走时按支撑次序补偿髋部偏航")
    cli.add_argument("--ankle-speed", action="store_true", help="按前进速度误差调节双踝俯仰")
    cli.add_argument("--still-heading", action="store_true", help="在静站时按实际脚向小幅修正髋偏航")
    cli.add_argument("--stride-feedback", nargs="?", const="raw", choices=("raw", "upright", "speed", "phase"),
                        help="upright 在参考倾斜时减弱慢走反馈，speed 额外补偿高速冲击，phase 按平衡状态提前摆腿")
    cli.add_argument("--tilt-recovery", nargs="?", const="crouch", choices=("crouch", "step", "pitch"),
                        help="屈膝恢复，可选 step 保留步幅或 pitch 修正前倾")
    cli.add_argument("--swing-roll-feedback", action="store_true", help="实验性慢走侧倾纠偏，减速时渐出")
    cli.add_argument("--brake-speed", action="store_true", help="在停步前同时补偿局部前向欠速")
    cli.add_argument("--brake-balance", action="store_true", help="在减速停步时启用髋踝姿态反馈")
    from .mozi_centroid_preview import add_centroid_argument
    add_centroid_argument(cli)
    cli.add_argument("--transfer-preview-radius", type=int, default=0, help="换脚速度预览半径，单位为控制帧，默认关闭")
    cli.add_argument("--preview-reward", action="store_true", help="训练时让水平速度和位移奖励使用同一换脚预览")
    cli.add_argument("--reduce-ankle-roll", action="store_true", help="前进时衰减双踝同向侧摆残差")
    cli.add_argument("--transfer-lead", type=int, choices=range(7), default=0, help="侧向移重额外预览的控制周期数")
    cli.add_argument("--contact-reset", action="store_true")
    cli.add_argument("--actuator", choices=ACTUATORS, default="position")
    cli.add_argument("--plastic-flex", choices=MODES, default="rigid")
    cli.add_argument("--flex-seed", type=int, default=42)
    args = cli.parse_args()
    if not 0. <= args.switch_start_ratio <= 1.:
        cli.error("--switch-start-ratio 须在 0 到 1 之间")
    if args.switch_speed_curriculum and (not args.switch_start_ratio or min(args.updates, args.horizon) <= 0):
        cli.error("起步课程需要正的换脚采样概率和训练步数")
    if args.switch_start_ratio and (args.mode != "train" or args.follow != "local"
                                    or args.transfer_preview_radius <= 0 or not args.reset_from_targets):
        cli.error("换脚采样需要局部训练、换脚预览和贴地目标起步")
    if args.preview_reward and (args.mode != "train" or args.transfer_preview_radius <= 0
                                or not (args.turning_reward or args.progress_reward)):
        cli.error("--preview-reward 仅用于有换脚预览且使用位移或转向奖励的训练")
    if args.stride_feedback and not args.brake_balance:
        cli.error("--stride-feedback 需要 --brake-balance")
    if args.tilt_recovery and not args.brake_balance:
        cli.error("--tilt-recovery 需要 --brake-balance")
    if args.swing_roll_feedback and not args.brake_balance:
        cli.error("--swing-roll-feedback 需要 --brake-balance")
    if args.brake_speed and not args.brake_balance:
        cli.error("--brake-speed 需要 --brake-balance")
    if args.brake_balance and not args.quiet_legs:
        cli.error("--brake-balance 需要 --quiet-legs")
    if args.centroid_preview and (args.transfer_preview_radius or not args.quiet_legs or args.actuator == "position"):
        cli.error("质心预览需要 BAM 和 --quiet-legs，不能叠加换脚预览")
    if args.transfer_preview_radius < 0 or (args.transfer_preview_radius and not args.quiet_legs):
        cli.error("--transfer-preview-radius 需非负，启用时需要 --quiet-legs")
    if args.reduce_ankle_roll and not args.quiet_legs:
        cli.error("--reduce-ankle-roll 需要 --quiet-legs")
    if args.still_heading and not args.quiet_legs:
        cli.error("--still-heading 需要 --quiet-legs")
    if args.ankle_speed and not args.quiet_legs:
        cli.error("--ankle-speed 需要 --quiet-legs")
    if args.yaw_compensation and not args.quiet_legs:
        cli.error("--yaw-compensation 需要 --quiet-legs")
    if (args.quiet_legs and not args.sole_targets) or ((args.transfer_lead or args.stop_preview) and not args.quiet_legs):
        cli.error("--quiet-legs 需要 --sole-targets，预览控制需要 --quiet-legs")
    if args.reset_from_targets and (not args.contact_reset or not args.sole_targets):
        cli.error("--reset-from-targets 需要 --contact-reset 和 --sole-targets")
    if args.leg_command_speed is not None and (not np.isfinite(args.leg_command_speed) or args.leg_command_speed <= 0):
        cli.error("--leg-command-speed 须为有限正数")
    if args.flex_seed < 0:
        cli.error("flex seed must be nonnegative")
    if args.policy != "mlp" and args.follow != "local":
        cli.error("Tiny SONIC 需要 --follow local")
    if args.route_recovery_reward and (args.mode != "train" or args.policy not in (
            "tiny-sonic-route-error", "tiny-sonic-wide-route-error")):
        cli.error("--route-recovery-reward 仅用于 tiny-sonic-route-error 训练")
    if args.snapshot_every < 0 or (args.snapshot_every and args.mode != "train"):
        cli.error("仅训练时可设置正数快照间隔")
    if min(args.workers, args.per_worker, args.episode_ticks) < 1:
        cli.error("worker counts and episode length must be positive")
    if not 0 <= args.assistance_updates < args.updates:
        cli.error("assistance must leave at least one completely unassisted training update")
    if args.swing_reward in ("height", "support") and not args.sole_targets:
        cli.error("机身姿态奖励需要 --sole-targets")
    if args.swing_reward != "off" and not args.transfer_reward:
        cli.error("摆腿奖励需同时启用 --transfer-reward")
    if args.progress_reward and args.turning_reward:
        cli.error("半秒位移奖励和八帧转向奖励只能选一种")
    if args.tracking_loss_sampling and (args.adaptive_reference_sampling or args.switch_start_ratio):
        cli.error("首次失跟采样不能和其他复位课程叠加")
    if args.tracking_loss_bank is not None and not args.tracking_loss_sampling:
        cli.error("共享失跟样本需要开启首次失跟采样")
    if ((args.tracking_loss_sampling or args.foot_loading_reward != "off")
            and (args.mode != "train" or args.follow != "local" or args.assistance_updates)):
        cli.error("首次失跟采样与承重奖励要求零辅助局部训练")
    if ((args.rate_tracking_reward or args.adaptive_reference_sampling or args.support_reward
         or args.transfer_reward or args.progress_reward or args.turning_reward)
            and (args.mode != "train" or args.follow != "local")):
        cli.error("support and rate rewards and adaptive sampling require local training")
    if args.init is not None and args.mode != "train":
        cli.error("policy initialization requires training")
    if not 0. < args.lr <= .01:
        cli.error("learning rate must be positive and no greater than 0.01")
    upstream = pinned("mozi_rl", args.upstream)
    clips, digest = load_clips(args.refs, args.expected)
    tracking_loss_bank = tracking_loss_bank_hash = None
    if args.tracking_loss_bank is not None:
        from .mozi_failure_sampling import load_tracking_loss_bank
        tracking_loss_bank, tracking_loss_bank_hash = load_tracking_loss_bank(args.tracking_loss_bank, clips, digest)
    has_stance = clips[0].stance is not None
    if args.contact_reset and not has_stance:
        cli.error("contact reset requires a stance reference")
    obs_size = OBS + CONTACT_OBS if has_stance else OBS
    layout = STANCE_LAYOUT if has_stance else LAYOUT
    local = args.follow == "local"
    saved = (torch.load(args.checkpoint, map_location="cpu", weights_only=True)
             if args.resume or args.mode == "evaluate" else None)
    dynamic = args.dynamic_gravity or bool((saved or {}).get("training_actuator", {}).get("dynamic_gravity"))
    step_turn = args.step_turn or bool((saved or {}).get("training_actuator", {}).get("step_turn"))
    if step_turn and not (dynamic and local and args.sole_targets and args.quiet_legs and args.leg_command_speed):
        cli.error("分步转身要求虚拟载荷、局部跟踪、足底目标、支撑控制和腿部限速")
    if dynamic and (args.gravity_compensation is False or not args.load_model):
        cli.error("动态重力补偿需要 --load-model 且不能关闭补偿")
    gravity, scale = settings(saved, True if dynamic else args.gravity_compensation, args.residual_scale)
    load_model = LoadModel.load(args.load_model) if args.load_model else None
    strength = (.25 if dynamic and saved is None and args.dynamic_gain is None
                else dynamic_gain(saved, args.dynamic_gain))
    if not dynamic and args.dynamic_gain is not None:
        cli.error("--dynamic-gain 仅用于动态补偿")
    if dynamic != (load_model is not None) or (dynamic and scale != 1.):
        cli.error("仅动态重力补偿使用 --load-model，且必须保留完整网络残差")
    if saved is not None and checkpoint_load_model(saved, load_model) is not load_model:
        cli.error("不能在复验或续训时切换动态重力补偿")
    if dynamic and args.mode == "train" and args.contact_observation != "virtual":
        cli.error("动态重力补偿训练需使用 --contact-observation virtual")
    if (gravity or scale != 1.) and not local:
        cli.error("重力前馈和残差缩放需要 --follow local")
    if gravity and (args.actuator == "position" or not has_stance):
        cli.error("重力前馈需要 BAM 及支撑标注")
    contact_model = ContactModel.load(args.contact_model) if args.contact_model else None
    if args.mode == "train":
        if VARIANT == "v2-visual":
            cli.error("纯外观版仅供对照，训练请使用 V2 物理版")
        check_contact_model(args.contact_observation, contact_model, args.actuator)
        if args.contact_observation != "truth" and not local:
            cli.error("虚拟触地或屏蔽接触需要 --follow local")
        if args.resume:
            state = saved
            check_resume(state)
            if checkpoint_contact_mode(state, contact_model, args.actuator) != args.contact_observation:
                cli.error("续训时必须使用原来的接触观测来源")
            if state.get("training_actuator", {}).get("route_recovery_reward", False) != args.route_recovery_reward:
                cli.error("续训时必须使用原来的路线奖励设置")
    if local:
        prepare_local_commands(upstream, clips)
        layout = TINY_SONIC_LAYOUT if args.policy == "tiny-sonic" else LOCAL_LAYOUT
        obs_size = LOCAL_OBS
        if args.policy == "tiny-sonic-foot-error":
            layout = FOOT_ERROR_LAYOUT
            obs_size += FOOT_ERROR_DIM
        elif args.policy in ("tiny-sonic-route-error", "tiny-sonic-wide-route-error"):
            layout = WIDE_ROUTE_ERROR_LAYOUT if args.policy == "tiny-sonic-wide-route-error" else ROUTE_ERROR_LAYOUT
            obs_size += ROUTE_ERROR_DIM
    targets_hash = None
    if args.sole_targets:
        if not local:
            cli.error("sole targets require local tracking")
        from .mozi_sole_targets import attach
        targets_hash = attach(args.sole_targets, args.refs, clips, Scene(upstream),
                              reset_from_targets=args.reset_from_targets)
        if args.quiet_legs:
            from .mozi_stance_control import prepare_stance_control
            if args.centroid_preview:
                from .mozi_centroid_preview import apply_preview
                apply_preview(clips, Scene(upstream, actuator="bam").model, args.centroid_preview)
            prepare_stance_control(clips, Scene(upstream).model, args.transfer_lead, args.stop_preview,
                                   yaw_compensation=args.yaw_compensation, ankle_speed=args.ankle_speed,
                                   swing_roll=args.swing_roll_feedback,
                                   recovery=args.tilt_recovery,
                                   stride_feedback=args.stride_feedback,
                                   brake_speed=args.brake_speed,
                                   brake_balance=args.brake_balance,
                                   preview_radius=args.transfer_preview_radius,
                                   still_heading=args.still_heading, reduce_roll=args.reduce_ankle_roll)
    if step_turn:
        from .mozi_step_turn import prepare_step_turn
        scene = Scene(upstream)
        for clip in clips:
            print(clip.name, prepare_step_turn(scene, clip, args.leg_command_speed), flush=True)
    if gravity and not dynamic:
        prepare_gravity(Scene(upstream, actuator="bam"), clips, LIMIT)
    clips = [configured(clip, (gravity, scale), load_model, strength) for clip in clips]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.mode == "train":
        if args.preview_reward:
            from .mozi_transfer_preview import reward_trajectory
            for clip in clips:
                clip.reward_pose = reward_trajectory(clip, args.transfer_preview_radius)
        if args.checkpoint.exists() and not args.resume:
            cli.error("existing checkpoint: use --resume or a fresh output")
        print(f"clips={len(clips)} workers={args.workers} simulation_envs={args.workers * args.per_worker} "
              f"assistance_updates={args.assistance_updates} horizon={args.horizon} follow={args.follow} "
              f"rate_tracking_reward={args.rate_tracking_reward} support_reward={args.support_reward} "
              f"transfer_reward={args.transfer_reward} swing_reward={args.swing_reward} progress_reward={args.progress_reward} "
              f"turning_reward={args.turning_reward} route_recovery_reward={args.route_recovery_reward} "
              f"yaw_compensation={args.yaw_compensation} "
              f"ankle_speed={args.ankle_speed} still_heading={args.still_heading} "
              f"reduce_ankle_roll={args.reduce_ankle_roll} "
              f"adaptive_reference_sampling={args.adaptive_reference_sampling} "
              f"tracking_loss_sampling={args.tracking_loss_sampling} foot_loading_reward={args.foot_loading_reward} "
              f"switch_start_ratio={args.switch_start_ratio}", flush=True)
        env = ParallelEnv(upstream, clips, args.workers, args.per_worker, args.seed, args.episode_ticks,
                          args.assistance_updates * args.horizon, local=local,
                          worker_fn=partial(_worker, rate_tracking_reward=args.rate_tracking_reward,
                                            support_reward=args.support_reward,
                                            transfer_reward=args.transfer_reward,
                                            swing_reward=args.swing_reward,
                                            progress_reward=args.progress_reward, turning_reward=args.turning_reward,
                                            adaptive_reference_sampling=args.adaptive_reference_sampling,
                                            switch_start_ratio=args.switch_start_ratio,
                                            switch_speed_ticks=args.updates * args.horizon if args.switch_speed_curriculum else 0,
                                            plastic_flex=args.plastic_flex, flex_seed=args.flex_seed,
                                            actuator=args.actuator, contact_reset=args.contact_reset,
                                            leg_command_speed=args.leg_command_speed,
                                            observation_layout=layout, contact_observation=args.contact_observation,
                                            contact_model=contact_model,
                                            route_recovery_reward=args.route_recovery_reward,
                                            tracking_loss_sampling=args.tracking_loss_sampling,
                                            foot_loading_reward=args.foot_loading_reward,
                                            tracking_loss_bank=tracking_loss_bank))
        try:
            train(env, (), args.checkpoint, updates=args.updates, horizon=args.horizon,
                  minibatch=512, seed=args.seed, lr=args.lr, agent_factory=agent_factory(layout, obs_size),
                  snapshot_every=args.snapshot_every,
                  training_actuator=dict(describe_actuator(upstream, args.actuator, args.flex_seed),
                                         gravity_compensation=gravity, residual_scale=scale,
                                         dynamic_gravity=dynamic, load_model_sha256=load_model.digest if dynamic else None,
                                         dynamic_gain=strength, step_turn=step_turn,
                                         contact_observation=args.contact_observation,
                                         contact_model_sha256=(contact_model.digest if args.contact_observation == "virtual" else None),
                                         contact_reset=args.contact_reset, targets_sha256=targets_hash,
                                         reset_from_targets=args.reset_from_targets,
                                         support_reward=args.support_reward, transfer_reward=args.transfer_reward,
                                         swing_reward=args.swing_reward,
                                         progress_reward=args.progress_reward, turning_reward=args.turning_reward,
                                         route_recovery_reward=args.route_recovery_reward,
                                         tracking_loss_sampling=args.tracking_loss_sampling,
                                         tracking_loss_bank_sha256=tracking_loss_bank_hash,
                                         foot_loading_reward=args.foot_loading_reward,
                                         quiet_legs=args.quiet_legs, transfer_lead=args.transfer_lead,
                                         stop_preview=args.stop_preview, yaw_compensation=args.yaw_compensation,
                                         ankle_speed=args.ankle_speed,
                                         still_heading=args.still_heading,
                                         swing_roll_feedback=args.swing_roll_feedback,
                                         tilt_recovery=args.tilt_recovery,
                                         stride_feedback=args.stride_feedback,
                                         brake_speed=args.brake_speed,
                                         brake_balance=args.brake_balance,
                                         transfer_preview_radius=args.transfer_preview_radius,
                                         centroid_preview=args.centroid_preview,
                                         switch_start_ratio=args.switch_start_ratio,
                                         switch_speed_curriculum=args.switch_speed_curriculum,
                                         preview_reward=args.preview_reward,
                                         reduce_ankle_roll=args.reduce_ankle_roll,
                                         leg_command_speed=args.leg_command_speed),
                  training_flex=describe_flex(args.plastic_flex, args.flex_seed),
                  action_limit=LIMIT, layout=layout, fingerprint=digest,
                  resume=args.checkpoint if args.resume else None, init=args.init)
        finally:
            env.close()
    else:
        if args.report is None:
            cli.error("evaluate requires --report")
        checkpoint = saved
        if (checkpoint["layout"], checkpoint["clips_sha256"]) != (layout, digest):
            raise ValueError("checkpoint does not match the reference library")
        contact_observation = checkpoint_contact_mode(checkpoint, contact_model, args.actuator)
        results = {}
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_evaluation,
                                 initargs=(upstream, clips, checkpoint["agent"], obs_size, args.full_rollout,
                                           local, layout, args.plastic_flex, args.flex_seed, args.actuator,
                                           args.contact_reset, args.leg_command_speed, contact_observation,
                                           contact_model)) as pool:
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
                      trained_robot=checkpoint.get("training_actuator", {}).get("robot_id", "legacy-unspecified"),
                      gravity_compensation=gravity, residual_scale=scale,
                      dynamic_gravity=dynamic, load_model_sha256=load_model.digest if dynamic else None,
                      dynamic_gain=strength, step_turn=step_turn,
                      contact_observation=contact_observation,
                      targets_sha256=targets_hash, leg_command_speed=args.leg_command_speed,
                      reset_from_targets=args.reset_from_targets,
                      quiet_legs=args.quiet_legs, transfer_lead=args.transfer_lead,
                      stop_preview=args.stop_preview, yaw_compensation=args.yaw_compensation,
                      ankle_speed=args.ankle_speed,
                      still_heading=args.still_heading,
                      swing_roll_feedback=args.swing_roll_feedback,
                      tilt_recovery=args.tilt_recovery,
                      stride_feedback=args.stride_feedback,
                      brake_speed=args.brake_speed,
                      brake_balance=args.brake_balance,
                      transfer_preview_radius=args.transfer_preview_radius,
                      centroid_preview=args.centroid_preview,
                      reduce_ankle_roll=args.reduce_ankle_roll,
                      contact_reset=args.contact_reset, actuator=describe_actuator(upstream, args.actuator, args.flex_seed),
                      flex=describe_flex(args.plastic_flex, args.flex_seed),
                      clips=len(results), max_mean_root_m=MAX_MEAN_ROOT_M,
                      full_rollout=args.full_rollout,
                      max_rms_joint_rad=MAX_RMS_JOINT_RAD, metrics=metrics,
                      results=dict(sorted(results.items())))
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report["metrics"]), flush=True)


if __name__ == "__main__":
    main()
