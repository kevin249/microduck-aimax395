"""Simulation-only lookahead controller for testing physically executable MOZI gait."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
from mujoco.rollout import Rollout
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
import torch

from . import mozi_branch
from .mozi import JOINT_COUNT, position_scene
from .mozi_balance_guide import guide_offset
from .mozi_grounded_start import _score
from .mozi_mocap import _reference_step_index, _sole, _sole_height, _sole_points, _step_bounds
from .mozi_mocap_reference import CONTROL_HZ
from .mozi_mocap_train import (LIMIT, LOCAL_LAYOUT, LOCAL_OBS, TINY_SONIC_LAYOUT, Scene, agent_factory, load_clips,
                               planned_ground_mask, prepare_local_commands)
from .mozi_rate_refine import refine_rate
from .mozi_start_study import _normal_load
from .mozi_support_trace import SupportTrace
from .mozi_tracking_study import GATES, _spans, choose_windows
from .mozi_walk_reference import LEG_JOINTS
from .upstream import pinned


FULL = mj.mjtState.mjSTATE_FULLPHYSICS
FEET = ("right_foot", "left_foot")
FOOT_COLLISION_GEOMS = tuple(f"{name}_collision_1" for name in FEET)
BODY_CONTACT_PREFIX = "predict_body_floor_"
GROUND_REACH_PREFIX = "predict_ground_reach_"
FOOT_REACH_PREFIX = "predict_foot_reach_"


def _load_sensor_name(foot, surface):
    return f"predict_load_{foot}" if surface == "floor" else f"predict_load_{surface}_{foot}"


def _scene(upstream, load_sensors=False, body_contacts=False, foot_velocity=False, servo_damping=False,
           support_platform=None, terrain_steps=(), head_clearance=False, ground_reach_geoms=(),
           foot_support_reach=False):
    spec = position_scene(upstream, support_platform=support_platform, terrain_steps=terrain_steps)
    if servo_damping:
        suffixes = tuple(LEG_JOINTS)
        for actuator in spec.actuators:
            if actuator.name.endswith(suffixes):
                # Position feedback keeps the same motor effort limit.
                actuator.biasprm[2] -= .16
    for name in FEET:
        spec.add_sensor(name=f"predict_{name}", type=mj.mjtSensor.mjSENS_FRAMEPOS,
                        objtype=mj.mjtObj.mjOBJ_SITE, objname=name)
        spec.add_sensor(name=f"predict_axis_{name}", type=mj.mjtSensor.mjSENS_FRAMEZAXIS,
                        objtype=mj.mjtObj.mjOBJ_SITE, objname=name)
        if foot_velocity:
            spec.add_sensor(name=f"predict_velocity_{name}", type=mj.mjtSensor.mjSENS_FRAMELINVEL,
                            objtype=mj.mjtObj.mjOBJ_SITE, objname=name)
    spec.add_sensor(name="predict_com", type=mj.mjtSensor.mjSENS_SUBTREECOM,
                    objtype=mj.mjtObj.mjOBJ_BODY, objname="trunk")
    if head_clearance:
        for name, kind in (("position", mj.mjtSensor.mjSENS_FRAMEPOS),
                           ("quaternion", mj.mjtSensor.mjSENS_FRAMEQUAT)):
            spec.add_sensor(name=f"predict_head_{name}", type=kind,
                            objtype=mj.mjtObj.mjOBJ_GEOM, objname="head_collision")
    for prefix, geoms in ((GROUND_REACH_PREFIX, ground_reach_geoms),
                          (FOOT_REACH_PREFIX, FOOT_COLLISION_GEOMS if foot_support_reach else ())):
        for geom in geoms:
            spec.add_sensor(name=prefix + "position_" + geom, type=mj.mjtSensor.mjSENS_FRAMEPOS,
                            objtype=mj.mjtObj.mjOBJ_GEOM, objname=geom)
            spec.add_sensor(name=prefix + "quaternion_" + geom, type=mj.mjtSensor.mjSENS_FRAMEQUAT,
                            objtype=mj.mjtObj.mjOBJ_GEOM, objname=geom)
    surfaces = ["floor", *(f"terrain_step_{i}" for i in range(len(terrain_steps)))]
    if load_sensors:
        geom = mj.mjtObj.mjOBJ_GEOM
        for name in FEET:
            # Contact sensor parameters are force data, net-force reduction, one result.
            for surface in surfaces:
                spec.add_sensor(name=_load_sensor_name(name, surface), type=mj.mjtSensor.mjSENS_CONTACT,
                                objtype=geom, objname=surface, reftype=geom,
                                refname=f"{name}_collision_1", intprm=[2, 3, 1])
        spec.add_sensor(name="predict_com_vel", type=mj.mjtSensor.mjSENS_SUBTREELINVEL,
                        objtype=mj.mjtObj.mjOBJ_BODY, objname="trunk")
    if body_contacts:
        geom_type = mj.mjtObj.mjOBJ_GEOM
        for geom in spec.geoms:
            if "_collision" in geom.name and geom.name not in FOOT_COLLISION_GEOMS:
                for surface in surfaces:
                    suffix = geom.name if surface == "floor" else f"{surface}_{geom.name}"
                    # Report contacts from the collision solve used to advance the robot.
                    spec.add_sensor(name=BODY_CONTACT_PREFIX + suffix, type=mj.mjtSensor.mjSENS_CONTACT,
                                    objtype=geom_type, objname=surface, reftype=geom_type,
                                    refname=geom.name, intprm=[1, 0, 1])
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


def _planar(velocity, heading):
    tangent = np.stack([-heading[..., 1], heading[..., 0]], axis=-1)
    return np.stack([(velocity[..., :2] * heading).sum(axis=-1),
                     (velocity[..., :2] * tangent).sum(axis=-1)], axis=-1)


def _planned_stop_ticks(clip):
    planar = gaussian_filter1d(clip.qvel[:, :2], 10., axis=0)
    speed = np.linalg.norm(planar, axis=1)
    yaw = np.abs(gaussian_filter1d(clip.qvel[:, 5], 8.))
    stands = _spans((speed < .045) & (yaw < .25))
    return np.asarray([first for first, end in stands
                       if first > 0 and end - first >= 30 and speed[max(0, first - 60):first].max() > .10],
                      dtype=int)


def _root_spike_correction(clip, before_projection=None):
    xy = clip.qpos[:, :2].astype(np.float64)
    velocity = clip.qvel[:, :2]
    displacement = xy
    if before_projection is None:
        roughness = np.linalg.norm(velocity - gaussian_filter1d(velocity, 3.5, axis=0), axis=1)
        abnormal = np.clip((roughness - .25) / .45, 0., 1.)
    else:
        source_xy, source_velocity = before_projection
        displacement = xy - source_xy
        roughness = np.linalg.norm(velocity - source_velocity, axis=1)
        switch = np.r_[False, np.any(clip.stance[1:] != clip.stance[:-1], axis=1)]
        near_switch = maximum_filter1d(switch, size=7)
        abnormal = near_switch * np.clip((roughness - .42) / .58, 0., 1.)
    weight = gaussian_filter1d(maximum_filter1d(abnormal, size=13), 2.2)
    delta = gaussian_filter1d(displacement, 3.5, axis=0) - displacement
    distance = np.linalg.norm(delta, axis=1)
    ticks = np.arange(len(xy))
    edge = np.clip(np.minimum(ticks, ticks[::-1]) / 8., 0., 1.)
    delta *= (edge * weight * np.minimum(1., .045 / np.maximum(distance, 1e-8)))[:, None]
    return delta, np.gradient(delta, .02, axis=0)


def _projection_root_correction(clip, path, fixed_path, preserve_source_motion=False):
    with np.load(path, allow_pickle=False) as raw, np.load(fixed_path, allow_pickle=False) as fixed:
        q, v = raw["qpos"], raw["qvel"]
        if (q.shape != clip.qpos.shape or v.shape != clip.qvel.shape
                or any(raw[k].item() != fixed[k].item() for k in ("source_frames", "source_s"))
                or not np.isfinite(q[:, :2]).all() or not np.isfinite(v[:, :2]).all()):
            raise ValueError(f"reference clocks differ before and after stance projection: {clip.name}")
    if preserve_source_motion:
        # Filter the pelvis offset added by foot projection. The retargeted
        # motion and its clock remain intact, including intentional acceleration.
        offset = clip.qpos[:, :2].astype(np.float64) - q[:, :2]
        delta = gaussian_filter1d(offset, 5., axis=0) - offset
        distance = np.linalg.norm(delta, axis=1)
        delta *= np.minimum(1., .070 / np.maximum(distance, 1e-8))[:, None]
        correction = delta, np.gradient(delta, .02, axis=0)
    else:
        correction = _root_spike_correction(clip, (q[:, :2], v[:, :2]))
    return correction, sha256(path.read_bytes()).hexdigest()


def _reference_speed_tail(clip):
    return float(np.quantile(np.linalg.norm(clip.qvel[:, :2], axis=1), .995))


def _load_source_recordings(folder):
    manifest_path = folder / "source-manifest.json"
    raw_manifest = manifest_path.read_bytes()
    manifest = json.loads(raw_manifest)
    if manifest["hz"] != CONTROL_HZ:
        raise ValueError("the source reference control clock differs from the simulator")
    sources = manifest["recordings"]
    clips, _ = load_clips(folder, len(sources), allow_flight=True)
    if set(sources) != {clip.name for clip in clips}:
        raise ValueError("source manifest and reference filenames differ")
    for clip in clips:
        item = sources[clip.name]
        path = folder / f"{clip.name}.npz"
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        with np.load(path, allow_pickle=False) as reference:
            if (reference["source_frames"].item(), reference["source_s"].item()) != (
                    item["source_frames"], item["source_seconds"]):
                raise ValueError(f"source reference metadata differs from its manifest: {clip.name}")
        duration_error = item["source_seconds"] - (len(clip.qpos) - 1) / CONTROL_HZ
        if digest != item["reference_sha256"] or not -1e-7 <= duration_error < 1 / CONTROL_HZ + 1e-7:
            raise ValueError(f"source reference changed or does not cover the full recording: {clip.name}")
        if clip.stance is None or not clip.stance[0].any():
            raise ValueError(f"source recording needs observed foot support at startup: {clip.name}")
        if bool(item.get("planned_ground_support", False)) != (clip.ground_contacts is not None):
            raise ValueError(f"source manifest does not declare the planned ground contacts: {clip.name}")
    return clips, sources, sha256(raw_manifest).hexdigest()


def _audited_stance_adjustment(frozen, control, item):
    if any(not np.array_equal(getattr(frozen, key), getattr(control, key))
           for key in ("qpos", "qvel", "up", "soft_floor")):
        return False
    if item.get("adjustment") == "conservative_landing_labels":
        return not np.any(frozen.stance & ~control.stance)
    if (item.get("adjustment") != "suspended_feet_during_body_support"
            or frozen.ground_contacts is None or item.get("terrain_steps")
            or np.any(control.stance & ~frozen.stance)):
        return False
    first, stop = item.get("control_first_tick"), item.get("control_stop_tick")
    if not (isinstance(first, int) and isinstance(stop, int) and 1 <= first < stop < len(frozen.stance)):
        return False
    removed = frozen.stance & ~control.stance
    changed = removed.any(axis=1)
    if (changed[:first].any() or changed[stop:].any()
            or np.any(changed & ~frozen.ground_contacts.any(axis=1))
            or int(changed.sum()) != item.get("removed_foot_label_frames")):
        return False
    spans = {}
    for name, mask in zip(("right", "left"), removed.T, strict=True):
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        spans[name] = [[int(a), int(b)] for a, b in zip(edges[::2], edges[1::2], strict=True)]
        if any(b - a < 3 for a, b in spans[name]):
            return False
    return spans == item.get("removed_foot_label_spans_by_side")


class Lookahead:
    """Choose bounded servo setpoints by comparing short future physical rollouts."""
    def __init__(self, scene, actor, seed, profile, guide=None, rollout_threads=0, intent_clip=None,
                 recover_support=False, rate_priority=False, level_support=False, root_correction=None,
                 support_preview_guard=False, lower_pelvis=False, recenter_drift=False, robust_rate_cost=False,
                 stance_rate_candidates=False, proposal_actor=None, planning_blocks=None, velocity_lead_ticks=0,
                 contact_rate_pulses=False, yaw_stabilization=False, body_contact_window=None,
                 commit_ticks=None, scoring_rates=None, absolute_rate_fit=False, momentum_support=False,
                 momentum_route_gate=None, skip_steady_refine=False, prefer_immediate_rates=False,
                 transfer_load_cost=False, protect_head_clearance=False, reuse_identical_rollouts=False,
                 recenter_near_route_limit=False, track_takeoff_speed=False,
                 scoring_route=None, source_route_margin=None, single_support_load=False, support_repair_from_tick=0,
                 avoid_unplanned_step=False, first_tick_fit=False, ground_fit=None, platform_load_fit=False):
        self.scene, self.actor = scene, actor
        self.rng = np.random.default_rng(seed)
        self.profile = profile
        self.stop_ticks = _planned_stop_ticks(intent_clip) if intent_clip is not None else None
        self.rate_priority = rate_priority
        self.rate_error = np.zeros(2)
        self.rate_weights = None
        self.root_correction = root_correction
        self.recenter_drift = recenter_drift
        self.recenter_near_route_limit = recenter_near_route_limit
        self.recenter_ticks = []
        self.robust_rate_cost = robust_rate_cost
        self.stance_rate_candidates = stance_rate_candidates
        self.velocity_lead_ticks = velocity_lead_ticks
        self.contact_rate_pulses = contact_rate_pulses
        self.yaw_stabilization = yaw_stabilization
        self.first_tick_fit = first_tick_fit
        self.platform_load_fit = platform_load_fit
        self.first_tick_corrections = 0
        self.ground_fit = ground_fit
        self.arm_corrections = 0
        self.body_contact_window = body_contact_window
        self.scoring_rates = scoring_rates
        self.absolute_rate_fit = absolute_rate_fit
        self.prefer_immediate_rates = prefer_immediate_rates
        self.transfer_load_cost = transfer_load_cost
        self.single_support_load = single_support_load
        self.support_repair_from_tick = support_repair_from_tick
        self.step_force_sensors = None
        self.protect_head_clearance = protect_head_clearance
        self.track_takeoff_speed = track_takeoff_speed
        self.scoring_route = scoring_route
        self.source_route_margin = source_route_margin
        self.momentum_support = momentum_support
        self.momentum_route_gate = momentum_route_gate
        self.skip_steady_refine = skip_steady_refine
        self.refine_count = 0
        self.steady_skip_count = 0
        self.yaw_stabilized_ticks = []
        self.stance_rate_ticks = []
        self.proposal_actor = proposal_actor
        self.learned_proposal_ticks = []
        self.next_intent_tick = -1
        self.guide = guide
        self.blocks, self.block_ticks, self.rate, self.candidates = (
            (5, 4, 3, 32) if profile == "tracking" else (4, 3, 2, 20))
        if commit_ticks is not None:
            self.rate = commit_ticks
        if profile == "long-horizon":
            self.blocks = 7
        if planning_blocks is not None:
            self.blocks = planning_blocks
        self.ticks = self.blocks * self.block_ticks
        model = scene.model
        self.legs = np.array([model.actuator(f"{side}_{name}").id for side in ("right", "left")
                              for name in LEG_JOINTS])
        rate_joints = ("hip_yaw", "hip_roll", "hip_pitch", "ankle_roll")
        self.rate_actuators = np.array([model.actuator(f"{side}_{name}").id for side in ("right", "left")
                                        for name in rate_joints])
        self.hip_yaw = np.array([model.actuator(f"{side}_hip_yaw").id for side in ("right", "left")])
        if ground_fit in ("arms", "combined"):
            self.arms = np.array([model.actuator(f"{side}_{joint}").id for side in ("right", "left")
                                  for joint in ("shoulder_pitch", "shoulder_roll", "elbow")])
        self.propulsion_actuators = np.array([model.actuator(f"{side}_{name}").id for side in ("right", "left")
                                              for name in (*rate_joints, "knee", "ankle_pitch")])
        self.loaded_streak = np.zeros(2, dtype=int)
        self.established_support = np.zeros(2, dtype=bool)
        self.minimum_support = .15 * model.body_mass.sum() * abs(model.opt.gravity[2])
        self.feet = np.stack([_sensor(model, f"predict_{n}") for n in FEET])
        self.soles = tuple(_sole(model, side) for side in ("right", "left")) if level_support else ()
        self.foot_up = np.stack([_sensor(model, f"predict_axis_{n}") for n in FEET])
        self.com = _sensor(model, "predict_com")
        if protect_head_clearance:
            self.head_position = _sensor(model, "predict_head_position")
            self.head_quaternion = _sensor(model, "predict_head_quaternion")
            # 头部传感器以原碰撞网格为坐标系，合并新头盔、面罩与耳翼的边界。
            ref = model.geom("head_collision")
            def rotation(geom):
                mat = np.empty(9)
                mj.mju_quat2Mat(mat, geom.quat)
                return mat.reshape(3, 3)
            points = []
            for i in np.flatnonzero((model.geom_bodyid == ref.bodyid.item()) & (model.geom_contype != 0)):
                geom = model.geom(int(i))
                mesh = geom.dataid.item()
                if geom.type.item() != mj.mjtGeom.mjGEOM_MESH:
                    continue
                first, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                xyz = model.mesh_vert[first:first + count]
                points.append(xyz if i == ref.id else
                              (xyz @ rotation(geom).T + geom.pos - ref.pos) @ rotation(ref))
            self.head_vertices = np.concatenate(points).T.copy()
        body_sensors = [model.sensor(i).name for i in range(model.nsensor)
                        if model.sensor(i).name.startswith(BODY_CONTACT_PREFIX)]
        self.body_contacts = np.array([_sensor(model, name)[0] for name in body_sensors], dtype=int)
        self.body_contact_geoms = np.asarray([
            model.geom(name.removeprefix(BODY_CONTACT_PREFIX)).id
            if not name.removeprefix(BODY_CONTACT_PREFIX).startswith("terrain_step_") else -1
            for name in body_sensors], dtype=int)
        self.planned_ground = None
        self.ground_plan_clip = None
        self.ground_reach = []
        self.foot_reach = []
        for prefix, probes in ((GROUND_REACH_PREFIX, self.ground_reach), (FOOT_REACH_PREFIX, self.foot_reach)):
            position_prefix = prefix + "position_"
            for name in (model.sensor(i).name for i in range(model.nsensor)):
                if not name.startswith(position_prefix):
                    continue
                geom_name = name.removeprefix(position_prefix)
                geom = model.geom(geom_name)
                if geom.type.item() != mj.mjtGeom.mjGEOM_MESH:
                    raise ValueError(f"planned ground support geometry must be a mesh: {geom_name}")
                mesh = geom.dataid.item()
                first, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                height = _sensor(model, name)[-1]
                quaternion = _sensor(model, prefix + "quaternion_" + geom_name)
                vertices = model.mesh_vert[first:first + count].T.copy()
                index = geom.id if prefix == GROUND_REACH_PREFIX else FOOT_COLLISION_GEOMS.index(geom_name)
                probes.append((index, height, quaternion, vertices))
        if self.foot_reach:
            self.foot_reach_soles = self.soles or tuple(_sole(model, side) for side in ("right", "left"))
            self.foot_reach_mask = np.empty((self.ticks, len(FEET)), dtype=bool)
            self.foot_reach_height = np.zeros((self.ticks, len(FEET)))
            self.foot_reach_stage = np.full((self.ticks, len(FEET)), -1, dtype=int)
            self.foot_reach_boxes = _step_bounds(model, scene.support_geoms[1:])
        if recover_support or transfer_load_cost or single_support_load or profile in ("load-aware", "transfer", "touchdown"):
            self.foot_load = np.array([[_sensor(model, _load_sensor_name(n, model.geom(i).name))[2]
                                        for i in scene.support_geoms] for n in FEET])
            self.com_vel = _sensor(model, "predict_com_vel")
            self.weight = model.body_mass.sum() * abs(model.opt.gravity[2])
            if avoid_unplanned_step:
                self.step_force_sensors = np.array([[
                    _sensor(model, _load_sensor_name(name, model.geom(index).name))
                    for index in scene.support_geoms[1:]] for name in FEET])
        if profile == "touchdown":
            self.foot_vertical_speed = np.array([_sensor(model, f"predict_velocity_{n}")[2] for n in FEET])
        self.recover_support = recover_support
        self.support_preview_guard = support_preview_guard
        self.lower_pelvis = lower_pelvis
        self.unloaded_streak = np.zeros(2, dtype=int)
        self.recovery_foot = None
        self.recovery_ticks = []
        self.accepted_recovery_ticks = []
        self.level_ticks = []
        self.vel = 1 + model.nq
        self.data = ([mj.MjData(model) for _ in range(rollout_threads)] if rollout_threads
                     else mj.MjData(model))
        self.targets = mj.MjData(model)
        self.engine = Rollout(nthread=rollout_threads)
        self.state = np.empty(mj.mj_stateSize(model, FULL))
        self.rollout_cache = {} if reuse_identical_rollouts else None
        self.requested_rollouts = 0
        self.executed_rollouts = 0
        self.previous = None
        self.last_targets = None
        self.route_error = np.zeros(2)
        self.route_distance_sum = 0.
        self.route_samples = 0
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

    def _vertical_foot_load(self, sensors):
        return np.maximum(sensors[..., self.foot_load], 0.).sum(axis=-1)

    def _predicted_support_cost(self, sensors, com, feet, support, qgoal):
        # Average real vertical force over one control interval to catch short strikes.
        load = self._vertical_foot_load(sensors).reshape(
            len(sensors), self.ticks, self.scene.substeps, len(FEET)).mean(axis=2) / self.weight
        before = np.concatenate([load[:, :1], load[:, :-1]], axis=1)
        after = np.concatenate([load[:, 1:], load[:, -1:]], axis=1)
        averaged = .50 * load + .25 * (before + after)

        # The reference sets the new stance foot. A force sample alone does not
        # establish support if the predicted COM is already moving past that foot.
        capture = com[..., :2] + sensors[:, self.scene.substeps - 1::self.scene.substeps,
                                         self.com_vel][..., :2] * np.sqrt(np.maximum(com[..., 2:], .04) / 9.81)
        heading = _heading(qgoal[:, 3:7])
        lateral = np.stack([-heading[:, 1], heading[:, 0]], axis=-1)
        offsets = ((capture[:, :, None] - feet[..., :2]) * lateral[None, :, None]).sum(axis=-1)
        reliable = averaged > .15
        # When both soles bear load, the support interval spans both feet.
        outside = np.maximum(np.abs(offsets) - .025, 0.)
        bracket = reliable.all(axis=-1) & (offsets.prod(axis=-1) <= 0.)
        edge = np.where(reliable, outside, np.inf).min(axis=-1)
        edge = np.where(reliable.any(axis=-1), edge, outside.min(axis=-1))
        edge = np.where(bracket, 0., edge)
        single = support.sum(axis=-1) == 1
        expected = (averaged * support[None]).sum(axis=-1)
        missed = np.maximum(.22 - expected, 0.) * single
        flight = np.maximum(.30 - averaged.sum(axis=-1), 0.)
        return .35 * missed + .23 * flight + 39. * edge**2

    def _landing_prior(self, body, qgoal, support, foot_goal, base, stance_prior, lowered=None):
        if lowered is not None:
            landing, side = lowered
        elif self.recovery_foot is not None:
            landing, side = 0, self.recovery_foot
        else:
            now = body.clip.stance[body.tick]
            upcoming = np.argwhere(support & ~np.vstack([now, support[:-1]]))
            if not len(upcoming):
                return None
            landing, side = upcoming[0]
        scene, data = self.scene, self.targets
        model = scene.model
        com = body.data.subtree_com[scene.trunk]
        com_velocity = body.data.subtree_linvel[scene.trunk, :2]
        travel_time = min((landing + 1) / 50., .16)
        capture = com[:2] + com_velocity * (travel_time + np.sqrt(max(com[2], .04) / 9.81))
        forward = _heading(qgoal[landing, 3:7])
        lateral = np.array([-forward[1], forward[0]])
        offset = capture - foot_goal[landing, side, :2]
        shift = lateral * np.clip(offset @ lateral, -.06, .06)
        if self.recovery_foot is not None:
            shift += forward * np.clip(offset @ forward, -.045, .045)
        correction = np.r_[shift, -.010]
        if lowered is not None:
            correction.fill(0.)  # The supported foot goal was already lowered.
        prior = stance_prior.copy()
        site = scene.sites[side]
        for block in range(self.blocks):
            tick = block * self.block_ticks
            if lowered is not None and not support[tick].all():
                continue
            # Ease in over the final portion of swing and keep the adjustment
            # through initial loading. Broader trajectory repair stays with MPC.
            blend = float(np.clip(1. - max(0, landing - tick) / 8., .15, 1.))
            target = foot_goal[tick, side].copy()
            if self.recovery_foot is None or support[tick, side]:
                target += blend * correction
            data.qpos[:] = qgoal[tick]
            data.qpos[scene.qids] = np.clip(base[tick], scene.lower, scene.upper)
            first = data.qpos[self.leg_qpos].copy()
            angles = np.clip(first + prior[block], scene.lower[self.legs], scene.upper[self.legs])
            for _ in range(3):
                data.qpos[self.leg_qpos] = angles
                mj.mj_kinematics(model, data)
                mj.mj_comPos(model, data)
                mj.mj_jacSite(model, data, self.jac_pos, self.jac_rot, site)
                jac = self.jac_pos[:, self.leg_dofs]
                delta = jac.T @ np.linalg.solve(jac @ jac.T + .0015 * np.eye(3),
                                                 target - data.site_xpos[site])
                angles = np.clip(angles + np.clip(delta, -.12, .12),
                                 scene.lower[self.legs], scene.upper[self.legs])
            prior[block] = np.clip(angles - base[tick, self.legs], -.35, .35)
        return prior

    def _raised_support_sole(self):
        heights = np.array([_sole_height(self.targets, (sole,)) for sole in self.soles])
        side = int(np.argmax(heights))
        return side, heights[side] - heights[1 - side]

    def _check_support_recovery(self, body):
        double = body.clip.stance[body.tick].all()
        load = _normal_load(self.scene, body) / self.weight
        eligible = np.full(2, double)
        if self.soles and double:
            self.targets.qpos[:] = body.clip.qpos[body.tick]
            mj.mj_kinematics(self.scene.model, self.targets)
            raised, gap = self._raised_support_sole()
            # When both options are selected, require evidence from the reference
            # mesh as well as the measured contacts before changing support.
            eligible &= (np.arange(2) == raised) & (gap >= .024)
        weak = eligible & (load < .05)
        self.unloaded_streak = np.where(weak, self.unloaded_streak + 1, 0)
        if self.recovery_foot is not None and (not eligible[self.recovery_foot] or load[self.recovery_foot] >= .20):
            self.recovery_foot = None
        # Wait for sustained missing load and a tipped trunk. Brief contact gaps during
        # ordinary exchanges should not cause a separate touchdown plan.
        if self.recovery_foot is None and body.data.xmat[self.scene.trunk, 8] < .978:
            ready = (self.unloaded_streak >= 5) & (load[::-1] >= .25)
            if ready.any():
                self.recovery_foot = int(np.flatnonzero(ready)[0])
        if self.recovery_foot is not None:
            self.recovery_ticks.append(body.tick)

    def _simulate_candidates(self, body, planned):
        self.executed_rollouts += len(planned)
        controls = np.ascontiguousarray(np.repeat(planned, self.scene.substeps, axis=1))
        return self.engine.rollout(
            self.scene.model, self.data, np.repeat(self.state[None], len(controls), axis=0), controls,
            initial_warmstart=np.repeat(body.data.qacc_warmstart[None], len(controls), axis=0))

    def _rollout_candidates(self, body, planned):
        self.requested_rollouts += len(planned)
        cache = self.rollout_cache
        if cache is None:
            return self._simulate_candidates(body, planned)
        # Every candidate in this planning cycle starts from the same physics
        # state and solver warm start. Reuse only byte-identical command arrays.
        keys = [candidate.tobytes() for candidate in planned]
        missing = {}
        for i, key in enumerate(keys):
            if key not in cache:
                missing.setdefault(key, i)
        if len(missing) == len(keys):
            states, sensors = self._simulate_candidates(body, planned)
            cache.update(zip(keys, zip(states, sensors, strict=True), strict=True))
            return states, sensors
        if missing:
            states, sensors = self._simulate_candidates(body, planned[list(missing.values())])
            cache.update(zip(missing, zip(states, sensors, strict=True), strict=True))
        states, sensors = zip(*(cache[key] for key in keys), strict=True)
        return np.stack(states), np.stack(sensors)

    def _rollout_cost(self, body, planned, qgoal, vgoal, up_goal, foot_goal, support, locked=None,
                      rates=False, return_load=False):
        scene, substeps = self.scene, self.scene.substeps
        state, sensors = self._rollout_candidates(body, planned)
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
        ground_pose = False
        ground_permitted = None
        if body.clip.ground_contacts is not None:
            if self.ground_plan_clip is not body.clip:
                self.ground_plan_clip = body.clip
                self.planned_ground = planned_ground_mask(scene, body.clip)
            ticks = np.minimum(body.tick + 1 + np.arange(self.ticks), len(self.planned_ground) - 1)
            ground_permitted = self.planned_ground[ticks]
            ground_pose = ground_permitted.any(axis=1)
        height_floor = np.where(ground_pose, np.clip(qgoal[:, 2] - .045, .025, .12), .12)
        floor = np.maximum(height_floor - pos[..., 2], 0.) ** 2
        height_above_support = com[..., 2:]
        if len(scene.support_geoms) > 1:
            # The planned support feet give the local reference height.
            support_z = np.where(support, foot_goal[..., 2] - .024, 0.).max(axis=-1)
            height_above_support = height_above_support - support_z[:, None]
        capture = com[..., :2] + v[..., :2] * np.sqrt(np.maximum(height_above_support, .09) / 9.81)
        d0, d1 = feet[..., 0, :2], feet[..., 1, :2]
        both = support.all(axis=-1)[None, :, None]
        a = np.where(support[None, :, :1], d0, d1)
        b = np.where(both, d1, a)
        edge = b - a
        frac = np.clip(np.sum((capture-a) * edge, axis=-1) / np.maximum(np.sum(edge**2, axis=-1), 1e-8), 0., 1.)
        capture_offset = capture - (a + frac[..., None] * edge)
        if self.momentum_support:
            # During acceleration, preserve the forward momentum already
            # present in the reference. Still charge lateral capture error
            # and any additional forward drift in the physical rollout.
            desired_speed = np.linalg.norm(vgoal[:, :2], axis=-1)
            direction = vgoal[:, :2] / np.maximum(desired_speed[:, None], 1e-8)
            support_center = (foot_goal[..., :2] * support[..., None]).sum(axis=1)
            support_center /= np.maximum(support.sum(axis=1, keepdims=True), 1)
            momentum_point = qgoal[:, :2] + vgoal[:, :2] * np.sqrt(np.maximum(qgoal[:, 2:3], .09) / 9.81)
            nominal_forward = np.sum((momentum_point - support_center) * direction, axis=-1)
            allowance = np.clip(nominal_forward, 0., .12) * np.clip((desired_speed - .55) / .40, 0., 1.)
            if self.momentum_route_gate is not None:
                # Give up the extra forward allowance as tracking drifts
                # away from the recorded route.
                route_offset = np.linalg.norm(body.data.qpos[:2] - body.clip.qpos[body.tick, :2])
                allowance *= np.clip(2. * (1. - route_offset / self.momentum_route_gate), 0., 1.)
            predicted_forward = np.sum(capture_offset * direction, axis=-1)
            credit = np.clip(predicted_forward, 0., allowance)
            capture_offset -= credit[..., None] * direction
        capture_error = (np.maximum(np.linalg.norm(capture_offset, axis=-1) - .035, 0.)
                         * support.any(axis=-1))
        collision_risk = np.zeros_like(route)
        missing_ground = 0.
        if len(self.body_contacts):
            contact = sensors[..., self.body_contacts] > 0.
            if ground_permitted is not None:
                on_floor = self.body_contact_geoms >= 0
                permitted = ground_permitted[:, self.body_contact_geoms] & on_floor
                permitted_ticks = np.repeat(permitted, substeps, axis=0)
                supported = (contact & permitted_ticks).any(axis=-1)
                supported = supported.reshape(len(supported), self.ticks, substeps).mean(axis=-1)
                capture_error *= 1. - .70 * supported
                missing_ground = .064 * ground_pose * (1. - supported)
                contact &= ~permitted_ticks
            collision_risk = contact.any(axis=-1).reshape(len(contact), self.ticks, substeps).mean(axis=-1)
            if self.body_contact_window is not None:
                first, stop = self.body_contact_window
                predicted = body.tick + 1 + np.arange(self.ticks)
                collision_risk *= (first <= predicted) & (predicted < stop)
        change = np.mean(np.diff(planned, axis=1, prepend=body.data.ctrl[None, None, :]
                                 + np.zeros((len(planned), 1, 1))) ** 2, axis=-1)
        cost = (1.8 * velocity + 20 * route + 80 * height + 1.5 * tilt + .35 * heading
                + .18 * joints + 20 * (foot_error * foot_weight).sum(axis=-1) + .16 * foot_tilt
                + 110 * floor + 43 * capture_error**2 + .24 * change + missing_ground)
        if self.scoring_route is not None:
            ticks = np.minimum(body.tick + 1 + np.arange(self.ticks), len(self.scoring_route) - 1)
            source_distance = np.linalg.norm(pos - self.scoring_route[ticks], axis=-1)
            # Recentering can use a reachable temporary target, but a viable
            # proposal should also make progress toward the frozen source route.
            cost += 30. * np.maximum(source_distance - self.source_route_margin, 0.)**2
        if self.ground_reach and body.tick >= self.support_repair_from_tick and np.any(ground_pose):
            # A nearby designated knee or elbow can be improved before a rollout
            # predicts its first contact. Multiple planned geoms are alternatives.
            nearest = np.full_like(route, np.inf)
            for geom, height_index, quaternion, vertices in self.ground_reach:
                active = ground_permitted[:, geom]
                if active.any():
                    planned_sensor = ss[:, active]
                    normal = _up(planned_sensor[..., quaternion])
                    clearance = planned_sensor[..., height_index] + (normal @ vertices).min(axis=-1)
                    nearest[:, active] = np.minimum(nearest[:, active], clearance)
                    if self.ground_fit in ("contacts", "combined"):
                        # Keep each requested support within reach, including the
                        # knee that must stay planted as the elbow lifts away.
                        cost[:, active] += 240. * np.maximum(clearance - .008, 0.)**2
            gap = np.maximum(nearest[:, ground_pose] - .003, 0.)
            cost[:, ground_pose] += 160. * gap**2
        for side, height, quaternion, vertices in self.foot_reach:
            active = self.foot_reach_mask[:, side] & ~np.asarray(ground_pose)
            if active.any():
                predicted = ss[:, active]
                normal = _up(predicted[..., quaternion])
                clearance = predicted[..., height] + (normal @ vertices).min(axis=-1)
                top = self.foot_reach_height[active, side]
                gap = clearance - top
                if self.platform_load_fit and np.any(top > 0.):
                    # Count load on the requested tread only. A riser can exert
                    # friction while the bottom of the sole is still below it.
                    slots = np.flatnonzero(active)[top > 0.]
                    stages = self.foot_reach_stage[slots, side]
                    z_sensor = self.step_force_sensors[side, stages, 2]
                    samples = slots[:, None] * substeps + np.arange(substeps)
                    force = sensors[:, samples, z_sensor[:, None]]
                    load = np.maximum(force, 0.).mean(axis=-1) / self.weight
                    load = np.where(np.abs(gap[:, top > 0.]) <= .008, load, 0.)
                    offset = feet[:, slots, side, :2] - foot_goal[slots, side, :2]
                    cost[:, slots] += (1.5 * np.maximum(.12 - load, 0.)
                                       + 200. * np.sum(offset**2, axis=-1))
                # A foot below a step cannot provide the planned top support.
                gap = np.where(top > 0., np.abs(gap), gap)
                cost[:, active] += 240. * np.maximum(gap - .003, 0.)**2
        if self.track_takeoff_speed and body.tick >= self.support_repair_from_tick:
            ascending = vgoal[:, 2] > .18
            # Use the rising part of an actual reference flight, not short
            # contact-label gaps during ordinary steps.
            if np.any(~support.any(axis=1) & ascending) and np.ptp(qgoal[:, 2]) > .025:
                vertical_error = v[:, ascending, 2] - vgoal[ascending, 2]
                cost[:, ascending] += 3. * vertical_error**2
        if self.protect_head_clearance and ground_permitted is not None:
            low = qgoal[:, 2] < .20
            if low.any():
                head = ss[:, low]
                # Express the floor normal in the head mesh's coordinate frame.
                normal = _up(head[..., self.head_quaternion])
                head_floor = head[..., self.head_position[-1]] + (normal @ self.head_vertices).min(axis=-1)
                cost[:, low] += 28. * np.maximum(.018 - head_floor, 0.)
        if self.robust_rate_cost:
            # Keep local corrections quadratic and prevent isolated reference
            # spikes from outweighing route and balance over the whole horizon.
            delta_speed = .17**2
            robust_speed = 2. * delta_speed * (np.sqrt(1. + velocity / delta_speed) - 1.)
            omega = rs[..., self.vel + 3:self.vel + 6]
            yaw_error = (omega * up).sum(axis=-1) - (vgoal[..., 3:6] * up_goal).sum(axis=-1)
            robust_yaw = 2. * .65**2 * (np.sqrt(1. + (yaw_error / .65)**2) - 1.)
            cost += 1.8 * (robust_speed - velocity) + .045 * robust_yaw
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
        if self.profile in ("load-aware", "transfer"):
            cost += self._predicted_support_cost(sensors, com, feet, support, qgoal)
        if self.transfer_load_cost:
            stance = body.clip.stance
            ticks = np.minimum(body.tick + 1 + np.arange(self.ticks), len(stance) - 1)
            # Give a new stance foot time to touch down. During the short
            # transfer, penalize missing load without rewarding harder impact.
            incoming = support & stance[np.maximum(ticks - 2, 0)] & ~stance[np.maximum(ticks - 6, 0)]
            if incoming.any():
                loads = self._vertical_foot_load(sensors).reshape(
                    len(sensors), self.ticks, substeps, len(FEET)).mean(axis=2) / self.weight
                deficit = np.maximum(.16 - loads, 0.)
                cost += .60 * (deficit * incoming).sum(axis=-1)
        if self.single_support_load:
            stance = body.clip.stance
            ticks = np.minimum(body.tick + 1 + np.arange(self.ticks), len(stance) - 1)
            # Preserve sustained single support, leaving toe-off, flight and
            # intentional knee or hand support to the existing objectives.
            single = (support.sum(axis=1) == 1) & ~np.asarray(ground_pose)
            before = stance[np.maximum(ticks - 2, 0)]
            after = stance[np.minimum(ticks + 2, len(stance) - 1)]
            holding = single[:, None] & support & before & after
            if holding.any():
                loads = self._vertical_foot_load(sensors).reshape(
                    len(sensors), self.ticks, substeps, len(FEET)).mean(axis=2) / self.weight
                deficit = np.maximum(.25 - loads, 0.)
                cost += .55 * (deficit * holding).sum(axis=-1)
        if self.step_force_sensors is not None:
            # Include horizontal forces from risers even when the foot has no vertical load.
            if self.platform_load_fit:
                expected = self.foot_reach_stage[..., None] == np.arange(len(self.foot_reach_boxes[2]))
            else:
                expected = self.foot_reach_mask[..., None] & np.isclose(
                    self.foot_reach_height[..., None], self.foot_reach_boxes[2], atol=1e-8)
            padded = np.pad(expected, ((2, 2), (0, 0), (0, 0)))
            permitted = np.logical_or.reduce([padded[i:i + self.ticks] for i in range(5)])
            forces = sensors[..., self.step_force_sensors]
            touched = np.sum(forces**2, axis=-1) > (.05 * self.weight)**2
            hits = touched.reshape(len(sensors), self.ticks, substeps, *permitted.shape[1:]).any(axis=2)
            # Penalize a support foot catching the wrong surface. A swinging
            # foot approaching its next step needs a separate clearance target.
            wrong_support = hits & support[..., None] & ~permitted
            cost += .65 * wrong_support.any(axis=(-2, -1))
        recovery_risk = 0.
        recovery_cost = self.recovery_foot is not None and not self.support_preview_guard
        if recovery_cost or return_load:
            load = self._vertical_foot_load(sensors).reshape(
                len(sensors), self.ticks, substeps, len(FEET)).mean(axis=2) / self.weight
        if recovery_cost:
            side = self.recovery_foot
            missing = np.maximum(.20 - load[..., side], 0.) * support[:, side]
            flight = np.maximum(.45 - load.sum(axis=-1), 0.)
            recovery_risk = .55 * missing + .22 * flight
            cost += recovery_risk + .8 * tilt
        if self.profile == "touchdown":
            load = self._vertical_foot_load(sensors) / self.weight
            vertical = sensors[..., self.foot_vertical_speed]
            initial_load = self._vertical_foot_load(body.data.sensordata) / self.weight
            prior_load = np.concatenate([np.broadcast_to(initial_load, (len(load), 1, 2)), load[:, :-1]], axis=1)
            start_speed = np.broadcast_to(body.data.sensordata[self.foot_vertical_speed],
                                          (len(load), 1, 2))
            prior_speed = np.concatenate([start_speed, vertical[:, :-1]], axis=1)
            strike = (load >= .18) & (prior_load < .10)
            approach = np.maximum(-prior_speed - .045, 0.)
            force_jump = np.maximum(load - prior_load - 1.15, 0.)
            impact = (strike * (.75 * approach + .11 * force_jump**2)).sum(axis=-1)
            cost += impact.reshape(len(load), self.ticks, substeps).max(axis=-1)
        if len(self.body_contacts):
            cost += 5. * collision_risk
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
        risk = .80 * tilt + 155 * floor + 65 * capture_error**2 + .14 * foot_tilt + 3. * collision_risk + recovery_risk
        envelope = risk.mean(axis=1) + .60 * risk[:, -1]
        track = track_cost.mean(axis=1) + .35 * track_cost[:, -1]
        if rates:
            actual_xy = _planar(v, _heading(rot))
            actual_yaw = (rs[..., self.vel + 3:self.vel + 6] * up).sum(axis=-1)
            if self.scoring_rates is None:
                desired_xy = _planar(vgoal, _heading(qgoal[:, 3:7]))
                desired_yaw = (vgoal[..., 3:6] * up_goal).sum(axis=-1)
            else:
                # Keep the physical rollout targets filtered, and use the
                # frozen reference when comparing feasible servo candidates.
                ticks = np.minimum(body.tick + 1 + np.arange(self.ticks), len(self.scoring_rates) - 1)
                desired_xy, desired_yaw = self.scoring_rates[ticks, :2], self.scoring_rates[ticks, 2]
            track = np.concatenate([(actual_xy - desired_xy) / GATES["speed_m_s"],
                                    ((actual_yaw - desired_yaw) / GATES["yaw_rad_s"])[..., None]], axis=-1)
        objective = np.where(np.isfinite(out), out, np.inf)
        if return_load:
            return objective, envelope, track, load
        return objective, envelope, track

    def _guarded_landing(self, body, targets, landing_prior, base, q, v, up, goals, support, locked, bounded):
        proposed = targets.copy()
        proposed[:, self.legs] = base[:, self.legs] + np.repeat(landing_prior, self.block_ticks, axis=0)
        fraction = np.array([.25, .55, 1.])[:, None, None]
        variants = np.concatenate([targets[None], bounded(targets + fraction * (proposed - targets))])
        cost, risk, _, load = self._rollout_cost(body, variants, q, v, up, goals, support, locked, return_load=True)
        length = min(6, self.ticks)
        side = self.recovery_foot
        expected = support[:length, side]
        credit = np.mean(np.minimum(load[:, :length, side], .35) * expected, axis=1)
        flight = np.mean(np.maximum(.40 - load[:, :length].sum(axis=-1), 0.), axis=1)
        safe = ((credit >= credit[0] + .055) & (flight <= flight[0] + .025)
                & (risk <= risk[0] + .006) & (cost <= cost[0] + .025))
        if safe.any():
            self.accepted_recovery_ticks.append(body.tick)
            winner = int(np.argmax(np.where(safe, credit - .4 * flight - .3 * cost, -np.inf)))
            return variants[winner]
        return targets

    def _stance_rate_correction(self, body, targets, q, v, up, locked, bounded, evaluate):
        scene, model, data = self.scene, self.scene.model, self.targets
        measured_yaw = _up(body.data.qpos[3:7]) @ body.data.qvel[3:6]
        changes = np.zeros((self.blocks, len(self.legs)))
        for block, tick in enumerate(range(0, self.ticks, self.block_ticks)):
            anchored = np.flatnonzero(locked[tick])
            if not len(anchored):
                continue
            linear = .07 * (v[tick, :2] - body.data.qvel[:2])
            linear *= min(1., .020 / max(np.linalg.norm(linear), 1e-8))
            yaw = np.clip(.075 * (v[tick, 3:6] @ up[tick] - measured_yaw), -.095, .095)
            data.qpos[:] = q[tick]
            data.qpos[scene.qids] = targets[tick]
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            jacobian, residual = [], []
            for side in anchored:
                site = scene.sites[side]
                arm = data.site_xpos[site, :2] - data.qpos[:2]
                lateral = np.array([-arm[1], arm[0]])
                mj.mj_jacSite(model, data, self.jac_pos, self.jac_rot, site)
                jacobian.extend((self.jac_pos[:, self.leg_dofs], .07 * self.jac_rot[:, self.leg_dofs]))
                # Counter the desired trunk motion in joint space so the planted
                # sole can stay in the same world position and orientation.
                residual.extend((np.r_[-linear - yaw * lateral, 0.], [0., 0., -.07 * yaw]))
            jac = np.concatenate(jacobian)
            error = np.concatenate(residual)
            changes[block] = np.clip(jac.T @ np.linalg.solve(jac @ jac.T + .002 * np.eye(len(jac)), error), -.15, .15)
        if not np.any(changes):
            return targets
        delta = np.zeros_like(targets)
        delta[:, self.legs] = np.repeat(changes, self.block_ticks, axis=0)
        variants = np.concatenate([targets[None], bounded(targets + np.array([.35, .7, 1.])[:, None, None] * delta)])
        winner = self._best_rate_correction(variants, evaluate)
        if winner:
            self.stance_rate_ticks.append(body.tick)
        return variants[winner]

    def _best_rate_correction(self, variants, evaluate):
        cost, risk, rates = evaluate(variants)
        speed = np.linalg.norm(rates[..., :2], axis=-1).mean(axis=1)
        yaw = np.abs(rates[..., 2]).mean(axis=1)
        safe = (risk <= risk[0] + .005) & (cost <= cost[0] + .018)
        objective = .65 * speed + .35 * yaw + 1.6 * (cost - cost[0])
        return int(np.argmin(np.where(safe & np.isfinite(objective), objective, np.inf)))

    def _fit_support_arms(self, body, targets, q, bounded, evaluate):
        """Search shoulder and elbow commands around planned body support."""
        first = max(body.tick - 5, 0)
        stop = body.tick + self.ticks + 1
        if self.planned_ground is None or not self.planned_ground[first:stop].any():
            return targets
        # Leave the leg solution in place. Vary one joint at a time, with
        # the offset decaying over the horizon to keep the release smooth.
        pulse = np.maximum(1. - np.arange(self.ticks) / 8., 0.)
        offsets = .13 * np.eye(len(self.arms))[:, None, :] * pulse[None, :, None]
        variants = np.repeat(targets[None], 2 + 2 * len(self.arms), axis=0)
        variants[1][:, self.arms] = q[:, self.scene.qids[self.arms]]
        variants[2:, :, self.arms] += np.concatenate((offsets, -offsets))
        variants = bounded(variants)
        cost, risk, errors = evaluate(variants)
        speed = np.linalg.norm(errors[..., :2], axis=-1)
        tracking = (.65 * speed + .35 * np.abs(errors[..., 2])).mean(axis=1)
        score = cost + .12 * tracking
        safe = (risk <= risk[0] + .004) & (cost <= cost[0] + .006)
        winner = int(np.argmin(np.where(safe & np.isfinite(score), score, np.inf)))
        if winner and score[winner] < score[0] - .002:
            self.arm_corrections += 1
            return variants[winner]
        return targets

    def _fit_first_tick(self, body, targets, bounded, evaluate):
        """Fit the next executed command, then verify the whole prediction before accepting it."""
        cost, risk, rates = evaluate(targets[None])
        error = rates[0, 0]
        if not np.isfinite(error).all() or np.linalg.norm(error) < .12:
            return targets

        # Probe one control interval only. Joint limits may make the two
        # perturbations asymmetric, so divide by the actual command span.
        joints = self.legs
        perturb = .018 * np.eye(targets.shape[1])[joints]
        probes = np.repeat(targets[None], 2 * len(joints), axis=0)
        probes[:, 0] += np.concatenate((perturb, -perturb))
        controls = bounded(probes)[:, :1]
        states, _ = self._rollout_candidates(body, controls)
        final = states[:, -1]
        rot = final[:, 4:8]
        xy = _planar(final[:, self.vel:self.vel + 3], _heading(rot))
        yaw = (final[:, self.vel + 3:self.vel + 6] * _up(rot)).sum(axis=1)
        response = np.column_stack((xy / GATES["speed_m_s"], yaw / GATES["yaw_rad_s"]))
        positive, negative = np.split(response, 2)
        span = np.diag(controls[:len(joints), 0, joints] - controls[len(joints):, 0, joints])
        valid = (span > 1e-6) & np.isfinite(response.reshape(2, len(joints), 3)).all(axis=(0, 2))
        if not valid.any():
            return targets
        jacobian = ((positive[valid] - negative[valid]) / span[valid, None]).T
        correction = -jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 30. * np.eye(3), error)
        delta = np.zeros_like(targets)
        delta[0, joints[valid]] = np.clip(correction, -.045, .045)
        variants = bounded(targets + np.array([.4, .75, 1.])[:, None, None] * delta)
        new_cost, new_risk, new_rates = evaluate(variants)

        def loss(residual):
            return .65 * np.linalg.norm(residual[..., :2], axis=-1) + .35 * np.abs(residual[..., 2])

        gain = loss(rates) - loss(new_rates)
        safe = ((new_risk <= risk[0] + .004) & (new_cost <= cost[0] + .015)
                & (gain[:, 0] > .015) & (gain.mean(axis=1) >= -.015))
        score = gain[:, 0] + 2. * gain.mean(axis=1) - 4. * (new_cost - cost[0])
        winner = int(np.argmax(np.where(safe, score, -np.inf)))
        if safe[winner] and score[winner] > 0.:
            self.first_tick_corrections += 1
            return variants[winner]
        return targets

    def _stabilize_yaw(self, body, targets, reference, bounded, evaluate):
        joints = self.hip_yaw
        reference_yaw = reference[:, self.scene.qids[joints]]
        previous = body.data.ctrl[joints] - body.clip.qpos[body.tick, self.scene.qids[joints]]
        residual = targets[:, joints] - reference_yaw
        fractions = np.array([.45, .70])[:, None]
        filtered = np.broadcast_to(previous, (len(fractions), len(joints)))
        variants = np.repeat(targets[None], len(fractions), axis=0)
        for t in range(len(targets)):
            filtered = filtered + fractions * (residual[t] - filtered)
            variants[:, t, joints] = reference_yaw[t] + filtered
        variants = np.concatenate([targets[None], bounded(variants)])
        cost, risk, error = evaluate(variants)
        planar = np.linalg.norm(error[..., :2], axis=-1).mean(axis=1)
        yaw_error = error[..., 2]
        yaw = np.abs(yaw_error).mean(axis=1)
        oscillation = np.abs(np.diff(yaw_error, axis=1)).mean(axis=1)
        # Require a better yaw forecast without trading away the predicted
        # planar tracking or the baseline's physical stability reserve.
        acceptable = ((cost <= cost[0] + .012) & (risk <= risk[0] + .004)
                      & (planar <= planar[0] + .018) & (yaw <= yaw[0] - .022))
        acceptable[0] = True
        score = yaw + .30 * oscillation
        winner = int(np.argmin(np.where(acceptable & np.isfinite(score), score, np.inf)))
        if winner:
            self.yaw_stabilized_ticks.append(body.tick)
        return variants[winner]

    def _choose_continuation(self, body, targets, q, v, up, goals, support, locked, alternatives=()):
        scene = self.scene
        variants = [targets, *alternatives]
        if self.last_targets is not None:
            retained = np.concatenate([self.last_targets[self.rate:], targets[-self.rate:]])
            reference = q[:, scene.qids]
            retained = np.clip(np.clip(retained, reference - LIMIT, reference + LIMIT), scene.lower, scene.upper)
            variants.extend([retained, .45 * targets + .55 * retained, .75 * targets + .25 * retained])
        if len(variants) == 1:
            return targets
        variants = np.stack(variants)
        cost, risk, rates = self._rollout_cost(body, variants, q, v, up, goals, support, locked, rates=True)
        planar = np.linalg.norm(rates[..., :2], axis=-1)
        yaw = np.abs(rates[..., 2])
        # Check both the next applied ticks and the rest of the horizon when
        # deciding whether a replan justifies replacing a viable continuation.
        speed_weight, yaw_weight = (.65, .35) if self.rate_weights is None else self.rate_weights
        tracking = speed_weight * planar + yaw_weight * yaw
        rank = tracking.mean(axis=1) + .45 * tracking[:, :self.rate].mean(axis=1) + 1.5 * cost
        baseline = 0 if not alternatives else int(np.argmin(risk[:1 + len(alternatives)]))
        acceptable = (risk <= risk[baseline] + .008) & (cost <= cost[baseline] + .035) & np.isfinite(rank)
        return variants[int(np.argmin(np.where(acceptable, rank, np.inf)))]

    def __call__(self, body, obs):
        t = body.tick
        if self.recover_support:
            self._check_support_recovery(body)
        if self.stop_ticks is not None and t >= self.next_intent_tick:
            stop_ahead = np.any((self.stop_ticks >= t + 12) & (self.stop_ticks <= t + 170))
            self.profile = "rate-carry" if stop_ahead else "rate-ensemble"
            self.next_intent_tick = t + 200
        if self.rate_priority:
            measured = np.asarray(body.local_errors()[:2]) / (GATES["speed_m_s"], GATES["yaw_rad_s"])
            self.rate_error += .07 * (np.minimum(measured, 3.) - self.rate_error)
            # The existing stop policy retains its balance and stopping priorities.
            if self.profile == "rate-ensemble":
                weights = np.array([.65, .35]) * (1. + np.maximum(self.rate_error - .85, 0.))
                self.rate_weights = weights / weights.sum()
            else:
                self.rate_weights = None
        can_push = self.profile in ("rate-propulsion", "contact-shield", "touchdown", "servo-damped",
                                    "rate-carry", "rate-ensemble", "rate-route", "rate-route-budget")
        if self.profile == "rate-ready":
            loaded = (_normal_load(self.scene, body) >= self.minimum_support) & body.clip.stance[t]
            self.loaded_streak = np.where(loaded, self.loaded_streak + 1, 0)
            self.established_support |= self.loaded_streak >= 2
            can_push = self.established_support.all() and body.data.xmat[self.scene.trunk, 8] > .96
        if self.recenter_drift or self.profile in ("rate-route", "rate-route-budget"):
            route_offset = body.clip.qpos[t, :2] - body.data.qpos[:2]
            self.route_error += .10 * (route_offset - self.route_error)
            self.route_distance_sum += np.linalg.norm(route_offset)
            self.route_samples += 1
        if t < self.next_tick:
            return self.pending[t - self.next_tick + self.rate]
        scene, model = self.scene, self.scene.model
        clip = body.clip
        indices = np.minimum(t + 1 + np.arange(self.ticks), len(clip.qpos) - 1)
        q, v, up, support = clip.qpos[indices], clip.qvel[indices], clip.up[indices], clip.stance[indices]
        velocity_indices = indices
        if self.velocity_lead_ticks:
            # Preview commanded motion slightly ahead of the servo response.
            # Pose and contact targets retain their original timing.
            velocity_indices = np.minimum(indices + self.velocity_lead_ticks, len(clip.qvel) - 1)
            v[:, :2] = clip.qvel[velocity_indices, :2]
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
        lowered = None
        for j, target in enumerate(q):
            self.targets.qpos[:] = target
            mj.mj_kinematics(model, self.targets)
            if self.foot_reach:
                self.foot_reach_mask[j] = False
                self.foot_reach_stage[j] = -1
                for side in np.flatnonzero(support[j]):
                    sole = self.foot_reach_soles[side]
                    if len(self.foot_reach_boxes[2]):
                        stage = _reference_step_index(_sole_points(self.targets, sole), *self.foot_reach_boxes)
                        if stage is None:
                            continue
                        self.foot_reach_stage[j, side] = stage
                        top = 0. if stage < 0 else self.foot_reach_boxes[2][stage]
                    else:
                        top = 0. if _sole_height(self.targets, (sole,)) <= .008 else None
                    if top is not None:
                        self.foot_reach_mask[j, side] = True
                        self.foot_reach_height[j, side] = top
            feet = self.targets.site_xpos[scene.sites].copy()
            if self.soles and support[j].all() and (not self.recover_support or self.recovery_foot is not None):
                raised, excess = self._raised_support_sole()
                # Keep ordinary toe clearance and allow the planner to reject the
                # geometric proposal when the higher sole cannot reach safely.
                if not self.recover_support or self.recovery_foot == raised:
                    taper = np.clip((excess - .018) / .012, 0., 1.)
                    adjustment = taper * np.clip(excess - .006, 0., .034)
                    feet[raised, 2] -= adjustment
                    if self.lower_pelvis:
                        # Let the raised sole reach the floor without demanding
                        # full leg extension at the original pelvis height.
                        q[j, 2] -= min(.60 * adjustment, max(0., float(q[j, 2]) - .145))
                    if lowered is None and excess >= .024:
                        lowered = j, raised
            goals.append(feet)
        goals = np.asarray(goals)
        if lowered is not None:
            self.level_ticks.append(t)
        if self.root_correction is not None:
            root_xy, root_velocity = self.root_correction[:2]
            q[:, :2] += root_xy[indices]
            v[:, :2] += root_velocity[velocity_indices]
        if self.guide is not None:
            first, position_delta, velocity_delta = self.guide
            guide_indices = np.clip(indices - first, 0, len(position_delta) - 1)
            q[:, :2] += position_delta[guide_indices]
            v[:, :2] += velocity_delta[guide_indices]
        if self.recenter_drift:
            distance = np.linalg.norm(self.route_error)
            if distance > .085:
                # Use a reachable near-term reference and move its origin
                # gradually back toward the recorded route.
                direction = self.route_error / distance
                displacement = min(.84 * (distance - .085), .22) * direction
                recovery_time = 1.30
                if self.recenter_near_route_limit and np.any(body.feet_on_floor & clip.stance[t]):
                    urgency = np.clip((distance - .18) / .11, 0., 1.)
                    recovery_time -= .45 * urgency
                decay = np.exp(-.02 * (np.arange(self.ticks) + 1) / recovery_time)
                shift = decay[:, None] * displacement
                q[:, :2] -= shift
                goals[..., :2] -= shift[:, None]
                v[:, :2] += shift / recovery_time
                self.recenter_ticks.append(t)
        route_correction = (self.profile == "rate-route" or
                            (self.profile == "rate-route-budget"
                             and self.route_distance_sum > .070 * self.route_samples))
        if route_correction:
            distance = np.linalg.norm(self.route_error)
            # Correct sustained positional drift gently within the lookahead.
            # The evaluator continues to score the original reference rate.
            correction = np.clip(1.35 * (distance - .055), 0., .070)
            v[:, :2] += correction * self.route_error / max(distance, 1e-8)
        root_residual = LIMIT * self.actor.actor(torch.from_numpy(obs)).tanh().numpy()
        nominal = q[:, scene.qids] + root_residual
        base = nominal
        retained = None
        if self.profile == "continuous" and self.last_targets is not None:
            retained = np.concatenate([self.last_targets[self.rate:], nominal[-self.rate:]])
            base = .85 * retained + .15 * nominal
        stance_prior, locked = (self._contact_prior(body, q, support, base)
                                if self.profile in ("anchored", "load-aware", "transfer", "continuous",
                                                    "zmp-guide", "rate-refine", "long-horizon", "rate-propulsion",
                                                    "rate-ready", "contact-shield", "touchdown", "servo-damped",
                                                    "rate-carry", "rate-ensemble", "rate-route", "rate-route-budget")
                                else (None, None))
        landing_prior = (self._landing_prior(body, q, support, goals, base, stance_prior, lowered)
                         if self.profile == "transfer" or self.recovery_foot is not None or lowered is not None
                         else None)
        fitted_legs = None
        if self.root_correction is not None and len(self.root_correction) == 3:
            fitted_legs = self.root_correction[2][indices[::self.block_ticks]][:, self.legs]
        if self.previous is None or self.profile == "continuous":
            mean = np.zeros((self.blocks, len(self.legs)))
        else:
            shift = np.minimum(np.arange(self.blocks) * self.block_ticks + self.rate, self.ticks - 1)
            mean = self.previous[shift]
        sigma = np.full_like(mean, .16)
        mj.mj_getState(model, body.data, self.state, FULL)
        if self.rollout_cache is not None:
            self.rollout_cache.clear()
        best, best_cost = mean.copy(), np.inf
        best_trial = None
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
            if landing_prior is not None and not self.support_preview_guard:
                points[6], points[7] = landing_prior, .50 * landing_prior + .50 * mean
            if fitted_legs is not None and np.any(fitted_legs):
                points = np.concatenate([points, fitted_legs[None], (.55 * fitted_legs + .45 * mean)[None]])
            trial = base[None] + np.zeros((len(points), 1, 1))
            trial[:, :, self.legs] += np.repeat(points, self.block_ticks, axis=1)
            if retained is not None:
                trial[8], trial[9] = retained, nominal
            if self.profile == "continuous" and best_trial is not None:
                trial[2] = best_trial
            trial = np.clip(trial, q[None, :, scene.qids] - LIMIT, q[None, :, scene.qids] + LIMIT)
            trial = np.clip(trial, scene.lower, scene.upper)
            trial = self._smooth_targets(trial, q[:, scene.qids], body.data.ctrl, blend)
            costs, risks, tracking = self._rollout_cost(body, trial, q, v, up, goals, support, locked)
            if self.profile == "guarded":
                evaluated.append((points.copy(), costs, risks, tracking))
            order = np.argsort(costs)[:4]
            if costs[order[0]] < best_cost:
                best, best_cost = points[order[0]].copy(), costs[order[0]]
                if self.profile == "continuous":
                    best_trial = trial[order[0]].copy()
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
        if self.profile == "continuous":
            targets = best_trial if best_trial is not None else targets
            self.last_targets = targets.copy()
        if self.profile in ("rate-refine", "rate-propulsion", "rate-ready", "contact-shield", "touchdown",
                            "servo-damped", "rate-carry", "rate-ensemble", "rate-route", "rate-route-budget"):
            def bounded(value):
                return np.clip(np.clip(value, q[:, scene.qids] - LIMIT, q[:, scene.qids] + LIMIT),
                               scene.lower, scene.upper)

            def evaluate(value):
                return self._rollout_cost(body, value, q, v, up, goals, support, locked, rates=True)

            nominal_targets = targets
            actuators = self.propulsion_actuators if can_push else self.rate_actuators
            pulse_contacts = (np.vstack([clip.stance[t], support]) if self.contact_rate_pulses else None)
            can_skip = False
            if (self.skip_steady_refine and support.all() and body.feet_on_floor.all()
                    and np.linalg.norm(v[:, :2], axis=1).max() < .10
                    and np.linalg.norm(body.data.qpos[:2] - q[0, :2]) < .04
                    and body.data.xmat[scene.trunk, 8] > .97):
                cost_check, risk_check, error_check = evaluate(targets[None])
                can_skip = (cost_check[0] < .10 and risk_check[0] < .022
                            and np.linalg.norm(error_check[0, :, :2], axis=1).max() < .55
                            and np.abs(error_check[0, :, 2]).max() < .55)
            if can_skip:
                self.steady_skip_count += 1
            else:
                self.refine_count += 1
                targets = refine_rate(targets, actuators, bounded, evaluate, self.rate, propulsion=can_push,
                                      rate_weights=self.rate_weights, pulse_contacts=pulse_contacts,
                                      absolute_fit=self.absolute_rate_fit,
                                      prefer_immediate_rates=self.prefer_immediate_rates)
            if self.profile == "rate-ensemble":
                ordinary = refine_rate(nominal_targets, self.rate_actuators, bounded, evaluate, self.rate,
                                       rate_weights=self.rate_weights, pulse_contacts=pulse_contacts,
                                       absolute_fit=self.absolute_rate_fit)
                targets = self._choose_continuation(
                    body, targets, q, v, up, goals, support, locked, alternatives=(ordinary, nominal_targets))
            elif self.profile in ("rate-carry", "rate-route", "rate-route-budget"):
                targets = self._choose_continuation(body, targets, q, v, up, goals, support, locked)
            if self.stance_rate_candidates and locked is not None:
                targets = self._stance_rate_correction(body, targets, q, v, up, locked, bounded, evaluate)
            if self.proposal_actor is not None:
                learned = LIMIT * self.proposal_actor.actor(torch.from_numpy(obs)).tanh().numpy()
                delta = np.clip(q[:, scene.qids] + learned - targets, -.20, .20)
                taper = np.maximum(1. - np.arange(self.ticks) / 6., 0.)[:, None]
                proposals = targets + np.array([.35, .70, 1.])[:, None, None] * taper * delta
                candidates = np.concatenate([targets[None], bounded(proposals)])
                winner = self._best_rate_correction(candidates, evaluate)
                if winner:
                    self.learned_proposal_ticks.append(t)
                    targets = candidates[winner]
            if self.support_preview_guard and self.recovery_foot is not None and landing_prior is not None:
                targets = self._guarded_landing(body, targets, landing_prior, base, q, v, up, goals, support,
                                                locked, bounded)
            if self.yaw_stabilization:
                targets = self._stabilize_yaw(body, targets, q, bounded, evaluate)
            if self.ground_fit in ("arms", "combined") and body.tick >= self.support_repair_from_tick:
                targets = self._fit_support_arms(body, targets, q, bounded, evaluate)
            if self.first_tick_fit:
                targets = self._fit_first_tick(body, targets, bounded, evaluate)
            if self.profile in ("rate-ensemble", "rate-carry", "rate-route", "rate-route-budget"):
                self.last_targets = targets.copy()
            self.previous = targets[:, self.legs] - base[:, self.legs]
        self.pending = self._smooth_targets(targets, q[:, scene.qids], body.data.ctrl, blend) - q[:, scene.qids]
        self.next_tick = t + self.rate
        return self.pending[0]


_evaluation = None


def _init(upstream, clips, state, evidence, profile, telemetry, teacher, student_state, rollin_state,
          rollout_threads, walk_start_ramp, recover_support, rate_priority, level_support, root_corrections,
          support_preview_guard, lower_pelvis, recenter_drift, robust_rate_cost, stance_rate_candidates,
          proposal_state, planning_blocks, velocity_lead_ticks, contact_rate_pulses, yaw_stabilization,
          commit_ticks, body_contact_guard, score_reference_rates, absolute_rate_fit, controls, momentum_support,
          momentum_route_gate, skip_steady_refine, prefer_immediate_rates, transfer_load_cost,
          protect_head_clearance, reuse_identical_rollouts, recenter_near_route_limit, track_takeoff_speed,
          source_route_margin, terrain_steps, ground_support_reach, foot_support_reach, single_support_load,
          support_repair_from_tick, avoid_unplanned_step, first_tick_fit, ground_fit, platform_load_fit,
          policy_layout=LOCAL_LAYOUT):
    global _evaluation
    factory = agent_factory(policy_layout, LOCAL_OBS)

    def loaded(checkpoint):
        policy = factory().eval()
        policy.load_state_dict(checkpoint)
        return policy

    actor = loaded(state)
    student = loaded(student_state) if student_state is not None else None
    rollin = loaded(rollin_state) if rollin_state is not None else None
    proposal_actor = loaded(proposal_state) if proposal_state is not None else None
    reach_geoms = sorted({geom for clip in clips for geom in clip.ground_contact_names}) if ground_support_reach else ()
    _evaluation = (_scene(upstream, load_sensors=recover_support or transfer_load_cost or single_support_load
                          or profile in ("load-aware", "transfer", "touchdown"),
                          body_contacts=profile == "contact-shield" or body_contact_guard,
                          foot_velocity=profile == "touchdown",
                          servo_damping=profile == "servo-damped", head_clearance=protect_head_clearance,
                           terrain_steps=terrain_steps, ground_reach_geoms=reach_geoms,
                           foot_support_reach=foot_support_reach),
                   {c.name: c for c in clips}, actor, evidence, profile, telemetry, teacher, student, rollin,
                   rollout_threads, walk_start_ramp, recover_support, rate_priority, level_support, root_corrections,
                   support_preview_guard, lower_pelvis, recenter_drift, robust_rate_cost, stance_rate_candidates,
                   proposal_actor, planning_blocks, velocity_lead_ticks, contact_rate_pulses, yaw_stabilization,
                   commit_ticks, score_reference_rates, absolute_rate_fit, controls, momentum_support,
                   momentum_route_gate, skip_steady_refine, prefer_immediate_rates, transfer_load_cost,
                   protect_head_clearance, reuse_identical_rollouts, recenter_near_route_limit, track_takeoff_speed,
                   source_route_margin, single_support_load, support_repair_from_tick, avoid_unplanned_step,
                   first_tick_fit, ground_fit, platform_load_fit)


@torch.inference_mode()
def _evaluate(case):
    (scene, clips, actor, evidence, profile, telemetry, teacher, student, rollin, threads, walk_ramp,
     recover, rate_priority, level_support, root_corrections, support_preview_guard, lower_pelvis,
     recenter_drift, robust_rate_cost, stance_rate_candidates, proposal_actor, planning_blocks,
     velocity_lead_ticks, contact_rate_pulses, yaw_stabilization, commit_ticks, score_reference_rates,
     absolute_rate_fit, controls, momentum_support, momentum_route_gate, skip_steady_refine,
     prefer_immediate_rates, transfer_load_cost, protect_head_clearance, reuse_identical_rollouts,
     recenter_near_route_limit, track_takeoff_speed, source_route_margin, single_support_load,
     support_repair_from_tick, avoid_unplanned_step, first_tick_fit, ground_fit, platform_load_fit) = _evaluation
    clip = clips[case["clip"]]
    guide = guide_offset(scene, clip, case["start"], case["stop"]) if profile == "zmp-guide" else None
    def lookahead(level=level_support, filter_root=True):
        return Lookahead(scene, actor, seed=42, profile=profile, guide=guide, rollout_threads=threads,
                         intent_clip=clip if profile == "rate-intent" else None, recover_support=recover,
                         rate_priority=rate_priority, level_support=level,
                         root_correction=root_corrections.get(clip.name) if filter_root else None,
                         support_preview_guard=support_preview_guard, lower_pelvis=level and lower_pelvis,
                         recenter_drift=recenter_drift, robust_rate_cost=robust_rate_cost,
                         stance_rate_candidates=stance_rate_candidates, proposal_actor=proposal_actor,
                         planning_blocks=planning_blocks, velocity_lead_ticks=velocity_lead_ticks,
                         contact_rate_pulses=contact_rate_pulses, yaw_stabilization=yaw_stabilization,
                         commit_ticks=commit_ticks,
                         scoring_rates=clip.local_command[:, JOINT_COUNT:JOINT_COUNT + 3]
                         if score_reference_rates else None, absolute_rate_fit=absolute_rate_fit,
                         momentum_support=momentum_support, momentum_route_gate=momentum_route_gate,
                         skip_steady_refine=skip_steady_refine, prefer_immediate_rates=prefer_immediate_rates,
                         transfer_load_cost=transfer_load_cost, protect_head_clearance=protect_head_clearance,
                         reuse_identical_rollouts=reuse_identical_rollouts,
                         recenter_near_route_limit=recenter_near_route_limit, track_takeoff_speed=track_takeoff_speed,
                         scoring_route=clip.qpos[:, :3] if source_route_margin is not None else None,
                         source_route_margin=source_route_margin, single_support_load=single_support_load,
                         support_repair_from_tick=support_repair_from_tick, avoid_unplanned_step=avoid_unplanned_step,
                         first_tick_fit=first_tick_fit, ground_fit=ground_fit, platform_load_fit=platform_load_fit)

    controller = lookahead() if student is None else None
    capture_at = case.get("capture_tick")
    capture_targets = {}
    if capture_at is not None:
        capture_targets[capture_at] = Path(case["capture_path"])
    if "state_interval" in case:
        interval = case["state_interval"]
        folder = Path(case["state_directory"])
        capture_targets.update((tick, folder / f"{tick:06d}.npz") for tick in range(interval, case["stop"], interval))
    reference_sha = mozi_branch.reference_digest(clip) if capture_targets else None
    captured = []
    resume = None
    if "from_state" in case:
        def resume(body):
            return mozi_branch.restore(Path(case["from_state"]), body, controller, clip)

    def with_capture(body, observation):
        path = capture_targets.get(body.tick)
        if path is not None:
            mozi_branch.capture(path, body, observation, controller, clip, reference_sha)
            captured.append(dict(tick=body.tick, path=str(path)))
        return controller(body, observation)

    continuous = case["phase"] == "continuous"
    trace_limit = 251 if continuous and not platform_load_fit and case["stop"] - case["start"] > 1_000 else None
    trace = (SupportTrace(scene, clip, case["start"], max_steps=trace_limit,
                          poses=continuous, summarize_rates=continuous)
             if telemetry else None)
    ramp = walk_ramp and case["phase"] == "walk"
    diagnostic = case["phase"] == "diagnostic"
    baseline_trace = SupportTrace(scene, clip, case["start"]) if (ramp or diagnostic) and telemetry else None
    inputs, labels = [], []

    def record(body, observation):
        action = controller(body, observation)
        inputs.append(observation.copy())
        labels.append(action.copy())
        tick = body.tick - case["start"]
        if rollin is not None and 2 <= tick % 9 < 4:
            # Query the expert on states actually reached by the student.
            # A cached expert action assumes its previous command was applied.
            controller.next_tick = -1
            return LIMIT * rollin.actor(torch.from_numpy(observation)).tanh().numpy()
        return action

    def progress(body, loads):
        if trace is not None:
            trace(body, loads)
        steps = body.tick - case["start"]
        if continuous and steps and steps % 500 == 0:
            print(f'{case["clip"]} 已连续仿真 {steps / 50.:.0f} 秒', flush=True)

    began = perf_counter()
    try:
        if ramp or diagnostic:
            with_baseline = lookahead(False, False)
            try:
                before, old = _score(scene, actor, clip, case, True, evidence,
                                     action_fn=with_baseline, on_step=baseline_trace)
            finally:
                with_baseline.close()
        elif not walk_ramp:
            before, old = _score(scene, actor, clip, case, True, evidence, stop_on_fall=continuous,
                                 restore_start=resume)
        policy = record if teacher else with_capture if capture_targets else controller
        after, new = _score(scene, actor if student is None else student, clip, case, True, evidence,
                            action_fn=policy, on_step=progress if continuous or trace else None,
                            stop_on_fall=continuous, startup_ramp=ramp, control_reference=controls.get(clip.name),
                            restore_start=resume)
        if walk_ramp and not ramp:
            before, old = after, new
    finally:
        if controller is not None:
            controller.close()
    if continuous:
        if after["first_fall_s"] is not None:
            outcome = f'首次摔倒于 {after["first_fall_s"]:.2f} 秒'
        elif after["no_fall"]:
            outcome = f'连续跑完 {after["seconds"]:.2f} 秒'
        else:
            outcome = f'仿真在 {after["seconds"]:.2f} 秒停止'
        print(f'{case["clip"]} {outcome}', flush=True)
    traces = (clip.qpos[case["start"]:case["stop"] + 1], old, new) if evidence else None
    samples = None
    if teacher:
        end = len(inputs) if after["no_fall"] and after["route_pass"] else 0
        if rollin is not None and not end:
            event = min((time for time in (after["first_fall_s"], after["first_drift_s"])
                         if time is not None), default=None)
            if event is not None:
                end = max(0, round(event * 50) - 8)
        if end >= 12:
            samples = np.asarray(inputs[:end], dtype=np.float32), np.asarray(labels[:end], dtype=np.float32)
    ticks = list(trace.rows) if trace else None
    if (walk_ramp or diagnostic) and ticks is not None:
        ticks = dict(before=list(baseline_trace.rows) if baseline_trace else ticks, predictive=ticks)
    result = dict(**case, before=before, predictive=after, elapsed_s=perf_counter() - began)
    if capture_at is not None:
        result["state_captured"] = bool(captured)
    if "state_interval" in case:
        result["state_checkpoints"] = captured
    if controller is not None and controller.refine_count + controller.steady_skip_count:
        result.update(refined_cycles=controller.refine_count, steady_cycles_without_refine=controller.steady_skip_count)
    if controller is not None:
        result.update(requested_rollouts=controller.requested_rollouts, executed_rollouts=controller.executed_rollouts)
    if continuous and trace is not None:
        result["source_second_rate_audit"] = trace.rate_buckets
    if recover:
        result["recovery_ticks"] = [tick - case["start"] for tick in controller.recovery_ticks]
    if support_preview_guard:
        result["accepted_recovery_ticks"] = [tick - case["start"] for tick in controller.accepted_recovery_ticks]
    if level_support:
        result["level_ticks"] = [tick - case["start"] for tick in controller.level_ticks]
    if recenter_drift:
        result["recenter_ticks"] = [tick - case["start"] for tick in controller.recenter_ticks]
    if stance_rate_candidates:
        result["stance_rate_ticks"] = [tick - case["start"] for tick in controller.stance_rate_ticks]
    if yaw_stabilization:
        result["yaw_stabilized_ticks"] = [tick - case["start"] for tick in controller.yaw_stabilized_ticks]
    if first_tick_fit:
        result["first_tick_corrections"] = controller.first_tick_corrections
    if ground_fit in ("arms", "combined"):
        result["arm_corrections"] = controller.arm_corrections
    if proposal_actor is not None:
        result["learned_proposal_ticks"] = [tick - case["start"] for tick in controller.learned_proposal_ticks]
    return result, traces, ticks, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_refs", type=Path)
    parser.add_argument("holdout_refs", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rollout-threads", type=int, default=0,
                        help="native simulation threads per predictive worker (zero uses serial rollouts)")
    parser.add_argument("--planning-blocks", type=int, choices=range(4, 9),
                        help="number of three-tick command blocks in the predictive horizon")
    parser.add_argument("--commit-ticks", type=int, choices=(1, 2, 3),
                        help="number of 20 ms servo commands applied before replanning")
    parser.add_argument("--body-contact-guard", action="store_true",
                        help="penalize predicted contact between the floor and non-foot collision geoms")
    parser.add_argument("--score-reference-rates", action="store_true",
                        help="compare safe servo candidates using frozen, unfiltered local target rates")
    parser.add_argument("--absolute-rate-fit", action="store_true",
                        help="reduce the influence of isolated large rate errors in the local servo fit")
    parser.add_argument("--prefer-immediate-rates", action="store_true",
                        help="give more weight to the rates reached near the committed servo commands")
    parser.add_argument("--transfer-load-cost", action="store_true",
                        help="penalize insufficient predicted load just after a planned support transfer")
    parser.add_argument("--single-support-load", action="store_true",
                        help="penalize loss of load during sustained planned single-foot support")
    parser.add_argument("--protect-head-clearance", action="store_true",
                        help="favor greater head clearance during planned ground motion")
    parser.add_argument("--ground-support-reach", action="store_true",
                        help="penalize the distance from source-designated body support to the floor")
    parser.add_argument("--support-repair-from-tick", type=int, default=0,
                        help="apply ground support reach and takeoff speed only from this source tick")
    parser.add_argument("--foot-support-reach", action="store_true",
                        help="favor physically reachable near-floor soles during planned stance")
    parser.add_argument("--avoid-unplanned-step", action="store_true",
                        help="discourage a stance foot catching an unintended platform or riser")
    parser.add_argument("--platform-load-fit", action="store_true",
                        help="fit the planned foot position and vertical load on the identified platform")
    parser.add_argument("--reuse-identical-rollouts", action="store_true",
                        help="reuse simulated states for identical commands within a planning cycle")
    parser.add_argument("--recenter-near-route-limit", action="store_true",
                        help="recover faster near excessive route error when a planned foot is grounded")
    parser.add_argument("--track-takeoff-speed", action="store_true",
                        help="penalize vertical speed error during reference takeoff")
    parser.add_argument("--source-route-margin", type=float, metavar="METERS",
                        help="penalize predicted deviations beyond this distance from the frozen source route")
    parser.add_argument("--momentum-support", action="store_true",
                        help="account for planned forward momentum during running support transitions")
    parser.add_argument("--momentum-route-gate", type=float,
                        help="fade out the forward momentum allowance as route error approaches this many meters")
    parser.add_argument("--skip-steady-refine", action="store_true",
                        help="skip sampling servo corrections when the steady two-foot rollout is already accurate")
    parser.add_argument("--windows", nargs="+", type=int)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--telemetry", type=Path)
    parser.add_argument("--teacher", type=Path, help="save prediction labels from training recordings")
    parser.add_argument("--student", type=Path, help="compare a learned checkpoint directly with B")
    parser.add_argument("--learned-proposals", type=Path,
                        help="include a learned checkpoint only as an extra simulated control proposal")
    parser.add_argument("--rollin", type=Path, help="occasionally execute a student while labelling its reached states")
    parser.add_argument("--profile", choices=("balance", "tracking", "guarded", "smooth", "adaptive",
                                              "anchored", "load-aware", "transfer", "continuous", "zmp-guide",
                                              "rate-refine", "long-horizon", "rate-propulsion", "rate-ready",
                                              "contact-shield", "touchdown", "servo-damped", "rate-carry",
                                              "rate-ensemble", "rate-route", "rate-route-budget", "rate-intent"),
                        default="balance")
    parser.add_argument("--development", action="store_true",
                        help="evaluate development windows from the training library")
    parser.add_argument("--whole-recordings", action="store_true",
                        help="start each held-out recording at frame zero and stop at a verified fall or clip end")
    parser.add_argument("--recordings", nargs="+", help="select named recordings in the selected split")
    parser.add_argument("--recording-set", choices=("holdout", "training", "source"), default="holdout",
                        help="reference split for the whole-recording audit or continuous probes")
    parser.add_argument("--source-reference-dir", type=Path,
                        help="frozen full source references and source-manifest.json")
    parser.add_argument("--source-control-dir", type=Path,
                        help="optional control references for the same frozen source recordings")
    state_options = parser.add_mutually_exclusive_group()
    state_options.add_argument("--save-state", nargs=2, metavar=("TICK", "NPZ"),
                               help="capture the live physics state and controller memory before one control action")
    state_options.add_argument("--save-state-every", type=int, metavar="TICKS",
                               help="capture periodic states in a directory named after the report")
    state_options.add_argument("--from-state", type=Path,
                               help="start one continuous diagnostic at a previously captured state")
    parser.add_argument("--continuous-probe", action="append", nargs=3,
                        metavar=("CLIP", "START_TICK", "STOP_TICK"),
                        help="replay an uninterrupted source interval; report it separately from whole recordings")
    parser.add_argument("--recover-support", action="store_true",
                        help="restore a planned support foot when it stops carrying load")
    parser.add_argument("--support-preview-guard", action="store_true",
                        help="accept a recovery command only if simulation predicts adequate load and posture")
    parser.add_argument("--rate-priority", action="store_true",
                        help="prioritize whichever body-rate error has been high recently")
    parser.add_argument("--level-support-targets", action="store_true",
                        help="correct a raised sole target during marked double support")
    parser.add_argument("--lower-pelvis-for-support", action="store_true",
                        help="lower the pelvis with a raised sole target when both feet should bear load")
    parser.add_argument("--filter-root-spikes", action="store_true",
                        help="smooth short horizontal reference spikes for prediction and retain the original evaluation")
    parser.add_argument("--filter-outlier-refs", action="store_true",
                        help="only filter references whose speed tail exceeds the frozen training references")
    parser.add_argument("--recenter-drift-targets", action="store_true",
                        help="move unreachable foot and pelvis targets closer during a sustained route deviation")
    parser.add_argument("--robust-rate-cost", action="store_true",
                        help="make the predictive rate cost less sensitive to isolated target spikes")
    parser.add_argument("--stance-rate-candidates", action="store_true",
                        help="try velocity corrections through the currently anchored feet")
    parser.add_argument("--velocity-lead-ticks", type=int, choices=range(5), default=0,
                        help="advance only the planar velocity targets used by the predictive cost")
    parser.add_argument("--contact-rate-pulses", action="store_true",
                        help="add brief speed correction candidates around the next support transfer")
    parser.add_argument("--yaw-stabilization", action="store_true",
                        help="accept smoother hip yaw commands only when a physical replay predicts lower error")
    parser.add_argument("--first-tick-fit", action="store_true",
                        help="fit one executed command using short physical probes with a full horizon stability check")
    parser.add_argument("--ground-fit", choices=("arms", "contacts", "combined"),
                        help="search arm commands or track each planned body support during low poses")
    parser.add_argument("--before-projection-refs", type=Path,
                        help="restrict root filtering to motion added by the stance projection")
    parser.add_argument("--preserve-source-root-motion", action="store_true",
                        help="filter only the pelvis offset introduced by stance projection")
    parser.add_argument("--fit-root-shift-joints", action="store_true",
                        help="add joint proposals that keep the soles fixed when correcting the pelvis path")
    parser.add_argument("--diagnostic-window", action="append", nargs=2, metavar=("CLIP", "START_TICK"),
                        help="pair the selected target correction with the original controller")
    parser.add_argument("--walk-start-ramp", action="store_true",
                        help="compare the same controller before and after a slow walking start ramp")
    parser.add_argument("--development-per-phase", type=int, default=1,
                        help="number of training recordings to sample per phase")
    args = parser.parse_args()
    if args.rollout_threads < 0:
        parser.error("rollout threads must be nonnegative")
    if args.teacher is not None and (not args.development or args.student is not None):
        parser.error("teacher labels require development recordings and a predictive controller")
    if args.rollin is not None and args.teacher is None:
        parser.error("student roll-in requires teacher labels")
    if args.whole_recordings and (args.development or args.windows):
        parser.error("choose complete holdout recordings, development recordings, or selected windows")
    if args.recordings and not args.whole_recordings:
        parser.error("--recordings requires --whole-recordings")
    if args.recording_set == "training" and not (args.whole_recordings or args.continuous_probe):
        parser.error("training selection applies only to whole recordings or continuous probes")
    if args.recording_set == "source" and not (args.whole_recordings or args.continuous_probe):
        parser.error("source selection requires whole recordings or continuous source probes")
    if (args.source_reference_dir is not None) != (args.recording_set == "source"):
        parser.error("use --recording-set source with --source-reference-dir")
    if args.source_control_dir and not args.source_reference_dir:
        parser.error("alternate source control requires frozen source references")
    if (args.save_state or args.from_state or args.save_state_every is not None) and (
            args.profile != "rate-carry" or args.student is not None or args.teacher is not None
            or args.walk_start_ramp):
        parser.error("diagnostic states require a standalone rate-carry controller")
    if args.save_state_every is not None and args.save_state_every <= 0:
        parser.error("the state capture interval must be positive")
    if args.continuous_probe and (args.whole_recordings or args.development or args.windows or args.diagnostic_window
                                  or args.walk_start_ramp or args.student or args.teacher):
        parser.error("continuous probes require a standalone predictive controller and source intervals")
    if args.recover_support and (args.profile not in ("rate-carry", "rate-intent") or args.student is not None
                                 or args.walk_start_ramp):
        parser.error("support recovery requires a standalone rate-carry or rate-intent evaluation")
    if args.support_preview_guard and (not args.recover_support or args.level_support_targets or args.filter_root_spikes):
        parser.error("support preview guard requires the standalone support recovery comparison")
    if args.rate_priority and (args.profile != "rate-intent" or args.student is not None or args.walk_start_ramp):
        parser.error("rate priority requires a standalone rate-intent evaluation")
    if args.level_support_targets and (args.profile not in ("rate-carry", "rate-intent") or args.student is not None
                                       or args.walk_start_ramp):
        parser.error("level support targets require a standalone rate-carry or rate-intent evaluation")
    if args.lower_pelvis_for_support and not args.level_support_targets:
        parser.error("lowering the pelvis requires a level support target")
    if args.filter_root_spikes and (args.profile not in ("rate-carry", "rate-intent") or args.student is not None
                                   or args.walk_start_ramp):
        parser.error("root spike filtering requires a standalone rate-carry or rate-intent evaluation")
    if args.before_projection_refs is not None and not args.filter_root_spikes:
        parser.error("before-projection references require root spike filtering")
    if args.preserve_source_root_motion and args.before_projection_refs is None:
        parser.error("preserving source root motion requires before-projection references")
    if args.filter_outlier_refs and not args.filter_root_spikes:
        parser.error("outlier reference selection requires root spike filtering")
    if args.fit_root_shift_joints and args.before_projection_refs is None:
        parser.error("root-shift joint fitting requires before-projection references")
    if args.recenter_drift_targets and (args.profile not in ("rate-carry", "rate-intent") or args.student is not None
                                        or args.walk_start_ramp or args.diagnostic_window):
        parser.error("drift recentering requires a standalone rate-carry or rate-intent evaluation")
    if args.recenter_near_route_limit and not args.recenter_drift_targets:
        parser.error("faster route recovery requires drift recentering")
    if args.track_takeoff_speed and (args.profile != "rate-carry" or args.student is not None):
        parser.error("takeoff speed tracking requires a standalone rate-carry evaluation")
    if args.source_route_margin is not None and (
            not np.isfinite(args.source_route_margin) or args.source_route_margin <= 0.
            or args.student is not None or not args.recenter_drift_targets):
        parser.error("a positive source route margin requires predictive drift recentering")
    if args.robust_rate_cost and (args.profile not in ("rate-carry", "rate-intent") or args.student is not None
                                  or args.walk_start_ramp or args.diagnostic_window):
        parser.error("a robust rate cost requires a standalone rate-carry or rate-intent evaluation")
    if args.stance_rate_candidates and (args.profile not in ("rate-carry", "rate-intent") or args.student is not None
                                        or args.walk_start_ramp or args.diagnostic_window):
        parser.error("stance rate candidates require a standalone rate-carry or rate-intent evaluation")
    if args.learned_proposals is not None and (args.profile not in ("rate-carry", "rate-intent")
                                               or args.student is not None or args.walk_start_ramp
                                               or args.diagnostic_window):
        parser.error("learned proposals require a standalone rate-carry or rate-intent evaluation")
    if args.planning_blocks is not None and (args.profile not in ("rate-carry", "rate-intent") or args.student):
        parser.error("the custom horizon requires a predictive rate-carry or rate-intent profile")
    if args.commit_ticks is not None and args.student is not None:
        parser.error("a custom replanning interval requires a predictive controller")
    if args.body_contact_guard and args.student is not None:
        parser.error("the body contact guard requires a predictive controller")
    if args.score_reference_rates and (args.profile not in ("rate-carry", "rate-intent") or args.student is not None
                                       or args.walk_start_ramp or args.diagnostic_window):
        parser.error("frozen rate targets require a standalone rate-carry or rate-intent evaluation")
    if args.absolute_rate_fit and (args.profile not in ("rate-carry", "rate-intent") or args.student is not None
                                   or args.walk_start_ramp or args.diagnostic_window):
        parser.error("the absolute rate fit requires a standalone rate-carry or rate-intent evaluation")
    if args.prefer_immediate_rates and (args.profile != "rate-carry" or args.student is not None
                                        or args.walk_start_ramp or args.diagnostic_window):
        parser.error("immediate rate weighting requires a standalone rate-carry evaluation")
    if args.first_tick_fit and (args.profile != "rate-carry" or args.commit_ticks != 1
                                or args.student is not None or args.walk_start_ramp or args.diagnostic_window):
        parser.error("first tick fitting requires a standalone rate-carry controller with --commit-ticks 1")
    if args.transfer_load_cost and (args.profile != "rate-carry" or args.student is not None
                                     or args.walk_start_ramp or args.diagnostic_window):
        parser.error("the transfer load penalty requires a standalone rate-carry evaluation")
    if args.single_support_load and (args.profile != "rate-carry" or args.student is not None
                                     or args.walk_start_ramp or args.diagnostic_window):
        parser.error("single support load requires a standalone rate-carry evaluation")
    if args.support_repair_from_tick < 0 or (args.support_repair_from_tick
                                            and not (args.ground_support_reach or args.track_takeoff_speed)):
        parser.error("support repair timing requires ground support reach or takeoff speed")
    if args.protect_head_clearance and (args.profile != "rate-carry" or not args.body_contact_guard
                                        or args.recording_set != "source" or args.student is not None):
        parser.error("head clearance requires a guarded rate-carry source evaluation")
    if args.ground_fit and not args.ground_support_reach:
        parser.error("ground fitting requires --ground-support-reach")
    if args.ground_support_reach and (args.profile != "rate-carry" or not args.body_contact_guard
                                      or args.recording_set != "source" or args.student is not None):
        parser.error("ground support reach requires a guarded rate-carry source evaluation")
    if args.foot_support_reach and (args.profile != "rate-carry" or args.student is not None
                                    or args.walk_start_ramp or args.diagnostic_window):
        parser.error("foot support reach requires a standalone rate-carry evaluation")
    if args.momentum_route_gate is not None and (not args.momentum_support
                                                or not np.isfinite(args.momentum_route_gate)
                                                or args.momentum_route_gate <= 0.):
        parser.error("a positive momentum route gate requires momentum support")
    if args.skip_steady_refine and (args.profile != "rate-carry" or args.student is not None):
        parser.error("the steady refinement shortcut requires a predictive rate-carry controller")
    if args.velocity_lead_ticks and (args.profile not in ("rate-carry", "rate-intent") or args.student is not None
                                     or args.walk_start_ramp or args.diagnostic_window):
        parser.error("velocity preview requires a standalone rate-carry or rate-intent evaluation")
    if args.contact_rate_pulses and (args.profile not in ("rate-carry", "rate-intent") or args.student is not None
                                     or args.walk_start_ramp or args.diagnostic_window):
        parser.error("contact rate pulses require a standalone rate-carry or rate-intent evaluation")
    if args.yaw_stabilization and (args.profile not in ("rate-carry", "rate-intent") or args.student is not None
                                  or args.walk_start_ramp or args.diagnostic_window):
        parser.error("yaw stabilization requires a standalone rate-carry or rate-intent evaluation")
    if args.diagnostic_window and (args.level_support_targets == args.filter_root_spikes or args.development or args.windows
                                   or args.whole_recordings or args.recover_support or args.rate_priority):
        parser.error("diagnostic windows require one target correction without other evaluation options")
    if args.walk_start_ramp and (args.whole_recordings or args.student is not None or args.teacher is not None):
        parser.error("the paired slow start comparison requires a predictive controller and labelled short windows")
    training, train_digest = load_clips(args.train_refs, 9)
    clips, holdout_digest = load_clips(args.holdout_refs, 3)
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    ckpt = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    policy_layout = ckpt["layout"]
    if (policy_layout not in (LOCAL_LAYOUT, TINY_SONIC_LAYOUT)
            or (manifest["train_digest"], manifest["holdout_digest"], manifest["gates"], ckpt["clips_sha256"])
            != (train_digest, holdout_digest, GATES, train_digest)):
        raise ValueError("frozen evaluation and the servo action prior do not match")
    def candidate(path):
        if path is None:
            return None
        state = torch.load(path, weights_only=True, map_location="cpu")
        if (state["clips_sha256"], state["layout"]) != (train_digest, policy_layout):
            raise ValueError("student checkpoint does not match the frozen training set")
        return state["agent"]

    student_state, rollin_state = candidate(args.student), candidate(args.rollin)
    proposal_state = candidate(args.learned_proposals)
    source_manifest, source_recordings, control_manifest = None, {}, None
    controls = {}
    if args.recording_set == "training":
        clips = training
    if args.recording_set == "source":
        frozen_names = {clip.name for clip in [*training, *clips]}
        clips, source_recordings, source_manifest = _load_source_recordings(args.source_reference_dir)
        if set(source_recordings) & frozen_names:
            parser.error("source recordings must be outside the frozen walking splits")
        if args.source_control_dir:
            alternatives, control_sources, control_manifest = _load_source_recordings(args.source_control_dir)
            controls = {clip.name: clip for clip in alternatives}
            if set(controls) - set(source_recordings):
                parser.error("control directory contains recordings outside the frozen source set")
            for clip in clips:
                key = clip.name
                if key not in controls:
                    continue
                other = controls[key]
                fields = ("source_sha256", "source_frames", "source_seconds")
                if any(source_recordings[key][field] != control_sources[key][field] for field in fields):
                    parser.error(f"control reference changes source identity or clock: {key}")
                if (clip.ground_contact_names != other.ground_contact_names
                        or not np.array_equal(clip.ground_contacts, other.ground_contacts)):
                    parser.error(f"control reference changes the frozen planned body contacts: {key}")
                if (not np.array_equal(clip.stance, other.stance)
                        and not _audited_stance_adjustment(clip, other, control_sources[key])):
                    parser.error(f"control reference changes stance without a valid support label audit: {key}")
    if args.continuous_probe:
        lengths = {clip.name: len(clip.qpos) for clip in clips}
        cases = []
        for name, first, last in args.continuous_probe:
            try:
                start, stop = int(first), int(last)
            except ValueError:
                parser.error("continuous probe endpoints must be integer ticks")
            if not 0 <= start < stop < lengths.get(name, 0):
                parser.error("continuous probe is outside the named recording")
            probe_clip = next(clip for clip in clips if clip.name == name)
            if not (args.from_state or probe_clip.stance[start].any() or
                    (probe_clip.ground_contacts is not None and probe_clip.ground_contacts[start].any())):
                parser.error("continuous probe needs foot or planned ground support at its starting tick")
            cases.append(dict(clip=name, phase="continuous", start=start, stop=stop, stop_interval=None))
    elif args.diagnostic_window:
        lengths = {clip.name: len(clip.qpos) for clip in clips}
        cases = []
        for name, value in args.diagnostic_window:
            try:
                start = int(value)
            except ValueError:
                parser.error("diagnostic start tick must be an integer")
            if start < 0 or start + 200 >= lengths.get(name, 0):
                parser.error("diagnostic window is outside the named recording")
            cases.append(dict(clip=name, phase="diagnostic", start=start, stop=start + 200, stop_interval=None))
    elif args.whole_recordings:
        if args.recordings and set(args.recordings) - {c.name for c in clips}:
            parser.error("unknown recording in the selected split")
        cases = [dict(clip=c.name, phase="continuous", start=0, stop=len(c.qpos) - 1,
                      stop_interval=None) for c in clips if not args.recordings or c.name in args.recordings]
    elif args.development:
        if args.windows:
            parser.error("choose --development or --windows")
        phase_cases = [row for c in training for row in choose_windows(c)]
        cases = []
        for phase in ("walk", "stop", "turn"):
            recordings = {}
            for row in phase_cases:
                if row["phase"] == phase:
                    recordings.setdefault(row["clip"], row)
            # Prefer diversity across takes, then fill with distinct actors.
            takes = {}
            for name, row in recordings.items():
                takes.setdefault(name.split("_", 1)[0], row)
            ordered = list(takes.values())
            ordered += [row for row in recordings.values() if row not in ordered]
            count = args.development_per_phase
            if not 1 <= count <= len(ordered):
                parser.error(f"development recording count is unavailable for {phase}")
            cases.extend(ordered[:count])
        clips = training
    else:
        cases = [manifest["windows"][i] for i in args.windows] if args.windows else manifest["windows"]
    if args.save_state or args.from_state:
        if len(cases) != 1 or cases[0]["phase"] != "continuous":
            parser.error("diagnostic states require one continuous recording or probe")
        case = cases[0]
        if args.save_state:
            if case["start"] != 0:
                parser.error("capture a state from a continuous run that began at the source start")
            tick, path = args.save_state
            try:
                tick = int(tick)
            except ValueError:
                parser.error("capture tick must be an integer")
            if not 0 < tick < case["stop"]:
                parser.error("capture tick lies outside the requested interval")
            path = Path(path).resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            case.update(capture_tick=tick, capture_path=str(path))
        if args.from_state:
            if not args.continuous_probe:
                parser.error("a captured state can be replayed only as a diagnostic probe")
            meta = mozi_branch.metadata(args.from_state)
            if (case["clip"], case["start"]) != (meta["clip"], meta["scalars"]["episode"]["tick"]):
                parser.error("probe clip and start tick must match the captured state")
            case["from_state"] = str(args.from_state.resolve())
    if args.save_state_every is not None:
        if any(case["phase"] != "continuous" or case["start"] != 0 for case in cases):
            parser.error("periodic state capture requires continuous runs from the start of the source")
        root = args.output.resolve().with_name(f"{args.output.stem}-states")
        for case in cases:
            folder = root / (case["clip"] if args.whole_recordings else f'{case["clip"]}-{case["stop"]:06d}')
            if args.save_state_every < case["stop"]:
                folder.mkdir(parents=True, exist_ok=True)
            case.update(state_interval=args.save_state_every, state_directory=str(folder))
    needed = {row["clip"] for row in cases}
    clips = [c for c in clips if c.name in needed]
    terrain_steps = []
    if args.recording_set == "source" and clips:
        terrain_steps = source_recordings[clips[0].name].get("terrain_steps", [])
        if any(source_recordings[clip.name].get("terrain_steps", []) != terrain_steps for clip in clips):
            parser.error("evaluate source recordings with different terrain layouts in separate runs")
    if args.platform_load_fit and not args.avoid_unplanned_step:
        parser.error("platform load fitting requires --avoid-unplanned-step")
    if args.avoid_unplanned_step and not (args.transfer_load_cost and args.foot_support_reach and terrain_steps):
        parser.error("unexpected platform contact requires terrain, foot clearance and transfer load sensors")
    upstream = pinned("mozi_rl", args.upstream)
    root_corrections, projection_sources = {}, {}
    speed_threshold = max(map(_reference_speed_tail, training)) if args.filter_outlier_refs else None
    speed_by_clip = {c.name: _reference_speed_tail(c) for c in clips} if speed_threshold is not None else {}
    if args.filter_root_spikes:
        for clip in clips:
            if speed_threshold is not None and speed_by_clip[clip.name] <= speed_threshold:
                continue
            if args.before_projection_refs is not None:
                path = args.before_projection_refs / f"{clip.name}.npz"
                from_training = args.development or args.recording_set == "training"
                fixed_folder = args.source_reference_dir or (args.train_refs if from_training else args.holdout_refs)
                fixed_path = fixed_folder / path.name
                root_corrections[clip.name], projection_sources[clip.name] = _projection_root_correction(
                    clip, path, fixed_path, preserve_source_motion=args.preserve_source_root_motion)
            else:
                root_corrections[clip.name] = _root_spike_correction(clip)
    joint_fit = {}
    if args.fit_root_shift_joints:
        from .mozi_root_ik import fit_support_joints
        scene = _scene(upstream)
        for clip in clips:
            position, velocity = root_corrections[clip.name]
            offsets, joint_fit[clip.name] = fit_support_joints(scene, clip, position)
            root_corrections[clip.name] = position, velocity, offsets
    prepare_local_commands(upstream, clips)
    if controls:
        prepare_local_commands(upstream, [controls[name] for name in sorted(needed & controls.keys())])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    manifest_digest = sha256(raw).hexdigest()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                                 initargs=(upstream, clips, ckpt["agent"], args.evidence is not None,
                                           args.profile, args.telemetry is not None, args.teacher is not None,
                                           student_state, rollin_state, args.rollout_threads, args.walk_start_ramp,
                                           args.recover_support, args.rate_priority, args.level_support_targets,
                                           root_corrections, args.support_preview_guard,
                                           args.lower_pelvis_for_support, args.recenter_drift_targets,
                                           args.robust_rate_cost, args.stance_rate_candidates, proposal_state,
                                           args.planning_blocks, args.velocity_lead_ticks,
                                           args.contact_rate_pulses, args.yaw_stabilization,
                                           args.commit_ticks, args.body_contact_guard,
                                           args.score_reference_rates, args.absolute_rate_fit, controls,
                                           args.momentum_support, args.momentum_route_gate,
                                           args.skip_steady_refine, args.prefer_immediate_rates,
                                           args.transfer_load_cost, args.protect_head_clearance,
                                           args.reuse_identical_rollouts, args.recenter_near_route_limit,
                                            args.track_takeoff_speed, args.source_route_margin, terrain_steps,
                                            args.ground_support_reach, args.foot_support_reach,
                                            args.single_support_load, args.support_repair_from_tick,
                                            args.avoid_unplanned_step, args.first_tick_fit, args.ground_fit,
                                            args.platform_load_fit, policy_layout)) as pool:
        results = [None] * len(cases)
        arrays, events, telemetry = {}, {}, {}
        observations, actions, sample_windows = [], [], []
        if args.whole_recordings:
            jobs = {pool.submit(_evaluate, case): index for index, case in enumerate(cases)}
            completed = ((jobs[job], job.result()) for job in as_completed(jobs))
        else:
            completed = enumerate(pool.map(_evaluate, cases))
        for index, (row, traces, trace, samples) in completed:
            results[index] = row
            name = f'{row["clip"]} {row["start"] / 50.:.2f}s'
            if trace is not None:
                telemetry[name] = trace
                if args.whole_recordings and len(telemetry) < len(cases):
                    partial = args.telemetry.with_suffix(".partial.json")
                    pending = partial.with_suffix(".tmp")
                    pending.write_text(json.dumps(dict(complete=False, manifest_sha256=manifest_digest,
                                                       windows=[result for result in results if result is not None],
                                                       telemetry=telemetry), separators=(",", ":")) + "\n",
                                       encoding="utf-8")
                    pending.replace(partial)
            if samples is not None:
                obs, target = samples
                observations.append(obs)
                actions.append(target)
                sample_windows.append(dict(clip=row["clip"], phase=row["phase"], start=row["start"],
                                           stop=row["stop"], frames=len(obs)))
            if traces is not None:
                for label, trace in zip(("reference", "baseline", "policy"), traces, strict=True):
                    arrays[f"{name}_{label}"] = trace
                events[name] = {label: dict(first_fall_s=row[key]["first_fall_s"],
                                            first=[row[key]["first_drift_s"], "tracking_loss"]
                                            if row[key]["first_drift_s"] is not None else None)
                                for label, key in (("baseline", "before"), ("policy", "predictive"))}
            print(row["clip"], row["phase"], row["before"]["first_fall_s"],
                  row["predictive"]["first_fall_s"], row["predictive"]["local_pass"], flush=True)
    report = dict(windows=results, manifest_sha256=manifest_digest,
                  profile=args.profile if args.student is None else "student",
                  student_rollin=rollin_state is not None,
                  rollout_threads=args.rollout_threads,
                  split=(f"whole-{args.recording_set}" if args.whole_recordings else
                         "continuous-probe" if args.continuous_probe else
                         "development" if args.development else "diagnostic" if args.diagnostic_window else "holdout"),
                  no_assistance=True, local_pass=sum(r["predictive"]["local_pass"] for r in results),
                  route_pass=sum(r["predictive"]["route_pass"] for r in results))
    if args.walk_start_ramp:
        report.update(walk_start_ramp=True, baseline_profile=args.profile)
    if args.recover_support:
        report["recover_support"] = True
    if args.support_preview_guard:
        report["support_preview_guard"] = True
    if args.rate_priority:
        report["rate_priority"] = True
    if args.level_support_targets:
        report["level_support_targets"] = True
    if args.lower_pelvis_for_support:
        report["lower_pelvis_for_support"] = True
    if args.filter_root_spikes:
        report["filter_root_spikes"] = True
    if args.filter_outlier_refs:
        report.update(reference_speed_quantile=.995, reference_filter_threshold_m_s=speed_threshold,
                      reference_speed_tail_m_s=speed_by_clip, filtered_recordings=sorted(root_corrections))
    if args.recenter_drift_targets:
        report["recenter_drift_targets"] = True
    if args.robust_rate_cost:
        report["robust_rate_cost"] = True
    if args.stance_rate_candidates:
        report["stance_rate_candidates"] = True
    if args.learned_proposals is not None:
        report["learned_proposals_sha256"] = sha256(args.learned_proposals.read_bytes()).hexdigest()
    if args.planning_blocks is not None:
        report["planning_horizon_ticks"] = 3 * args.planning_blocks
    if args.commit_ticks is not None:
        report["commit_ticks"] = args.commit_ticks
    if args.body_contact_guard:
        report["body_contact_guard"] = True
    if args.score_reference_rates:
        report["score_reference_rates"] = True
    if args.absolute_rate_fit:
        report["absolute_rate_fit"] = True
    if args.prefer_immediate_rates:
        report["prefer_immediate_rates"] = True
    if args.transfer_load_cost:
        report["transfer_load_cost"] = True
    if args.single_support_load:
        report["single_support_load"] = True
    if args.support_repair_from_tick:
        report["support_repair_from_tick"] = args.support_repair_from_tick
    if args.avoid_unplanned_step:
        report["avoid_unplanned_step"] = True
    if args.platform_load_fit:
        report["platform_load_fit"] = True
    if args.protect_head_clearance:
        report["protect_head_clearance"] = True
    if args.ground_support_reach:
        report["ground_support_reach"] = True
    if args.ground_fit:
        report["ground_fit"] = args.ground_fit
    if args.foot_support_reach:
        report["foot_support_reach"] = True
    if args.reuse_identical_rollouts:
        report["reuse_identical_rollouts"] = True
    if args.recenter_near_route_limit:
        report["recenter_near_route_limit"] = True
    if args.track_takeoff_speed:
        report["track_takeoff_speed"] = True
    if args.source_route_margin is not None:
        report["source_route_margin_m"] = args.source_route_margin
    if args.save_state_every is not None:
        report["state_interval_ticks"] = args.save_state_every
    if args.continuous_probe:
        report["recording_set"] = args.recording_set
    if args.momentum_support:
        report["momentum_support"] = True
    if args.momentum_route_gate is not None:
        report["momentum_route_gate_m"] = args.momentum_route_gate
    if args.skip_steady_refine:
        report["skip_steady_refine"] = True
    if args.velocity_lead_ticks:
        report["velocity_lead_ticks"] = args.velocity_lead_ticks
    if args.contact_rate_pulses:
        report["contact_rate_pulses"] = True
    if args.yaw_stabilization:
        report["yaw_stabilization"] = True
    if args.first_tick_fit:
        report["first_tick_fit"] = True
    if projection_sources:
        report["before_projection_sha256"] = projection_sources
    if args.preserve_source_root_motion:
        report["preserve_source_root_motion"] = True
    if source_manifest is not None:
        report["source_manifest_sha256"] = source_manifest
        report["source_recordings"] = {name: source_recordings[name] for name in sorted(needed)}
    if control_manifest is not None:
        report["control_manifest_sha256"] = control_manifest
        report["control_reference_recordings"] = sorted(needed & controls.keys())
    if joint_fit:
        report["root_shift_joint_fit"] = joint_fit
    report["policy_layout"] = policy_layout
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.telemetry is not None:
        args.telemetry.write_text(json.dumps(telemetry, separators=(",", ":")) + "\n", encoding="utf-8")
    if args.teacher is not None:
        if not observations:
            raise RuntimeError("no teacher rollout finished upright and on route")
        np.savez_compressed(args.teacher, observations=np.concatenate(observations),
                            actions=np.concatenate(actions), windows=json.dumps(sample_windows),
                            clips_sha256=train_digest, layout=policy_layout,
                            manifest_sha256=manifest_digest)
    if args.evidence is not None:
        args.evidence.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.evidence / "review-traces.npz", **arrays)
        (args.evidence / "review-events.json").write_text(json.dumps(events, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
