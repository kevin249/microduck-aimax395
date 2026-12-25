"""Retarget a human BVH for MOZI pose playback or a free-root servo baseline."""
from contextlib import nullcontext
from dataclasses import dataclass
import importlib
import math
import sys
import time

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .mozi import JOINT_COUNT, MODEL_ID, position_scene


@dataclass
class MotionReference:
    source: str
    fps: float
    frames: int
    model: mj.MjModel
    poses: np.ndarray
    times: np.ndarray
    joint_qpos: np.ndarray
    root_qpos: int
    soles: tuple


def _read_motion(upstream, path):
    if path.suffix.lower() != ".bvh" or not path.is_file():
        raise ValueError(f"expected a local .bvh file: {path}")
    # Use the reader and canonical human landmarks from the pinned MOZI checkout.
    sys.path.insert(0, str(upstream / "tools"))
    try:
        loaders = importlib.import_module("retarget_core.loaders")
    finally:
        sys.path.pop(0)
    try:
        motion = loaders.load_bvh(path)
    except (AssertionError, IndexError, ValueError, ZeroDivisionError) as error:
        raise ValueError(f"invalid or unsupported BVH: {path} ({error})") from error
    if (motion.num_frames < 2 or not math.isfinite(motion.fps) or motion.fps <= 0
            or not np.isfinite(motion.positions).all() or not np.isfinite(motion.rotations).all()):
        raise ValueError("BVH must contain at least two finite frames and a positive frame rate")
    return loaders, motion


def _segments(model, motion, start, end):
    segments, directions = [], []
    for side, foot in (("right", "foot"), ("left", "foot_2")):
        # The toe and wrist are virtual landmarks. The robot has no joints for them.
        for human_a, human_b, robot_a, robot_b, tip in (
            ("hip", "knee", "hip_yaw", "knee", (0, 0, 0)),
            ("knee", "foot", "knee", "ankle_pitch", (0, 0, 0)),
            ("foot", "toe", None, None, (.055, 0, -.0275)),
            ("shoulder", "elbow", "shoulder_roll", "elbow", (0, 0, 0)),
            ("elbow", "wrist", "elbow", "elbow", (0, 0, -.052)),
        ):
            a = model.body(foot if robot_a is None else f"{side}_{robot_a}").id
            b = model.body(foot if robot_b is None else f"{side}_{robot_b}").id
            segments.append((a, b, np.array(tip)))
            directions.append(motion.point(f"{side}_{human_b}")[start:end]
                              - motion.point(f"{side}_{human_a}")[start:end])
    return segments, np.stack(directions, axis=1)


def _sole(model, side):
    geom = model.geom(f"{side}_foot_collision_1")
    mesh = geom.dataid.item()
    start, size = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    return geom.id, model.mesh_vert[start:start + size]


def _sole_height(data, soles):
    return min(float(np.min(vertices @ data.geom_xmat[geom, 6:9]) + data.geom_xpos[geom, 2])
               for geom, vertices in soles)


def _sole_points(data, sole):
    geom, vertices = sole
    return vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]


def _step_bounds(model, steps):
    center, extent = model.geom_pos[steps], model.geom_size[steps]
    return center[:, :2] - extent[:, :2], center[:, :2] + extent[:, :2], center[:, 2] + extent[:, 2]


def _reference_step_index(points, low, high, top, tolerance=.008):
    """Return a platform index, -1 for floor, or None for an unmatched sole."""
    sole_z = points[:, 2].min()
    sole_xy = points[points[:, 2] <= sole_z + .004, :2]
    covered = ((sole_xy[:, None] >= low) & (sole_xy[:, None] <= high)).all(axis=-1)
    steps = covered.any(axis=0) & (np.abs(top - sole_z) <= tolerance)
    if steps.any():
        highest = steps & (top == top[steps].max())
        return int(np.argmax(covered.sum(axis=0) * highest))
    if sole_z <= tolerance and (~covered.any(axis=1)).any():
        return -1
    return None


def _reference_step_surface(points, low, high, top, tolerance=.008):
    """Return the intended support height, or None when no surface matches."""
    index = _reference_step_index(points, low, high, top, tolerance)
    if index is None:
        return None
    return 0. if index < 0 else float(top[index])


def _retarget(model, loaders, motion, first, stop):
    data = mj.MjData(model)
    root = model.joint("trunk_freejoint").qposadr.item()
    joint_ids = model.actuator_trnid[:, 0]
    if len(set(joint_ids)) != JOINT_COUNT or model.nu != JOINT_COUNT:
        raise ValueError(f"expected {JOINT_COUNT} actuated joints in {MODEL_ID}")
    qids = model.jnt_qposadr[joint_ids]
    dids = model.jnt_dofadr[joint_ids]
    lower, upper = model.jnt_range[joint_ids].T
    head = int(np.flatnonzero(joint_ids == model.joint("head").id)[0])
    limbs = np.arange(JOINT_COUNT) != head
    segments, directions = _segments(model, motion, first, stop)
    lengths = np.linalg.norm(directions, axis=-1, keepdims=True)
    if np.any(lengths < 1e-6):
        raise ValueError("BVH has a zero-length limb in the selected window")
    frames = loaders.compute_body_frames(motion)
    local = np.einsum("tji,tsj->tsi", frames[first:stop], directions / lengths)
    facing = frames[first, :, 0]
    align = Rotation.from_rotvec([0., 0., -math.atan2(facing[1], facing[0])])
    orientation = align * Rotation.from_matrix(frames[first:stop])
    head_angles = loaders.compute_head_yaw_relative(motion, frames)[first:stop]
    pelvis = motion.point("pelvis")[first:stop]
    feet = np.minimum.reduce([motion.point(f"{side}_{point}")[:, 2]
                              for side in ("left", "right") for point in ("toe", "foot")])
    floor = np.quantile(feet, .02)
    height = np.median(motion.point("pelvis")[:, 2] - feet)
    soles = tuple(_sole(model, side) for side in ("right", "left"))
    mj.mj_kinematics(model, data)
    scale = -_sole_height(data, soles) / max(height, .2)
    root_pos = align.apply((pelvis - [*pelvis[0, :2], floor]) * scale)

    ref = np.empty((stop - first, model.nq))
    foot_height = np.empty(len(ref))
    angles = data.qpos[qids].copy()
    jac_a, jac_b = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    jac = np.empty((len(segments) * 3, int(limbs.sum())))
    residual = np.empty((len(segments), 3))
    damping = .014 * np.eye(jac.shape[1])
    # The ankle roll only tilts the foot body (a leaf), so it moves the foot
    # origin cheaply and the direction-only IK parks it on its bound for the
    # whole clip.  A rolled foot loses its support patch, so keep it near flat.
    roll = np.array([model.joint(j).name.endswith("ankle_roll") for j in joint_ids])[limbs]
    prior = np.where(roll, .35, .004)
    for frame, targets in enumerate(local):
        angles[head] = np.clip(head_angles[frame], lower[head], upper[head])
        for _ in range(7):
            data.qpos[qids] = angles
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            for i, (a, b, offset) in enumerate(segments):
                pa = data.xpos[a]
                pb = data.xpos[b] + data.xmat[b].reshape(3, 3) @ offset
                delta = pb - pa
                length = np.linalg.norm(delta)
                residual[i] = targets[i] - delta / length
                mj.mj_jac(model, data, jac_a, None, pa, a)
                mj.mj_jac(model, data, jac_b, None, pb, b)
                jac[3 * i:3 * (i + 1)] = (jac_b - jac_a)[:, dids[limbs]] / length
            change = np.linalg.solve(jac.T @ jac + damping,
                                     jac.T @ residual.ravel() - prior * angles[limbs])
            next_angles = np.clip(angles[limbs] + np.clip(change, -.2, .2), lower[limbs], upper[limbs])
            if np.max(np.abs(next_angles - angles[limbs])) < .001:
                break
            angles[limbs] = next_angles
        ref[frame] = data.qpos
        ref[frame, qids] = angles
        ref[frame, root:root + 3] = root_pos[frame]
    ref[:, root + 3:root + 7] = orientation.as_quat(scalar_first=True)
    for frame, pose in enumerate(ref):
        data.qpos[:] = pose
        mj.mj_kinematics(model, data)
        foot_height[frame] = _sole_height(data, soles)
    # Align the median low-foot frame to the floor with one offset for the window.
    # A constant offset keeps the original vertical motion through hops and falls.
    low_feet = feet[first:stop]
    stance = low_feet <= min(floor + .035, np.quantile(low_feet, .25))
    if stance.any():
        ref[:, root + 2] += .001 - np.median(foot_height[stance])
    return ref, qids, root, soles


def _prepare(upstream, path, start, duration):
    loaders, motion = _read_motion(upstream, path)
    if start >= motion.duration:
        raise ValueError(f"BVH start must be before the clip ends ({motion.duration:.3f} s)")
    end = motion.duration if duration is None else min(start + duration, motion.duration)
    first = min(math.floor(start * motion.fps), motion.num_frames - 2)
    stop = min(motion.num_frames, max(first + 2, math.ceil(end * motion.fps) + 1))
    model = position_scene(upstream).compile()
    poses, qids, root, soles = _retarget(model, loaders, motion, first, stop)
    reference = MotionReference(path.name, motion.fps, motion.num_frames, model, poses,
                                np.arange(first, stop) / motion.fps, qids, root, soles)
    return reference, end


def simulate(upstream, path, *, start=None, duration=None, physics=False, viewer=False):
    start = 0. if start is None else start
    duration = 5. if duration is None else duration
    if not math.isfinite(start) or start < 0 or not math.isfinite(duration) or duration <= 0:
        raise ValueError("BVH start must be finite and nonnegative and duration must be finite and positive")
    reference, end = _prepare(upstream, path, start, duration)
    return _play(reference, start, end, physics=physics, viewer=viewer)


def simulate_full_clip(upstream, path):
    """Run both headless modes for the entire BVH using the same retargeted motion."""
    reference, end = _prepare(upstream, path, 0., None)
    return {
        "kinematic": _play(reference, 0., end, physics=False, viewer=False),
        "free_root_servo": _play(reference, 0., end, physics=True, viewer=False),
    }


def _play(reference, start, end, *, physics, viewer):
    model = reference.model
    qids, root, soles = reference.joint_qpos, reference.root_qpos, reference.soles
    timestep = model.opt.timestep if physics else 1. / reference.fps
    if physics:
        steps = math.floor((end - start) / timestep + 1e-8)
        if steps < 1:
            raise ValueError(f"BVH window must cover at least one physics step ({timestep:g} s)")
    else:
        steps = max(1, math.ceil((end - start) / timestep - 1e-8))
    times = np.minimum(start + np.arange(steps + 1) * timestep, end)
    ref, source_times = reference.poses, reference.times
    times = np.clip(times, source_times[0], source_times[-1])
    poses = np.stack([np.interp(times, source_times, ref[:, i]) for i in range(model.nq)], axis=1)
    quats = slice(root + 3, root + 7)
    poses[:, quats] = Slerp(source_times, Rotation.from_quat(ref[:, quats], scalar_first=True))(
        times).as_quat(scalar_first=True)
    data = mj.MjData(model)
    data.qpos[:] = poses[0]
    trunk = model.body("trunk").id
    floor = model.geom("floor").id
    foot_ids = {geom for geom, _ in soles}
    mj.mj_forward(model, data)
    if physics:
        data.qpos[root + 2] += max(0., .001 - _sole_height(data, soles))
        mj.mj_differentiatePos(model, data.qvel, timestep, poses[0], poses[1])
        mj.mj_forward(model, data)

    view = nullcontext()
    if viewer:
        from mujoco.viewer import launch_passive
        view = launch_passive(model, data)
    joint_errors, root_errors = [], []
    minimum_sole = _sole_height(data, soles)
    nonfoot_steps, completed, finite = 0, 0, True
    with view as window:
        if window is not None:
            with window.lock():
                window.cam.trackbodyid = trunk
                window.cam.type = mj.mjtCamera.mjCAMERA_TRACKING
                window.cam.distance = .9
        for pose in poses[1:]:
            tick = time.monotonic()
            if window is not None and not window.is_running():
                break
            if physics:
                data.ctrl[:] = pose[qids]
                mj.mj_step(model, data)
            else:
                data.qpos[:] = pose
            mj.mj_forward(model, data)
            finite = bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
                          and not data.warning.number.any())
            if not finite:
                break
            completed += 1
            minimum_sole = min(minimum_sole, _sole_height(data, soles))
            if physics:
                joint_errors.append(np.mean(np.abs(data.qpos[qids] - pose[qids])))
                root_errors.append(np.linalg.norm(data.qpos[root:root + 3] - pose[root:root + 3]))
                nonfoot_steps += any(floor in pair and not foot_ids.intersection(pair)
                                     for pair in data.contact.geom[:data.ncon])
            if window is not None:
                window.sync()
                time.sleep(max(0., timestep - (time.monotonic() - tick)))
        while window is not None and window.is_running():
            window.sync()
            time.sleep(1 / 60)
    return dict(robot=MODEL_ID, source=reference.source, source_fps=reference.fps, source_frames=reference.frames,
                source_start_s=start, mode="free_root_servo" if physics else "kinematic",
                steps=completed, expected_steps=steps, finite=finite, duration_s=float(times[completed] - times[0]),
                minimum_sole_m=minimum_sole, reference_path_m=float(
                    np.linalg.norm(np.diff(poses[:, root:root + 2], axis=0), axis=1).sum()),
                joint_mae_rad=float(np.mean(joint_errors)) if joint_errors else None,
                root_mae_m=float(np.mean(root_errors)) if root_errors else None,
                nonfoot_ground_steps=nonfoot_steps if physics else None,
                final_trunk_upright=float(data.xmat[trunk, 8]) if finite else None)
