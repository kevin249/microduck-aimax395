"""Project walking BVH references onto MOZI's stance contacts on a flat floor."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation

from .mozi import position_scene
from .mozi_mocap import _read_motion, _sole, _sole_height
from .mozi_mocap_reference import CONTROL_HZ
from .upstream import pinned


SIDES = ("right", "left")
LEG_JOINTS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")


def _spans(mask):
    bounds = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(bounds[::2], bounds[1::2], strict=True)


def _stance(upstream, path, length):
    loaders, motion = _read_motion(upstream, path)
    detected = loaders.detect_foot_contacts(motion, height_thresh_m=.065, speed_thresh_m_s=.27)
    points = np.stack([motion.point(f"{side}_{end}") for side in SIDES for end in ("foot", "toe")], axis=1)
    heights = points[:, :, 2].reshape(-1, 2, 2).min(axis=2)
    speed = np.linalg.norm(np.gradient(points, 1. / motion.fps, axis=0), axis=-1).reshape(-1, 2, 2).min(axis=2)
    frames = np.clip(np.rint(np.arange(length) * motion.fps / CONTROL_HZ).astype(int), 0, motion.num_frames - 1)
    contacts = median_filter(detected[frames], size=(5, 1), mode="nearest")
    # In walking clips retain one support when the human contact heuristic misses both feet.
    score = gaussian_filter1d((heights + .08 * speed)[frames], 2., axis=0)
    unsupported = np.flatnonzero(~contacts.any(axis=1))
    contacts[unsupported, np.argmin(score[unsupported], axis=1)] = True
    return contacts


def _yaws(frames):
    return np.unwrap(np.arctan2(frames[..., 1, 0], frames[..., 0, 0]), axis=0)


def _kinematics(model, data, poses, sites, soles):
    positions = np.empty((len(poses), 2, 3))
    yaw = np.empty((len(poses), 2))
    sole_z = np.empty((len(poses), 2))
    normals = np.empty((len(poses), 2, 3))
    for t, pose in enumerate(poses):
        data.qpos[:] = pose
        mj.mj_kinematics(model, data)
        positions[t] = data.site_xpos[sites]
        frames = data.site_xmat[sites].reshape(2, 3, 3)
        yaw[t] = np.arctan2(frames[:, 1, 0], frames[:, 0, 0])
        normals[t] = frames[:, :, 2]
        sole_z[t] = [_sole_height(data, (sole,)) for sole in soles]
    return positions, np.unwrap(yaw, axis=0), sole_z, normals


def _targets(positions, yaw, sole_z, contacts, nominal_site_z):
    anchor = positions.copy()
    heading = yaw.copy()
    # Smooth the motion during the swing, but blend into a constant world anchor on stance.
    for side in range(2):
        offset = anchor[:, side, 2] - sole_z[:, side]
        anchor[:, side, 2] = np.clip(sole_z[:, side], .004, .065) + offset
        for first, stop in _spans(contacts[:, side]):
            target = np.median(positions[first:stop, side], axis=0)
            target[2] = nominal_site_z[side]
            angle = np.median(yaw[first:stop, side])
            begin, end = max(0, first - 3), min(len(positions), stop + 3)
            t = np.arange(begin, end)
            weight = np.minimum(np.clip((t - first + 3) / 3, 0, 1),
                                np.clip((stop + 2 - t) / 3, 0, 1))
            anchor[begin:end, side] += weight[:, None] * (target - anchor[begin:end, side])
            heading[begin:end, side] += weight * (angle - heading[begin:end, side])
    orientation = Rotation.from_euler("z", heading.reshape(-1, 1)).as_matrix().reshape(-1, 2, 3, 3)
    return anchor, orientation


def _project(model, data, poses, sites, soles, contacts):
    pos, yaw, z, _ = _kinematics(model, data, poses, sites, soles)
    data.qpos[:] = model.qpos0
    mj.mj_kinematics(model, data)
    site_z = [data.site_xpos[s, 2] - _sole_height(data, (sole,)) + .001
              for s, sole in zip(sites, soles, strict=True)]
    anchor, frames = _targets(pos, yaw, z, contacts, site_z)
    support = (anchor[:, :, :2] * contacts[:, :, None]).sum(axis=1) / contacts.sum(axis=1)[:, None]
    repair = poses.copy()
    # The pelvis stays close to the recorded path. A small shift reduces the
    # lateral offset from the loaded foot without stopping the forward motion.
    shift = .60 * gaussian_filter1d(support - repair[:, :2], 5., axis=0)
    repair[:, :2] += np.clip(shift, -.045, .045)
    repair[:, 2] = np.clip(gaussian_filter1d(repair[:, 2], 2.5), .158, .191)
    body = Rotation.from_quat(repair[:, 3:7], scalar_first=True).as_matrix()
    heading = Rotation.from_euler("z", _yaws(body)[:, None])
    tilt = (heading.inv() * Rotation.from_matrix(body)).as_rotvec()
    tilt = np.clip(.40 * gaussian_filter1d(tilt, 3.0, axis=0), -.18, .18)
    repair[:, 3:7] = (heading * Rotation.from_rotvec(tilt)).as_quat(scalar_first=True)

    ids = np.array([model.joint(f"{side}_{name}").id for side in SIDES for name in LEG_JOINTS])
    qi = np.r_[:3, model.jnt_qposadr[ids]]
    di = np.r_[:3, model.jnt_dofadr[ids]]
    lower = np.r_[np.full(3, -np.inf), model.jnt_range[ids, 0]]
    upper = np.r_[np.full(3, np.inf), model.jnt_range[ids, 1]]
    jac_p, jac_r = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    jac, error = np.empty((12, len(di))), np.empty(12)
    regularizer = np.r_[.12, .16, .18, np.full(12, .0025)]
    pose_prior = repair[:, qi].copy()
    delta_previous = np.zeros(len(qi))
    for t, pose in enumerate(repair):
        prior = pose_prior[t]
        pose[qi] = np.clip(prior + .70 * delta_previous, lower, upper)
        w = np.where(contacts[t], 1.0, .48)
        for _ in range(7):
            data.qpos[:] = pose
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            for side, site in enumerate(sites):
                mj.mj_jacSite(model, data, jac_p, jac_r, site)
                actual = data.site_xmat[site].reshape(3, 3)
                rotation_error = .5 * np.cross(actual.T, frames[t, side].T).sum(axis=0)
                i = side * 6
                jac[i:i + 3] = w[side] * jac_p[:, di]
                jac[i + 3:i + 6] = w[side] * .055 * jac_r[:, di]
                error[i:i + 3] = w[side] * (anchor[t, side] - data.site_xpos[site])
                error[i + 3:i + 6] = w[side] * .055 * rotation_error
            change = np.linalg.solve(jac.T @ jac + np.diag(regularizer + .0008),
                                     jac.T @ error + regularizer * (prior - pose[qi]))
            bounded = np.clip(change, np.r_[[-.015] * 3, [-.22] * 12], np.r_[[.015] * 3, [.22] * 12])
            pose[qi] = np.clip(pose[qi] + bounded, lower, upper)
            if np.max(np.abs(bounded)) < .00025:
                break
        delta_previous = pose[qi] - prior
    # Use the actual lowest mesh vertex after IK. Keep the stance foot on the
    # floor and leave the swing foot's positive clearance in the reference.
    _, _, corrected_z, _ = _kinematics(model, data, repair, sites, soles)
    contact_z = np.where(contacts, corrected_z, np.inf).min(axis=1)
    repair[:, 2] += np.maximum(.001 - contact_z, -0.020)
    return repair


def _foot_metrics(positions, sole_z, normals, contacts):
    stance_pair = contacts[:-1] & contacts[1:]
    slip = np.linalg.norm(np.diff(positions[:, :, :2], axis=0), axis=-1)[stance_pair] * CONTROL_HZ
    tilt = np.arccos(np.clip(normals[:, :, 2][contacts], -1., 1.))
    return dict(stance_height_abs_p95_m=float(np.quantile(np.abs(sole_z[contacts]), .95)),
                stance_slip_p95_m_s=float(np.quantile(slip, .95)),
                stance_tilt_p95_deg=float(np.degrees(np.quantile(tilt, .95))))


def repair_clip(upstream, path, original, output, report_only):
    with np.load(original, allow_pickle=False) as source:
        poses = source["qpos"].astype(np.float64)
        source_frames = int(source["source_frames"])
        source_s = float(source["source_s"])
    model = position_scene(upstream).compile()
    data = mj.MjData(model)
    sites = [model.site(f"{side}_foot").id for side in SIDES]
    soles = tuple(_sole(model, side) for side in SIDES)
    if report_only:
        with np.load(output, allow_pickle=False) as existing:
            repaired, vel, contact = (existing[key] for key in ("qpos", "qvel", "stance"))
    else:
        contact = _stance(upstream, path, len(poses))
        repaired = _project(model, data, poses, sites, soles, contact)
        orientation = Rotation.from_quat(repaired[:, 3:7], scalar_first=True)
        omega = (orientation[:-1].inv() * orientation[1:]).as_rotvec() * CONTROL_HZ
        derivative = np.gradient(repaired[:, np.r_[:3, 7:26]], 1 / CONTROL_HZ, axis=0)
        vel = np.c_[derivative[:, :3], np.vstack([omega, omega[-1]]), derivative[:, 3:]]
        if not np.isfinite(repaired).all() or not np.isfinite(vel).all():
            raise ValueError(f"non-finite stance projection for {path.name}")
        temp = output.with_suffix(".tmp")
        with temp.open("wb") as file:
            np.savez(file, qpos=repaired.astype(np.float32), qvel=vel.astype(np.float32),
                     up=orientation.as_matrix()[:, 2, :].astype(np.float32),
                     soft_floor=np.zeros(len(poses), dtype=bool), stance=contact,
                     source_frames=source_frames, source_s=source_s)
    raw_pos, _, raw_z, raw_n = _kinematics(model, data, poses, sites, soles)
    fixed_pos, _, fixed_z, fixed_n = _kinematics(model, data, repaired, sites, soles)
    orientation = Rotation.from_quat(repaired[:, 3:7], scalar_first=True)
    body_yaw = _yaws(orientation.as_matrix())
    speed = np.linalg.norm(gaussian_filter1d(vel[:, :2], 10., axis=0), axis=1)
    yaw_rate = np.abs(gaussian_filter1d(np.gradient(body_yaw) * CONTROL_HZ, 8.))
    stopped = (speed < .045) & (yaw_rate < .25)
    turning = yaw_rate > .55
    report = dict(
        clip=path.stem, frames=len(poses), source_frames=source_frames, source_s=source_s,
        stop_windows=int(sum(stop - first >= 25 and first > 0 and np.max(speed[max(0, first - 75):first]) > .10
                             for first, stop in _spans(stopped))),
        turn_windows=int(sum(stop - first >= 15 for first, stop in _spans(turning))),
        raw=_foot_metrics(raw_pos, raw_z, raw_n, contact),
        repaired=_foot_metrics(fixed_pos, fixed_z, fixed_n, contact),
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bvh", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--report-only", action="store_true", help="measure existing corrected references without rewriting them")
    args = parser.parse_args()
    upstream = pinned("mozi_rl", args.upstream)
    sources = sorted(args.bvh.glob("walk*.bvh"))
    if len(sources) != 12:
        parser.error(f"expected 12 LAFAN1 walking sequences, got {len(sources)}")
    args.output.mkdir(parents=True, exist_ok=True)
    reports = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(repair_clip, upstream, src, args.original / f"{src.stem}.npz",
                            args.output / f"{src.stem}.npz", args.report_only) for src in sources]
        for job in as_completed(jobs):
            report = job.result()
            reports[report["clip"]] = report
            print(json.dumps(report, ensure_ascii=False), flush=True)
    (args.output / "stance-report.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
