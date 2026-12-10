"""Build 50 Hz simulation references from the local LAFAN1 BVH library."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .mozi_mocap import _prepare, _sole_height
from .upstream import pinned


CONTROL_HZ = 50


def prepare_clip(upstream, source, output):
    reference, end = _prepare(upstream, source, 0., None)
    model = reference.model
    root = reference.root_qpos
    if root != 0 or model.nq != 26 or model.nv != 25:
        raise ValueError("unexpected MOZI qpos layout")
    times = np.arange(int(end * CONTROL_HZ) + 1) / CONTROL_HZ
    poses = np.stack([np.interp(times, reference.times, track) for track in reference.poses.T], axis=1)
    orientation = Slerp(reference.times, Rotation.from_quat(reference.poses[:, 3:7], scalar_first=True))(times)
    poses[:, 3:7] = orientation.as_quat(scalar_first=True)
    data = mj.MjData(model)
    # Keep the target soles clear of the floor. The policy cannot overwrite the simulated root.
    for pose in poses:
        data.qpos[:] = pose
        mj.mj_kinematics(model, data)
        pose[2] += max(0., .001 - _sole_height(data, reference.soles))
    rot = orientation.as_matrix()
    local_omega = (orientation[:-1].inv() * orientation[1:]).as_rotvec() * CONTROL_HZ
    linear_and_joints = np.gradient(poses[:, np.r_[:3, 7:26]], 1 / CONTROL_HZ, axis=0)
    velocity = np.c_[linear_and_joints[:, :3], np.vstack([local_omega, local_omega[-1]]),
                     linear_and_joints[:, 3:]]
    # Floor transitions are allowed only in low or tilted reference frames.
    support = (poses[:, 2] < .135) | ((poses[:, 2] < .19) & (rot[:, 2, 2] < .62))
    temp = output.with_suffix(".tmp")
    with temp.open("wb") as file:
        np.savez(file, qpos=poses.astype(np.float32), qvel=velocity.astype(np.float32),
                 up=rot[:, 2, :].astype(np.float32), soft_floor=support,
                 source_frames=reference.frames, source_s=end)
    temp.replace(output)
    return source.name, len(times)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--upstream", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=12)
    cli.add_argument("--expected", type=int, default=77)
    args = cli.parse_args()
    upstream = pinned("mozi_rl", args.upstream)
    sources = sorted(args.inputs.glob("*.bvh"), key=lambda p: p.stat().st_size, reverse=True)
    if len(sources) != args.expected:
        cli.error(f"expected {args.expected} BVH clips, got {len(sources)}")
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(prepare_clip, upstream, source, args.output / f"{source.stem}.npz")
                for source in sources]
        for count, job in enumerate(as_completed(jobs), 1):
            name, frames = job.result()
            print(f"{count}/{len(sources)} {name} {frames} reference frames", flush=True)


if __name__ == "__main__":
    main()
