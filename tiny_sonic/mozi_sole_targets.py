"""生成独立的平地足底控制参考，原始动捕轨迹继续用于计分。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest, sha256
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .mozi_contact_reset import align_start, sole_jacobian
from .mozi_flex import LEG_JOINTS
from .mozi_mocap_reference import CONTROL_HZ
from .upstream import pinned


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def _repair_rate_conflicts(scene, data, targets, stance, heights, max_step, radius=2):
    """仅在逐帧限速与接触冲突的短区间内，同时优化前后帧。"""
    from scipy.optimize import Bounds, LinearConstraint, minimize

    model = scene.model
    legs = [model.joint(f"{side}_{name}").id for side in ("right", "left") for name in LEG_JOINTS]
    qi = np.r_[2, model.jnt_qposadr[legs]]
    vi = np.r_[2, model.jnt_dofadr[legs]]
    scale = np.r_[.055, np.ones(len(legs))]

    def violations(h, support):
        return np.where(support, (h > 0.) | (h < -1.), h < 0.)

    bad = np.flatnonzero(violations(heights, stance).any(axis=1))
    for tick in bad:
        if not violations(heights[tick], stance[tick]).any():
            continue
        begin, end = max(0, tick - radius), min(len(targets), tick + radius + 1)
        n, width = end - begin, len(qi)
        poses = targets[begin:end].copy()
        base = poses[:, qi]
        lower = np.maximum(base - .25 * scale, np.r_[-np.inf, model.jnt_range[legs, 0]])
        upper = np.minimum(base + .25 * scale, np.r_[np.inf, model.jnt_range[legs, 1]])
        if begin:
            prev = targets[begin - 1, qi[1:]]
            lower[0, 1:] = np.maximum(lower[0, 1:], prev - max_step)
            upper[0, 1:] = np.minimum(upper[0, 1:], prev + max_step)
        if end < len(targets):
            nxt = targets[end, qi[1:]]
            lower[-1, 1:] = np.maximum(lower[-1, 1:], nxt - max_step)
            upper[-1, 1:] = np.minimum(upper[-1, 1:], nxt + max_step)
        delta = np.diff(base[:, 1:], axis=0).ravel()
        difference = np.kron(np.diff(np.eye(n), axis=0), np.eye(width)[1:])
        rate = LinearConstraint(difference, -max_step - delta, max_step - delta)
        bounds = Bounds(((lower - base) / scale).ravel(), ((upper - base) / scale).ravel())
        support = stance[begin:end]
        candidate = heights[begin:end].copy()
        update = np.zeros(n * width)
        for _ in range(10):
            jac = np.zeros((n * 2, n * width))
            for k, pose in enumerate(poses):
                data.qpos[:] = pose
                height, gradient = sole_jacobian(scene, data)
                candidate[k] = height * 1000
                jac[k*2:k*2+2, k*width:(k+1)*width] = gradient[:, vi] * scale
            if not violations(candidate, support).any():
                changes = np.diff(poses[:, qi[1:]], axis=0)
                if np.max(np.abs(changes), initial=0.) <= max_step + 1e-9:
                    targets[begin:end] = poses
                    heights[begin:end] = candidate
                break
            offset = jac @ update - candidate.ravel() / 1000
            floor = LinearConstraint(jac, np.where(support, -.00055, .001).ravel() + offset,
                                     np.where(support, -.00015, np.inf).ravel() + offset)
            # 鞋底最低点会随脚踝转动切换，逐次求最小增量，避免在两个顶点间反复跳动。
            result = minimize(lambda x: .5 * ((x - update) @ (x - update)), update,
                              method="SLSQP", jac=lambda x: x - update,
                              bounds=bounds, constraints=(rate, floor),
                              options={"maxiter": 30, "ftol": 1e-10})
            if not result.success:
                break
            update = result.x
            poses[:, qi] = base + scale * update.reshape(n, width)


def project(scene, poses, stance, *, leg_speed=None):
    if leg_speed is not None and (not np.isfinite(leg_speed) or leg_speed <= 0):
        raise ValueError("腿关节转速上限须为有限正数")
    data = mj.MjData(scene.model)
    targets = np.empty_like(poses, dtype=np.float64)
    before, after = (np.empty((len(poses), 2)) for _ in range(2))
    for t, pose in enumerate(poses):
        data.qpos[:] = pose
        info = align_start(scene, data, stance[t], velocity=False)
        targets[t] = data.qpos
        before[t] = info["before_mm"]
    # 对修正量而非原动作做时间平滑。二次投影恢复接触边界。
    targets = poses + gaussian_filter1d(targets - poses, 1.5, axis=0, mode="nearest")
    for t, target in enumerate(targets):
        data.qpos[:] = target
        if leg_speed is None or t == 0:
            align_start(scene, data, stance[t], velocity=False)
        else:
            align_start(scene, data, stance[t], velocity=False,
                        previous=targets[t - 1], max_step=leg_speed / CONTROL_HZ)
        target[:] = data.qpos
        after[t] = sole_jacobian(scene, data)[0] * 1000
    if leg_speed is not None:
        for radius in (2, 4):
            _repair_rate_conflicts(scene, data, targets, stance, after, leg_speed / CONTROL_HZ, radius)
    if not np.isfinite(targets).all() or not np.array_equal(poses[:, [0, 1, 3, 4, 5, 6]],
                                                            targets[:, [0, 1, 3, 4, 5, 6]]):
        raise ValueError("无效的足底投影")
    def counts(h):
        return dict(swing_below_1mm=int(np.count_nonzero(h[~stance] < -1.)),
                    swing_below_floor=int(np.count_nonzero(h[~stance] < 0.)),
                    stance_over_1mm=int(np.count_nonzero(np.abs(h[stance]) > 1.)),
                    min_mm=float(h.min()))
    stats = dict(frames=len(poses), swing=int((~stance).sum()), stance=int(stance.sum()),
                 before=counts(before), after=counts(after),
                 max_delta_rad=float(np.max(np.abs(targets[:, 7:] - poses[:, 7:]))))
    if leg_speed is not None:
        joints = [scene.model.joint(f"{side}_{name}").id
                  for side in ("right", "left") for name in LEG_JOINTS]
        qids = scene.model.jnt_qposadr[joints]
        def max_speed(q):
            return float(np.max(np.abs(np.diff(q[:, qids], axis=0))) * CONTROL_HZ)
        stats.update(leg_speed_limit_rad_s=leg_speed,
                     input_leg_speed_max_rad_s=max_speed(poses),
                     output_leg_speed_max_rad_s=max_speed(targets))
        if stats["output_leg_speed_max_rad_s"] > leg_speed + 1e-8:
            raise RuntimeError("足底投影超出转速上限")
    return targets, stats


def _init(upstream):
    from .mozi_mocap_train import Scene
    global _scene
    _scene = Scene(upstream)


def _one(item):
    src, out, leg_speed = item
    with np.load(src, allow_pickle=False) as f:
        targets, stats = project(_scene, f["qpos"], f["stance"].astype(bool), leg_speed=leg_speed)
    with (out / src.name).open("xb") as f:
        np.savez_compressed(f, targets=targets, source=digest(src))
    return src.stem, stats


def attach(folder, refs, clips, scene, *, reset_from_targets=False):
    from dataclasses import replace
    from .mozi_mocap_train import build_local_commands
    checksum = sha256()
    for clip in clips:
        path = folder / (clip.name + ".npz")
        with np.load(path, allow_pickle=False) as f:
            if f["source"].item() != digest(refs / path.name):
                raise ValueError(f"控制参考来源不匹配 {path}")
            targets = f["targets"]
            preview = f["preview_xy"] if "preview_xy" in f else None
        if targets.shape != clip.qpos.shape or not np.isfinite(targets).all():
            raise ValueError(f"无效的控制参考 {path}")
        if reset_from_targets and not np.array_equal(targets[:, [0, 1, 3, 4, 5, 6]],
                                                     clip.qpos[:, [0, 1, 3, 4, 5, 6]]):
            raise ValueError("起步目标不能改写原始路线和机身朝向")
        velocity = clip.qvel
        if preview is not None:
            from .mozi_continuous_ik import preview_velocity
            if (preview.shape != (len(targets), 2) or len(preview) < 3
                    or not np.array_equal(preview[[0, -1]], targets[[0, -1], :2])):
                raise ValueError(f"预览路径长度或端点与原路线不符 {path}")
            velocity = clip.qvel.copy()
            velocity[:, :2] = preview_velocity(preview)
        clip.reset_from_targets = reset_from_targets
        clip.control_pose = targets
        clip.control_command = build_local_commands(scene, replace(clip, qpos=targets, qvel=velocity))
        checksum.update(path.name.encode("utf-8"))
        checksum.update(targets.tobytes())
        if preview is not None:
            checksum.update(preview.tobytes())
    return checksum.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("refs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--upstream", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--leg-speed", type=float, help="腿关节控制目标的最大转速，单位 rad/s")
    args = p.parse_args()
    up = pinned("mozi_rl", args.upstream)
    files = sorted(args.refs.glob("*.npz"))
    if not files or args.workers < 1:
        p.error("请检查参考目录和进程数")
    if args.leg_speed is not None and (not np.isfinite(args.leg_speed) or args.leg_speed <= 0):
        p.error("--leg-speed 须为有限正数")
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(up,)) as pool:
        rows = dict(pool.map(_one, [(f, args.output, args.leg_speed) for f in files]))
    (args.output / "projection.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("frames", sum(r["frames"] for r in rows.values()), flush=True)


if __name__ == "__main__":
    main()
