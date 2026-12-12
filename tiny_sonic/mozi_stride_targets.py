"""为平地移重参考恢复双腿前后摆幅，在后脚离地前加入踝跖屈。"""
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.spatial.transform import Rotation

from .mozi_mocap_reference import CONTROL_HZ
from .mozi_stance_heading import leg_axes, still_frames


def stride_changes(source, current, stance, gate, restore, push):
    """只补偿缩短的双腿差动摆幅，保留两腿共同的俯仰调整。"""
    if not 0. <= restore <= 1. or not 0. <= push <= .20:
        raise ValueError("摆幅恢复比例须在 0 到 1，跖屈幅度须在 0 到 0.20 弧度")
    def difference(q):
        angle = q[:, :, 0] + .5 * q[:, :, 3]
        return .5 * (angle[:, 0] - angle[:, 1])

    original = difference(source)
    moved = difference(current)
    loss = np.sign(original) * np.clip(abs(original) - np.sign(original) * moved, 0., .18)
    change = restore * gaussian_filter1d(loss, 1.6, mode="nearest") * gate
    hip = np.column_stack((change, -change))
    toe = np.zeros_like(hip)
    # 对准支撑结束前的后脚，脚仍在前方时不推蹬。
    for side in (0, 1):
        behind = np.clip(moved * (1 - 2 * side) / .20, 0., 1.)
        for end in np.flatnonzero(stance[:-1, side] & ~stance[1:, side]) + 1:
            lo = max(0, end - round(.16 * CONTROL_HZ))
            hi = min(len(stance), end + round(.06 * CONTROL_HZ))
            u = (np.arange(lo, hi) - end + 2.) / (.10 * CONTROL_HZ)
            pulse = .5 + .5 * np.cos(np.pi * np.clip(u, -1., 1.))
            toe[lo:hi, side] = np.maximum(toe[lo:hi, side], pulse * behind[lo:hi])
    return hip, push * toe * gate[:, None]


def stride_targets(model, original, current, velocity, stance, *, restore, push):
    """original 为移重前参考，current 为移重后参考，均不改写。"""
    q = np.array(current, dtype=float, copy=True)
    source = np.asarray(original, dtype=float)
    st = np.asarray(stance, dtype=bool)
    if (len(q) < 2 or q.shape != (len(st), model.nq) or q.shape != source.shape
            or st.shape != (len(q), 2) or not st.any(axis=1).all()
            or not np.isfinite(q).all() or not np.isfinite(source).all()
            or not np.array_equal(source[:, [0, 1, 3, 4, 5, 6]], q[:, [0, 1, 3, 4, 5, 6]])):
        raise ValueError("两套参考需要逐帧对齐路线、躯干姿态与支撑标注")
    quiet = still_frames(velocity, st)
    heading = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_euler("ZYX")[:, 0]
    forward = np.sum(velocity[:, :2] * np.c_[np.cos(heading), np.sin(heading)], axis=1)
    speed = gaussian_filter1d(forward, 5., mode="nearest")
    turn = gaussian_filter1d(velocity[:, 5], 5., mode="nearest")
    gate = np.clip((speed - .05) / .10, 0., 1.) * np.clip((1.2 - abs(turn)) / .7, 0., 1.)
    if quiet.any():
        u = np.minimum(distance_transform_edt(~quiet) / 10., 1.)
        gate *= u * u * (3. - 2. * u)
    ids = leg_axes(model)
    hip, toe = stride_changes(source[:, ids], q[:, ids], st, gate, restore, push)
    q[:, ids[:, 0]] += hip
    q[:, ids[:, 4]] += toe - hip
    return q


def project_stride(scene, original, current, velocity, stance, *, restore, push):
    """经落地、自碰撞、限位与限速检查后才可作为控制轨迹。"""
    from .mozi_self_collision import repair
    q = stride_targets(scene.model, original, current, velocity, stance, restore=restore, push=push)
    result, stats = repair(scene, q, stance, speed=9., passes=12)
    fixed = [0, 1, 3, 4, 5, 6]
    if not np.array_equal(result[:, fixed], q[:, fixed]):
        raise ValueError("步幅修正改变了原始路线或朝向")
    return result, stats


def main():
    """从同一条原始录制和两份已校验的控制参考生成新轨迹。"""
    import argparse
    import json
    from pathlib import Path
    from .mozi_mocap_train import Scene
    from .mozi_sole_targets import digest
    from .upstream import pinned

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="原始参考文件")
    parser.add_argument("original", type=Path, help="移重前的控制参考")
    parser.add_argument("current", type=Path, help="移重后的贴地参考")
    parser.add_argument("output", type=Path, help="新轨迹文件")
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--restore", type=float, required=True)
    parser.add_argument("--push", type=float, default=0.)
    args = parser.parse_args()
    key = digest(args.reference)

    def read(path):
        with np.load(path, allow_pickle=False) as f:
            if f["source"].item() != key:
                raise ValueError(f"控制轨迹来源不匹配 {path}")
            return f["targets"]

    scene = Scene(pinned("mozi_rl", args.upstream), actuator="bam",
                  contact_reset=True, leg_command_speed=11.)
    with np.load(args.reference, allow_pickle=False) as f:
        ref, vel, stance = f["qpos"], f["qvel"], f["stance"].astype(bool)
    q, stats = project_stride(scene, read(args.original), read(args.current),
                              vel, stance, restore=args.restore, push=args.push)
    fixed = [0, 1, 3, 4, 5, 6]
    if q.shape != ref.shape or not np.array_equal(q[:, fixed], ref[:, fixed]):
        raise ValueError("原始路线和机身朝向必须保持不变")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as dest:
        np.savez_compressed(dest, targets=q, source=key)
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
