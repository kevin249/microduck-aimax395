"""在连续动作上修正自碰撞，保留原始评分轨迹和地面支撑标注。"""
import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .mozi_clear_start import body_contacts
from .mozi_contact_reset import align_start, sole_jacobian
from .mozi_mocap_reference import CONTROL_HZ
from .mozi_sole_targets import _repair_rate_conflicts


def limit_speed(values, step):
    """从两侧计算每个关节满足速率限制的上下包络，取中点避免单向滞后。"""
    ramp = np.arange(len(values))[:, None] * step

    def upper(x):
        return np.maximum(np.maximum.accumulate(x + ramp, axis=0) - ramp,
                          np.maximum.accumulate((x - ramp)[::-1], axis=0)[::-1] + ramp)
    return (upper(values) - upper(-values)) * .5


def groups(scene):
    model = scene.model
    arm = ("shoulder_pitch", "shoulder_roll", "elbow")
    leg = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
    return [np.array([model.joint(side + "_" + j).id for j in joints])
            for joints in (arm, leg) for side in ("right", "left")]


def scan(scene, poses):
    model = scene.model
    data = mj.MjData(model)
    flags = np.zeros((len(poses), 5))
    names = [model.geom(i).name for i in range(model.ngeom)]
    for t, pose in enumerate(poses):
        data.qpos[:] = pose
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        mj.mj_collision(model, data)
        for i, j, dist in body_contacts(scene, data):
            pair = (names[i], names[j])
            limbs = [idx for idx, side in enumerate(("right", "left"))
                     if any(name.startswith(side) and ("elbow" in name or "shoulder" in name)
                            for name in pair)]
            if not limbs:
                sides = [idx for idx, side in enumerate(("right", "left"))
                         if any(name.startswith(side) for name in pair)]
                limbs = [2 + sides[0]] if len(sides) == 1 else [4]
            for k in limbs:
                flags[t, k] = max(flags[t, k], -dist)
    return flags


def spread(flags, previous):
    # 累加发生冲突处的修正量，在前后数帧平滑展开，避免瞬时跳变。
    scale = np.array([.10, .10, .10, .10, .23])
    push = np.where(flags > 0., np.clip(flags / scale + .028, .045, .27), 0.)
    requested = np.where(push > 0., previous + push, 0.)
    return np.maximum(previous, gaussian_filter1d(maximum_filter1d(requested, size=5, axis=0),
                                                  1.25, axis=0, mode="nearest"))


def adjust(scene, original, amounts, speed):
    model = scene.model
    q = original.copy()
    right, left, rleg, lleg = groups(scene)
    for i, (arm, leg, side) in enumerate(((right, rleg, -1.), (left, lleg, 1.))):
        ai, li = model.jnt_qposadr[arm], model.jnt_qposadr[leg]
        # 前臂贴到腰胯时先向外展肩，过度反折时才逐步恢复自然垂臂。
        widen = amounts[:, i]
        # 肩侧摆超过 90 度时，继续增加角度会使手肘反而靠近躯干。
        roll = q[:, ai[1]]
        roll += np.clip(side * (np.pi / 2.) - roll, -widen, widen)
        q[:, ai[2]] *= 1. - np.clip((widen - .18) * .90, 0., 1.)
        # 双脚交叉时髋外展，反向调踝避免脚底一起翻转。
        cross = amounts[:, 4]
        opening = np.minimum(cross, .38)
        q[:, li[1]] += side * opening
        q[:, li[5]] -= side * opening * .85
        fold = np.maximum(amounts[:, 2 + i], np.maximum(0., cross - .35))
        blend = np.minimum(1., fold * 1.20)[:, None]
        q[:, li] += blend * (np.array([-.24, side * .015, 0., .48, -.24, 0.]) - q[:, li])
    q[:, scene.qids] = limit_speed(np.clip(q[:, scene.qids], scene.lower, scene.upper), speed / CONTROL_HZ)
    q[:, scene.qids] = np.clip(q[:, scene.qids], scene.lower, scene.upper)
    return q


def ground(scene, poses, stance, speed):
    data = mj.MjData(scene.model)
    heights = np.empty((len(poses), 2))
    for t, pose in enumerate(poses):
        data.qpos[:] = pose
        align_start(scene, data, stance[t], velocity=False,
                    previous=poses[t - 1] if t else None, max_step=speed / CONTROL_HZ)
        pose[:] = data.qpos
        heights[t] = sole_jacobian(scene, data)[0] * 1000
    for radius in (2, 4):
        _repair_rate_conflicts(scene, data, poses, stance, heights, speed / CONTROL_HZ, radius)
    return heights


def prepare_crouch(scene, poses, stance):
    """深屈膝时分摊俯仰变化并重置支撑高度，输出仍须经 repair 和全段检查。"""
    model = scene.model
    q = np.array(poses, dtype=np.float64, copy=True)
    stance = np.asarray(stance, dtype=bool)
    if (q.ndim != 2 or q.shape[1] != model.nq or len(q) < 2 or stance.shape != (len(q), 2)
            or not stance.any(axis=1).all() or not np.isfinite(q).all()):
        raise ValueError("深屈膝预处理需要逐帧支撑脚及有效姿态")
    for joints in groups(scene)[2:]:
        hip, roll, yaw, knee, ankle, ankle_roll = model.jnt_qposadr[joints]
        weight = gaussian_filter1d(np.clip((q[:, knee] - 1.42) / .62, 0., 1.), 2.)
        diff = gaussian_filter1d(np.maximum(q[:, knee] - 1.90, 0.), 1.5)
        q[:, knee] -= diff
        q[:, hip] += .5 * diff
        q[:, ankle] += .5 * diff
        pitch = np.clip(-q[:, hip] - q[:, knee], -.82, .82)
        q[:, ankle] += weight * (pitch - q[:, ankle])
        q[:, roll] += weight * (np.clip(q[:, roll], -.13, .13) - q[:, roll])
        q[:, ankle_roll] += weight * (-q[:, roll] - q[:, ankle_roll])
        q[:, yaw] += weight * (np.clip(q[:, yaw], -.42, .42) - q[:, yaw])
    data = mj.MjData(model)
    for pose, support in zip(q, stance, strict=True):
        data.qpos[:] = pose
        pose[2] -= np.mean(sole_jacobian(scene, data)[0][support]) + .0003
    return q


def repair(scene, poses, stance, speed=9., passes=12):
    if not np.isfinite(speed) or speed <= 0 or passes < 1:
        raise ValueError("关节速度和修复轮数需要为正")
    raw = np.asarray(poses, dtype=np.float64)
    stance = np.asarray(stance, dtype=bool)
    if (raw.shape != (len(stance), scene.model.nq) or stance.shape != (len(raw), 2)
            or len(raw) < 2 or not stance.any(axis=1).all() or not np.isfinite(raw).all()):
        raise ValueError("需要连续的平地动作和支撑脚标注")
    flags = scan(scene, raw)
    amounts = np.zeros_like(flags)
    legs = np.r_[2, scene.model.jnt_qposadr[np.concatenate(groups(scene)[2:])]]
    history = []
    for it in range(passes):
        amounts = spread(flags, amounts)
        q = adjust(scene, raw, amounts, speed)
        if it == 0 or not np.array_equal(q[:, legs], last_input):
            last_input = q[:, legs].copy()
            heights = ground(scene, q, stance, speed)
            last_output = q[:, legs].copy()
        else:
            q[:, legs] = last_output
        flags = scan(scene, q)
        bad = (flags > 0.).any(axis=1)
        history.append([int(bad.sum()), round(float(flags.max() * 1000), 4)])
        if not bad.any():
            break
    data = mj.MjData(scene.model)
    for t in np.flatnonzero(bad):
        refine_frame(scene, data, q, stance, t, speed / CONTROL_HZ)
        data.qpos[:] = q[t]
        heights[t] = sole_jacobian(scene, data)[0] * 1000
    if bad.any():
        flags[bad] = scan(scene, q[bad])
        history.append([int(np.sum(flags.any(axis=1))), round(float(flags.max() * 1000), 4)])
    diff = q[:, scene.qids] - raw[:, scene.qids]
    stats = dict(frames=len(q), history=history, stance=int(np.sum((heights[stance] < -1.) | (heights[stance] > 0.))),
                 swing=int(np.sum(heights[~stance] < 0.)), joint_rms=float(np.sqrt(np.mean(diff**2))),
                 max_speed=float(np.max(np.abs(np.diff(q[:, scene.qids], axis=0))) * CONTROL_HZ))
    if (flags.any() or stats["stance"] or stats["swing"] or stats["max_speed"] > speed + 1e-8
            or not np.isfinite(q).all() or np.any(q[:, scene.qids] < scene.lower - 1e-8)
            or np.any(q[:, scene.qids] > scene.upper + 1e-8)):
        raise ValueError(f"未通过自碰撞、支撑或关节可行性检查 {stats}")
    return q, stats


def refine_frame(scene, data, poses, stance, t, max_step):
    """把接触法向距离和脚底高度线性化，保持前后两帧的转速约束。"""
    from scipy.optimize import Bounds, LinearConstraint, minimize

    model = scene.model
    qi, vi = np.r_[2, scene.qids], np.r_[2, scene.dids]
    scale = np.r_[.055, np.ones(model.nu)]
    origin = poses[t, qi].copy()
    lo = np.r_[origin[0] - .015, scene.lower]
    hi = np.r_[origin[0] + .015, scene.upper]
    for near in (t - 1, t + 1):
        if 0 <= near < len(poses):
            lo[1:] = np.maximum(lo[1:], poses[near, scene.qids] - max_step)
            hi[1:] = np.minimum(hi[1:], poses[near, scene.qids] + max_step)
    if np.any(lo > hi + 1e-8):
        return False
    bounds = Bounds((lo - origin) / scale, (np.maximum(lo, hi) - origin) / scale)
    data.qpos[:] = poses[t]
    change = np.zeros(len(qi))
    jac1 = np.empty((3, model.nv))
    jac2 = np.empty_like(jac1)
    for _ in range(14):
        height, gradient = sole_jacobian(scene, data)
        mj.mj_collision(model, data)
        support = stance[t]
        rows, distances = [], []
        for con in data.contact:
            g1, g2 = con.geom
            if scene.floor in (g1, g2) or con.dist >= 0.:
                continue
            mj.mj_jac(model, data, jac1, None, con.pos, model.geom_bodyid[g1])
            mj.mj_jac(model, data, jac2, None, con.pos, model.geom_bodyid[g2])
            rows.append((con.frame[:3] @ (jac2 - jac1))[vi] * scale)
            distances.append(con.dist)
        if (not rows and np.all(height[~support] >= 0.) and np.all(height[support] >= -.001)
                and np.all(height[support] < 0.)):
            poses[t] = data.qpos
            return True
        matrix = gradient[:, vi] * scale
        offset = matrix @ change - height
        constraints = [LinearConstraint(matrix, np.where(support, -.00055, .0004) + offset,
                                        np.where(support, -.00012, np.inf) + offset)]
        if rows:
            matrix = np.stack(rows)
            constraints.append(LinearConstraint(matrix, matrix @ change - distances + .00025, np.inf))
        result = minimize(lambda x: .5 * ((x - change) @ (x - change)), change, jac=lambda x: x - change,
                          method="SLSQP", constraints=constraints, bounds=bounds, options={"ftol": 1e-11})
        if not result.success:
            return False
        change = result.x
        data.qpos[qi] = origin + scale * change
    return False
