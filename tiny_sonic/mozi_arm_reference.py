"""MOZI 双臂的多初值方向拟合，仅生成独立的控制目标。"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .mozi_mocap import _read_motion, _segments
from .mozi_mocap_reference import CONTROL_HZ
from .mozi_self_collision import adjust, groups, limit_speed, scan, spread


def arm_directions(angles):
    """返回躯干系下的上臂、前臂单位向量，肩俯仰绕 Y，肩侧摆和肘绕 X。"""
    p, r, e = np.moveaxis(angles, -1, 0)
    roll = np.stack((r, r + e), axis=-1)
    return np.stack((-np.sin(p)[..., None] * np.cos(roll), np.sin(roll),
                     -np.cos(p)[..., None] * np.cos(roll)), axis=-1)


def arm_motion(model, upstream, path, count):
    loaders, motion = _read_motion(upstream, path)
    _, raw = _segments(model, motion, 0, motion.num_frames)
    raw = raw[:, [3, 4, 8, 9]]
    local = np.einsum("tji,tsj->tsi", loaders.compute_body_frames(motion), raw)
    times = np.arange(motion.num_frames) / motion.fps
    ticks = np.arange(count) / CONTROL_HZ
    if count < 2 or abs(times[-1] - ticks[-1]) > 1. / CONTROL_HZ:
        raise ValueError("动捕和控制轨迹时长不一致")
    return np.column_stack([np.interp(ticks, times, v)
                            for v in local.reshape(len(local), -1).T]).reshape(count, 2, 2, 3)


def fit_arms(original, directions, bounds, speed=9.):
    """每侧单独在原解和中立初值间择优，用整段的转动代价抑制解支跳变。"""
    old = np.asarray(original, dtype=float)
    v = np.asarray(directions, dtype=float)
    bounds = np.asarray(bounds, dtype=float)
    if (old.ndim != 3 or old.shape[1:] != (2, 3) or len(old) < 2
            or v.shape != (*old.shape[:2], 2, 3) or bounds.shape != (2, 3, 2)
            or not all(np.isfinite(a).all() for a in (old, v, bounds, speed))
            or speed <= 0 or np.any(bounds[..., 0] >= bounds[..., 1])):
        raise ValueError("双臂姿态、方向或关节限值无效")
    lengths = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(lengths < 1.e-7):
        raise ValueError("手臂方向长度为零")
    v = v / lengths
    lo, hi = bounds.transpose(2, 0, 1)
    # 俯仰与侧摆的方向导数正交。侧摆和肘先在两个骨段上求解，再转回关节角。
    q = np.zeros_like(old)
    x, y, z = np.moveaxis(v, -1, 0)
    for _ in range(14):
        p, r, e = np.moveaxis(q, -1, 0)
        c, s = np.cos(p)[..., None], np.sin(p)[..., None]
        roll = np.stack((r, r + e), axis=-1)
        cr, sr = np.cos(roll), np.sin(roll)
        dp = ((cr * (s * z - c * x)).sum(axis=-1) - .004 * p) / (
            (cr ** 2).sum(axis=-1) + .014)
        dr = cr * y + sr * (s * x + c * z)
        dr1 = np.clip(r + np.clip(dr[..., 0] - .004 * r, -.4, .4), lo[:, 1], hi[:, 1])
        de = dr[..., 1] - (dr1 - r) - .004 * e
        q = np.clip(q + np.clip(np.stack((dp, dr1 - r, de), axis=-1), -.4, .4), lo, hi)

    choices = np.stack((np.clip(old, lo, hi), q), axis=2)
    cost = ((arm_directions(choices) - v[:, :, None]) ** 2).sum(axis=(-1, -2))
    cost += .004 * (choices ** 2).sum(axis=-1)
    move = choices[:-1, :, :, None] - choices[1:, :, None, :]
    transition = .35 * (move ** 2).sum(axis=-1)
    parent = np.empty_like(cost, dtype=np.intp)
    for t in range(1, len(old)):
        step = cost[t - 1, :, :, None] + transition[t - 1]
        parent[t] = step.argmin(axis=1)
        cost[t] += step.min(axis=1)
    path = np.empty(old.shape[:2], dtype=np.intp)
    path[-1] = cost[-1].argmin(axis=1)
    for t in range(len(old) - 1, 0, -1):
        path[t - 1] = parent[t, [0, 1], path[t]]
    result = choices[np.arange(len(old))[:, None], [0, 1], path]
    smooth = gaussian_filter1d(result.reshape(len(old), 6), 1., axis=0, mode="nearest")
    return np.clip(limit_speed(smooth, speed / CONTROL_HZ).reshape(old.shape), lo, hi)


def arm_targets(scene, controls, directions, speed=9., passes=24):
    """只替换双臂六轴。若修复后仍穿模，拒绝导出该轨迹。"""
    model = scene.model
    joints = np.stack(groups(scene)[:2])
    ids = model.jnt_qposadr[joints]
    initial = np.array(controls, dtype=float, copy=True)
    initial[:, ids] = fit_arms(initial[:, ids], directions, model.jnt_range[joints], speed)
    result = initial.copy()
    amounts = np.zeros((len(initial), 5))
    for step in range(passes + 1):
        flags = scan(scene, result)
        if not flags[:, :2].any():
            return result
        if step == passes:
            break
        flags[:, 2:] = 0.
        amounts = spread(flags, amounts)
        result[:, ids] = adjust(scene, initial, amounts, speed)[:, ids]
    raise ValueError("手臂与机身仍有碰撞，请检查参考")
