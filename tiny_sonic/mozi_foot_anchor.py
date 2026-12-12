"""平地支撑期限制脚底水平滑动和偏航，保留原始评分路线与静站姿态。"""
import mujoco as mj
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d

from .mozi_mocap_reference import CONTROL_HZ
from .mozi_stance_heading import leg_axes, still_frames


def _contact_offsets(xy, yaw, heading, support, gains):
    """以每次连续接触的平均脚位为锚点，前后、横向和偏航可独立控制。"""
    delta = np.zeros((len(xy), 3))
    for start, end in np.flatnonzero(np.diff(np.r_[False, support, False])).reshape(-1, 2):
        if end - start < 2:
            continue
        where = slice(start, end)
        theta = heading[(start + end - 1) // 2]
        c, s = np.cos(theta), np.sin(theta)
        basis = np.array([[c, -s], [s, c]])
        p = xy[where]
        change = (p.mean(axis=0) - p) @ basis
        delta[where, :2] = (np.clip(change, -.046, .046) * gains[:2]) @ basis.T
        angle = np.unwrap(yaw[where])
        delta[where, 2] = np.clip(angle.mean() - angle, -.38, .38) * gains[2]
    return delta


def anchor_targets(scene, poses, velocity, stance, *, forward, lateral, yaw):
    """给定移重后的整段轨迹，用支撑脚雅可比解髋踝增量，不改变膝关节抬脚曲线。"""
    gains = np.array([forward, lateral, yaw], dtype=float)
    if gains.shape != (3,) or not np.isfinite(gains).all() or np.any((gains < 0) | (gains > 1)):
        raise ValueError("各方向修正系数须在 0 到 1 之间")
    model = scene.model
    q = np.array(poses, dtype=float, copy=True)
    stance = np.asarray(stance, dtype=bool)
    if (q.ndim != 2 or len(q) < 2 or q.shape[1] != model.nq or not np.isfinite(q).all()
            or stance.shape != (len(q), 2) or not stance.any(axis=1).all()):
        raise ValueError("平地轨迹每帧至少需要一只支撑脚")
    quiet = still_frames(velocity, stance)
    if quiet.all() or not gains.any():
        return q
    legs = leg_axes(model)
    ids = legs[:, [0, 1, 2, 4, 5]]
    dofs = model.jnt_dofadr[np.searchsorted(model.jnt_qposadr, ids)]
    data = mj.MjData(model)
    jac = np.empty((len(q), 2, 5, 5))
    xy = np.empty((len(q), 2, 2))
    angles = np.empty((len(q), 2))
    heading = np.empty(len(q))
    jp, jr = np.empty((2, 3, model.nv))
    for t, pose in enumerate(q):
        data.qpos[:] = pose
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        trunk = data.xmat[scene.trunk]
        heading[t] = np.arctan2(trunk[3], trunk[0])
        for side, site in enumerate(scene.sites):
            xy[t, side] = data.site_xpos[site, :2]
            mat = data.site_xmat[site]
            angles[t, side] = np.arctan2(mat[3], mat[0])
            mj.mj_jacSite(model, data, jp, jr, site)
            jac[t, side, :2] = jp[:2, dofs[side]]
            jac[t, side, 2:] = .09 * jr[:, dofs[side]]
    # 静站与深屈膝沿用原有参考，边界在约 0.2 秒内平滑接入。
    gate = np.clip((1.45 - q[:, legs[:, 3]].min(axis=1)) / .50, 0., 1.)
    if quiet.any():
        x = np.minimum(distance_transform_edt(~quiet) / (.2 * CONTROL_HZ), 1.)
        gate *= x * x * (3. - 2. * x)
    for side in range(2):
        times = np.flatnonzero(stance[:, side])
        if not len(times):
            continue
        delta = _contact_offsets(xy[:, side], angles[:, side], heading, stance[:, side], gains)
        rhs = np.zeros((len(times), 5, 1))
        rhs[:, :2, 0] = delta[times, :2]
        rhs[:, 4, 0] = .09 * delta[times, 2]
        # 旋转与位移用约一段小腿的尺度换算，阻尼避免腿接近奇异位姿时放大。
        j = jac[times, side]
        jt = j.transpose(0, 2, 1)
        dq = np.linalg.solve(jt @ j + .012**2 * np.eye(5), jt @ rhs)[:, :, 0]
        dq = np.clip(dq, -.38, .38)
        # 摆动中衔接上次离地与下次落脚，首尾未接触的区间向零过渡。
        tick = np.arange(len(q))
        interp = np.column_stack([np.interp(tick, times, col, left=0., right=0.) for col in dq.T])
        q[:, ids[side]] += gate[:, None] * gaussian_filter1d(interp, 1.15, axis=0, mode="nearest")
    return q


def project_anchored(scene, poses, velocity, stance, *, forward, lateral, yaw):
    """重新检查关节速度、碰撞和足底接触。参数只作用于控制参考。"""
    from .mozi_self_collision import repair

    candidate = anchor_targets(scene, poses, velocity, stance, forward=forward, lateral=lateral, yaw=yaw)
    result, stats = repair(scene, candidate, stance, passes=12)
    fixed = [0, 1, 3, 4, 5, 6]
    if not np.array_equal(result[:, fixed], np.asarray(poses)[:, fixed]):
        raise ValueError("不可修改原始评分路线或躯干方向")
    stats.update(forward=forward, lateral=lateral, yaw=yaw)
    return result, stats
