"""平地转身的可选脚向修正。只改腿部参考，不改变原始评分姿态和时钟。"""
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .mozi_contact_reset import sole_jacobian
from .mozi_flex import LEG_JOINTS
from .mozi_mocap_reference import CONTROL_HZ


def _smooth(u):
    t = np.clip(u, 0., 1.)
    return t*t*(3.-2.*t)


def stance_headings(yaw, stance):
    """传入连续展开的世界脚向。保留切入脚向，在后续摆动期转向下一个落脚角。"""
    yaw = np.asarray(yaw, dtype=float)
    stance = np.asarray(stance)
    if (yaw.ndim != 2 or yaw.shape[1] != 2 or not len(yaw) or stance.shape != yaw.shape
            or not np.isfinite(yaw).all() or not np.isin(stance, [0, 1]).all()):
        raise ValueError("需要两脚逐帧朝向和对应支撑标记")
    plan = yaw.copy()
    stance = stance.astype(bool, copy=False)
    for j in range(2):
        edges = np.flatnonzero(np.diff(np.r_[False, stance[:, j], False])).reshape(-1, 2)
        end, angle = 0, yaw[0, j]
        for lo, hi in edges:
            new = np.median(yaw[lo:hi, j]) if lo else angle
            u = np.arange(1, lo-end+1)/(lo-end+1)
            plan[end:lo, j] = angle + (new-angle)*_smooth(u)
            plan[lo:hi, j] = new
            end, angle = hi, new
    return plan


def turn_targets(scene, poses, stance, speed=11.):
    """只传入需要修正的连续窗口。用阻尼逆运动学保留足端位置和倾角，返回新数组及诊断。"""
    m = scene.model
    d = mj.MjData(m)
    poses = np.asarray(poses)
    stance = np.asarray(stance)
    n = poses.shape[0] if poses.ndim else 0
    if (n < 3 or poses.shape != (n, m.nq) or stance.shape != (n, 2)
            or not np.issubdtype(poses.dtype, np.floating) or not np.isin(stance, [0, 1]).all()
            or not np.all(np.isfinite(poses)) or not np.all(stance.any(axis=1))
            or not np.isfinite(speed) or speed <= 0):
        raise ValueError("无效的平地转身轨迹、支撑标记或限速")
    stance = stance.astype(bool, copy=False)
    ids = np.array([[m.joint(f"{side}_{joint}").id for joint in LEG_JOINTS]
                    for side in ("right", "left")])
    qi, vi = m.jnt_qposadr[ids], m.jnt_dofadr[ids]
    step = speed/CONTROL_HZ
    if np.max(abs(np.diff(poses[:, qi], axis=0))) > step+1.e-6:
        raise ValueError("需先完成原腿部轨迹限速")
    pos, rot, height = [], [], []
    for pose in poses:
        d.qpos[:] = pose
        height.append(sole_jacobian(scene, d)[0])
        pos.append(d.site_xpos[scene.sites].copy())
        rot.append(d.site_xmat[scene.sites].reshape(2, 3, 3).copy())
    pos, rot, height = map(np.array, (pos, rot, height))
    angles = np.unwrap(np.arctan2(rot[:, :, 1, 0], rot[:, :, 0, 0]), axis=0)
    plan = stance_headings(angles, stance)
    frame = np.arange(n)
    blend = _smooth(frame/12.)*_smooth((n-1-frame)/30.)
    delta = blend[:, None]*np.clip(plan-angles, -.60, .60)
    rotation = Rotation.from_rotvec(np.column_stack((np.zeros((n*2, 2)), delta.ravel())))
    desired = rotation.as_matrix().reshape(n, 2, 3, 3) @ rot
    path = poses.copy()
    linear, angular = np.empty((3, m.nv)), np.empty((3, m.nv))
    scale = np.array([1., 1., 4., .14, .14, .07])
    for i in range(1, n-1):
        for j, site in enumerate(scene.sites):
            if abs(delta[i, j]) < 1.e-6:
                continue
            for _ in range(7):
                d.qpos[:] = path[i]
                mj.mj_kinematics(m, d)
                mj.mj_comPos(m, d)
                mj.mj_jacSite(m, d, linear, angular, site)
                mat = d.site_xmat[site].reshape(3, 3)
                dr = Rotation.from_matrix(desired[i, j] @ mat.T).as_rotvec()
                dp = pos[i, j]-d.site_xpos[site]
                jac = np.vstack((linear, angular))[:, vi[j]]*scale[:, None]
                rhs = scale*np.r_[dp, dr]
                prior = poses[i, qi[j]]-path[i, qi[j]]
                shift = np.linalg.solve(jac.T@jac+.00005*np.eye(6), jac.T@rhs+.00005*prior)
                path[i, qi[j]] = np.clip(path[i, qi[j]]+np.clip(shift, -.18, .18),
                                         *m.jnt_range[ids[j]].T)
                if np.max(abs(shift)) < 1.e-5:
                    break
    # 先约束从两端出发的可达范围，再逐帧限速。保留首尾以便与窗口外拼接。
    for i in range(1, n-1):
        first, last = poses[0, qi], poses[-1, qi]
        lo = np.maximum(first-i*step, last-(n-1-i)*step)
        hi = np.minimum(first+i*step, last+(n-1-i)*step)
        path[i, qi] = np.clip(path[i, qi], lo, hi)
    for i in range(1, n-1):
        prev = path[i-1, qi]
        path[i, qi] = np.clip(path[i, qi], prev-step, prev+step)

    def collision():
        mj.mj_collision(m, d)
        return min([c.dist for c in d.contact if scene.floor not in c.geom]+[0.])

    def stance_change(yaw):
        held = stance[1:] & stance[:-1]
        return float(np.degrees((np.abs(np.diff(yaw, axis=0))*held).sum()))

    after, dz, offsets, collisions = [], [], [], []
    for i, pose in enumerate(path):
        d.qpos[:] = poses[i]
        sole_jacobian(scene, d)
        old = collision()
        d.qpos[:] = pose
        actual, _ = sole_jacobian(scene, d)
        collisions.append(max(0., old-collision()))
        dz.append(actual-height[i])
        offsets.append(np.linalg.norm(d.site_xpos[scene.sites]-pos[i], axis=1))
        mat = d.site_xmat[scene.sites].reshape(2, 3, 3)
        after.append(np.arctan2(mat[:, 1, 0], mat[:, 0, 0]))
    report = dict(before_deg=stance_change(angles), after_deg=stance_change(np.unwrap(after, axis=0)),
                  max_xyz_mm=float(np.max(offsets)*1000), max_sole_delta_mm=float(np.max(np.abs(dz))*1000),
                  extra_collision_mm=float(max(collisions)*1000),
                  peak_rad_s=float(np.max(abs(np.diff(path[:, qi], axis=0)))*CONTROL_HZ))
    # 无法同时保留脚位、间隙、限速和原有自碰撞余量时拒绝整窗改写。
    report["applied"] = bool(report["extra_collision_mm"] < .001 and report["max_xyz_mm"] <= 1.
                             and report["max_sole_delta_mm"] <= .15 and report["peak_rad_s"] <= speed+1.e-5
                             and report["after_deg"] < report["before_deg"])
    return (path if report["applied"] else poses.copy()), report
