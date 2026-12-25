"""平地分步转身。原片复位、路线和验收时钟保持不变，另存控制参考。"""
from dataclasses import dataclass

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .mozi_mocap_reference import CONTROL_HZ
from .mozi_stance_heading import leg_axes


@dataclass
class StepTurn:
    pose: np.ndarray
    command: np.ndarray
    stance: np.ndarray
    swing: np.ndarray
    active: np.ndarray


def smooth(u):
    u = np.clip(u, 0., 1.)
    return u*u*(3.-2.*u)


def windows(heading):
    """用一秒净转角识别急转。短暂减速仍属于同一次转身。"""
    n = len(heading)
    idx = np.arange(n)
    half = CONTROL_HZ//2
    delta = heading[np.minimum(idx+half, n-1)]-heading[np.maximum(idx-half, 0)]
    ids = np.flatnonzero(np.abs(delta) >= np.deg2rad(32.))
    if not len(ids):
        return
    for run in np.split(ids, np.flatnonzero(np.diff(ids) > 2*half+2)+1):
        a, b = max(0, run[0]-half), min(n, run[-1]+half+1)
        if b-a >= 48:
            yield int(a), int(b)


def footsteps(xy, heading):
    """分配交替落脚。支撑时锁定世界坐标，摆动前半程优先调整脚尖。"""
    n = len(xy)
    if (xy.shape != (n, 2) or heading.shape != (n,) or n < 48
            or not np.isfinite(xy).all() or not np.isfinite(heading).all()):
        raise ValueError("需要连续的平面路径和展开后的朝向")
    yaw = gaussian_filter1d(heading, 5, mode="nearest")
    center = gaussian_filter1d(xy, 4, axis=0, mode="nearest")
    # 按路程或转角先到的阈值分步，留出双支撑以及抬脚所需时间。
    edges = [0]
    while n-1-edges[-1] >= 26:
        a = edges[-1]
        b = a+13
        while (b < min(a+20, n-14) and abs(yaw[b]-yaw[a]) < np.deg2rad(17.)
               and np.linalg.norm(center[b]-center[a]) < .044):
            b += 1
        edges.append(b)
    edges.append(n-1)
    forward = np.stack([np.cos(yaw), np.sin(yaw)], axis=1)
    lateral = forward[:, ::-1]*[-1., 1.]
    width = .105 + .009*np.clip(np.abs(np.gradient(yaw))*CONTROL_HZ, 0., 1.5)
    anchors = center[:, None, :] + .028*forward[:, None, :] + (
        lateral[:, None, :]*width[:, None, None]*np.array([-.5, .5])[None, :, None])
    feet = np.tile(anchors[0], (n, 1, 1))
    angle = np.full((n, 2), yaw[0])
    swing = np.zeros((n, 2))
    first = int(yaw[edges[1]] > yaw[0])
    for k, (a, b) in enumerate(zip(edges, edges[1:])):
        j = (first+k) % 2
        lo, hi = a+2, b-2
        u = np.linspace(0., 1., hi-lo+1)
        # 落脚按下一次支撑中点定，避免机身在支撑过程中把脚拖走。
        mid = (b+edges[min(k+2, len(edges)-1)])//2
        feet[lo:hi+1, j] += smooth(u)[:, None]*(anchors[mid, j]-feet[lo, j])
        angle[lo:hi+1, j] += smooth(u*1.32)*(yaw[mid]-angle[lo, j])
        swing[lo:hi+1, j] = np.sin(np.pi*u)**2
        feet[hi:, j] = anchors[mid, j]
        angle[hi:, j] = yaw[mid]
    swing[swing < 1.e-8] = 0.
    # 在脚离地前先向支撑侧移重心，目标位置用机身相对坐标表达。
    shift = gaussian_filter1d(swing[:, 0]-swing[:, 1], 3)
    shift = np.interp(np.arange(n)+2, np.arange(n), shift)
    feet -= (.016*shift)[:, None, None]*lateral[:, None, :]
    return feet, angle, swing


def _solve(scene, poses, feet, angle, swing):
    """按 MOZI 关节限位拟合位置和水平足姿，逐帧限制偏离已有步态的幅度。"""
    m = scene.model
    d = mj.MjData(m)
    qi = leg_axes(m)
    joints = np.array([[m.joint(i).id for i in range(m.njnt) if m.jnt_qposadr[i] in row] for row in qi])
    if not np.array_equal(m.jnt_qposadr[joints], qi):
        raise ValueError("MOZI 腿轴顺序不匹配")
    vi = m.jnt_dofadr[joints]
    lower, upper = np.moveaxis(m.jnt_range[joints], 2, 0)
    n = len(poses)
    rot = Rotation.from_euler("z", angle.reshape(-1, 1)).as_matrix().reshape(n, 2, 3, 3)
    xyz = np.concatenate((feet, (.014*swing)[:, :, None]), axis=2)
    out = poses.astype(float, copy=True)
    jac = np.empty((6, m.nv))
    buf = np.empty((n, 2, 6, 6))
    err = np.empty((n, 2, 6))
    w = np.array([1., 1., 1.6, .09, .09, .09])
    # 允许膝盖略屈，避免在直腿奇异点用髋部旋转代偿抬脚。
    out[:, qi[:, 3]] = np.maximum(out[:, qi[:, 3]], .35 + .4*swing)
    for _ in range(5):
        for t, q in enumerate(out):
            d.qpos[:] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            for j, site in enumerate(scene.sites):
                mj.mj_jacSite(m, d, jac[:3], jac[3:], site)
                buf[t, j] = jac[:, vi[j]]
                err[t, j, :3] = xyz[t, j]-d.site_xpos[site]
                mat = rot[t, j] @ d.site_xmat[site].reshape(3, 3).T
                err[t, j, 3:] = .5*(mat[[2, 0, 1], [1, 2, 0]]-mat[[1, 2, 0], [2, 0, 1]])
        buf *= w[:, None]
        jt = buf.swapaxes(-1, -2)
        damping = .00012
        rhs = (jt @ (err*w)[..., None])[..., 0] + damping*(poses[:, qi]-out[:, qi])
        dq = np.linalg.solve(jt @ buf + damping*np.eye(6), rhs[..., None])[..., 0]
        out[:, qi] = np.clip(out[:, qi]+np.clip(dq, -.23, .23), lower, upper)
    return out[:, qi]


def _safe_path(scene, poses, target, speed):
    """首尾保持原姿态。超速、碰撞或数值异常时缩小调整量，再失败则回退。"""
    m = scene.model
    qi = leg_axes(m)
    d = mj.MjData(m)
    if not np.isfinite(target).all():
        return None, 0.
    def collisions(q):
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_collision(m, d)
        return {tuple(c.geom): c.dist for c in d.contact if scene.floor not in c.geom and c.dist < 0}
    for scale in (1., .65, .35):
        path = poses.copy()
        path[:, qi] += scale*(target-poses[:, qi])
        # 从两端限制关节增量，保持与窗口外的原姿态连续。
        step = speed/CONTROL_HZ
        leg = path[:, qi]
        for i in range(1, len(path)-1):
            leg[i] = np.clip(leg[i], leg[i-1]-step, leg[i-1]+step)
        for i in range(len(path)-2, 0, -1):
            leg[i] = np.clip(leg[i], leg[i+1]-step, leg[i+1]+step)
        path[:, qi] = leg
        if np.max(np.abs(np.diff(path[:, qi], axis=0)))*CONTROL_HZ > speed+1.e-4:
            continue
        for q, old in zip(path, poses):
            hit = collisions(q)
            if hit:
                prior = collisions(old)
                if any(depth < prior.get(pair, 0.)-1.e-6 for pair, depth in hit.items()):
                    break
        else:
            return path, scale
    return None, 0.


def prepare_step_turn(scene, clip, speed=11.):
    """为有独立足底控制参考的动作生成候选，不改复位目标与验收参考。"""
    from .mozi_mocap_train import _feet_local
    if clip.control_pose is None or clip.control_command is None or not np.isfinite(speed) or speed <= 0:
        raise ValueError("分步转身需要原始控制参考和有效限速")
    m = scene.model
    d = mj.MjData(m)
    poses = clip.control_pose
    pose = poses.copy()
    cmd = clip.control_command.copy()
    yaw = np.unwrap(Rotation.from_quat(poses[:, [4, 5, 6, 3]]).as_euler("ZYX")[:, 0])
    active = np.zeros(len(poses), dtype=bool)
    stance = clip.stance.copy()
    swing = np.zeros_like(stance, dtype=float)
    stats = dict(windows=0, accepted=0, steps=0, frames=0)
    qi = leg_axes(m)
    for a, b in windows(yaw):
        stats["windows"] += 1
        q = poses[a:b]
        feet, angle, lift = footsteps(q[:, :2], yaw[a:b])
        solved = _solve(scene, q, feet, angle, lift)
        blend = smooth(np.minimum(np.arange(b-a), np.arange(b-a)[::-1])/12.)
        # 小步接管时保留一部分原有伸膝、屈髋轨迹，减少与旧策略的突变。
        mix = np.array([.50, .56, .85, .55, .55, .56])*blend[:, None, None]
        desired = q[:, qi]+mix*(solved-q[:, qi])
        path, _ = _safe_path(scene, q, desired, speed)
        if path is None:
            continue
        stats["accepted"] += 1
        pose[a:b] = path
        valid = blend >= .5
        active[a:b] = valid
        stance[a:b][valid] = lift[valid] == 0.
        swing[a:b][valid] = lift[valid]
        for i in range(a+1, b-1):
            d.qpos[:] = pose[i]
            mj.mj_kinematics(m, d)
            cmd[i, :19] = pose[i, scene.qids]
            cmd[i, 25:31] = _feet_local(scene, d, d.xmat[scene.trunk].reshape(3, 3))
    cmd[:, 31:33] = stance
    clip.step_turn = StepTurn(pose, cmd, stance, swing, active)
    stats.update(frames=int(active.sum()), steps=int(np.sum((swing[1:] > 0) & (swing[:-1] == 0))))
    return stats


class TransferGate:
    """在摆动初期按虚拟载荷渐放指令，最多延缓四拍，不冻结策略或计分时钟。"""
    def __init__(self):
        self.last = None
        self.start = None
        self.ready = 0
        self.released = False
        self.delayed = self.confirmed = self.expired = 0

    def update(self, tick, swing, loads):
        if tick == self.last:
            return self.factor
        self.last = tick
        self.factor = 1.
        if not np.any(swing > 0):
            self.start = None
            return 1.
        j = int(np.argmax(swing))
        if self.start is None:
            self.start, self.ready, self.released = tick, 0, False
        total = float(np.sum(loads))
        valid = np.isfinite(total) and total >= .3 and np.all(loads >= 0.)
        ready = valid and loads[1-j] >= .30 and loads[j] <= .32*total
        self.ready = self.ready+1 if ready else 0
        age = tick-self.start
        if not self.released:
            if self.ready >= 2:
                self.released = True
                self.confirmed += 1
            elif age >= 4:
                self.released = True
                self.expired += 1
            else:
                self.delayed += 1
                self.factor = .25+.75*smooth(age/4.)
        return self.factor
