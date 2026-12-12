"""将换脚附近集中的水平位移分配到相邻帧，仅用于策略预览。"""
import numpy as np

from .mozi_continuous_ik import preview_velocity


def transfer_path(xy, stance, radius=5):
    """保持每个修正区间的起终点。相邻换脚帧不接收彼此转移的位移。"""
    xy = np.asarray(xy, dtype=np.float64)
    st = np.asarray(stance)
    if (xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3 or st.shape != xy.shape
            or not np.isfinite(xy).all() or not np.isin(st, [0, 1]).all()
            or not st.any(axis=1).all() or not isinstance(radius, (int, np.integer))
            or isinstance(radius, (bool, np.bool_)) or radius < 1):
        raise ValueError("需要有效的水平轨迹、双脚支撑标注和正整数半径")
    events = np.flatnonzero((st[:-1] != st[1:]).any(axis=1))
    path = xy.copy()
    if not len(events):
        return path
    # 同时处理相邻事件，避免按时间顺序修改后污染下一个事件的速度估计。
    n = len(xy) - 1
    edge = np.arange(n)
    delta = np.diff(xy, axis=0)
    usable = np.ones(n, dtype=bool)
    usable[events] = False
    if not usable.any():
        return path
    normal = np.column_stack([np.interp(events, edge[usable], col[usable]) for col in delta.T])
    change = np.zeros_like(delta)
    mask = np.zeros(n, dtype=bool)
    for e, extra in zip(events, delta[events] - normal, strict=True):
        lo, hi = max(0, e - radius), min(n, e + radius + 1)
        index = edge[lo:hi]
        mask[lo:hi] = True
        weights = 1. + np.cos(np.pi * (index - e) / (radius + 1))
        weights[~usable[lo:hi] & (index != e)] = 0.
        change[lo:hi] += (weights / weights.sum())[:, None] * extra
        change[e] -= extra
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    for lo, hi in boundaries.reshape(-1, 2):
        path[lo + 1:hi] += np.cumsum(change[lo:hi - 1], axis=0)
    return path


def preview_command(clip, radius=5):
    """只生成新的本体局部速度输入。保留原控制姿态、评分目标和重置速度。"""
    from scipy.spatial.transform import Rotation
    if clip.control_command is None or clip.control_pose is None:
        raise ValueError("换脚预览需要已准备的足底目标")
    poses = clip.control_pose
    path = transfer_path(poses[:, :2], clip.stance, radius)
    # 直接计算修正量，未改变的帧保留原始浮点精度。
    correction = preview_velocity(path - poses[:, :2])
    heading = Rotation.from_quat(poses[:, [4, 5, 6, 3]]).as_matrix()[:, :2, 0]
    heading /= np.maximum(np.linalg.norm(heading, axis=1, keepdims=True), 1.e-8)
    cmd = clip.control_command.copy()
    cmd[:, 19] += np.sum(heading * correction, axis=1)
    cmd[:, 20] += heading[:, 0] * correction[:, 1] - heading[:, 1] * correction[:, 0]
    return cmd


def reward_trajectory(clip, radius):
    """只为训练的位移奖励生成轨迹，保持复位状态和验收参考原样。"""
    if clip.control_pose is None or clip.control_command is None or clip.local_command is None:
        raise ValueError("换脚奖励需要接触参考和局部指令")
    if not np.array_equal(clip.control_pose[:, :2], clip.qpos[:, :2]):
        raise ValueError("换脚预览与评分路线的来源不一致")
    pose = clip.qpos[:, :7].astype(float, copy=True)
    pose[:, :2] = transfer_path(pose[:, :2], clip.stance, radius)
    return pose
