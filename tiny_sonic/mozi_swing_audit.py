"""分解 50 Hz 平地摆腿的意外接地帧，不修改原始判摔与跟踪分数。"""
import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation


def height_components(model, scratch, site, axes, target, actual):
    """分解脚底中心高度误差，正反顺序各替换一次取均值，结果以毫米为单位。

    只对 MOZI 浮动基座与单侧六轴腿使用。scratch 为独立运动学缓存。
    这是姿态差的几何分解，不能推断舵机或力矩的因果关系。
    """
    import mujoco as mj
    q = np.array([target, actual], dtype=float)
    axes = np.asarray(axes)
    if (q.shape != (2, model.nq) or not np.isfinite(q).all() or axes.shape != (6,)
            or not np.issubdtype(axes.dtype, np.integer) or len(np.unique(axes)) != 6
            or axes.min() < 7 or axes.max() >= model.nq):
        raise ValueError("需要两个完整姿态和按髋、膝、踝顺序给出的同侧六轴索引")
    # 世界竖直轴的偏航不影响高度。先固定航向，再替换俯仰和侧倾。
    angles = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_euler("ZYX")
    values = np.column_stack((angles[:, 1:], q[:, axes]))

    def height(params):
        scratch.qpos[:] = q[0]
        scratch.qpos[3:7] = Rotation.from_euler("YX", params[:2]).as_quat()[[3, 0, 1, 2]]
        scratch.qpos[axes] = params[2:]
        mj.mj_kinematics(model, scratch)
        return float(scratch.site_xpos[site, 2])

    parts = np.zeros(8)
    for order in (range(8), reversed(range(8))):
        params = values[0].copy()
        prev = height(params)
        for i in order:
            params[i] = values[1, i]
            cur = height(params)
            parts[i] += 500 * (cur - prev)
            prev = cur
    names = ("pitch", "roll", "hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
    return dict(root=float(1000 * (q[1, 2] - q[0, 2])), **dict(zip(names, parts.tolist(), strict=True)))


def _binary(values):
    raw = np.asarray(values)
    if raw.ndim != 2 or raw.shape[1] != 2 or not len(raw) or not np.isin(raw, [0, 1]).all():
        raise ValueError("接触标记必须为非空的两列布尔值")
    return raw.astype(bool)


def swing_contacts(reference, actual, *, smooth=5, minimum=8):
    """只分析两端完整的摆腿区间。离地和落地边界按未滤波的参考确定。"""
    ref, measured = _binary(reference), _binary(actual)
    if (ref.shape != measured.shape or not isinstance(smooth, int) or smooth < 1
            or not smooth % 2 or not isinstance(minimum, int) or minimum < 1):
        raise ValueError("接触序列应等长，滤波帧数应为正奇数，最短摆动期应为正整数")
    contact = median_filter(measured.astype(np.uint8), size=(smooth, 1), mode="nearest").astype(bool)
    intervals = []
    for side, name in enumerate(("right", "left")):
        bounds = np.flatnonzero(np.diff(np.r_[False, ~ref[:, side], False]))
        for lo, hi in bounds.reshape(-1, 2):
            if lo == 0 or hi == len(ref) or hi - lo < minimum:
                continue
            hit = contact[lo:hi, side]
            air = np.flatnonzero(~hit)
            late = early = middle = missed = 0
            if not len(air):
                missed = len(hit)
            else:
                late = int(air[0])
                early = int(len(hit) - 1 - air[-1])
                middle = int(hit[air[0]:air[-1]].sum())
            intervals.append(dict(side=name, start=int(lo), stop=int(hi), frames=len(hit),
                                  late_liftoff=late, early_landing=early, recontact=middle,
                                  never_lifted=missed, unexpected=int(hit.sum()),
                                  raw_unexpected=int(measured[lo:hi, side].sum())))
    keys = ("frames", "late_liftoff", "early_landing", "recontact", "never_lifted",
            "unexpected", "raw_unexpected")
    totals = {k: sum(row[k] for row in intervals) for k in keys}
    return dict(swings=len(intervals), totals=totals, intervals=intervals)
