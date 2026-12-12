"""训练时从换脚实际速度与预览不一致的位置起步，不改写任何轨迹或状态。"""
import numpy as np


def switch_frames(stance, original, preview, episode_ticks, *, min_gap=.12):
    """返回换脚前后紧邻的有效帧号，速度差按水平向量范数计算。"""
    support = np.asarray(stance)
    raw, command = np.asarray(original), np.asarray(preview)
    if (raw.ndim != 2 or raw.shape[1] < 21 or raw.shape != command.shape
            or support.shape != (len(raw), 2) or not np.isin(support, (0, 1)).all()
            or not np.isfinite(raw[:, 19:21]).all() or not np.isfinite(command[:, 19:21]).all()
            or not isinstance(episode_ticks, (int, np.integer)) or episode_ticks < 1
            or not np.isfinite(min_gap) or min_gap <= 0.):
        raise ValueError("需要逐帧对齐的支撑标注、局部速度指令和正的训练长度与速度阈值")
    changed = np.any(support[1:] != support[:-1], axis=1)
    adjacent = np.zeros(len(raw), dtype=bool)
    adjacent[:-1] |= changed
    adjacent[1:] |= changed
    gap = np.linalg.norm(command[:, 19:21] - raw[:, 19:21], axis=1)
    return np.flatnonzero((adjacent & (gap >= min_gap))[:-episode_ticks])


def switch_start(frames, ratio, rng):
    """三分之二直接经历速度突变，其余提前 3 至 9 个控制周期进入换脚。"""
    if not 0. <= ratio <= 1.:
        raise ValueError("换脚起步概率应在 0 到 1 之间")
    if not ratio or not len(frames) or rng.random() >= ratio:
        return None
    event = int(rng.choice(frames))
    lead = 0 if rng.random() < 2. / 3. else min(event, int(rng.integers(3, 10)))
    return event - lead, lead


SPEED_CAPS = (.28, .45, .65, np.inf)


def speed_stage(tick, duration):
    """每个并行环境按实际收集步数推进，最后四分之一恢复全速采样。"""
    if tick < 0 or duration <= 0:
        raise ValueError("课程步数必须为正，当前步不能为负")
    return min(len(SPEED_CAPS) - 1, tick * len(SPEED_CAPS) // duration)


def speed_pools(frames, velocity):
    """按实际重置帧的原始水平速度分组，包括提前进入换脚的帧。"""
    v = np.asarray(velocity)
    ids = np.asarray(frames)
    if (v.ndim != 2 or v.shape[1] < 2 or not np.isfinite(v[:, :2]).all()
            or ids.ndim != 1 or (ids.size and not np.issubdtype(ids.dtype, np.integer))
            or np.any(ids < 0) or np.any(ids >= len(v))):
        raise ValueError("需要有效的换脚帧和水平速度")
    speed = np.linalg.norm(v[:, :2], axis=1)
    events = ids.astype(int)
    return [{lead: events[speed[np.maximum(0, events - lead)] <= cap]
             for lead in (0, *range(3, 10))} for cap in SPEED_CAPS]


def curriculum_start(pools, stage, ratio, rng):
    """不改写姿态和初速。当前录制没有合适的起点时让原采样器选段。"""
    if not 0. <= ratio <= 1. or not 0 <= stage < len(SPEED_CAPS):
        raise ValueError("无效的采样概率或速度阶段")
    if not ratio or not len(pools[-1][0]) or rng.random() >= ratio:
        return None
    lead = 0 if rng.random() < 2. / 3. else int(rng.integers(3, 10))
    eligible = pools[stage][lead]
    if not len(eligible):
        return None
    event = int(rng.choice(eligible))
    lead = min(lead, event)
    return event - lead, lead
