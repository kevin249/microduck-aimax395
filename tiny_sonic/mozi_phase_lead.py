"""由参考步态预计算摆腿提前量，不改变重置、评分或执行器约束。"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d


@dataclass(frozen=True)
class PhaseGains:
    """只用训练录制搜索的髋、膝、踝参数，速度以米每秒计。"""
    amplitude: float = 0.17449969012986064
    lead: float = 0.2128590647197596
    knee: float = 0.20431755398662443
    release: float = -0.014976455771258331
    push: float = -0.01753768228215744
    lift: float = -0.03466382268049295
    hip_roll: float = 0.007414650066404811
    ankle_roll: float = 0.027478036719881103
    lean: float = 0.004981413393996803
    toe: float = -0.021720363557046072


def phase_offsets(angles, stance, profile, moving, braking, gains=PhaseGains()):
    """输入为右腿、左腿的六轴参考，返回同形状的残差。以 50 Hz 预看四帧。"""
    q = np.asarray(angles, dtype=float)
    st = np.asarray(stance)
    p = np.asarray(profile)
    scale = np.asarray(moving)
    brake = np.asarray(braking)
    if q.ndim != 3 or q.shape[1:] != (2, 6) or len(q) < 2:
        raise ValueError("预览需要至少两帧双腿六轴角度")
    n = len(q)
    if (st.shape != (n, 2) or p.shape != (n, 4) or scale.shape != (n,) or brake.shape != (n,)
            or not all(np.isfinite(x).all() for x in (q, p, scale, brake))
            or not np.isin(st, [0, 1]).all() or not st.any(axis=1).all()
            or np.any((scale < 0.) | (scale > 1.) | (brake < 0.) | (brake > 1.))):
        raise ValueError("支撑、速度、运动及制动权重须对齐且有效")
    # 用双腿相对摆动消去共同俯仰，再单独预览两膝的屈伸。
    pitch = gaussian_filter1d(q[:, :, 0] + .5 * q[:, :, 3], 1.5, axis=0)
    pitch = (pitch - pitch.mean(axis=1, keepdims=True))[:, 0]
    bend = gaussian_filter1d(q[:, :, 3], 1.5, axis=0)
    future = np.minimum(np.arange(n) + 4, n - 1)
    support = gaussian_filter1d(st[:, 1] * 1. - st[:, 0], 2.5)
    phase = support[future]
    weight = np.clip((p[:, 0] - .04) / .10, 0., 1.) * np.clip((2. - abs(p[:, 1])) / 1.15, 0., 1.)
    weight *= scale * (1. - brake)
    weight = weight[:, None]
    side = np.array([1., -1.])
    delta = weight * side * (gains.amplitude * pitch + gains.lead * (pitch[future] - pitch)
                             + gains.release * (phase - support))[:, None]
    swing = phase[:, None] * side
    knee = weight * (gains.knee * (bend[future] - bend) + gains.lift * np.maximum(swing, 0.))
    result = np.zeros_like(q)
    result[:, :, 0] = delta - .5 * knee + weight * gains.lean
    result[:, :, 1] = weight * gains.hip_roll * phase[:, None]
    result[:, :, 3] = knee
    result[:, :, 4] = -delta - .5 * knee + weight * (gains.toe + gains.push * np.maximum(-swing, 0.))
    result[:, :, 5] = weight * gains.ankle_roll * phase[:, None]
    return result


def apply_phase_offsets(action, legs, offset, limit):
    """在原控制反馈之前施加补偿。站立和制动时原样返回。"""
    if not offset.any():
        return action
    result = action.copy()
    result[legs] += offset
    return np.clip(result, -limit, limit)


@dataclass
class PhaseLead:
    """按实测角速度和约 55 毫秒后的倾斜风险，快速退出、缓慢恢复。"""
    weight: float = 0.

    def step(self, action, legs, offset, frame, omega, limit):
        lean = np.hypot(frame[2, 1] + .055 * omega[0], -frame[2, 0] + .055 * omega[1])
        yaw = abs(frame[2] @ omega)
        gate = np.clip((0.17 - lean) / .085, 0., 1.) * np.clip((1.75 - yaw) / .85, 0., 1.)
        self.weight = min(gate, self.weight + 0.12)
        return apply_phase_offsets(action, legs, offset * self.weight, limit)
