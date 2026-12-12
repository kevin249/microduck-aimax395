"""用训练集拟合的慢走腿部反馈，作用于 Tiny SONIC 输出的残差。"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d


@dataclass(frozen=True)
class StrideGains:
    """第 2040 轮策略在九条训练录制上的联合搜索结果。"""
    hip_roll: float = .009328400248540316
    ankle_roll: float = .06337712474275667
    roll_lead: float = .0033086029523109184
    hip_yaw: float = .32418992901058796
    yaw_to_pitch: float = .2123625914457794
    speed_to_ankle: float = .31516595163802597
    knee: float = -.00653610906292433
    step_pitch: float = .004333411934546955
    hip_pitch: float = .006853323053849519
    width: float = -.021617118867986472


def stride_profile(command, stance, up=None):
    """按前进速度和转向速度渐入，左脚承重时相位为正。"""
    cmd = np.asarray(command)
    st = np.asarray(stance)
    if (cmd.ndim != 2 or cmd.shape[1] < 22 or len(cmd) < 2 or st.shape != (len(cmd), 2)
            or not np.isfinite(cmd[:, 19:22]).all() or not np.isin(st, [0, 1]).all()
            or not st.any(axis=1).all()):
        raise ValueError("需要按控制帧对齐的速度和左右支撑标记")
    forward = gaussian_filter1d(cmd[:, 19], 5.)
    rate = gaussian_filter1d(cmd[:, 21], 3.)
    active = np.clip((forward - .04) / .10, 0., 1.) * np.clip((1.25 - abs(rate)) / .8, 0., 1.)
    support = st.astype(float)
    phase = gaussian_filter1d(support[:, 1] - support[:, 0], 4.)
    profile = np.stack([forward, rate, active, phase], axis=-1)
    if up is not None:
        # 参考躯干倾斜时让出控制余量，实际失衡仍由倾斜恢复处理。
        up = np.asarray(up)
        if up.shape != (len(cmd), 3) or not np.isfinite(up).all():
            raise ValueError("参考躯干上方向必须与指令逐帧对应")
        lean = np.linalg.norm(up[:, :2], axis=1)
        profile[:, 2] *= np.clip((.16 - lean) / .08, 0., 1.)
    return profile


@dataclass
class SpeedRecovery:
    """用机身实测速度触发短时双腿补偿，增益由 23 个训练片段拟合。"""
    forward: float = 0.
    lateral: float = 0.

    def step(self, action, legs, frame, velocity, stance, moving, braking, limit):
        vx, vy = velocity[:2]
        speed = np.hypot(vx, vy)
        decay = .8915230506951087
        fx, fy = self.forward * decay, self.lateral * decay
        if speed > .50:
            heading = frame[:2, 0]
            scale = min(1., (speed - .50) / .32) / max(1.e-8, np.linalg.norm(heading) * speed)
            x = (vx * heading[0] + vy * heading[1]) * scale
            y = (vy * heading[0] - vx * heading[1]) * scale
            if x*x + y*y > fx*fx + fy*fy:
                fx, fy = x, y
        strength = np.hypot(fx, fy)
        weight = moving * (1. - braking)
        if strength < .01 or weight <= 0.:
            self.forward = self.lateral = 0.
            return action
        self.forward, self.lateral = fx, fy
        support = float(stance[0]) - stance[1]
        sign = np.array([support, -support])
        bx, by = fx * weight, fy * weight
        pitch = np.clip(-frame[2, 0] + .06 * velocity[4], -.5, .5) * strength * weight
        roll = np.clip(frame[2, 1] + .06 * velocity[3], -.5, .5) * strength * weight
        out = action.copy()
        out[legs[:, 0]] += .32997352763791976 * bx + .029398301147485963 * sign * bx
        out[legs[:, 3]] += .2912640979371995 * abs(bx) - .004728494742755426 * sign * abs(bx)
        out[legs[:, 4]] += .5322444865645349 * bx + .2534243921196436 * pitch
        out[legs[:, 1]] += (.23881873466511333 * by
                            + np.array([-1., 1.]) * .09795691418977784 * strength * weight)
        out[legs[:, 5]] += -.13827178217800784 * by + .009851988998159294 * roll
        return np.clip(out, -limit, limit)


@dataclass
class StrideFeedback:
    """每个并行环境独立保存误差，重置时重新创建。"""
    yaw_rate: float = 0.
    yaw_bias: float = 0.
    speed_deficit: float = 0.

    def step(self, action, legs, profile, tick, frame, velocity, scale, braking, limit,
             gains=StrideGains()):
        forward, _, active, phase = profile[tick]
        future = profile[min(tick + 6, len(profile) - 1), 3]
        rate = profile[min(tick + 2, len(profile) - 1), 1]
        error = frame[2] @ velocity[3:6] - rate
        self.yaw_rate = .60 * self.yaw_rate + .40 * error
        self.yaw_bias = np.clip(.966 * self.yaw_bias + .02 * error, -.42, .42)
        measured = frame[:2, 0] @ velocity[:2] / max(np.linalg.norm(frame[:2, 0]), 1.e-6)
        self.speed_deficit = .78 * self.speed_deficit + .22 * (forward - measured)
        weight = (1. - braking) * scale * active
        if weight == 0.:
            return action

        output = action.copy()
        yaw = np.clip(self.yaw_bias + .06 * self.yaw_rate, -.38, .38)
        output[legs[:, 1]] -= weight * gains.hip_roll * future
        output[legs[:, 5]] += weight * (gains.ankle_roll * future + gains.roll_lead * (future - phase))
        output[legs[:, 2]] += weight * gains.hip_yaw * yaw
        # 用相反的髋踝俯仰修正两腿的前后差，尽量保持足底俯仰角。
        pitch = gains.yaw_to_pitch * yaw + gains.step_pitch * phase
        right, left = legs
        output[right[0]] -= weight * pitch
        output[left[0]] += weight * pitch
        output[right[4]] += weight * pitch
        output[left[4]] -= weight * pitch
        output[legs[:, 4]] -= weight * gains.speed_to_ankle * np.clip(self.speed_deficit, -.22, .22)
        output[legs[:, 0]] += weight * gains.hip_pitch
        bend = weight * gains.knee * np.maximum([future, -future], 0.)
        output[legs[:, 3]] += bend
        output[legs[:, 0]] -= .5 * bend
        output[legs[:, 4]] -= .5 * bend
        output[right[1]] -= weight * gains.width
        output[left[1]] += weight * gains.width
        output[right[5]] += weight * gains.width
        output[left[5]] -= weight * gains.width
        return np.clip(output, -limit, limit)
