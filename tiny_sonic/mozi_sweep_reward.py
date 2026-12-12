"""只在训练时奖励单支撑期间机身越过承重脚的有效位移。"""
from collections import deque
from math import exp, hypot

from .mozi_mocap_reference import CONTROL_HZ
from .mozi_start_study import _normal_load
from .mozi_swing_reward import SwingEpisode


def sweep_term(speed, forward, sweep, support, drag, cross):
    """速度单位为米每秒，支撑及拖脚力均为体重倍数。"""
    active = min(1., max(0., (speed - .04) / .10))
    if not active:
        return 0.
    # 既要身体向目标方向前进，也要支撑脚相对身体后移。滑行、蹬空均不计进度。
    loaded = min(1., support / .55)
    released = max(0., 1. - drag / .25)
    target = min(speed, .32)
    useful = min(1., max(0., min(forward, sweep) / target))
    tracking = exp(-.5 * ((forward - target)**2 + cross**2) / .14**2)
    anchored = exp(-.5 * ((forward - sweep) / .12)**2)
    return active * (3. * loaded * released * useful * tracking * anchored
                     - .65 * (1. - released) - .45 * (1. - loaded))


class SweepEpisode(SwingEpisode):
    """沿用摆腿和落脚奖励，仅对持续至少 100 毫秒的同侧单支撑加分。"""

    def reset(self, clip, start, rng=None):
        obs = super().reset(clip, start, rng)
        self.span = max(1, round(.10 * CONTROL_HZ))
        self.samples = deque(maxlen=self.span + 1)
        self.side = None
        return obs

    def step(self, action, assistance=0., training=False):
        reward, failure, stats = super().step(action, assistance, training)
        if not training or failure or stats is None:
            self.samples.clear()
            return reward, failure, stats
        scene, data, clip, t = self.scene, self.data, self.clip, self.tick
        right, left = clip.stance[t]
        if right == left:
            self.samples.clear()
            self.side = None
            return reward, failure, stats
        side = 0 if right else 1
        if self.side != side:
            self.samples.clear()
            self.side = side
        load = _normal_load(scene, self) / self.weight
        self.samples.append((data.qpos[:2].copy(), data.site_xpos[scene.sites[side], :2].copy(),
                             load[side], load[1 - side]))
        if len(self.samples) <= self.span:
            return reward, failure, stats
        hz = CONTROL_HZ / self.span
        desired = (clip.qpos[t, :2] - clip.qpos[t - self.span, :2]) * hz
        speed = hypot(*desired)
        if speed <= .04:
            return reward, failure, stats
        # 只投影最近窗口的增量，不使用全局坐标偏差或未来实测状态。
        axis = desired.astype(float) / speed
        actual = (self.samples[-1][0] - self.samples[0][0]) * hz
        foot = (self.samples[-1][1] - self.samples[0][1]) * hz
        support = sum(min(1., s[2]) for s in self.samples) / len(self.samples)
        drag = sum(min(1., s[3]) for s in self.samples) / len(self.samples)
        bonus = sweep_term(speed, actual @ axis, (actual - foot) @ axis, support, drag,
                           actual[1] * axis[0] - actual[0] * axis[1])
        return float(reward + bonus), failure, stats
