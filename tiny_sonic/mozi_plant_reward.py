"""训练时联合考察机身进度和承重脚的扭转，不改变控制输入和验收标准。"""
from collections import deque
from math import atan2, cos, exp, hypot, sin

from .mozi_mocap_reference import CONTROL_HZ
from .mozi_progress_reward import _delta, _pose
from .mozi_start_study import _normal_load
from .mozi_swing_reward import SwingEpisode


def plant_term(actual, expected, spin, load):
    """局部水平速度用米/秒，角速度用弧度/秒，双脚载荷以体重为单位。"""
    vx, vy, yaw = actual
    tx, ty, turn = expected
    speed = hypot(tx, ty)
    # 原地休息、纯转身以及幅度较大的转弯仍由原奖励评价。
    active = min(1., max(0., (speed - .04) / .10)) * min(1., max(0., (1.5 - abs(turn)) / .8))
    if not active:
        return 0.
    total = load[0] + load[1]
    support = min(1., total / .7)
    stable = sum(force * exp(-.5 * (rate / .8)**2) for rate, force in zip(spin, load, strict=True))
    stable = support * stable / max(total, 1.e-8)
    tracking = exp(-.5 * (((vx - tx)**2 + (vy - ty)**2) / .14**2 + ((yaw - turn) / .85)**2))
    advance = (vx * tx + vy * ty) / (speed * max(.13, speed))
    advance = min(1., max(-.5, advance))
    return float(active * (2.2 * tracking * stable + 1.3 * advance * stable
                           - .8 * (1. - stable) - .4))


class PlantEpisode(SwingEpisode):
    """只在训练时增加奖励，比较过去 100 毫秒内的位移和最近一次足向变化。"""

    def _headings(self):
        axes = self.data.site_xmat
        return tuple(atan2(axes[s, 3], axes[s, 0]) for s in self.scene.sites)

    def reset(self, clip, start, rng=None):
        obs = super().reset(clip, start, rng)
        self.span = round(.1 * CONTROL_HZ)
        self.positions = deque([_pose(self.data.qpos)], maxlen=self.span + 1)
        self.previous_feet_yaw = self._headings()
        return obs

    def step(self, action, assistance=0., training=False):
        reward, failure, stats = super().step(action, assistance, training)
        if not training or failure or stats is None:
            return reward, failure, stats
        feet = self._headings()
        spin = [atan2(sin(b - a), cos(b - a)) * CONTROL_HZ
                for a, b in zip(self.previous_feet_yaw, feet, strict=True)]
        self.previous_feet_yaw = feet
        self.positions.append(_pose(self.data.qpos))
        if len(self.positions) <= self.span:
            return reward, failure, stats

        def rates(a, b):
            x, y, yaw = _delta(a, b)
            hz = CONTROL_HZ / self.span
            return x * hz, y * hz, atan2(sin(yaw), cos(yaw)) * hz

        actual = rates(self.positions[0], self.positions[-1])
        ref = self.clip.qpos
        expected = rates(_pose(ref[self.tick - self.span]), _pose(ref[self.tick]))
        load = _normal_load(self.scene, self) / self.weight
        return reward + plant_term(actual, expected, spin, load), failure, stats
