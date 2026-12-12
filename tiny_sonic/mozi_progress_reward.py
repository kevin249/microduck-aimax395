"""按最近半秒的实际位移与转向做训练反馈，不改变控制输入和验收指标。"""
from collections import deque
from math import atan2, cos, exp, hypot, sin

from .mozi_mocap_reference import CONTROL_HZ


def _pose(q):
    w, x, y, z = q[3:7]
    return float(q[0]), float(q[1]), atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _delta(start, end):
    x, y, angle = start
    dx, dy = end[0] - x, end[1] - y
    c, s = cos(angle), sin(angle)
    return c * dx + s * dy, c * dy - s * dx, end[2] - angle


class TurningReward:
    """以八个控制周期的实际转向和推进量评分，只用于训练。"""

    def __init__(self):
        self.history = deque(maxlen=9)

    def reset(self, actual, target):
        self.history.clear()
        self.history.append((_pose(actual), _pose(target)))

    def step(self, actual, target):
        if not self.history:
            raise RuntimeError("需要先设置初始位姿")
        self.history.append((_pose(actual), _pose(target)))
        if len(self.history) < self.history.maxlen:
            return 0.
        (a, ref), (b, goal) = self.history[0], self.history[-1]
        dx, dy, yaw = _delta(a, b)
        tx, ty, turn = _delta(ref, goal)
        seconds = (len(self.history) - 1) / CONTROL_HZ
        # 在各自起始朝向下计算平移。转身时按要求的角度变化评分。
        error = atan2(sin(yaw - turn), cos(yaw - turn)) / seconds
        speed = hypot(tx, ty) / seconds
        active = min(1., max(0., (speed - .04) / .10))
        active = max(active, min(1., abs(turn) / seconds / .65))
        follow = exp(-.5 * (hypot(dx - tx, dy - ty) / seconds / .15)**2)
        heading = exp(-.5 * (error / .65)**2)
        # 同时跟上位移和转向才给满分，原地锁住机身不能拿到同等奖励。
        return active * (1.8 * heading * follow + .6 * follow - .75)


class ProgressReward:
    """把各自的平移投影到窗口起点的朝向上，避免把全局位置误差重复计入。"""

    def __init__(self):
        self.span = round(.5 * CONTROL_HZ)
        self.history = deque(maxlen=self.span + 1)

    def reset(self, actual, target):
        self.history.clear()
        self.history.append((_pose(actual), _pose(target)))

    def step(self, actual, target):
        if not self.history:
            raise RuntimeError("必须先用本段初始姿态复位")
        self.history.append((_pose(actual), _pose(target)))
        ticks = len(self.history) - 1
        if ticks < self.span // 2:
            return 0.
        a, b = self.history[0]
        x, y, yaw = _delta(a, self.history[-1][0])
        tx, ty, turn = _delta(b, self.history[-1][1])
        seconds = ticks / CONTROL_HZ
        speed_error = hypot(x - tx, y - ty) / seconds
        turn_error = atan2(sin(yaw - turn), cos(yaw - turn)) / seconds
        # 约束净前进、横漂和转向，转过正负 π 的边界时保持连续。
        position = exp(-.5 * (speed_error / .12)**2)
        rotation = exp(-.5 * (turn_error / .65)**2)
        return (ticks / self.span) * (1.8 * position + .85 * rotation - 1.25)
