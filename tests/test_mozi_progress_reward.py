"""半秒局部净位移奖励的坐标系与复位回归。"""
import math
import unittest

from tiny_sonic.mozi_progress_reward import ProgressReward


def pose(s, yaw=0., offset=0., turn=0.):
    half = (yaw + turn) * .5
    return [offset + s * math.cos(yaw), s * math.sin(yaw), .2,
            math.cos(half), 0., 0., math.sin(half)]


class ProgressTests(unittest.TestCase):
    def test_turning_reward_tracks_motion_across_wrap(self):
        from tiny_sonic.mozi_progress_reward import TurningReward
        r = TurningReward()
        with self.assertRaises(RuntimeError):
            r.step(pose(0.), pose(0.))

        def run(scale, rate):
            r.reset(pose(0., 3.1, 2.), pose(0.))
            for t in range(1, 9):
                value = r.step(pose(scale * t * .005, 3.1, 2., rate * t * .02),
                               pose(t * .005, turn=t * .02))
                if t < 8:
                    self.assertEqual(value, 0.)
            return value

        self.assertAlmostEqual(run(1., 1.), 1.65)
        self.assertLess(run(0., 1.), 0.)
        self.assertLess(run(1., -1.), 0.)
        r.reset(pose(0.), pose(0.))
        for _ in range(10):
            self.assertEqual(r.step(pose(0.), pose(0.)), 0.)

    def test_local_frame_and_wrap(self):
        r = ProgressReward()
        r.reset(pose(0., 3.1, 4.), pose(0.))
        for t in range(1, 26):
            value = r.step(pose(t * .005, 3.1, 4., t * .01), pose(t * .005, turn=t * .01))
        self.assertAlmostEqual(value, 1.4)

    def test_progress_order_and_reset(self):
        r = ProgressReward()
        with self.assertRaises(RuntimeError):
            r.step(pose(0.), pose(0.))
        def score(ratio, yaw=0.):
            r.reset(pose(0.), pose(0.))
            for t in range(1, 26):
                value = r.step(pose(t * .005 * ratio, turn=t * yaw), pose(t * .005))
                if t < 12:
                    self.assertEqual(value, 0.)
            return value
        self.assertGreater(score(1.), score(.5))
        self.assertGreater(score(.5), score(0.))
        self.assertGreater(score(0.), score(-1.))
        self.assertGreater(score(1.), score(1., .015))
        self.assertAlmostEqual(score(1.5), score(.5))

    def test_old_error_expires(self):
        r = ProgressReward()
        r.reset(pose(-1.), pose(0.))
        for t in range(1, 27):
            value = r.step(pose(.005 * t), pose(.005 * t))
        self.assertAlmostEqual(value, 1.4)
