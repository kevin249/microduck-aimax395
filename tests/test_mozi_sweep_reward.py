"""单支撑前进奖励边界。"""
import unittest

from tiny_sonic.mozi_sweep_reward import sweep_term


class SweepRewardTests(unittest.TestCase):
    def test_standing_and_reverse(self):
        for v in (0., .04):
            self.assertEqual(sweep_term(v, 0., 0., 0., 1., 0.), 0.)
        self.assertLessEqual(sweep_term(.2, -.2, -.2, 1., 0., 0.), 0.)

    def test_no_credit_for_sliding_or_flying(self):
        for args in ((.2, 0., 1., 0.), (0., .2, 1., 0.), (.2, .2, 0., 0.), (.2, .2, .9, .3)):
            self.assertLessEqual(sweep_term(.2, *args, 0.), 0.)

    def test_direction_and_progress(self):
        good = sweep_term(.2, .2, .2, .9, 0., 0.)
        self.assertAlmostEqual(good, 3.)
        self.assertGreater(good, sweep_term(.2, .2, .2, .9, 0., .2))
        self.assertGreater(good, sweep_term(.2, .08, .08, .9, 0., 0.))
        self.assertGreater(good, sweep_term(.2, .2, .2, .9, .1, 0.))
