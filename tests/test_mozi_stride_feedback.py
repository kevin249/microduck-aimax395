"""慢走反馈的相位、误差符号和并行状态隔离。"""
import unittest

import numpy as np

from tiny_sonic.mozi_stride_feedback import SpeedRecovery, StrideFeedback, stride_profile


class StrideFeedbackTest(unittest.TestCase):
    def setUp(self):
        self.legs = np.array([[4, 5, 6, 7, 8, 9], [13, 14, 15, 16, 17, 18]])
        self.cmd = np.zeros((30, 34), dtype=np.float32)
        self.cmd[:, 19] = .2
        self.stance = np.ones((30, 2), dtype=bool)
        self.action = np.zeros(19, dtype=np.float32)

    def evaluate(self, state, yaw=0., scale=1., braking=0.):
        return state.step(self.action, self.legs, stride_profile(self.cmd, self.stance), 28,
                          np.eye(3), np.array([.2, 0., 0., 0., 0., yaw]), scale, braking, .65)

    def test_velocity_gate_and_decay(self):
        state = SpeedRecovery()
        def run(v, active=1., brake=0.):
            return state.step(self.action, self.legs, np.eye(3), np.array([v, 0., 0., 0., 0., 0.]),
                              [True, False], active, brake, .65)
        self.assertIs(run(.50), self.action)
        self.assertGreater(run(.82)[8], .5)
        self.assertTrue(0. < run(.1)[8] < .5)
        self.assertIs(run(1., brake=1.), self.action)
        self.assertIs(run(.1), self.action)
        self.assertIs(run(.9, active=0.), self.action)
        np.testing.assert_array_equal(self.action, 0.)

    def test_velocity_feedback_frame_and_limit(self):
        def run(frame, vel):
            return SpeedRecovery().step(self.action, self.legs, frame, np.r_[vel, np.zeros(4)],
                                        [False, True], 1., 0., .65)
        self.action[:] = .48
        out = run(np.eye(3), [1., 0.])
        turned = run(np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]), [0., 1.])
        np.testing.assert_array_equal(out, turned)
        self.assertLessEqual(np.max(abs(out)), .650001)
        other = np.setdiff1d(np.arange(19), self.legs)
        np.testing.assert_array_equal(out[other], self.action[other])

    def test_static_or_turn(self):
        for forward, yaw in [(0., 0.), (-.2, 0.), (.2, 1.5)]:
            self.cmd[:, 19] = forward
            self.cmd[:, 21] = yaw
            self.assertIs(self.evaluate(StrideFeedback()), self.action)

    def test_yaw_and_independent_states(self):
        state = StrideFeedback()
        positive = self.evaluate(state, yaw=1.)
        negative = self.evaluate(StrideFeedback(), yaw=-1.)
        self.assertGreater(positive[6], 0.)
        self.assertAlmostEqual(positive[6], -negative[6])
        self.assertLess(positive[4], positive[13])
        self.assertGreater(self.evaluate(state)[6], 0.)
        self.assertEqual(self.evaluate(StrideFeedback())[6], 0.)
        np.testing.assert_array_equal(self.action, 0.)

    def test_gating_and_limits(self):
        self.assertIs(self.evaluate(StrideFeedback(), braking=1.), self.action)
        self.assertIs(self.evaluate(StrideFeedback(), scale=0.), self.action)
        self.action[:] = .64
        output = self.evaluate(StrideFeedback(), yaw=8.)
        self.assertLessEqual(float(np.max(abs(output))), .6500001)
        other = np.setdiff1d(np.arange(19), self.legs)
        np.testing.assert_array_equal(output[other], self.action[other])

    def test_reduce_when_reference_leans(self):
        up = np.tile([0., 0., 1.], (len(self.cmd), 1))
        up[1, 0], up[2, 1], up[3, :2] = -.12, .16, (.12, -.12)
        up[:, 2] = np.sqrt(1. - np.sum(up[:, :2] ** 2, axis=1))
        raw = stride_profile(self.cmd, self.stance)
        safe = stride_profile(self.cmd, self.stance, up)
        np.testing.assert_allclose(safe[:5, 2], [1., .5, 0., 0., 1.])
        np.testing.assert_array_equal(safe[:, [0, 1, 3]], raw[:, [0, 1, 3]])
        self.cmd[:, 19] = 0.
        np.testing.assert_array_equal(stride_profile(self.cmd, self.stance, up)[:, 2], 0.)

    def test_invalid_up(self):
        for up in (np.zeros((29, 3)), np.full((30, 3), np.nan)):
            with self.assertRaises(ValueError):
                stride_profile(self.cmd, self.stance, up)

    def test_phase_and_invalid_stance(self):
        self.stance[:, 0] = False
        self.assertTrue((stride_profile(self.cmd, self.stance)[:, 3] > 0.).all())
        self.stance[-1, 1] = False
        with self.assertRaises(ValueError):
            stride_profile(self.cmd, self.stance)
        with self.assertRaises(ValueError):
            stride_profile(self.cmd, self.stance[:-1])
