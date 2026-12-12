"""验证摆腿预览的方向、时序和限幅。"""
import unittest

import numpy as np

from tiny_sonic.mozi_phase_lead import PhaseGains, apply_phase_offsets, phase_offsets


class PhaseTests(unittest.TestCase):
    def setUp(self):
        self.q = np.zeros((40, 2, 6))
        self.q[15:, 0, 0] = .4
        self.q[15:, 1, 0] = -.4
        self.stance = np.ones((40, 2), dtype=bool)
        self.stance[5:24, 0] = False
        self.profile = np.zeros((40, 4))
        self.profile[:, 0] = .24
        self.scale = np.ones(40)
        self.brake = np.zeros(40)

    def plan(self, **options):
        return phase_offsets(self.q, self.stance, self.profile, self.scale, self.brake, **options)

    def test_preview_and_no_wrap(self):
        gains = PhaseGains(0., 1., 0., 0., 0., 0., 0., 0., 0., 0.)
        p = self.plan(gains=gains)
        self.assertGreater(p[12, 0, 0], .25)
        np.testing.assert_allclose(p[:, 0, 0], -p[:, 1, 0])
        np.testing.assert_allclose(p[:, :, 0], -p[:, :, 4])
        np.testing.assert_array_equal(p[-1], 0.)

    def test_still_braking_and_turn(self):
        self.scale[:10] = 0.
        self.profile[10:20, 0] = 0.
        self.brake[20:30] = 1.
        self.profile[30:, 1] = -2.2
        np.testing.assert_array_equal(self.plan(), 0.)

    def test_left_right_and_limit(self):
        p = self.plan()
        flipped = phase_offsets(self.q[:, ::-1], self.stance[:, ::-1], self.profile, self.scale, self.brake)
        p = p[:, ::-1].copy()
        p[:, :, [1, 5]] *= -1.
        np.testing.assert_allclose(flipped, p)
        legs = np.array([range(4, 10), range(13, 19)])
        action = np.zeros(19, np.float32)
        out = apply_phase_offsets(action, legs, 100. * p[12], .65)
        self.assertLessEqual(np.max(abs(out)), .650001)
        np.testing.assert_array_equal(out[[0, 1, 2, 3, 10, 11, 12]], 0.)
        np.testing.assert_array_equal(action, 0.)
        self.assertIs(apply_phase_offsets(action, legs, p[12] * 0., .65), action)

    def test_bad_inputs(self):
        self.stance[1] = False
        with self.assertRaises(ValueError):
            self.plan()
        self.stance[:] = True
        self.q[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.plan()

    def test_lean_and_yaw_cut_off_then_ramp(self):
        from tiny_sonic.mozi_phase_lead import PhaseLead
        state = PhaseLead()
        legs = np.array([range(4, 10), range(13, 19)])
        action = np.zeros(19)
        def step(omega):
            return state.step(action, legs, self.plan()[12], np.eye(3), np.array(omega), .65)
        a = step([0., 0., 0.])
        self.assertGreater(np.linalg.norm(a), 0.)
        np.testing.assert_allclose(step([0., 0., 0.]), a * 2.)
        np.testing.assert_array_equal(step([0., 6., 0.]), action)
        np.testing.assert_allclose(step([0., 0., 0.]), a)
        np.testing.assert_array_equal(step([0., 0., -4.]), action)
