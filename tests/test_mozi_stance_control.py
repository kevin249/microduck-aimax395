"""验证静站残差的平滑过渡、左右对称性和动作边界。"""
import unittest
import numpy as np

from tiny_sonic.mozi_stance_control import apply_stance_control, stance_schedule, stop_schedule, yaw_schedule


class StanceControlTests(unittest.TestCase):
    def test_swing_roll_only_corrects_toward_swing_foot(self):
        from tiny_sonic.mozi_stance_control import swing_roll_feedback
        legs = np.arange(12).reshape(2, 6)
        raw = np.zeros(19)
        for sign in (-1, 1):
            out = swing_roll_feedback(raw, legs, sign, sign * .5, .3, .65)
            np.testing.assert_allclose(out[legs[:, 1]], -.07 * sign)
            np.testing.assert_allclose(out[legs[:, 5]], .07 * sign)
            self.assertIs(swing_roll_feedback(raw, legs, sign, -sign, 0., .65), raw)
            self.assertIs(swing_roll_feedback(raw, legs, sign, sign, 1., .65), raw)
        self.assertFalse(raw.any())

    def test_swing_roll_schedule_mirrors_and_excludes_standing(self):
        from tiny_sonic.mozi_stance_control import swing_roll_schedule
        cmd = np.zeros((80, 34), dtype=np.float32)
        cmd[:, 19] = .18
        st = np.ones((80, 2), dtype=bool)
        st[4:24, 0] = st[46:66, 1] = False
        scale = np.ones(len(cmd))
        curve = swing_roll_schedule(cmd, st, scale)
        self.assertGreater(curve[14], .95)
        self.assertLess(curve[56], -.95)
        np.testing.assert_allclose(swing_roll_schedule(cmd, st[:, ::-1], scale), -curve)
        self.assertFalse(swing_roll_schedule(cmd, st, scale * 0.).any())
        cmd[:, 21] = -1.5
        self.assertFalse(swing_roll_schedule(cmd, st, scale).any())
        with self.assertRaises(ValueError):
            swing_roll_schedule(cmd, st[:-1], scale)

    def test_ankle_common_component(self):
        from tiny_sonic.mozi_stance_control import reduce_ankle_roll, ankle_roll_weight
        action = np.zeros(19)
        ids = np.array([4, 13])
        action[ids] = [.4, .2]
        self.assertIs(reduce_ankle_roll(action, ids, 0., .65), action)
        out = reduce_ankle_roll(action, ids, 1., .65)
        np.testing.assert_allclose(out[ids], [.25, .05])
        np.testing.assert_array_equal(action[ids], [.4, .2])
        action[ids] = [-.3, .3]
        np.testing.assert_array_equal(reduce_ankle_roll(action, ids, 1., .65), action)
        cmd = np.zeros((40, 34))
        for speed, turn, expected in ((.15, 0., 1.), (-.2, 0., 0.), (.2, -1.5, 0.)):
            cmd[:, 19], cmd[:, 21] = speed, turn
            np.testing.assert_allclose(ankle_roll_weight(cmd, np.ones(40)), expected)
        np.testing.assert_array_equal(ankle_roll_weight(cmd, np.zeros(40)), 0.)
        with self.assertRaises(ValueError):
            ankle_roll_weight(cmd, np.ones(39))

    def test_static_heading_is_relative_and_bounded(self):
        from tiny_sonic.mozi_stance_control import still_heading_feedback
        ids = np.array([3, 15])
        action = np.zeros(19)
        for degrees in (0., 179., -179.):
            a = np.radians(degrees + np.array([0., 14., -14.]))
            axes = np.column_stack((np.cos(a), np.sin(a)))
            out, _ = still_heading_feedback(action, ids, axes[0], axes[1:], .65)
            np.testing.assert_allclose(out[ids], np.radians([-5., 5.]))
            self.assertEqual(np.count_nonzero(out), 2)
            np.testing.assert_array_equal(action, 0.)
            out, _ = still_heading_feedback(action, ids, axes[0], axes[1:], .005)
            np.testing.assert_allclose(out[ids], [-.005, .005])
        prior = np.radians([1., -1.])
        a = np.radians([3., -3.])
        feet = np.column_stack((np.cos(a), np.sin(a)))
        output, current = still_heading_feedback(action, ids, [1., 0.], feet, .65, prior)
        np.testing.assert_allclose(current, a)
        correction = 4.5
        np.testing.assert_allclose(output[ids], np.radians([-correction, correction]))
        a = np.radians([.4, -.4])
        feet = np.column_stack((np.cos(a), np.sin(a)))
        np.testing.assert_array_equal(still_heading_feedback(action, ids, [1., 0.], feet, .65)[0], action)

    def test_ankle_feedback(self):
        from tiny_sonic.mozi_stance_control import ankle_feedback, ankle_schedule
        cmd = np.zeros((60, 34))
        cmd[:, 19] = .22
        scale = np.ones(len(cmd))
        plan = ankle_schedule(cmd, scale)
        state = 0.
        for _ in range(200):
            state, bias = ankle_feedback(state, plan[0], -.5)
        self.assertAlmostEqual(bias, -.0375)
        self.assertGreater(ankle_feedback(0., plan[0], .6)[1], 0.)
        self.assertEqual(ankle_feedback(0., plan[0], plan[0, 1])[1], 0.)
        self.assertEqual(ankle_feedback(state, ankle_schedule(cmd, scale * 0.)[0], 0.)[1], 0.)
        cmd[:, 21] = -1.2
        self.assertFalse(ankle_schedule(cmd, scale)[:, 0].any())
        cmd[:, 19], cmd[:, 21] = -.2, 0.
        self.assertFalse(ankle_schedule(cmd, scale)[:, 0].any())
        with self.assertRaises(ValueError):
            ankle_schedule(cmd, scale[:-1])

    def test_alternating_yaw(self):
        st = np.tile(np.repeat([[1, 0], [0, 1]], 24, axis=0), (5, 1))
        cmd = np.zeros((len(st), 34))
        scale = np.ones(len(st))
        self.assertFalse(yaw_schedule(cmd, st, scale).any())
        cmd[:, 19] = .22
        a = yaw_schedule(cmd, st, scale)
        self.assertGreater(abs(a).max(), .06)
        self.assertLessEqual(abs(a).max(), .14)
        np.testing.assert_allclose(yaw_schedule(cmd, st[:, ::-1], scale), -a)
        self.assertFalse(yaw_schedule(cmd, np.ones_like(st), scale).any())
        self.assertFalse(yaw_schedule(cmd, st, scale * 0.).any())
        cmd[:, 21] = -1.25
        self.assertFalse(yaw_schedule(cmd, st, scale).any())
        with self.assertRaises(ValueError):
            yaw_schedule(cmd, st[:-1], scale)

    def test_quiet_and_short_pause(self):
        st = np.ones((110, 2), bool)
        vel = np.zeros((110, 6))
        scale, shift = stance_schedule(vel, st)
        self.assertFalse(scale.any() or shift.any())
        vel[:30, 0] = vel[45:55, 0] = vel[-10:, 0] = .2
        scale, shift = stance_schedule(vel, st)
        self.assertTrue((scale[:55] == 1.).all())
        self.assertTrue((np.diff(scale[54:61]) < 0.).all())
        self.assertTrue((scale[60:95] == 0.).all())
        self.assertTrue((scale[100:] == 1.).all())
        self.assertFalse(shift.any())

    def test_preview_and_mirror(self):
        st = np.ones((120, 2), bool)
        st[34:56, 1] = False
        st[60:84, 0] = False
        vel = np.zeros((120, 6))
        scale, shift = stance_schedule(vel, st, 3)
        rev, opposite = stance_schedule(vel, st[:, ::-1], 3)
        np.testing.assert_allclose(scale, rev)
        np.testing.assert_allclose(shift, -opposite)
        self.assertTrue(np.all(shift[scale < 1.] == 0.))
        self.assertGreater(np.max(shift), 0.)
        self.assertLess(np.min(shift), 0.)
        self.assertLessEqual(abs(shift).max(), .12)
        with self.assertRaises(ValueError):
            stance_schedule(vel, st, 7)

    def test_action_does_not_change_policy_buffer(self):
        legs = np.arange(7, 19).reshape(2, 6)
        schedule = (legs, np.array([0., 1., 1.]), np.array([0., 0., .10]), None)
        action = np.full(19, .60, dtype=np.float32)
        work = apply_stance_control(action, schedule, 0, .65)
        np.testing.assert_allclose(work[:7], .60)
        np.testing.assert_allclose(work[7:], 0.)
        self.assertIs(action, apply_stance_control(action, schedule, 1, .65))
        moving = apply_stance_control(action, schedule, 2, .65)
        np.testing.assert_allclose(moving[legs[:, 1]], .65)
        np.testing.assert_allclose(moving[legs[:, 5]], .50)
        np.testing.assert_allclose(moving[:7], .60)
        np.testing.assert_allclose(action, .60)

    def test_stop_preview_only_before_quiet_double_support(self):
        st = np.ones((60, 2), bool)
        st[12, 0] = False
        vel = np.zeros((60, 6))
        vel[:20, 0] = .2
        yaw = np.arange(60)[:, None] * np.array([.02, -.02])
        scale, feed = stop_schedule(vel, st, yaw)
        self.assertFalse(feed[:13].any() or feed[20:].any())
        self.assertTrue((scale[:14] == 1.).all())
        np.testing.assert_allclose(feed[15], [.06, -.06])
        np.testing.assert_allclose(feed[19], [.02, -.02])
        np.testing.assert_allclose(scale[20:], 0.)
        legs = np.arange(7, 19).reshape(2, 6)
        a = apply_stance_control(np.zeros(19), (legs, scale, np.zeros(60), feed), 15, .65)
        np.testing.assert_allclose(a[legs[:, 2]], [.06, -.06])
        self.assertEqual(np.count_nonzero(a), 2)
