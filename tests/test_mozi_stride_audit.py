"""防止左右脚方向或提前滞后的符号被反转。"""
import unittest
import numpy as np

from tiny_sonic.mozi_stride_audit import landing_spacing, spacing_lag, contact_motion, support_progress


class StrideAuditTests(unittest.TestCase):
    def test_capture_edge_and_swing_foot(self):
        from tiny_sonic.mozi_stride_audit import capture_margins
        feet = [np.array([[.01, .1, 0.], [.05, .1, 0.]]), np.array([[.12, -.1, .02]])]
        # 高度 0.0981 米时，捕获点在质心前 0.1 米。
        args = ([0., 0., .0981], [1., 0.], feet)
        np.testing.assert_allclose(capture_margins(*args, [1, 0]), [.02, -.05])
        np.testing.assert_allclose(capture_margins(*args, [1, 1]), [.02, .02])
        rotated = [np.column_stack((-p[:, 1], p[:, 0], p[:, 2])) for p in feet]
        np.testing.assert_allclose(capture_margins(args[0], [0., 1.], rotated, [1, 0]), [.02, -.05])

    def test_capture_margin_invalid_or_stationary(self):
        from tiny_sonic.mozi_stride_audit import capture_margins
        feet = np.zeros((2, 1, 3))
        self.assertIsNone(capture_margins([0., 0., .2], [0., 0.], feet, [1, 0]))
        for s in ([0, 0], [2, 1]):
            with self.assertRaises(ValueError):
                capture_margins([0., 0., .2], [0., 1.], feet, s)
        feet[0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            capture_margins([0., 0., .2], [0., 1.], feet, [1, 1])

    def test_travel_fixed_support_and_free_step(self):
        from tiny_sonic.mozi_stride_audit import travel_components
        pos = np.array([[0, 0], [.1, 0], [.2, 0]])
        feet = np.zeros((3, 2, 2))
        feet[:, 1, 0] = [0., .3, .9]
        axis = np.tile([2., 0.], (3, 1))
        v = travel_components(pos, feet, axis, [[1., 0.], [0., 0.]], [1., 0.])
        self.assertAlmostEqual(v["fore_aft_m"], .1)
        self.assertAlmostEqual(v["foot_motion_m"], 0.)
        self.assertAlmostEqual(v["low_load_m"], .1)
        self.assertAlmostEqual(v["along_m"], .2)

    def test_travel_turn_and_translation(self):
        from tiny_sonic.mozi_stride_audit import travel_components
        rng = np.random.default_rng(341)
        pos, feet, axis = (rng.normal(size=shape) for shape in ((37, 2), (37, 2, 2), (37, 2)))
        load = rng.random((36, 2))
        load[::4] = 0.
        v = travel_components(pos, feet, axis, load, [1., 3.])
        w = travel_components(pos + 7., feet + 7., axis, load, [2., 6.])
        self.assertAlmostEqual(sum(value for key, value in v.items() if key != "along_m"), v["along_m"])
        for key in w:
            self.assertAlmostEqual(v[key], w[key])
        for bad in [load[:-1], -load, load * np.nan]:
            with self.assertRaises(ValueError):
                travel_components(pos, feet, axis, bad, [1., 3.])

    def test_turn_with_fixed_feet(self):
        from tiny_sonic.mozi_stride_audit import travel_components
        v = travel_components([[-1., 0.], [0., -1.]], np.zeros((2, 2, 2)),
                              [[1., 0.], [0., 1.]], [[.4, .6]], [1., 0.])
        self.assertAlmostEqual(v["rotation_m"], 1.)
        self.assertAlmostEqual(v["fore_aft_m"], 0.)
        self.assertAlmostEqual(v["lateral_m"], 0.)

    def test_swing_loads_align_after_reset_and_average_substeps(self):
        from tiny_sonic.mozi_stride_audit import swing_loads
        st = np.ones((30, 2), dtype=int)
        st[1:9, 0] = st[13:21, 1] = 0
        w = np.zeros((29, 5, 2))
        w[1, :, 0] = 5.  # 中段前一个周期，不能计入
        w[2, 0, 0] = 1.  # 均值正好 0.2，不超限
        w[5, :, 0] = .4
        w[14:18, :, 1] = .3
        x = np.zeros(30)
        x[[9, 21]] = [.07, -.09]
        a, b = swing_loads(st, w, x)
        self.assertAlmostEqual(a["mid_load"], .15)
        self.assertEqual((a["loaded_fraction"], b["loaded_fraction"]), (.25, 1.))
        self.assertEqual((a["landing_spacing_m"], b["landing_spacing_m"]), (.07, .09))
        st[0, 0] = 0
        self.assertEqual(swing_loads(st, w, x, margin=9), [])
        with self.assertRaises(ValueError):
            swing_loads(st, w[1:], x)
        w[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            swing_loads(st, w, x)

    def test_landing_speeds(self):
        from tiny_sonic.mozi_stride_audit import landing_speeds
        st = np.ones((80, 2), dtype=int)
        st[:15, 1] = st[20:30, 0] = st[42:55, 1] = st[60:64, 0] = 0
        vel = np.c_[np.ones(80), np.arange(80) * .01]
        t, side, before, after = landing_speeds(st, vel, [0., -2.])
        np.testing.assert_array_equal(t, [30, 55])
        np.testing.assert_array_equal(side, [0, 1])
        np.testing.assert_allclose(before, [-.25, -.50])
        np.testing.assert_allclose(after, [-.35, -.60])
        self.assertEqual(len(landing_speeds(np.ones_like(st), vel, [1., 0.])[0]), 0)
        with self.assertRaises(ValueError):
            landing_speeds(st, vel, [0., 0.])
        with self.assertRaises(ValueError):
            landing_speeds(st, vel, [1., 0.], offset=2, radius=2)

    def test_forward_components(self):
        root = np.array([[0., 0.], [.2, 0.], [.5, 0.], [.6, 0.]])
        feet = np.zeros((4, 2, 2))
        feet[:, :, 0] = [[0., 0.], [.1, .4], [.55, .4], [.65, .5]]
        stance = [[1, 1], [1, 0], [0, 1], [1, 1]]
        loads = [[.75, .25], [.03, .8], [.07, .09]]
        a = support_progress(root, feet, [2., 0.], stance, loads)
        self.assertAlmostEqual(a["forward"], .6)
        self.assertAlmostEqual(a["planned"], .4)
        self.assertAlmostEqual(a["loaded"], .325)
        self.assertAlmostEqual(a["center"], .175)
        self.assertAlmostEqual(a["unloaded"], .1)
        self.assertAlmostEqual(a["forward"], a["loaded"] + a["center"] + a["unloaded"])
        with self.assertRaises(ValueError):
            support_progress(root, feet, [0., 0.], stance, loads)
        with self.assertRaises(ValueError):
            support_progress(root, feet, [1., 0.], stance, loads[1:])

    def test_rolling_is_not_sliding(self):
        import mujoco as mj
        model = mj.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <geom type="plane" size="1 1 .01"/>
          <body pos="0 0 .099"><freejoint/><geom type="sphere" size=".1"/><site/></body>
        </worldbody></mujoco>""")
        d = mj.MjData(model)
        d.qvel[0] = .2
        mj.mj_forward(model, d)
        slide = contact_motion(model, d, [1], 0, [0])[0]
        self.assertGreater(slide[0], 0.)
        self.assertAlmostEqual(slide[3], .2)
        d.qvel[4] = .2 / (d.qpos[2] - d.contact[0].pos[2])
        mj.mj_forward(model, d)
        roll = contact_motion(model, d, [1], 0, [0])[0]
        self.assertGreater(roll[0], 0.)
        self.assertAlmostEqual(roll[3], 0.)
        self.assertAlmostEqual(roll[4], .2)
        d.qpos[2] = .2
        mj.mj_forward(model, d)
        self.assertFalse(contact_motion(model, d, [1], 0, [0])[0, :4].any())

    def test_signed_landings(self):
        stance = np.array([[0, 1], [1, 1], [1, 0], [1, 1]])
        distance = np.array([0., .13, .1, -.11])
        for st, x in ((stance, distance), (stance[:, ::-1], -distance)):
            np.testing.assert_allclose(landing_spacing(st, x), [.13, .11])
        self.assertFalse(landing_spacing(np.ones_like(stance), distance).size)
        with self.assertRaises(ValueError):
            landing_spacing(stance[:-1], distance)

    def test_lag_uses_same_overlap(self):
        x = np.random.default_rng(7).normal(size=201)
        for delay in (-5, 0, 3):
            lag, similarity = spacing_lag(x, .8 * np.roll(x, delay) + .03)
            self.assertEqual(lag, delay)
            self.assertAlmostEqual(similarity, 1.)
        self.assertIsNone(spacing_lag(x, np.zeros_like(x)))
        with self.assertRaises(ValueError):
            spacing_lag(x[:12], x[:12])
