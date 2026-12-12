"""检查前后摆幅补偿、后脚推蹬与静站隔离。"""
import unittest
import numpy as np

from tiny_sonic.mozi_stride_targets import stride_changes


class StrideTargetsTests(unittest.TestCase):
    def setUp(self):
        self.q = np.zeros((80, 2, 6))
        self.q[:, :, 0] = [.25, -.25]
        self.st = np.ones((80, 2), dtype=bool)
        self.st[35:60, 0] = False
        self.gate = np.ones(80)

    def test_symmetric_and_only_lost_amplitude(self):
        hip, toe = stride_changes(1.4 * self.q, self.q, self.st, self.gate, .5, 0.)
        np.testing.assert_allclose(hip[:, 0], .05)
        np.testing.assert_allclose(hip.sum(1), 0.)
        self.assertFalse(toe.any())
        smaller, _ = stride_changes(.8 * self.q, self.q, self.st, self.gate, 1., 0.)
        self.assertFalse(smaller.any())

    def test_toe_off_on_trailing_side(self):
        _, toe = stride_changes(self.q, self.q, self.st, self.gate, 0., .12)
        self.assertEqual(np.argmax(toe[:, 0]), 33)
        self.assertAlmostEqual(toe[33, 0], .12)
        self.assertFalse(toe[:, 1].any() or toe[:25].any() or toe[40:].any())
        _, mirrored = stride_changes(self.q[:, ::-1], self.q[:, ::-1], self.st[:, ::-1], self.gate, 0., .12)
        np.testing.assert_array_equal(mirrored[:, ::-1], toe)
        _, ahead = stride_changes(-self.q, -self.q, self.st, self.gate, 0., .12)
        self.assertFalse(ahead.any())

    def test_gate_and_bounds(self):
        hip, toe = stride_changes(1.5 * self.q, self.q, self.st, self.gate * 0., 1., .15)
        self.assertFalse(hip.any() or toe.any())
        with self.assertRaises(ValueError):
            stride_changes(self.q, self.q, self.st, self.gate, 1.1, .12)

    def test_still_turn_and_forward(self):
        import os
        from pathlib import Path
        from tiny_sonic.mozi import position_scene
        from tiny_sonic.mozi_stance_heading import leg_axes
        from tiny_sonic.mozi_stride_targets import stride_targets
        from tiny_sonic.upstream import ROOT

        up = Path(os.environ.get("MOZI_UPSTREAM", ROOT / ".upstream/mozi_rl"))
        if not up.exists():
            self.skipTest("未安装 MOZI 模型")
        model = position_scene(up.resolve()).compile()
        axes = leg_axes(model)
        q = np.tile(model.qpos0, (80, 1))
        original = q.copy()
        original[:, axes[:, 0]] += [.16, -.16]
        before = q.copy()
        vel = np.zeros((80, model.nv))
        st = np.ones((80, 2), dtype=bool)

        def run():
            return stride_targets(model, original, q, vel, st, restore=.45, push=.12)

        np.testing.assert_array_equal(run(), q)
        vel[:, 0] = .25
        vel[:, 5] = 1.5
        np.testing.assert_array_equal(run(), q)
        vel[:, 5] = 0.
        moved = run()
        np.testing.assert_array_equal(q, before)
        np.testing.assert_array_equal(moved[:, :7], q[:, :7])
        np.testing.assert_array_equal(moved[:, axes[:, 2]], q[:, axes[:, 2]])
        self.assertGreater(np.max(abs(moved - q)), .05)
        original[0, 0] += .01
        with self.assertRaises(ValueError):
            run()
