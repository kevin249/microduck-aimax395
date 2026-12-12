"""摆腿接触时序分类回归。"""
import unittest
import numpy as np

from tiny_sonic.mozi_swing_audit import swing_contacts, height_components


class SwingAuditTests(unittest.TestCase):
    def test_height_components(self):
        import os
        from pathlib import Path
        import mujoco as mj
        from scipy.spatial.transform import Rotation
        from tiny_sonic.mozi import position_scene
        from tiny_sonic.mozi_stance_heading import leg_axes
        from tiny_sonic.upstream import ROOT
        up = Path(os.environ.get("MOZI_UPSTREAM", ROOT / ".upstream/mozi_rl"))
        if not up.exists():
            self.skipTest("未安装 MOZI 模型")
        model = position_scene(up.resolve()).compile()
        data = mj.MjData(model)
        for side, name in enumerate(("right", "left")):
            axes = leg_axes(model)[side]
            site = model.site(name + "_foot").id
            a = model.qpos0.copy()
            b = a.copy()
            b[3:7] = Rotation.from_euler("z", 1.3).as_quat()[[3, 0, 1, 2]]
            self.assertAlmostEqual(sum(height_components(model, data, site, axes, a, b).values()), 0.)
            b[2] -= .007
            b[3:7] = Rotation.from_euler("ZYX", [1.2, -.14, .1]).as_quat()[[3, 0, 1, 2]]
            b[axes] += [.05, -.02, .08, .1, -.15, .04]
            parts = height_components(model, data, site, axes, a, b)
            self.assertAlmostEqual(parts["root"], -7.)
            z = []
            for q in (a, b):
                data.qpos[:] = q
                mj.mj_kinematics(model, data)
                z.append(data.site_xpos[site, 2])
            self.assertAlmostEqual(sum(parts.values()), (z[1] - z[0]) * 1000)
            rev = height_components(model, data, site, axes, b, a)
            for key, val in parts.items():
                self.assertAlmostEqual(val, -rev[key])

    def test_boundaries_and_nonoverlap(self):
        ref = np.ones((50, 2), bool)
        ref[:9, 0] = ref[40:, 1] = False
        ref[10:24, 0] = ref[24:38, 1] = False
        measured = np.ones_like(ref)
        measured[12:15, 0] = measured[17:21, 0] = False
        audit = swing_contacts(ref, measured, smooth=1)
        self.assertEqual(audit["swings"], 2)
        self.assertEqual(audit["totals"], dict(frames=28, late_liftoff=2, early_landing=3,
                                                recontact=2, never_lifted=14, unexpected=21,
                                                raw_unexpected=21))

    def test_filter_and_validation(self):
        ref = np.ones((40, 2), bool)
        ref[5:35, 0] = False
        actual = ref.copy()
        actual[18, 0] = True
        r = swing_contacts(ref, actual)
        self.assertEqual(r["totals"]["unexpected"], 0)
        self.assertEqual(r["totals"]["raw_unexpected"], 1)
        self.assertTrue(actual[18, 0])
        with self.assertRaises(ValueError):
            swing_contacts(ref[:-1], actual)
        with self.assertRaises(ValueError):
            swing_contacts(ref, actual, smooth=4)
        with self.assertRaises(ValueError):
            swing_contacts(ref, np.full(ref.shape, np.nan))
