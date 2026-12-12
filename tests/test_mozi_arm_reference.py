"""手臂重定向的方向约定、分支、连续性和输入检查。"""
import unittest

import numpy as np

from tiny_sonic.mozi_arm_reference import arm_directions, fit_arms


class ArmReferenceTest(unittest.TestCase):
    def setUp(self):
        self.bounds = np.array([[[-3.316, 1.745], [-3.142, 0], [-1.571, 1.571]],
                                [[-3.316, 1.745], [0, 3.142], [-1.571, 1.571]]])
        self.q = np.zeros((80, 2, 3))

    def test_directions(self):
        # 俯仰为负时手向前，正肘角使前臂指向左侧。
        p = np.pi / 2
        np.testing.assert_allclose(arm_directions(np.array([-p, 0., p])),
                                   [[1, 0, 0], [0, 1, 0]], atol=1.e-10)

    def test_limit_branch(self):
        self.q[:, 0] = [-3.316, -2.75, -.46]
        source = self.q.copy()
        goal = arm_directions(self.q)
        goal[:, 0] = [[.461, .326, -.825], [.509, .722, -.469]]
        result = fit_arms(self.q, goal, self.bounds)
        self.assertTrue((result[:, 0, 0] > -1.).all())
        self.assertTrue((result[:, 0, 2] > .6).all())
        np.testing.assert_array_equal(self.q, source)
        np.testing.assert_allclose(result[:, 1], 0., atol=1.e-10)

    def test_speed_and_range(self):
        self.q[40:] = [[1.7, -1., -1.5], [-2., .9, 1.]]
        goal = arm_directions(self.q)
        result = fit_arms(self.q, goal, self.bounds, speed=4.)
        self.assertLessEqual(abs(np.diff(result, axis=0)).max(), .0800001)
        self.assertTrue((result >= self.bounds[..., 0]).all())
        self.assertTrue((result <= self.bounds[..., 1]).all())
        self.assertLess(np.linalg.norm(arm_directions(result[-1]) - goal[-1]), .05)

    def test_arm_contacts_and_unmodified_legs(self):
        import os
        from pathlib import Path
        from types import SimpleNamespace
        from tiny_sonic.mozi import position_scene
        from tiny_sonic.mozi_arm_reference import arm_targets, groups, scan
        from tiny_sonic.upstream import ROOT, pinned

        root = Path(os.environ.get("MOZI_UPSTREAM", ROOT / ".upstream/mozi_rl"))
        if not root.is_dir():
            self.skipTest("需要 MOZI 模型")
        model = position_scene(pinned("mozi_rl", root)).compile()
        joints = model.actuator_trnid[:, 0]
        lo, hi = model.jnt_range[joints].T
        scene = SimpleNamespace(model=model, qids=model.jnt_qposadr[joints], lower=lo,
                                upper=hi, support_geoms=[model.geom("floor").id])
        ids = model.jnt_qposadr[np.stack(groups(scene)[:2])]
        poses = np.tile(model.qpos0, (len(self.q), 1))
        self.q[:] = [[-.6, 0., 1.4], [-.6, 0., -1.4]]
        poses[:, ids] = self.q
        goal = arm_directions(self.q)
        self.assertTrue(scan(scene, poses)[:, :2].any())
        with self.assertRaises(ValueError):
            arm_targets(scene, poses, goal, passes=0)
        result = arm_targets(scene, poses, goal)
        self.assertFalse(scan(scene, result)[:, :2].any())
        other = np.setdiff1d(np.arange(model.nq), ids)
        np.testing.assert_array_equal(result[:, other], poses[:, other])
        np.testing.assert_array_equal(poses[:, ids], self.q)

    def test_invalid(self):
        goal = arm_directions(self.q)
        for arg in [goal[1:], goal * np.nan, goal * 0.]:
            with self.assertRaises(ValueError):
                fit_arms(self.q, arg, self.bounds)
        with self.assertRaises(ValueError):
            fit_arms(self.q, goal, self.bounds, speed=0.)
