"""验证转身时的支撑锁向、摆动过渡和轨迹边界。"""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from tiny_sonic.mozi import position_scene
from tiny_sonic.mozi_turn_reference import stance_headings, turn_targets


class TurnReferenceTest(unittest.TestCase):
    def test_stance_and_swing(self):
        yaw = np.column_stack(([0., .1, .9, .3, .7, .9], np.arange(6.)))
        held = np.ones((6, 2), dtype=int)
        held[2:4, 0] = 0
        plan = stance_headings(yaw, held)
        np.testing.assert_allclose(plan[:, 1], 0.)
        np.testing.assert_allclose(plan[[0, 1, 4, 5], 0], [0., 0., .8, .8])
        self.assertTrue(np.all(np.diff(plan[1:5, 0]) > 0))
        np.testing.assert_allclose(stance_headings(yaw, held.astype(bool)), plan)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            stance_headings([[0., np.nan]], [[1, 0]])
        with self.assertRaises(ValueError):
            stance_headings([[0., .1]], [[1, 2]])

    def test_window(self):
        root = Path(os.environ.get("MOZI_UPSTREAM", Path(__file__).resolve().parents[1]/".upstream/mozi_rl"))
        if not root.is_dir():
            self.skipTest("本地未安装 MOZI 模型")
        m = position_scene(root).compile()
        sides = ("right", "left")
        scene = SimpleNamespace(model=m, floor=m.geom("floor").id,
                                feet=[m.geom(f"{s}_foot_collision_1").id for s in sides],
                                sites=[m.site(f"{s}_foot").id for s in sides])
        q = np.tile(m.qpos0, (80, 1))
        q[:, 2] = .3
        held = np.ones((80, 2), dtype=bool)
        flat, stats = turn_targets(scene, q, held)
        self.assertFalse(stats["applied"])
        np.testing.assert_array_equal(flat, q)
        q[:, m.joint("right_hip_yaw").qposadr.item()] += .05*np.sin(np.linspace(0, np.pi, 80))
        original = q.copy()
        path, stats = turn_targets(scene, q, held)
        self.assertTrue(stats["applied"], stats)
        np.testing.assert_array_equal(q, original)
        np.testing.assert_array_equal(path[[0, -1]], q[[0, -1]])
        np.testing.assert_array_equal(path[:, :7], q[:, :7])
        self.assertLess(stats["after_deg"], stats["before_deg"])
        with self.assertRaises(ValueError):
            turn_targets(scene, q, held, speed=.001)
        held[2] = False
        with self.assertRaises(ValueError):
            turn_targets(scene, q, held)
