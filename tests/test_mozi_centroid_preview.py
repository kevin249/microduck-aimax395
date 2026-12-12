"""动力学筛查与质心速度预览的约束和单位。"""
import unittest
from types import SimpleNamespace

import numpy as np

from tiny_sonic.mozi_centroid_preview import centroid_preview, dynamics_samples, preview_command


class CentroidPreviewTest(unittest.TestCase):
    def setUp(self):
        self.n = 31
        self.com = np.tile([0., 0., .18], (self.n, 1))
        self.slip = np.zeros((self.n, 2, 2))
        self.stance = np.ones((self.n, 2), dtype=bool)

    def test_stationary_and_short(self):
        for n in (3, 4, 5, self.n):
            shift = centroid_preview(self.com[:n], self.slip[:n], self.stance[:n])
            np.testing.assert_array_equal(shift, 0.)

    def test_acceleration_and_mask(self):
        t = np.arange(self.n) / 50.
        self.com[:, 0] = 4. * t**2
        self.stance[8:, 0] = False
        a = dynamics_samples(self.com, self.slip, self.stance)
        np.testing.assert_allclose(a["planar"], 8.)
        self.assertTrue(a["excess"].all())
        np.testing.assert_array_equal(np.flatnonzero(a["change"]), [6, 7])
        self.assertFalse(a["loaded"][6:, 0].any())
        self.assertTrue(a["loaded"][:, 1].all())
        self.com[:, 2] = 2. - 5. * t**2
        self.assertTrue(dynamics_samples(self.com, self.slip, self.stance)["tensile"].all())

    def test_fixed_ends_and_rotation(self):
        self.com[13:, 0] = .045
        self.slip[12:14, :, 0] = 1.125
        q = self.com.copy()
        u = centroid_preview(q, self.slip, self.stance)
        np.testing.assert_array_equal(q, self.com)
        np.testing.assert_array_equal(u[[0, -1]], 0.)
        self.assertLess(np.linalg.norm(np.diff(q[:, :2] + u, 2, axis=0)), .01)
        rot = np.array([[0., 1.], [-1., 0.]])
        q[:, :2] = q[:, :2] @ rot
        np.testing.assert_allclose(centroid_preview(q, self.slip @ rot, self.stance), u @ rot, atol=1.e-10)

    def test_velocity_only_and_no_stacking(self):
        command = np.zeros((self.n, 34), np.float32)
        poses = np.zeros((self.n, 26))
        poses[:, 3] = 1.
        clip = SimpleNamespace(stance=self.stance, control_pose=poses,
                               control_command=command, local_command=command.copy())
        self.com[16:, 0] = .02
        def apply():
            return preview_command(clip, None, smooth=120., grip=12., geometry=(self.com, self.slip))
        result = apply()
        self.assertGreater(abs(result[:, 19]).max(), .01)
        np.testing.assert_array_equal(np.delete(result, 19, axis=1), 0.)
        np.testing.assert_array_equal(command, 0.)
        clip.control_command = result
        with self.assertRaises(ValueError):
            apply()

    def test_no_airborne_constraints(self):
        self.stance[:, 1] = False
        self.slip[:, 1] = 1.
        np.testing.assert_array_equal(centroid_preview(self.com, self.slip, self.stance), 0.)
        self.stance[4, 0] = False
        with self.assertRaises(ValueError):
            centroid_preview(self.com, self.slip, self.stance)
