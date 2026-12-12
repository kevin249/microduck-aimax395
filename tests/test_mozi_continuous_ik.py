"""检查联合求解的边界、支撑切换与坐标变换。"""
import unittest
import numpy as np

from tiny_sonic.mozi_continuous_ik import continuous_path, preview_velocity


class ContinuousTest(unittest.TestCase):
    def setUp(self):
        self.xy = np.column_stack([np.arange(18) * .01, np.zeros(18)])
        self.feet = np.zeros((18, 2, 2))
        self.st = np.ones((18, 2), bool)

    def solve(self, grip=60):
        return continuous_path(self.xy, self.feet, self.st, smooth=256, grip=grip)

    def test_constant(self):
        path, delta = self.solve()
        np.testing.assert_allclose(path, self.xy, atol=1e-12)
        np.testing.assert_allclose(delta, 0., atol=1e-12)
        np.testing.assert_allclose(preview_velocity(path)[:, 0], .5)

    def test_endpoints(self):
        self.xy[9] += .02
        path, _ = self.solve()
        np.testing.assert_array_equal(path[[0, -1]], self.xy[[0, -1]])
        self.assertLess(np.linalg.norm(np.diff(path, n=2, axis=0)),
                        .1 * np.linalg.norm(np.diff(self.xy, n=2, axis=0)))

    def test_grip(self):
        self.feet[9:, :, 0] += .01
        self.st[8:10, 1] = False
        path, delta = self.solve()
        self.feet[8:10, 1] += .2
        p, d = self.solve()
        np.testing.assert_array_equal(p, path)
        np.testing.assert_array_equal(d, delta)
        fixed = self.feet[:, 0] + path - self.xy + delta[:, 0]
        self.assertLess(np.linalg.norm(np.diff(fixed, axis=0)), .01)
        _, off = self.solve(0)
        np.testing.assert_allclose(off, 0., atol=1e-12)

    def test_coordinates(self):
        self.xy[8] += .02
        self.feet[9:, 1] += .01
        path, delta = self.solve()
        self.xy = 5. - self.xy[:, ::-1]
        self.feet = 5. - self.feet[:, ::-1, ::-1]
        p, d = self.solve()
        np.testing.assert_allclose(p, 5. - path[:, ::-1], atol=1e-12)
        np.testing.assert_allclose(d, -delta[:, ::-1, ::-1], atol=1e-12)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            self.solve(-1)
        self.st[6] = False
        with self.assertRaises(ValueError):
            self.solve()
        with self.assertRaises(ValueError):
            preview_velocity(self.xy[:2])

    def test_separate_score(self):
        import hashlib
        import sys
        from dataclasses import make_dataclass
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch
        from tiny_sonic.mozi_sole_targets import attach, digest
        clip_type = make_dataclass("Clip", ["name", "qpos", "qvel", "local_command"])
        targets = np.zeros((18, 26))
        targets[:, :2] = self.xy
        clip = clip_type("test", targets.copy(), np.zeros((18, 25)), np.ones((18, 34)))
        fake = SimpleNamespace(build_local_commands=lambda _, c: c.qvel.copy())
        with TemporaryDirectory() as folder, patch.dict(sys.modules, {"tiny_sonic.mozi_mocap_train": fake}):
            root = Path(folder)
            refs = root / "refs"
            refs.mkdir()
            path = root / "test.npz"
            src = refs / path.name
            np.savez(src, qpos=targets)
            params = dict(targets=targets, source=digest(src))
            np.savez(path, **params)
            sha = hashlib.sha256(path.name.encode() + targets.tobytes())
            self.assertEqual(attach(root, refs, [clip], None), sha.hexdigest())
            np.testing.assert_array_equal(clip.control_command, clip.qvel)
            np.savez(path, preview_xy=self.xy, **params)
            sha.update(self.xy.tobytes())
            self.assertEqual(attach(root, refs, [clip], None, reset_from_targets=True), sha.hexdigest())
            np.testing.assert_allclose(clip.control_command[:, 0], .5)
            np.testing.assert_array_equal(clip.qvel, 0.)
            np.testing.assert_array_equal(clip.local_command, 1.)
            np.testing.assert_array_equal(clip.qpos, targets)
            np.savez(path, preview_xy=self.xy + 1, **params)
            with self.assertRaises(ValueError):
                attach(root, refs, [clip], None)
