"""分步转身的几何、载荷时序与复位隔离检查。"""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tiny_sonic.mozi import position_scene
from tiny_sonic.mozi_step_turn import footsteps, windows, TransferGate, prepare_step_turn


class StepTurnTest(unittest.TestCase):
    def test_alternating_turn(self):
        yaw = np.linspace(2.9, 2.9+np.pi/2, 101)
        center = np.zeros((len(yaw), 2))
        feet, angles, swing = footsteps(center, yaw)
        self.assertGreaterEqual(len(list(windows(yaw))), 1)
        self.assertEqual(len(list(windows(yaw*0))), 0)
        self.assertTrue(np.all((swing == 0).any(axis=1)))
        self.assertTrue(np.all(np.linalg.norm(feet[:, 0]-feet[:, 1], axis=1) > .085))
        steps = np.where((swing[1:] > 0) & (swing[:-1] == 0))[1]
        self.assertGreaterEqual(len(steps), 4)
        self.assertTrue(np.all(steps[1:] != steps[:-1]))
        held = (swing[1:] == 0) & (swing[:-1] == 0)
        np.testing.assert_allclose(np.diff(angles,axis=0)[held],0.,atol=1e-8)
        _, mirrored, other = footsteps(center, -yaw)
        np.testing.assert_allclose(mirrored[:, ::-1],-angles)
        np.testing.assert_allclose(other[:, ::-1],swing)

    def test_confirmation_timeout_and_reset(self):
        gate = TransferGate()
        foot = np.array([.2, 0])
        ready = np.array([.1,.7])
        self.assertLess(gate.update(5, foot, ready), 1.)
        self.assertLess(gate.update(5, foot, ready), 1.)
        self.assertEqual(gate.update(6, foot, ready), 1.)
        self.assertEqual(gate.confirmed, 1)
        self.assertEqual(gate.update(7, foot*0, ready), 1.)
        vals = [gate.update(t,foot[::-1],np.array([np.nan, .8])) for t in range(8,13)]
        self.assertTrue(np.all(np.diff(vals) > 0))
        self.assertEqual(vals[-1], 1.)
        self.assertEqual(gate.expired, 1)

    def test_reference_isolation(self):
        root = Path(os.environ.get("MOZI_UPSTREAM",Path(__file__).resolve().parents[1]/".upstream/mozi_rl"))
        if not root.is_dir():
            self.skipTest("需要 MOZI 模型")
        m = position_scene(root).compile()
        scene = SimpleNamespace(model=m, floor=m.geom("floor").id,
                                sites=[m.site(s+"_foot").id for s in ("right","left")],
                                trunk=m.body("trunk").id, qids=m.jnt_qposadr[m.actuator_trnid[:,0]])
        n = 120
        q = np.tile(m.qpos0, (n, 1))
        q[:, 2] = .201
        for side, sign in (("right",-1), ("left",1)):
            q[:, m.joint(side+"_shoulder_roll").qposadr.item()] = sign*1.4
            q[:, m.joint(side+"_shoulder_pitch").qposadr.item()] = -1.7
            q[:, m.joint(side+"_hip_pitch").qposadr.item()] = -.16
            q[:, m.joint(side+"_knee").qposadr.item()] = .32
            q[:, m.joint(side+"_ankle_pitch").qposadr.item()] = -.16
        q[:, [4,5,6,3]] = Rotation.from_euler("z", np.linspace(0,1.57,n)[:,None]).as_quat()
        clip = SimpleNamespace(control_pose=q.copy(), control_command=np.zeros((n,34)),stance=np.ones((n,2),bool))
        stats = prepare_step_turn(scene,clip)
        self.assertGreater(stats["steps"], 1)
        np.testing.assert_array_equal(q,clip.control_pose)
        self.assertTrue(np.all(clip.stance))
        self.assertFalse(clip.control_command.any())
        plan = clip.step_turn
        np.testing.assert_array_equal(plan.pose[[0,-1]],q[[0,-1]])
        np.testing.assert_array_equal(plan.pose[:,:7],q[:,:7])
        np.testing.assert_array_equal(plan.command[:,31:33],plan.stance)
        self.assertLessEqual(np.max(abs(np.diff(plan.pose[:,7:], axis=0)))*50, 11.0001)
