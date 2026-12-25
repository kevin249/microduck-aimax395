"""平地转身实验的承重时钟。物理和评分仍使用原片时钟。"""

import mujoco as mj
import numpy as np

from .mozi_mocap_reference import CONTROL_HZ
from .mozi_mocap_train import LocalEpisode
from .mozi_start_study import _normal_load


UNLOAD = .08
RECEIVE = .25
WAIT_TICKS = 8
STABILIZE_TICKS = 25
TURN_RATE = .25
SHIFT_M = .018


class ContactClock:
    def __init__(self, phase, wait_ticks=WAIT_TICKS):
        if wait_ticks < 1:
            raise ValueError("等待卸载的控制拍数必须为正")
        self.phase = phase
        self.wait_ticks = wait_ticks
        self.next = phase
        self.confirmed = np.zeros(2, dtype=int)
        self.active = None
        self.events = []
        self.holding = False
        self.timed_out = False
        self.timeout_tick = None
        self.shift_m = 0.

    def prepare(self, tick, stance, yaw_rates, load, enabled):
        ready = (load <= UNLOAD) & (load[::-1] >= RECEIVE)
        self.confirmed = np.where(ready, self.confirmed + 1, 0)
        self.next = min(self.phase + 1, len(stance) - 1)
        self.holding = self.timed_out
        self.shift_m = 0.
        if self.timed_out:
            self.next = self.phase
            return
        leaving = stance[self.phase] & ~stance[self.next]
        yaw_window = yaw_rates[max(0, self.phase-8):self.phase+16]
        if not (enabled and stance[self.phase].all() and leaving.sum() == 1
                and np.max(np.abs(yaw_window)) >= TURN_RATE):
            return
        foot = int(np.flatnonzero(leaving)[0])
        if self.confirmed[foot] >= 2:
            if self.active is not None:
                self.active.update(result="release", end_tick=tick, outgoing_load=float(load[foot]),
                                   receiving_load=float(load[1-foot]))
                self.active = None
            return
        if self.active is None:
            self.active = dict(start_tick=tick, phase=self.phase, foot=foot, result="waiting", end_tick=None,
                               onset_load=float(load[foot]))
            self.events.append(self.active)
        elapsed = tick - self.active["start_tick"]
        self.next = self.phase
        self.holding = True
        if elapsed >= self.wait_ticks:
            self.active.update(result="timeout", end_tick=tick, outgoing_load=float(load[foot]),
                               receiving_load=float(load[1-foot]))
            self.timed_out = True
            self.timeout_tick = tick
            return
        self.shift_m = SHIFT_M * min(1., (elapsed + 1) / WAIT_TICKS)


class ContactClockEpisode(LocalEpisode):
    """CAS 计时原型。延迟摆脚时通过关节目标移重，超时保持双支撑。"""

    def __init__(self, scene, enable_after, wait_ticks=WAIT_TICKS):
        super().__init__(scene)
        self.enable_after = enable_after
        self.wait_ticks = wait_ticks
        self.weight = self.scene.model.body_mass.sum() * abs(self.scene.model.opt.gravity[2])
        self.ik = mj.MjData(self.scene.model)

    @property
    def command_phase(self):
        return self.clock.phase

    @property
    def next_command_phase(self):
        return self.clock.next

    def reset(self, clip, start, rng=None):
        self.clock = ContactClock(start, self.wait_ticks)
        self.clock_holding = False
        self._decision_tick = None
        self._hold_pose = None
        return super().reset(clip, start, rng)

    def observation(self):
        if self._decision_tick != self.tick:
            enabled = self.enable_after is not None and self.tick >= self.enable_after
            load = _normal_load(self.scene, self) / self.weight if enabled else np.zeros(2)
            self.clock.prepare(self.tick, self.clip.stance, self.clip.local_command[:, 21], load, enabled)
            self.clock_holding = self.clock.holding
            self._hold_pose = None
            if self.clock.shift_m > 0.:
                self._hold_pose = self.shift_pose(self.clock.phase, 1 - self.clock.active["foot"])
            self._decision_tick = self.tick
        return super().observation()

    def control_pose_at(self, phase):
        if self.clock_holding and self._hold_pose is not None and phase == self.clock.phase:
            return self._hold_pose
        return super().control_pose_at(phase)

    def step(self, action, assistance=0., training=False):
        if self.clock.timed_out:
            action = action.copy()
            action[self.scene.leg_actuators] *= .3
        result = super().step(action, assistance, training)
        self.clock.phase = self.clock.next
        return result

    def shift_pose(self, phase, receiving):
        """固定双足参考点和朝向，用腿关节表示小幅的躯干侧移。"""
        scene, data = self.scene, self.ik
        model = scene.model
        base = super().control_pose_at(phase)
        data.qpos[:] = base
        mj.mj_kinematics(model, data)
        feet = data.site_xpos[scene.sites].copy()
        frame = data.site_xmat[scene.sites].reshape(2, 3, 3).copy()
        direction = feet[receiving, :2] - feet[1-receiving, :2]
        data.qpos[:2] += self.clock.shift_m * direction / max(float(np.linalg.norm(direction)), 1e-6)
        jac_p, jac_r = np.empty((3, model.nv)), np.empty((3, model.nv))
        quat, rotation = np.empty(4), np.empty(3)
        for _ in range(3):
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            for side, site in enumerate(scene.sites):
                legs = scene.leg_actuators[6*side:6*(side+1)]
                ids, dofs = scene.qids[legs], scene.dids[legs]
                mj.mj_jacSite(model, data, jac_p, jac_r, site)
                relative = frame[side] @ data.site_xmat[site].reshape(3, 3).T
                mj.mju_mat2Quat(quat, relative.ravel())
                mj.mju_quat2Vel(rotation, quat, 1.)
                jacobian = np.vstack((jac_p[:, dofs], .04 * jac_r[:, dofs]))
                error = np.r_[feet[side] - data.site_xpos[site], .04 * rotation]
                change = np.linalg.solve(jacobian.T @ jacobian + np.eye(6)*2e-5, jacobian.T @ error)
                lower = np.maximum(scene.lower[legs], base[ids] - .12)
                upper = np.minimum(scene.upper[legs], base[ids] + .12)
                data.qpos[ids] = np.clip(data.qpos[ids] + change, lower, upper)
        target = base.copy()
        target[scene.qids[scene.leg_actuators]] = data.qpos[scene.qids[scene.leg_actuators]]
        return target
