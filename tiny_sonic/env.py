"""Training physics backends: local single-body rehearsal and batched mjlab/BAM."""
from copy import deepcopy

import numpy as np
import torch

from .contract import ACTION_DIM, DT, HEAD, HISTORY, HOME, JOINTS, LOOKAHEAD, PROP, REF


class CpuPhysics:
    def __init__(self, upstream, seed):
        from .sim import Body

        self.body = Body(upstream, seed)
        self.count = 1
        self.ids = torch.arange(1)

    def reset(self, ids=None):
        if ids is None or len(ids):
            self.body.reset()

    def step(self, action):
        self.body.step(HOME + action[0].numpy())

    def state(self):
        gyro, gravity, q, qd = self.body.sense()
        def t(x):
            return torch.as_tensor(np.asarray(x), dtype=torch.float32)[None]
        return t(gyro), t(gravity), t(q - HOME), t(qd), t(self.body.reference()[-3:]), t(self.body.support())

    def feet(self):
        return torch.tensor(self.body.data.site_xpos[self.body.feet, :2][None], dtype=torch.float32)

    def failed(self):
        return torch.tensor([self.body.fallen()])

    def close(self):
        pass


class GpuPhysics:
    def __init__(self, count, device, seed):
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.envs.mdp.actions import JointPositionActionCfg
        from mjlab_microduck.tasks.microduck_velocity_env_cfg import make_microduck_velocity_env_cfg

        cfg = make_microduck_velocity_env_cfg()
        cfg.scene.num_envs = count
        cfg.seed = seed
        cfg.auto_reset = False
        cfg.observations = {}
        cfg.commands = {}
        cfg.rewards = {}
        cfg.terminations = {}
        cfg.curriculum = {}
        cfg.events.pop("reset_action_history", None)
        cfg.events.pop("push_robot", None)  # introduce pushes after stationary tracking works
        for name in ("reset_base", "reset_robot_joints"):
            if name in cfg.events:
                params = cfg.events[name].params
                if name == "reset_base":
                    params.update(pose_range={"z": (.12, .12)}, velocity_range={})
                else:
                    params.update(position_range=(0, 0), velocity_range=(0, 0))
        cfg.actions = {"joint_pos": JointPositionActionCfg(entity_name="robot", actuator_names=(r"^(?!passive_).*",), scale=1.0)}
        cfg.scene.entities = deepcopy(cfg.scene.entities)
        self.env = ManagerBasedRlEnv(cfg, device=device)
        self.robot = self.env.scene["robot"]
        all_ids, names = self.robot.find_joints_by_actuator_names((r"^(?!passive_).*",))
        if set(names) != {*JOINTS, "mouth"} or not np.isclose(self.env.step_dt, DT):
            raise RuntimeError(f"unexpected training physics contract: {names}, dt={self.env.step_dt}")
        self.joints = [all_ids[names.index(j)] for j in JOINTS]
        self.action_ids = [names.index(j) for j in JOINTS]
        self.mouth = names.index("mouth")
        self.site_ids = self.robot.find_sites(("left_foot", "right_foot"))[0]
        if len(self.site_ids) != 2:
            raise RuntimeError("expected two foot sites")
        self.count = count
        self.ids = torch.arange(count, device=device)
        self.home = torch.tensor(HOME.copy(), device=device)
        self.qd_lag = torch.zeros(count, ACTION_DIM, device=device)
        self.target = torch.zeros(count, len(names), device=device)

    def reset(self, ids=None):
        if ids is None:
            ids = self.ids
        if len(ids):
            self.env.reset(env_ids=ids)
            self.qd_lag[ids] = self.robot.data.joint_vel[ids][:, self.joints]

    def step(self, action):
        self.qd_lag.copy_(self.robot.data.joint_vel[:, self.joints])
        self.target[:, self.action_ids] = action
        self.target[:, self.mouth] = -torch.pi / 36
        self.env.step(self.target)

    def state(self):
        d = self.robot.data
        w, x, y, z = d.root_link_quat_w.unbind(1)
        yaw = torch.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
        c, s = yaw.cos(), yaw.sin()
        vx, vy = d.root_link_lin_vel_w[:, :2].unbind(1)
        twist = torch.stack((c*vx + s*vy, -s*vx + c*vy, d.root_link_ang_vel_w[:, 2]), dim=1)
        found = self.env.scene["feet_ground_contact"].data.found
        support = found.reshape(self.count, 2, -1).any(-1)
        return (d.root_link_ang_vel_b, d.projected_gravity_b, d.joint_pos_biased[:, self.joints] - self.home,
                self.qd_lag, twist, support.float())

    def feet(self):
        return self.robot.data.site_pos_w[:, self.site_ids, :2]

    def failed(self):
        d = self.robot.data
        return ((~torch.isfinite(d.joint_pos).all(1)) | (~torch.isfinite(d.joint_vel).all(1))
                | (~torch.isfinite(d.root_link_pos_w).all(1)) | (~torch.isfinite(d.root_link_quat_w).all(1))
                | (d.root_link_pos_w[:, 2] < .07) | (d.projected_gravity_b[:, 2] > -.75))

    def close(self):
        self.env.close()


class TrackingEnv:
    def __init__(self, physics, clips, seed):
        self.physics = physics
        self.device = physics.ids.device
        self.ids = physics.ids
        self.count = physics.count
        d, n = self.device, physics.count
        self.rng = torch.Generator(device=d).manual_seed(seed)
        lengths = [len(c.frames) for c in clips]
        self.lengths = torch.tensor(lengths, device=d)
        self.frames = torch.tensor(np.stack([np.stack([c.at(i) for i in range(max(lengths))]) for c in clips]), device=d)
        self.lags = torch.tensor(LOOKAHEAD, device=d)
        self.history = torch.zeros(n, HISTORY, PROP, device=d)
        self.last = torch.zeros(n, ACTION_DIM, device=d)
        self.clip = torch.zeros(n, dtype=torch.long, device=d)
        self.cursor = torch.zeros_like(self.clip)
        self.attempts = torch.ones(len(clips), device=d) * 5
        self.failures = torch.zeros_like(self.attempts)
        self.reset(self.ids)

    def reset(self, ids):
        self.physics.reset(ids)
        # Keep every clip in the mix, including those which are already easy.
        weights = 1 + 3 * self.failures / self.attempts
        chosen = torch.multinomial(weights, len(ids), replacement=True, generator=self.rng)
        self.clip[ids] = chosen
        self.cursor[ids] = 0
        self.last[ids] = 0
        state = self.physics.state()
        first = torch.cat((*state[:4], self.last), dim=1)[ids]
        self.history[ids] = first[:, None, :]

    def obs(self):
        idx = (self.cursor[:, None] + self.lags).minimum(self.lengths[self.clip, None] - 1)
        refs = self.frames[self.clip[:, None], idx].reshape(-1, len(LOOKAHEAD) * REF)
        return torch.cat((self.history.flatten(1), refs), dim=1)

    def critic(self):
        return torch.cat((self.obs(), *self.physics.state()[4:]), dim=1)

    def step(self, action):
        feet = self.physics.feet().clone()
        support = self.physics.state()[-1].clone()
        self.physics.step(action)
        self.cursor += 1
        idx = self.cursor.minimum(self.lengths[self.clip] - 1)
        ref = self.frames[self.clip, idx]
        state = self.physics.state()
        gyro, gravity, q, qd, twist, contact = state
        drift = (self.physics.feet() - feet).square().sum(-1).sqrt() * (contact * support)
        # Reward references after one physics step; lookahead[0] is the same target.
        error = (q - ref[:, :ACTION_DIM]).square()
        upright = gravity[:, :2].square().sum(1)
        reward = (2 * (-error[:, HEAD] / .08**2).exp() + (-error.mean(1) / .08**2).exp()
                  + .4 * (-(twist - ref[:, ACTION_DIM:]).square().sum(1) / .15**2).exp()
                  - 2 * upright - 6 * drift.sum(1) - .3 * (action - self.last).square().sum(1))
        fail = self.physics.failed() | (~torch.isfinite(reward))
        done = fail | (self.cursor >= self.lengths[self.clip] - 1)
        reward = torch.where(fail, -5., reward)
        self.last.copy_(action)
        self.history = torch.cat((self.history[:, 1:], torch.cat((gyro, gravity, q, qd, action), 1)[:, None]), dim=1)
        ended = done.nonzero().flatten()
        if len(ended):
            bins = self.clip[ended]
            self.attempts.index_add_(0, bins, torch.ones_like(bins, dtype=torch.float32))
            self.failures.index_add_(0, bins, fail[ended].float())
            self.reset(ended)
        return reward, done