"""MOZI Tiny SONIC 的权重、双编码器与从零训练回归测试。"""
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")
pytest.importorskip("scipy")

from tiny_sonic.mozi_mocap_train import (Agent, JOINT_COUNT, LIMIT, LOCAL_LAYOUT, LOCAL_OBS,
                                         TINY_SONIC_LAYOUT, TinySonicAgent, agent_factory)
from tiny_sonic.train import Actor, DualEncoder, train


def test_dual_encoder_branches_and_action_contract():
    torch.manual_seed(42)
    policy = agent_factory(TINY_SONIC_LAYOUT, LOCAL_OBS)()
    assert isinstance(policy.actor, DualEncoder)
    assert policy.actor.prop[0].in_features == 340
    assert policy.actor.motion[0].in_features == 170
    x = torch.randn(5, LOCAL_OBS)
    out = policy.actor(x)
    assert out.shape == (5, JOINT_COUNT)
    torch.testing.assert_close(out[0], policy.actor(x[0]))
    assert torch.isfinite(out).all() and (LIMIT * out.tanh()).abs().max() <= LIMIT
    assert policy.value(x).shape == (5,)
    out.square().mean().backward()
    for block in (policy.actor.prop, policy.actor.motion, policy.actor.decoder):
        assert block[0].weight.grad.abs().sum().item() > 0.
    assert isinstance(agent_factory(LOCAL_LAYOUT, LOCAL_OBS)(), Agent)
    with pytest.raises(ValueError):
        agent_factory(TINY_SONIC_LAYOUT, 277)
    with pytest.raises(RuntimeError):
        policy.load_state_dict(Agent(LOCAL_OBS).state_dict())


def test_fit_balance_head_keeps_unrelated_actions():
    from tiny_sonic.mozi_balance_fit import fit_balance_head

    torch.manual_seed(97)
    actor = TinySonicAgent().actor
    x = torch.randn(96, LOCAL_OBS)
    before = LIMIT * actor(x).detach().tanh()
    ids = [2, 4, 7, 8, 9, 12, 15, 18]
    rest = [j for j in range(JOINT_COUNT) if j not in ids]
    y = before.clone()
    y[:, ids] += .04
    y[-1, ids] -= .3
    w = torch.ones(len(x), dtype=torch.float64)
    w[-1] = 0.
    fit_balance_head(actor, x, y, ids, penalty=.001, weights=w)
    after = LIMIT * actor(x).detach().tanh()
    assert torch.equal(before[:, rest], after[:, rest])
    assert (after[:-1, ids] - y[:-1, ids]).abs().max() < 1e-4
    assert w.sum().item() == 95.
    with pytest.raises(ValueError):
        fit_balance_head(actor, x, y, ids, penalty=0.)
    with pytest.raises(ValueError):
        fit_balance_head(actor, x, y, ids, penalty=.001, weights=w * 0.)


def test_microduck_actor_keeps_original_reference_and_weights():
    actor = Actor()
    x = torch.randn(3, 277)
    z = (x / actor.scale).clamp(-10, 10)
    delta = actor.decoder(torch.cat([actor.prop(z[:, :192]), actor.motion(z[:, 192:])], 1))
    ref = (x[:, 192:206] / .4).clamp(-.95, .95)
    torch.testing.assert_close(actor(x), .4 * (.5 * ((1 + ref) / (1 - ref)).log() + delta).tanh())
    Actor().load_state_dict(actor.state_dict(), strict=True)


class Batch:
    device = torch.device("cpu")
    count = 4

    def obs(self):
        return torch.ones((self.count, LOCAL_OBS)) * .25

    critic = obs

    def step(self, action):
        assert action.shape == (self.count, JOINT_COUNT)
        return -action.square().sum(-1), torch.zeros(self.count, dtype=torch.bool)


def test_scratch_snapshots_and_resume(tmp_path: Path):
    options = dict(horizon=4, minibatch=8, seed=42, agent_factory=TinySonicAgent,
                   layout=TINY_SONIC_LAYOUT, action_limit=LIMIT, fingerprint="unit", snapshot_every=2)
    path = tmp_path / "mozi.pt"
    train(Batch(), (), path, updates=3, **options)

    def read(t):
        return torch.load(tmp_path / f"mozi-u{t:06d}.pt", map_location="cpu", weights_only=True)

    initial = read(0)
    torch.manual_seed(42)
    fresh = TinySonicAgent().state_dict()
    assert not initial["optimizer"]["state"] and initial["updates"] == initial["imitation_rounds"] == 0
    assert all(torch.equal(x, initial["agent"][name]) for name, x in fresh.items())
    assert read(2)["updates"] == 2 and read(3)["updates"] == 3
    assert not torch.equal(read(3)["agent"]["actor.motion.0.weight"], fresh["actor.motion.0.weight"])
    train(Batch(), (), path, updates=1, resume=path, lr=.00015, **options)
    assert read(4)["updates"] == 4
    assert read(4)["optimizer"]["param_groups"][0]["lr"] == .00015
    assert all(torch.equal(x, read(0)["agent"][name]) for name, x in fresh.items())
