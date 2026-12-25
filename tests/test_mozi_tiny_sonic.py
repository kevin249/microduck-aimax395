"""MOZI Tiny SONIC 的权重、双编码器与从零训练回归测试。"""
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")
pytest.importorskip("scipy")

from tiny_sonic.mozi_mocap_train import (Agent, JOINT_COUNT, LIMIT, LOCAL_LAYOUT, LOCAL_OBS,
                                         ROUTE_ERROR_DIM, ROUTE_ERROR_LAYOUT, TINY_SONIC_LAYOUT,
                                         WIDE_ROUTE_ERROR_LAYOUT, TinySonicAgent, _route_observation,
                                         _route_recovery_reward, agent_factory)
from tiny_sonic.mozi_virtual_contact import HISTORY_LAGS, check_contact_model, history_rows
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


def test_route_observation_and_policy_width():
    # 机器人朝世界 Y 轴，目标位于机身前方 0.30 米、右侧 0.60 米，且目标朝向为世界 X 轴。
    frame = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    reference = np.array([.60, .30, .2, 1., 0., 0., 0.])
    np.testing.assert_allclose(_route_observation(frame, np.zeros(3), reference), [1., -2., -1., 0.], atol=1e-7)
    policy = agent_factory(ROUTE_ERROR_LAYOUT, LOCAL_OBS + ROUTE_ERROR_DIM)()
    x = torch.zeros(3, LOCAL_OBS + ROUTE_ERROR_DIM)
    assert policy.actor.prop[0].in_features == 344
    assert policy.actor.motion[0].in_features == 170
    assert policy.actor(x).shape == (3, JOINT_COUNT)
    assert policy.value(x).shape == (3,)
    with pytest.raises(ValueError):
        agent_factory(ROUTE_ERROR_LAYOUT, LOCAL_OBS)


def test_route_recovery_penalty_is_bounded_and_wraps_heading():
    assert _route_recovery_reward([0., 0., 0., 1.]) == 0.
    assert _route_recovery_reward([1., 0., 1., 0.]) == pytest.approx(-.7)
    assert _route_recovery_reward([-1., 0., -1., 0.]) == pytest.approx(-.7)
    assert _route_recovery_reward([20., 0., 0., -1.]) == pytest.approx(-1.4)


def test_virtual_contact_history_uses_only_available_samples():
    packets = np.arange(12).reshape(6, 2)
    history = history_rows(packets)
    np.testing.assert_array_equal(history[0], np.tile(packets[0], len(HISTORY_LAGS)))
    np.testing.assert_array_equal(history[4], packets[[4, 3, 2, 0]].ravel())
    altered_future = packets.copy()
    altered_future[5] += 1000
    np.testing.assert_array_equal(history_rows(altered_future)[:5], history[:5])
    check_contact_model("masked", None, "position")
    with pytest.raises(ValueError):
        check_contact_model("virtual", None, "bam")


def test_wider_route_actor_preserves_outputs_and_adds_capacity():
    from scripts.widen_mozi_actor import widen_agent

    obs_size = LOCAL_OBS + ROUTE_ERROR_DIM
    narrow = agent_factory(ROUTE_ERROR_LAYOUT, obs_size)()
    wide = agent_factory(WIDE_ROUTE_ERROR_LAYOUT, obs_size)()
    expanded, error = widen_agent(narrow.state_dict())
    wide.load_state_dict(expanded)
    assert sum(p.numel() for p in narrow.actor.parameters()) == 204499
    assert sum(p.numel() for p in wide.actor.parameters()) == 423507
    assert error < 3e-6
    observation = torch.randn(4, obs_size)
    torch.testing.assert_close(narrow.actor(observation), wide.actor(observation), atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(narrow.value(observation), wide.value(observation), atol=0., rtol=0.)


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
