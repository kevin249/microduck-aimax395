import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tiny_sonic.contract import ACTION_DIM, HEAD, Clip, Observation, OBS
from tiny_sonic.env import TrackingEnv
from tiny_sonic.train import train, export


class FakePhysics:
    count = 1
    ids = torch.arange(1)

    def reset(self, ids):
        self.q = torch.zeros(1, ACTION_DIM)

    def step(self, action):
        self.q = action.clone()

    def state(self):
        return torch.zeros(1, 3), torch.tensor([[0., 0., -1.]]), self.q, self.q * 0, torch.zeros(1, 3), torch.ones(1, 2)

    def feet(self):
        return torch.zeros(1, 2, 2)

    def failed(self):
        return torch.tensor([False])


def test_training_observation_matches_cpu():
    raw = np.zeros((25, 17), np.float32)
    raw[:, HEAD] = np.arange(25) / 100
    clip = Clip(raw)
    physics = FakePhysics()
    env = TrackingEnv(physics, [clip], 7)
    cpu = Observation()
    from tiny_sonic.contract import HOME
    for tick in range(24):
        gyro, gravity, pos, vel = [x[0].numpy() for x in physics.state()[:4]]
        expected = cpu.build(gyro, gravity, pos + HOME, vel, clip, tick)
        np.testing.assert_allclose(expected, env.obs()[0], atol=6e-8)
        action = np.linspace(-.04, .06, 14, dtype=np.float32)
        cpu.accept(action)
        env.step(torch.from_numpy(action[None]))
    assert env.cursor.item() == 0
    assert not env.last.any()


def test_ppo_resume_and_export(tmp_path):
    pytest.importorskip("bam")
    pytest.importorskip("onnxruntime")
    clip = Clip(np.zeros((9, 17)))
    ckpt = tmp_path / "a.pt"
    args = dict(updates=1, horizon=12, minibatch=6, seed=7)
    train(TrackingEnv(FakePhysics(), [clip], 7), [clip], ckpt, **args)
    train(TrackingEnv(FakePhysics(), [clip], 7), [clip], ckpt, resume=ckpt, **args)
    assert torch.load(ckpt, weights_only=True)["updates"] == 2
    model = tmp_path / "a.onnx"
    export(ckpt, model)
    from tiny_sonic.sim import session
    assert session(model).get_inputs()[0].shape == [1, OBS]