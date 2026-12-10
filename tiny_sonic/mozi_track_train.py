"""Train the MOZI fixed-gap residual actor with the project's CPU PPO loop."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from .mozi_track import (LAYOUT, LIMIT, META, N, OBS, PROP, TICKS, Observation, Physics,
                         Reference, Session, new, perturbation, replay)
from .train import mlp, train
from .upstream import pinned


class Env:
    device = torch.device("cpu")
    count = 1

    def __init__(self, upstream, reference, seed):
        self.body = Physics(upstream)
        self.reference = reference
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.tick = 0
        self.body.reset(None if self.rng.random() < .20 else perturbation(self.rng, .10))
        self.pack = Observation()
        self.update()

    def update(self):
        self.x = self.pack.build(self.body.sense(), self.reference, self.tick)

    def obs(self):
        return torch.from_numpy(self.x[None])

    def critic(self):
        extra = np.r_[self.body.root(), self.body.masks].astype(np.float32)
        return torch.from_numpy(np.r_[self.x, extra][None])

    def step(self, action):
        u = action[0].numpy()
        old = self.pack.previous
        self.body.step(self.reference.commands[self.tick], u)
        self.tick += 1
        fail = self.body.failed or self.body.bad
        state = self.body.sense()
        q_error = np.mean((state[6:6 + N] - self.reference.state[self.tick, 6:6 + N]) ** 2)
        pose_error = np.mean((state[3:6] - self.reference.state[self.tick, 3:6]) ** 2)
        root_error = np.sum((self.body.root()[:3] - self.reference.root[self.tick, :3]) ** 2)
        reward = (-5. if fail else 1.2 * np.exp(-8 * q_error - 3 * pose_error - 35 * root_error)
                  - .06 * np.mean((u / LIMIT) ** 2) - .03 * np.mean(((u - old) / LIMIT) ** 2)
                  + .3 * (self.body.stable > 0))
        done = fail or self.tick >= TICKS
        if done:
            if not fail:
                reward += 12. if self.body.report()["passed"] else -4.
            self.reset()
        else:
            self.pack.previous = u.copy()
            self.update()
        return torch.tensor([reward], dtype=torch.float32), torch.tensor([done])


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.prop = mlp(PROP, 96, 32)
        self.ref = mlp(OBS - PROP, 64, 32)
        self.head = mlp(64, 96, 64, N)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        prop = [.3] * 3 + [.08] * 3 + [.05] * N + [.8] * N + [.03] * N
        ref = [.5] * N + [.35, .8]
        self.register_buffer("scale", torch.tensor(prop * 4 + ref * 5 + [1.]))

    def latent(self, x):
        x = (x / self.scale).clamp(-10., 10.)
        state = x[:, :PROP]
        ref = self.ref(x[:, PROP:])
        actual = self.head(torch.cat((self.prop(state), ref), dim=1))
        nominal = self.head(torch.cat((self.prop(torch.zeros_like(state)), ref), dim=1))
        return actual - nominal  # zero error yields exactly zero correction

    def forward(self, x):
        return LIMIT * self.latent(x).tanh()


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = Actor()
        self.critic = mlp(OBS + 7, 128, 64, 1)
        self.log_std = nn.Parameter(torch.full((N,), -2.4))

    def distribution(self, x):
        return Normal(self.actor.latent(x), self.log_std.clamp(-4., -.8).exp())

    def value(self, x):
        return self.critic(x).squeeze(-1)


def export(checkpoint, output, reference):
    import io
    import tempfile

    import onnx

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (ckpt["layout"], ckpt["clips_sha256"]) != (LAYOUT, reference.digest) or ckpt["updates"] < 1:
        raise ValueError("checkpoint does not match the MOZI reference")
    actor = Actor().eval()
    actor.load_state_dict({k.removeprefix("actor."): v for k, v in ckpt["agent"].items() if k.startswith("actor.")})
    buf = io.BytesIO()
    torch.onnx.export(actor, torch.zeros(1, OBS), buf, input_names=["obs"], output_names=["residual"],
                      opset_version=17, dynamo=False)
    graph = onnx.load_model_from_string(buf.getvalue())
    onnx.helper.set_model_props(graph, dict(**META, reference_sha256=reference.digest, updates=str(ckpt["updates"])))
    onnx.checker.check_model(graph)
    binary = graph.SerializeToString()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "check.onnx"
        path.write_bytes(binary)
        session = Session(path, reference)
        obs = Observation()
        samples = np.stack([obs.build(reference.state[t], reference, t) for t in range(TICKS)])
        with torch.no_grad():
            expected = actor(torch.from_numpy(samples)).numpy()
        got = np.stack([session.infer(x) for x in samples])
        np.testing.assert_allclose(got, expected, atol=2e-6, rtol=2e-5)
        # Confirm the exported actor responds to sensed state at the same tick.
        changed = samples[TICKS // 4].copy()
        changed[PROP - (6 + 3 * N) + 1] += .5
        response = float(np.max(np.abs(session.infer(changed) - got[TICKS // 4])))
        if response <= 1e-7:
            raise ValueError("exported actor does not respond to the gyro probe")
        print(f"ONNX parity max error {np.max(np.abs(expected - got)):.3g} rad; gyro probe {response:.3g} rad")
    new(output, binary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("reference", type=Path)
    fit.add_argument("checkpoint", type=Path)
    fit.add_argument("--upstream", type=Path)
    fit.add_argument("--updates", type=int, default=20)
    fit.add_argument("--horizon", type=int, default=384)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--lr", type=float, default=5e-5)
    fit.add_argument("--resume", type=Path)
    convert = sub.add_parser("export")
    convert.add_argument("reference", type=Path)
    convert.add_argument("checkpoint", type=Path)
    convert.add_argument("onnx", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    reference = Reference(args.reference)
    if args.mode == "export":
        export(args.checkpoint, args.onnx, reference)
    else:
        if args.checkpoint.exists():
            p.error("choose a new checkpoint path")
        env = Env(pinned("mozi_rl", args.upstream), reference, args.seed)
        if not replay(env.body, reference)["passed"]:
            raise RuntimeError("zero residual does not reproduce the recorded reference")
        env.reset()
        train(env, (), args.checkpoint, updates=args.updates, horizon=args.horizon, minibatch=96,
              seed=args.seed, resume=args.resume, lr=args.lr, agent_factory=Agent, layout=LAYOUT,
              action_limit=LIMIT, fingerprint=reference.digest)


if __name__ == "__main__":
    main()