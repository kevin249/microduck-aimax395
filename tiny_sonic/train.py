"""PPO and deterministic ONNX export. No training framework required beyond PyTorch."""
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from .contract import ACTION_DIM, ACTION_LIMIT, ACTION_SCALE, HZ, JOINTS, LAYOUT, OBS


def mlp(*widths):
    layers = []
    for a, b in zip(widths[:-1], widths[1:]):
        layers.extend((nn.Linear(a, b), nn.ELU()))
    return nn.Sequential(*layers[:-1])


class DualEncoder(nn.Module):
    """Tiny SONIC 的本体和参考动作双编码器，共享解码器输出关节残差。"""

    def __init__(self, prop_dim, motion_dim, action_dim, *, wider=False):
        super().__init__()
        self.prop_dim = prop_dim
        encoder = (192, 96, 64) if wider else (128, 64, 32)
        decoder = (384, 384, 192) if wider else (256, 256, 128)
        self.prop = mlp(prop_dim, *encoder)
        self.motion = mlp(motion_dim, *encoder)
        self.decoder = mlp(2 * encoder[-1], *decoder, action_dim)
        nn.init.uniform_(self.decoder[-1].weight, -0.002, 0.002)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, obs):
        prop = self.prop(obs[..., :self.prop_dim])
        motion = self.motion(obs[..., self.prop_dim:])
        return self.decoder(torch.cat((prop, motion), dim=-1))


class Actor(DualEncoder):
    def __init__(self):
        super().__init__(192, 85, ACTION_DIM)
        # Fixed physical scaling: no changing running statistics during PPO updates.
        frame = [2.] * 3 + [1.] * 3 + [.25] * 14 + [4.] * 14 + [.25] * 14
        ref = [.25] * 14 + [.4, .4, 1.]
        self.register_buffer("scale", torch.tensor(frame * 4 + ref * 5))

    def latent(self, obs):
        x = (obs / self.scale).clamp(-10, 10)
        delta = super().forward(x)
        # Residual about the nearest reference. PPO learns corrective balance actions.
        ref = (obs[:, 192:206] / ACTION_LIMIT).clamp(-.95, .95)
        return .5 * ((1 + ref) / (1 - ref)).log() + delta

    def forward(self, obs):
        return ACTION_LIMIT * self.latent(obs).tanh()


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = Actor()
        self.critic = mlp(OBS + 5, 256, 128, 1)
        self.log_std = nn.Parameter(torch.full((ACTION_DIM,), -2.2))

    def distribution(self, obs):
        return Normal(self.actor.latent(obs), self.log_std.clamp(-4., .4).exp())

    def value(self, x):
        return self.critic(x).squeeze(-1)


def digest_clips(clips):
    h = sha256()
    for c in clips:
        h.update(len(c.frames).to_bytes(4, "little"))
        h.update(c.frames.astype("<f4").tobytes())
    return h.hexdigest()


def train(env, clips, output, *, updates, horizon, minibatch, seed, resume=None, init=None, lr=3e-4,
          agent_factory=Agent, layout=LAYOUT, action_limit=ACTION_LIMIT, fingerprint=None, snapshot_every=0,
          training_flex=None, training_actuator=None):
    if updates < 1 or horizon < 2 or minibatch < 2:
        raise ValueError("positive updates, horizon >= 2, minibatch >= 2 required")
    torch.manual_seed(seed)
    d = env.device
    if d.type == "cpu":
        torch.set_num_threads(1)
    agent = agent_factory().to(d)
    if not 0 < lr <= .01 or (init and resume):
        raise ValueError("invalid learning rate or combined --init/--resume")
    opt = torch.optim.Adam(agent.parameters(), lr=lr)
    if fingerprint is None:
        fingerprint = digest_clips(clips)
    start = 0
    imitation_rounds = 0
    if init or resume:
        ckpt = torch.load(init or resume, map_location=d, weights_only=True)
        if ckpt["layout"] != layout or ckpt["clips_sha256"] != fingerprint:
            raise ValueError("checkpoint does not match layout and ordered training clips")
        agent.load_state_dict(ckpt["agent"])
        imitation_rounds = ckpt.get("imitation_rounds", 0)
        if resume:
            opt.load_state_dict(ckpt["optimizer"])
            # Keep Adam moments while honoring the requested rate for this run.
            for group in opt.param_groups:
                group["lr"] = lr
            start = int(ckpt["updates"])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    def save(path, update):
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(dict(layout=layout, clips_sha256=fingerprint, seed=seed, updates=update,
                        horizon=horizon, minibatch=minibatch, envs=env.count, imitation_rounds=imitation_rounds,
                        agent=agent.state_dict(), optimizer=opt.state_dict(),
                        **({"training_actuator": training_actuator} if training_actuator else {}),
                        **({"training_flex": training_flex} if training_flex else {})), tmp)
        tmp.replace(path)

    def snapshot(update):
        path = output.with_name(f"{output.stem}-u{update:06d}{output.suffix}")
        if path.exists():
            raise FileExistsError(path)
        save(path, update)

    if snapshot_every and not resume:
        snapshot(start)
    for it in range(start, start + updates):
        t0 = time.monotonic()
        ob, cr, raw, lp, va, rw, dn = ([] for _ in range(7))
        with torch.no_grad():
            for _ in range(horizon):
                x, c = env.obs(), env.critic()
                dist = agent.distribution(x)
                latent = dist.sample()
                reward, done = env.step(action_limit * latent.tanh())
                ob.append(x); cr.append(c); raw.append(latent); lp.append(dist.log_prob(latent).sum(-1))
                va.append(agent.value(c)); rw.append(reward); dn.append(done)
            bootstrap = agent.value(env.critic())
            adv = [None] * horizon
            gae = torch.zeros_like(bootstrap)
            for t in reversed(range(horizon)):
                mask = (~dn[t]).float()
                delta = rw[t] + .99 * bootstrap * mask - va[t]
                gae = delta + .99 * .95 * mask * gae
                adv[t] = gae
                bootstrap = va[t]
            advantages = torch.cat(adv)
            returns = advantages + torch.cat(va)
            advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp(min=1e-6)
            x, c, u, old = map(torch.cat, (ob, cr, raw, lp))
        for _ in range(4):
            for idx in torch.randperm(len(x), device=d).split(minibatch):
                dist = agent.distribution(x[idx])
                ratio = (dist.log_prob(u[idx]).sum(-1) - old[idx]).exp()
                a = advantages[idx]
                loss = (-torch.minimum(a * ratio, a * ratio.clamp(.8, 1.2)).mean()
                        + .5 * (agent.value(c[idx]) - returns[idx]).square().mean()
                        - .001 * dist.entropy().sum(-1).mean())
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite PPO loss; checkpoint not overwritten")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 1., error_if_nonfinite=True)
                opt.step()
        if (it + 1) % 10 == 0 or it in (start, start + updates - 1):
            print(f"update {it+1}: reward={torch.cat(rw).mean().item():.3f}, "
                  f"done={torch.cat(dn).sum().item()}, {time.monotonic()-t0:.2f}s", flush=True)
        if (it + 1) % 50 == 0 or it == start + updates - 1:
            save(output, it + 1)
        if snapshot_every and ((it + 1) % snapshot_every == 0 or it == start + updates - 1):
            snapshot(it + 1)


def export(checkpoint, output):
    import onnx
    from .sim import session

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if ckpt["layout"] != LAYOUT or not (ckpt["updates"] or ckpt.get("imitation_rounds")):
        raise ValueError("not a trained tracking-v1 checkpoint")
    actor = Actor().eval()
    actor.load_state_dict({k.removeprefix("actor."): v for k, v in ckpt["agent"].items() if k.startswith("actor.")})
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp.onnx")
    torch.onnx.export(actor, torch.zeros(1, OBS), str(tmp), input_names=["obs"],
                      output_names=["actions"], opset_version=17, dynamo=False)
    graph = onnx.load(tmp)
    onnx.helper.set_model_props(graph, dict(layout=LAYOUT, mouth="robot", control_hz=str(HZ),
                                action_scale=str(ACTION_SCALE), action_limit=str(ACTION_LIMIT),
                                joints=",".join(JOINTS), clips_sha256=ckpt["clips_sha256"],
                                training_updates=str(ckpt["updates"]), imitation_rounds=str(ckpt.get("imitation_rounds", 0))))
    onnx.checker.check_model(graph)
    onnx.save(graph, tmp)
    sess = session(tmp)
    samples = np.vstack((np.zeros((1, OBS), dtype=np.float32),
                         np.random.default_rng(5).normal(0, .2, (16, OBS)).astype(np.float32)))
    with torch.no_grad():
        expected = actor(torch.from_numpy(samples)).numpy()
    actual = np.concatenate([sess.run(["actions"], {"obs": row[None]})[0] for row in samples])
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-5)
    tmp.replace(output)
    print(f"ONNX parity max abs error: {np.max(np.abs(actual-expected)):.3g}")
