"""Expert-guided data aggregation to initialize PPO's standing/balance feedback."""
import numpy as np
import torch

from .contract import ACTION_LIMIT, JOINTS, LAYOUT, Observation
from .sim import expert_action, yaw_command
from .train import Agent, digest_clips


def imitate(body, expert, clips, amplitudes, scale, output, rounds, seed):
    if rounds < 1:
        raise ValueError("imitation needs at least one round")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    agent = Agent()
    opt = torch.optim.Adam(agent.actor.parameters(), lr=8e-4)
    xs, ys = [], []
    width = expert.get_outputs()[0].shape[-1]
    for it in range(rounds):
        p_expert = max(.05, 1 - it / max(1, rounds * .65))
        ends = []
        for clip, amplitude in zip(clips, amplitudes, strict=True):
            body.reset()
            obs = Observation()
            previous = np.zeros(width, dtype=np.float32)
            for k in range(len(clip.frames)):
                x = obs.build(*body.sense(), clip, k)
                raw, label = expert_action(body, expert, yaw_command(amplitude, k), previous, scale)
                label = np.clip(label, -ACTION_LIMIT, ACTION_LIMIT)
                xs.append(x)
                ys.append(label)
                with torch.no_grad():
                    pred = agent.actor(torch.from_numpy(x)[None])[0].numpy()
                command = label if rng.random() < p_expert else pred
                previous = command / scale
                if width == 15:
                    previous = np.insert(previous, 9, raw[9])
                body.step(obs.accept(command))
                if body.fallen():
                    break
            ends.append(k + 1)
        x, y = torch.from_numpy(np.asarray(xs)), torch.from_numpy(np.asarray(ys))
        weights = torch.full((len(JOINTS),), 1.)
        weights[7] = 2.
        for _ in range(12):
            for batch in torch.randperm(len(x)).split(128):
                loss = ((agent.actor(x[batch]) - y[batch]).square() * weights).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        print(f"imitation {it+1}: steps={ends}, expert fraction={p_expert:.2f}, mse={loss.item():.5g}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(layout=LAYOUT, clips_sha256=digest_clips(clips), updates=0, seed=seed,
                    imitation_rounds=rounds, agent=agent.state_dict()), output)