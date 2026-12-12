"""用训练录制中的物理预控数据初始化 MOZI 策略。"""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .mozi_mocap_train import JOINT_COUNT, LIMIT, LOCAL_LAYOUT, LOCAL_OBS, TINY_SONIC_LAYOUT, agent_factory


def samples(path, manifest_hash, training_digest, layout=LOCAL_LAYOUT, train_clips=None):
    with np.load(path, allow_pickle=False) as data:
        if (data["manifest_sha256"].item(), data["clips_sha256"].item(), data["layout"].item()) != (
                manifest_hash, training_digest, layout):
            raise ValueError("teacher data must use the frozen training split")
        windows = json.loads(data["windows"].item())
        if train_clips is not None and any(w["clip"] not in train_clips for w in windows):
            raise ValueError("teacher data includes a recording outside the training set")
        observations, actions = (data[k] for k in ("observations", "actions"))
    if (observations.shape != (len(actions), LOCAL_OBS)
            or actions.shape != (len(observations), JOINT_COUNT)
            or sum(w["frames"] for w in windows) != len(observations) or not len(actions)
            or not np.isfinite(observations).all() or not np.isfinite(actions).all()
            or np.abs(actions).max() > LIMIT + 1e-6):
        raise ValueError("invalid teacher observation or bounded action")
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return windows, observations, actions, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("initial", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--additional", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")

    with args.manifest.open("rb") as stream:
        manifest_hash = file_digest(stream, "sha256").hexdigest()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    state = torch.load(args.initial, weights_only=True, map_location="cpu")
    layout = state["layout"]
    if layout not in (LOCAL_LAYOUT, TINY_SONIC_LAYOUT) or state["clips_sha256"] != manifest["train_digest"]:
        raise ValueError("policy initialization must use the frozen training split")
    windows, observations, actions, data_hashes = zip(*[
        samples(path, manifest_hash, manifest["train_digest"], layout, manifest["train_clips"])
        for path in [args.teacher, *args.additional]
    ], strict=True)

    torch.set_num_threads(1)
    torch.manual_seed(42)
    observations, actions = torch.from_numpy(np.concatenate(observations)), torch.from_numpy(np.concatenate(actions))
    actor = agent_factory(layout, LOCAL_OBS)()
    actor.load_state_dict(state["agent"])
    optimizer = torch.optim.AdamW(actor.actor.parameters(), lr=5e-4)

    def control(x):
        return LIMIT * actor.actor(x).tanh()

    with torch.no_grad():
        before = torch.mean(torch.abs(control(observations) - actions)).item()
    for _ in range(args.epochs):
        for indices in torch.randperm(len(actions)).split(128):
            loss = F.smooth_l1_loss(control(observations[indices]), actions[indices], beta=.10)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.actor.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
    with torch.no_grad():
        after = torch.mean(torch.abs(control(observations) - actions)).item()
    checkpoint = dict(layout=layout, clips_sha256=state["clips_sha256"],
                      seed=state["seed"], updates=0, imitation_rounds=state.get("imitation_rounds", 0) + args.epochs,
                      agent=actor.state_dict(), source_updates=state["updates"],
                      source_sha256=sha256(args.initial.read_bytes()).hexdigest(),
                      teacher_sha256=list(data_hashes))
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(args.output)
    print(json.dumps(dict(windows=sum(map(len, windows)), frames=len(actions), action_mae_before=before,
                          action_mae_after=after, epochs=args.epochs, teacher_sha256=list(data_hashes))), flush=True)


if __name__ == "__main__":
    main()
