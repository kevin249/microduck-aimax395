"""只在训练片段采集的舵机与 IMU 历史上拟合左右足连续竖直载荷。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from tiny_sonic.mozi_mocap_train import (LIMIT, LOCAL_OBS, ROUTE_ERROR_DIM, ROUTE_ERROR_LAYOUT,
                                         LocalEpisode, Scene, agent_factory, load_clips, prepare_local_commands)
from tiny_sonic.mozi_sole_targets import attach
from tiny_sonic.mozi_stance_control import prepare_stance_control
from tiny_sonic.mozi_start_study import _normal_load
from tiny_sonic.mozi_tracking_study import choose_windows
from tiny_sonic.mozi_virtual_contact import (HISTORY_LAGS, JOINT_NAMES, MODEL_SHAPES, ContactModel,
                                             LoadModel, ServoPacket, history_rows, checkpoint_contact_mode)
from tiny_sonic.upstream import pinned


def initialize(up, clips, contact, state):
    global sampler
    torch.set_num_threads(1)
    agent = agent_factory(ROUTE_ERROR_LAYOUT, LOCAL_OBS + ROUTE_ERROR_DIM)().eval()
    agent.load_state_dict(state)
    scenes = {mode: Scene(up, actuator=mode, contact_reset=True, leg_command_speed=11.)
              for mode in ("bam", "bam-random")}
    sampler = scenes, {c.name: c for c in clips}, contact, agent.actor


@torch.inference_mode()
def collect(task):
    scenes, clips, contact, actor = sampler
    case, mode, seed = task
    scene = scenes[mode]
    body = LocalEpisode(scene, plastic_flex="random" if mode == "bam-random" else "rigid", flex_seed=seed)
    body.contact_observation, body.contact_model, body.observe_route_error = "virtual", contact, True
    reader = ServoPacket(scene)
    weight = scene.model.body_mass.sum() * abs(scene.model.opt.gravity[2])
    obs = body.reset(clips[case["clip"]], case["start"])
    packets, loads = [], []
    while True:
        packets.append(reader(body))
        loads.append(_normal_load(body.scene, body) / weight)
        if body.tick == case["stop"]:
            break
        _, reason, stats = body.step(LIMIT * actor(torch.from_numpy(obs)).tanh().numpy())
        if stats is None or reason == "unexpected_fall":
            break
        obs = body.observation()
    return history_rows(np.stack(packets)), np.array(loads, dtype=np.float32)


def fit(rows, output):
    torch.manual_seed(42)
    x, y = (np.concatenate(items) for items in zip(*rows))
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1.e-4] = 1.
    inputs = torch.from_numpy(np.clip((x-center)/scale, -8., 8.))
    labels = torch.from_numpy(y).clamp(0., 2.)
    layers = [nn.Linear(a,b) for a,b in MODEL_SHAPES]
    net = nn.Sequential(layers[0], nn.Tanh(), layers[1], nn.Tanh(), layers[2], nn.Sigmoid())
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002)
    for _ in range(40):
        for batch in torch.randperm(len(inputs)).split(256):
            pred = 2. * net(inputs[batch])
            target = labels[batch]
            def fractions(v):
                return v / v.sum(1, keepdim=True).clamp_min(.25)
            loss = nn.functional.smooth_l1_loss(pred, target, beta=.1)
            loss += .5 * (fractions(pred)-fractions(target)).abs().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    params = {k:v for i, layer in enumerate(layers) for k,v in
              ((f"weight_{i}", layer.weight.detach().numpy().T), (f"bias_{i}", layer.bias.detach().numpy()))}
    np.savez_compressed(output, schema=LoadModel.schema, joint_names=JOINT_NAMES, history_lags=HISTORY_LAGS,
                        center=center, scale=scale, **params)
    model = LoadModel.load(output)
    np.testing.assert_allclose(model.predict(x[:16]), 2.*net(inputs[:16]).detach().numpy(), atol=2.e-6)
    return model


def metrics(model, rows):
    x, y = (np.concatenate(items) for items in zip(*rows))
    predicted = model.predict(x)
    valid = y.sum(1) >= .25
    double = np.min(y, axis=1) >= .12
    def right(v):
        return v[:,0]/np.maximum(v.sum(1), 1.e-6)
    delta = np.abs(right(predicted)-right(y))
    return dict(frames=len(y), per_foot_mae_bw=float(np.abs(predicted-y).mean()),
                supported_frames=int(valid.sum()), right_share_mae=float(delta[valid].mean()),
                double_frames=int(double.sum()), double_share_mae=float(delta[double].mean()) if double.any() else None)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("split","targets","upstream","checkpoint","contact","output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    torch.set_num_threads(1)
    up = pinned("mozi_rl", args.upstream)
    manifest = json.loads((args.split/"manifest.json").read_text(encoding="utf-8"))
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    contact = ContactModel.load(args.contact)
    if (state["layout"] != ROUTE_ERROR_LAYOUT or state["clips_sha256"] != manifest["train_digest"]
            or checkpoint_contact_mode(state, contact, "bam") != "virtual"):
        raise ValueError("需要同一划分的虚拟触地路线策略")
    report = {}
    for tag, count in (("train",9), ("holdout",3)):
        refs = args.split/f"{tag}-refs"
        clips, digest = load_clips(refs, count)
        if digest != manifest[f"{tag}_digest"]:
            raise ValueError("冻结划分不一致")
        prepare_local_commands(up, clips)
        scene = Scene(up)
        attach(args.targets/tag, refs, clips, scene, reset_from_targets=True)
        prepare_stance_control(clips, scene.model, 0, True, preview_radius=9)
        windows = ([w for c in clips for w in choose_windows(c)] if tag == "train" else manifest["windows"])
        tasks = [(w, mode, 1234+i) for i,w in enumerate(windows)
                 for mode in (("bam","bam-random") if tag == "train" else ("bam",))]
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                                 initargs=(up, clips, contact, state["agent"])) as pool:
            rows = list(pool.map(collect, tasks))
        if tag == "train":
            model = fit(rows, args.output)
            report["digest"] = model.digest
        report[tag] = dict(windows=len(windows),rollouts=len(rows),**metrics(model, rows))
        print(tag, report[tag], flush=True)
    args.output.with_suffix(".json").write_text(json.dumps(report,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
