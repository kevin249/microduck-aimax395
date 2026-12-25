"""在冻结的 MOZI 走停转划分上训练和复验虚拟触地估计器。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.evaluate_mozi_load_estimator import match_transitions, support_state, transitions
from tiny_sonic.mozi_mocap_reference import CONTROL_HZ
from tiny_sonic.mozi_mocap_train import LIMIT, LocalEpisode, Scene, TinySonicAgent, load_clips, prepare_local_commands
from tiny_sonic.mozi_sole_targets import attach
from tiny_sonic.mozi_stance_control import prepare_stance_control
from tiny_sonic.mozi_start_study import _normal_load
from tiny_sonic.mozi_tracking_study import choose_windows
from tiny_sonic.mozi_virtual_contact import (HISTORY_LAGS, JOINT_NAMES, JOINT_WIDTH, MODEL_SHAPES,
                                           ContactModel, ServoPacket, history_rows)
from tiny_sonic.upstream import pinned


_capture = None


def init_capture(upstream, clips, weights):
    global _capture
    torch.set_num_threads(1)
    agent = TinySonicAgent().eval()
    agent.load_state_dict(weights)
    scenes = {mode: Scene(upstream, actuator=mode, contact_reset=True, leg_command_speed=11.)
              for mode in ("bam", "bam-random")}
    _capture = scenes, {clip.name: clip for clip in clips}, agent.actor


@torch.inference_mode()
def capture(task):
    scenes, clips, actor = _capture
    case, mode, seed = task
    scene = scenes[mode]
    clip = clips[case["clip"]]
    body = LocalEpisode(scene, plastic_flex="random" if mode == "bam-random" else "rigid", flex_seed=seed)
    reader = ServoPacket(scene)
    weight = scene.model.body_mass.sum() * abs(scene.model.opt.gravity[2])
    observation = body.reset(clip, case["start"])
    packets, load = [], []
    while True:
        packets.append(reader(body))
        load.append(_normal_load(scene, body) / weight)
        if body.tick >= case["stop"]:
            break
        action = LIMIT * actor(torch.from_numpy(observation)).tanh().numpy()
        _, reason, stats = body.step(action)
        if stats is None or reason == "unexpected_fall":
            break
        observation = body.observation()
    return np.stack(packets), np.stack(load)


def input_history(packets, mode):
    if mode != "all":
        packets = packets.copy()
        load_start = 3 * JOINT_WIDTH
        begin = packets[:, load_start:load_start + JOINT_WIDTH]
        roll_indices = [i for i, name in enumerate(JOINT_NAMES) if name.endswith("ankle_roll")]
        selected = roll_indices if mode == "roll" else []
        begin[:, [i for i in range(JOINT_WIDTH) if i not in selected]] = 0.
    return history_rows(packets)


def train_estimator(records, mode):
    torch.manual_seed(42)
    x = np.concatenate([input_history(packets, mode) for packets, _ in records])
    y = np.concatenate([support_state(load).astype(np.float32) for _, load in records])
    event_weights = []
    for _, load in records:
        labels = support_state(load)
        edges = np.abs(np.diff(labels.astype(np.float32), axis=0, prepend=labels[:1]))
        event_weights.append(1. + 2. * edges)
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-4] = 1.
    data = torch.from_numpy(np.clip((x - center) / scale, -8., 8.))
    truth, weight = torch.from_numpy(y), torch.from_numpy(np.concatenate(event_weights))
    layers = tuple(nn.Linear(a, b) for a, b in MODEL_SHAPES)
    model = nn.Sequential(layers[0], nn.Tanh(), layers[1], nn.Tanh(), layers[2])
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0002)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    for _ in range(25):
        for batch in torch.randperm(len(data)).split(256):
            optimizer.zero_grad(set_to_none=True)
            loss = (loss_fn(model(data[batch]), truth[batch]) * weight[batch]).mean()
            loss.backward()
            optimizer.step()
    return model.eval(), center, scale, layers


def event_totals(traces, entering):
    delays, missed, extra = [], 0, 0
    for truth, prediction in traces:
        for side in range(2):
            actual = transitions(truth[:, side], entering)
            estimated = transitions(prediction[:, side], entering)
            paired, lost, false = match_transitions(actual, estimated, CONTROL_HZ)
            delays.extend(paired)
            missed += lost
            extra += false
    absolute = np.abs(delays)
    return dict(truth=len(delays) + missed, matched=len(delays), missed=missed, false=extra,
                within_40ms=int((absolute < .040).sum()),
                median_abs_ms=float(np.median(absolute) * 1000) if delays else None,
                p90_abs_ms=float(np.quantile(absolute, .9) * 1000) if delays else None)


@torch.inference_mode()
def evaluate(records, model, center, scale, mode):
    traces = []
    for packets, load in records:
        x = np.clip((input_history(packets, mode) - center) / scale, -8., 8.)
        estimate = model(torch.from_numpy(x)).numpy() >= 0.
        traces.append((support_state(load), estimate))
    truth = np.concatenate([a for a, _ in traces])
    pred = np.concatenate([b for _, b in traces])
    tp = int((truth & pred).sum())
    return dict(support_f1=2*tp / max(1, int(truth.sum() + pred.sum())),
                touchdown=event_totals(traces, entering=True), liftoff=event_totals(traces, entering=False))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", type=Path)
    cli.add_argument("targets", type=Path)
    cli.add_argument("upstream", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    torch.set_num_threads(1)
    upstream = pinned("mozi_rl", args.upstream)
    manifest = json.loads((args.split / "manifest.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    batches = {}
    for tag, count in (("train", 9), ("holdout", 3)):
        refs = args.split / f"{tag}-refs"
        clips, fingerprint = load_clips(refs, count)
        if fingerprint != manifest[f"{tag}_digest"] or (tag == "train" and checkpoint["clips_sha256"] != fingerprint):
            raise ValueError("轨迹与冻结划分或采集策略不匹配")
        prepare_local_commands(upstream, clips)
        scene = Scene(upstream)
        attach(args.targets / tag, refs, clips, scene, reset_from_targets=True)
        prepare_stance_control(clips, scene.model, 0, True, preview_radius=9)
        windows = ([case for clip in clips for case in choose_windows(clip)] if tag == "train" else manifest["windows"])
        tasks = [(case, "bam-random" if tag == "train" and i % 2 else "bam", 1234 + i)
                 for i, case in enumerate(windows)]
        if not tasks:
            raise ValueError("没有可用的采集窗口")
        print(f"{tag}: {len(tasks)} windows", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_capture,
                                 initargs=(upstream, clips, checkpoint["agent"])) as pool:
            batches[tag] = list(pool.map(capture, tasks))
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"windows": {tag: len(rows) for tag, rows in batches.items()},
              "frames": {tag: sum(len(p) for p, _ in rows) for tag, rows in batches.items()}, "models": {}}
    for mode in ("state", "roll", "all"):
        model, center, scale, layers = train_estimator(batches["train"], mode)
        report["models"][mode] = evaluate(batches["holdout"], model, center, scale, mode)
        if mode == "all":
            weights = {key: array for i, layer in enumerate(layers) for key, array in
                       ((f"weight_{i}", layer.weight.detach().numpy().T), (f"bias_{i}", layer.bias.detach().numpy()))}
            output = args.output / "contact-model.npz"
            np.savez_compressed(output, schema=1, joint_names=JOINT_NAMES, history_lags=HISTORY_LAGS,
                                center=center, scale=scale, **weights)
            sample = input_history(batches["holdout"][0][0], "all")[:8]
            standardized = np.clip((sample - center) / scale, -8., 8.)
            with torch.inference_mode():
                expected = model(torch.from_numpy(standardized)).sigmoid().numpy()
            np.testing.assert_allclose(ContactModel.load(output).predict(sample), expected, atol=1e-6)
    (args.output / "contact-estimator.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
