"""Command-line entry point for recording, training, evaluation and shadow fixtures."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path

from .contract import HEAD, OBS, Clip, Observation
from .upstream import pinned


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    record = sub.add_parser("record")
    record.add_argument("--expert", type=Path, required=True)
    record.add_argument("--out", type=Path, required=True)
    record.add_argument("--expert-scale", type=float, default=.9)
    train = sub.add_parser("train")
    train.add_argument("--device", default="cuda:0")
    train.add_argument("--num-envs", type=int)
    train.add_argument("--updates", type=int, default=1000)
    train.add_argument("--horizon", type=int, default=64)
    train.add_argument("--minibatch", type=int, default=1024)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--resume", type=Path)
    train.add_argument("--init", type=Path)
    train.add_argument("--lr", type=float, default=3e-4)
    train.add_argument("clips", type=Path, nargs="+")
    imitation = sub.add_parser("imitate")
    imitation.add_argument("--expert", type=Path, required=True)
    imitation.add_argument("--refs", type=Path, required=True)
    imitation.add_argument("--out", type=Path, required=True)
    imitation.add_argument("--rounds", type=int, default=16)
    exp = sub.add_parser("export")
    exp.add_argument("checkpoint", type=Path)
    exp.add_argument("model", type=Path)
    sim = sub.add_parser("sim")
    sim.add_argument("model", type=Path)
    sim.add_argument("clips", type=Path, nargs="+")
    sim.add_argument("--report", type=Path)
    sim.add_argument("--viewer", action="store_true")
    sim.add_argument("--seeds", type=int, nargs="+")
    fix = sub.add_parser("fixture")
    fix.add_argument("model", type=Path)
    fix.add_argument("clip", type=Path)
    fix.add_argument("out", type=Path)
    for p in (record, train, imitation, sim, fix):
        p.add_argument("--upstream", type=Path)
        p.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()

    if args.command == "export":
        from .train import export
        export(args.checkpoint, args.model)
        return

    upstream = pinned("microduck_rl", args.upstream)
    if args.command == "train":
        import torch
        from .env import CpuPhysics, GpuPhysics, TrackingEnv
        from .train import train as ppo

        clips = [Clip.load(c) for c in args.clips]
        n = args.num_envs if args.num_envs is not None else (1 if args.device == "cpu" else 512)
        if args.device == "cpu" and n == 1:
            physics = CpuPhysics(upstream, args.seed)
        elif args.device.startswith("cuda") and n > 0 and torch.cuda.is_available():
            import mjlab_microduck
            if not Path(mjlab_microduck.__file__).resolve().is_relative_to(upstream / "src"):
                cli.error("GPU training must use the pinned upstream's uv environment")
            physics = GpuPhysics(n, args.device, args.seed)
        else:
            cli.error("use --device cpu --num-envs 1 for smoke testing, or the pinned Linux CUDA environment")
        try:
            ppo(TrackingEnv(physics, clips, args.seed), clips, args.out, updates=args.updates,
                horizon=args.horizon, minibatch=args.minibatch, seed=args.seed, resume=args.resume, init=args.init, lr=args.lr)
        finally:
            physics.close()
        return

    from .sim import Body, record as collect, replay, session
    body = Body(upstream, args.seed)
    if args.command == "imitate":
        import onnxruntime as ort
        from .imitate import imitate
        meta = json.loads((args.refs / "provenance.json").read_text(encoding="utf-8"))
        if sha256(args.expert.read_bytes()).hexdigest() != meta["expert_sha256"]:
            cli.error("imitation expert does not match reference provenance")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        expert = ort.InferenceSession(str(args.expert), sess_options=opts, providers=["CPUExecutionProvider"])
        names = ("left", "right")
        imitate(body, expert, [Clip.load(args.refs / f"{n}.json") for n in names],
                [meta["amplitudes_rad"][n] for n in names], meta["expert_scale"], args.out, args.rounds, args.seed)
        return
    if args.command == "record":
        import onnxruntime as ort
        expert = ort.InferenceSession(str(args.expert), providers=["CPUExecutionProvider"])
        args.out.mkdir(parents=True, exist_ok=True)
        amplitudes = {"left": .25, "right": -.25, "heldout_left": .16, "heldout_right": -.16}
        clips = {name: collect(body, amplitude, expert, args.expert_scale) for name, amplitude in amplitudes.items()}
        for name, clip in clips.items():
            clip.save(args.out / f"{name}.json")
            print(f"{name}: {len(clip.frames)} frames, peak |yaw|={abs(clip.frames[:, HEAD]).max():.3f} rad")
        (args.out / "provenance.json").write_text(json.dumps(dict(expert_sha256=sha256(args.expert.read_bytes()).hexdigest(),
            expert_scale=args.expert_scale, seed=args.seed, amplitudes_rad=amplitudes), indent=2), encoding="utf-8")
        return

    sess = session(args.model)
    def infer(x):
        return sess.run(["actions"], {"obs": x.reshape(1, OBS)})[0][0]

    if args.command == "sim":
        report = {}
        from numpy.random import default_rng
        for seed in args.seeds or [args.seed]:
            for path in args.clips:
                body.rng = default_rng(seed)
                view = nullcontext()
                if args.viewer:
                    from mujoco.viewer import launch_passive
                    view = launch_passive(body.model, body.data)
                with view as viewer:
                    report[f"{path} [seed={seed}]"] = replay(body, Clip.load(path), infer, viewer)
        content = json.dumps(dict(model_sha256=sha256(args.model.read_bytes()).hexdigest(), clips=report), indent=2)
        print(content)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(content, encoding="utf-8")
        if not all(row["passed"] for row in report.values()):
            raise SystemExit(2)
    else:
        clip = Clip.load(args.clip)
        obs = Observation()
        rows = []
        for k in range(len(clip.frames) + 1):
            gyro, gravity, q, qd = body.sense()
            x = obs.build(gyro, gravity, q, qd, clip, k)
            a = infer(x)
            rows.append(dict(gyro=gyro.tolist(), gravity=gravity.tolist(), q=q.tolist(), qd=qd.tolist(),
                             obs=x.tolist(), actions=a.tolist()))
            body.step(obs.accept(a))
            if body.fallen():
                raise RuntimeError("fixture rollout fell; run sim acceptance before generating a fixture")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()