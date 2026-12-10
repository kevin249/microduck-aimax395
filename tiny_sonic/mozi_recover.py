"""Fit and validate a small closed-loop MOZI landing policy on CPU."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .mozi_track import JOINTS, N, TICKS, Physics, Reference, new, perturbation
from .mozi_jump_onnx import HZ
from .upstream import pinned

LAYOUT = "mozi-gap-recover-v1"
SHAPE = (1, 4)
LIMIT = .16
FIELDS = ("gravity_x", "gravity_y", "gyro_y", "gyro_x")
RIGHT, LEFT = "right", "left"
PITCH = ("ankle_pitch", "hip_pitch", "knee", "shoulder_pitch")
ROLL = ("ankle_roll", "hip_roll")
ROWS = np.array([[JOINTS.index(f"{side}_{joint}") for joint in (*PITCH, *ROLL)] for side in (RIGHT, LEFT)])
ZERO = np.zeros(N, np.float32)
INTEGRATION = mj.mjtState.mjSTATE_INTEGRATION
META = dict(layout=LAYOUT, joints=",".join(JOINTS), fields=",".join(FIELDS), control_hz=str(HZ),
            limit_rad=str(LIMIT), activation="after_target_contact")


def features(body):
    # mj_step integrates qpos after computing xmat. Read the current attitude so
    # the first observation after snapshot restore matches a continuous rollout.
    w, x, y, z = body.data.qpos[body.base + 3:body.base + 7]
    wx, wy = body.data.qvel[body.vel + 3:body.vel + 5]
    return np.array([2 * (w * y - x * z), -2 * (y * z + w * x), wy, wx], np.float32)


def matrix(gains):
    # Both legs share the pitch and roll axes in the pinned MJCF.
    g = np.asarray(gains, np.float32).reshape(-1, 2)
    w = np.zeros((4, N), np.float32)
    for row in ROWS:
        w[np.ix_((0, 2), row[:len(PITCH)])] = g[:len(PITCH)].T
        w[np.ix_((1, 3), row[len(PITCH):])] = g[len(PITCH):].T
    return w


def infer(w, x):
    return np.clip(x @ w, -LIMIT, LIMIT)


def start(body, ref, perturb=None):
    """Run fixed takeoff and flight until the first control boundary after contact."""
    body.reset(perturb)
    for tick, block in enumerate(ref.commands):
        body.step(block, ZERO)
        if body.bad or body.failed:
            return None
        if body.landing is not None:
            return tick + 1
    return None


def snapshot(body, tick):
    state = np.empty(mj.mj_stateSize(body.model, INTEGRATION))
    mj.mj_getState(body.model, body.data, state, INTEGRATION)
    return (tick, state, body.steps, body.takeoff, body.landing, body.stable, body.supported,
            body.push, body.model.geom_friction[list(body.supports[:2]), 0].copy())


def restore(body, saved):
    tick, state, body.steps, body.takeoff, body.landing, body.stable, body.supported, body.push, friction = saved
    body.model.geom_friction[list(body.supports[:2]), 0] = friction
    # Reset warning counters and then restore qacc_warmstart, time and applied inputs as well.
    mj.mj_resetData(body.model, body.data)
    mj.mj_setState(body.model, body.data, state, INTEGRATION)
    body.bad = body.failed = False
    return tick


def recovery(body, ref, tick, policy):
    if tick is None:
        return body.report(), -5.
    total = 0.
    used = 0
    start_tick = tick
    for i in range(tick, TICKS):
        u = ZERO if policy is None else policy(features(body))
        body.step(ref.commands[i], u)
        used += 1
        if body.failed or body.bad:
            break
        s = features(body)
        root = body.root()
        stable = body.masks[1] == 3
        total += (float(stable) - 1.5 * np.dot(s[:2], s[:2]) - .015 * np.dot(s[2:], s[2:])
                  - .25 * abs(root[3]) - .05 * np.mean((u / LIMIT) ** 2))
    report = body.report()
    report.update(handoff_tick=start_tick, recovery_ticks=used)
    score = total / (TICKS - start_tick) if start_tick < TICKS else 0.
    return report, score + (3. if report["passed"] else -2.)


def rollout(body, ref, policy=None, perturb=None):
    return recovery(body, ref, start(body, ref, perturb), policy)[0]


def scenarios(body, ref, rng, count, scale):
    saved = []
    for i in range(5 * count):
        tick = start(body, ref, None if i == 0 else perturbation(rng, scale))
        if tick is not None and tick < TICKS:
            saved.append(snapshot(body, tick))
        if len(saved) == count:
            return saved
    raise RuntimeError("not enough landed training states")


def fit(upstream, ref, path, *, seed, rounds, population, count):
    body = Physics(upstream)
    rng = np.random.default_rng(seed)
    train = scenarios(body, ref, rng, count, .18)
    validation = scenarios(body, ref, rng, max(6, count // 2), .14)
    center = np.array([.38, .034, -.07, -.01, .05, .0, -.02, .0, -.35, -.035, .06, .008])
    spread = np.tile((.24, .026), 6)
    best = None
    best_key = (-1, -np.inf)

    def measure(g, states):
        w = matrix(g)
        policy = lambda x: infer(w, x)
        n = 0
        score = 0.
        for state in states:
            result, val = recovery(body, ref, restore(body, state), policy)
            n += result["passed"]
            score += val
        return n, score

    for iteration in range(rounds):
        if iteration and iteration % 4 == 0:
            train = scenarios(body, ref, rng, count, .18)
        candidates = center + rng.normal(size=(population, len(center))) * spread
        candidates[0] = center
        if best is not None:
            candidates[1] = best
        candidates = np.clip(candidates, -np.tile((1.5, .18), 6), np.tile((1.5, .18), 6))
        ranked = sorted(((measure(g, train), i) for i, g in enumerate(candidates)), reverse=True)
        for _, i in ranked[:max(2, population // 6)]:
            g = candidates[i]
            n, score = measure(g, validation)
            # Nominal gate is measured from the source, not from a restored snapshot.
            if (n, score) > best_key and rollout(body, ref, lambda x: infer(matrix(g), x))["passed"]:
                best, best_key = g.copy(), (n, score)
        elite = candidates[[i for _, i in ranked[:max(2, population // 5)]]]
        center = .65 * elite.mean(axis=0) + .35 * center
        spread = np.maximum(.70 * spread + .30 * elite.std(axis=0), np.tile((.065, .009), 6))
        print(f"round {iteration + 1:02d}: train {ranked[0][0][0]}/{len(train)}, "
              f"best validation with nominal pass {max(0, best_key[0])}/{len(validation)}", flush=True)
    if best is None:
        raise RuntimeError("no trained recovery candidate passed nominal jump; no model exported")
    new(path, json.dumps(dict(layout=LAYOUT, reference_sha256=ref.digest, seed=seed, rounds=rounds,
                              gains=best.tolist(), validation_passes=best_key[0], validation_cases=len(validation)),
                         indent=2, allow_nan=False).encode())


class Session:
    def __init__(self, path, ref):
        import onnxruntime as ort

        binary = Path(path).read_bytes()
        self.digest = sha256(binary).hexdigest()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(binary, opts, providers=["CPUExecutionProvider"])
        for nodes, name, shape in ((self.session.get_inputs(), "obs", list(SHAPE)),
                                   (self.session.get_outputs(), "residual", [1, N])):
            if len(nodes) != 1 or (nodes[0].name, nodes[0].shape, nodes[0].type) != (name, shape, "tensor(float)"):
                raise ValueError(f"incompatible {LAYOUT} {name}")
        meta = self.session.get_modelmeta().custom_metadata_map
        if any(meta.get(k) != v for k, v in dict(**META, reference_sha256=ref.digest).items()):
            raise ValueError("recovery ONNX does not match the reference")

    def infer(self, x):
        (y,) = self.session.run(["residual"], {"obs": np.asarray(x, np.float32).reshape(SHAPE)})
        if y.shape != (1, N) or not np.isfinite(y).all() or np.any(np.abs(y) > LIMIT + 1e-6):
            raise ValueError("invalid recovery ONNX output")
        return y[0]


def export(ref, fit_path, model):
    import tempfile
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    doc = json.loads(Path(fit_path).read_text(encoding="utf-8"))
    g = np.asarray(doc["gains"], np.float32)
    if (doc["layout"], doc["reference_sha256"]) != (LAYOUT, ref.digest) or g.shape != (12,) or not np.isfinite(g).all():
        raise ValueError("invalid recovery training artifact")
    w = matrix(g)
    tensors = [numpy_helper.from_array(v, k) for k, v in (("w", w), ("lo", np.float32(-LIMIT)), ("hi", np.float32(LIMIT)))]
    graph = helper.make_graph([helper.make_node("MatMul", ["obs", "w"], ["raw"]),
                               helper.make_node("Clip", ["raw", "lo", "hi"], ["residual"])], LAYOUT,
                              [helper.make_tensor_value_info("obs", TensorProto.FLOAT, list(SHAPE))],
                              [helper.make_tensor_value_info("residual", TensorProto.FLOAT, [1, N])], tensors)
    proto = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    helper.set_model_props(proto, dict(**META, reference_sha256=ref.digest))
    onnx.checker.check_model(proto)
    binary = proto.SerializeToString()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "test.onnx"
        path.write_bytes(binary)
        actor = Session(path, ref)
        for x in np.vstack((np.zeros(4, np.float32), np.random.default_rng(8).normal(0., .5, (30, 4)).astype(np.float32))):
            np.testing.assert_allclose(actor.infer(x), infer(w, x), atol=1e-7)
    new(model, binary)


def evaluate(upstream, ref, model, seeds, scale):
    body = Physics(upstream)
    actor = Session(model, ref)
    nominal = rollout(body, ref, actor.infer)
    nominal_baseline = rollout(body, ref)
    cases = {}
    for seed in seeds:
        params = perturbation(np.random.default_rng(seed), scale)
        cases[str(seed)] = dict(baseline=rollout(body, ref, perturb=params), policy=rollout(body, ref, actor.infer, params))
    before = sum(row["baseline"]["passed"] for row in cases.values())
    after = sum(row["policy"]["passed"] for row in cases.values())
    return dict(layout=LAYOUT, reference_sha256=ref.digest, model_sha256=actor.digest, nominal=nominal,
                nominal_baseline=nominal_baseline, scale=scale, baseline_passes=before, policy_passes=after,
                scenarios=len(cases), passed=nominal["passed"] and nominal_baseline["passed"] and after > before,
                cases=cases)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    train = sub.add_parser("fit")
    train.add_argument("reference", type=Path)
    train.add_argument("output", type=Path)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--rounds", type=int, default=20)
    train.add_argument("--population", type=int, default=24)
    train.add_argument("--count", type=int, default=12)
    exp = sub.add_parser("export")
    exp.add_argument("reference", type=Path)
    exp.add_argument("fit", type=Path)
    exp.add_argument("model", type=Path)
    check = sub.add_parser("evaluate")
    check.add_argument("reference", type=Path)
    check.add_argument("model", type=Path)
    check.add_argument("--report", type=Path, required=True)
    check.add_argument("--scale", type=float, default=.10)
    check.add_argument("--seeds", type=int, nargs="+", default=list(range(1001, 1021)))
    for p in (train, check):
        p.add_argument("--upstream", type=Path)
    a = cli.parse_args()
    ref = Reference(a.reference)
    if a.mode == "export":
        export(ref, a.fit, a.model)
        return
    upstream = pinned("mozi_rl", a.upstream)
    if a.mode == "fit":
        if a.rounds < 1 or a.population < 4 or a.count < 2 or a.output.exists():
            train.error("choose a fresh output, positive rounds, population >= 4 and count >= 2")
        fit(upstream, ref, a.output, seed=a.seed, rounds=a.rounds, population=a.population, count=a.count)
    else:
        if not 0 < a.scale <= 1 or len(set(a.seeds)) != len(a.seeds):
            check.error("scale must be in (0,1] and seeds must be unique")
        report = evaluate(upstream, ref, a.model, a.seeds, a.scale)
        new(a.report, json.dumps(report, indent=2, allow_nan=False).encode())
        print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=2, allow_nan=False))
        if not report["passed"]:
            raise SystemExit(2)


if __name__ == "__main__":
    main()