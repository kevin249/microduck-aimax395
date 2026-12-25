"""CPU ONNX contract and offline benchmark for the scripted MOZI jump."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np

from .mozi_robot import MODEL_ID, VARIANT

DT = .004
SUBSTEPS = 5
HZ = 50
JOINTS = tuple(f"{side}_{joint}" for side in ("right", "left")
               for joint in ("hip_pitch", "knee", "ankle_pitch", "shoulder_pitch"))
SHAPE = (1, SUBSTEPS, len(JOINTS))
METADATA = dict(layout="mozi-gap-v1", robot="moziv1.1-1128" if VARIANT=="v2-visual" else MODEL_ID, joints=",".join(JOINTS),
                control_hz=str(HZ), substep_ms="4", substeps=str(SUBSTEPS),
                output_units="absolute_radians", source="scripted_position_trajectory")

# Offline-tuned targets for hip pitch, knee, ankle pitch and shoulder pitch, mirrored by name.
ORIGINAL_KEYFRAMES = (
    (.180000, (0., 0., 0., 0.)),
    (.530000, (-.414710, .465359, -.576621, .212431)),   # crouch and lean
    (.568582, (-.095734, -.040064, .676201, .353465)),  # push off
    (.621746, (-.574475, .452100, .214567, -1.275761)), # tuck and swing
    (.668584, (-.495282, .381108, -.538179, -.272778)), # reach for the landing
    (.828584, (-.050000, .100000, -.113726, 0.)),      # settle and hold
)

# V2 仅调整位置伺服演示。保持与验证时相同的计算顺序，避免提前舍入。
V2_KEYFRAMES = (
    ORIGINAL_KEYFRAMES[0],
    (.530000, (-.414710, .465359 + .010, -.576621, .212431)),
    *ORIGINAL_KEYFRAMES[2:5],
    (.828584 + .040, (-.050000, .100000, -.113726 + .080, 0.)),
)
KEYFRAMES = ORIGINAL_KEYFRAMES if VARIANT in ("v1","v2-visual") else V2_KEYFRAMES


def targets(sim_time):
    """Return absolute simulated joint targets in the ONNX ABI joint order."""
    for (start, before), (end, after) in zip(KEYFRAMES[:-1], KEYFRAMES[1:], strict=True):
        if sim_time < end:
            u = np.clip((sim_time - start) / (end - start), 0., 1.)
            blend = u * u * (3. - 2. * u)
            q = np.asarray(before) + blend * (np.asarray(after) - before)
            return np.tile(q, 2)
    return np.tile(KEYFRAMES[-1][1], 2)


def reference_blocks():
    end = int(np.ceil(KEYFRAMES[-1][0] * HZ))
    return np.array([targets(step * DT) for step in range((end + 1) * SUBSTEPS)],
                    dtype=np.float32).reshape(-1, SUBSTEPS, len(JOINTS))


class JumpSession:
    """Strict, single-thread CPU inference. No simulation or hardware IO."""

    def __init__(self, path):
        import onnxruntime as ort

        binary = Path(path).read_bytes()
        self.sha256 = sha256(binary).hexdigest()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(binary, opts, providers=["CPUExecutionProvider"])
        for nodes, name, shape, dtype in ((self.session.get_inputs(), "tick", [1], "tensor(int64)"),
                                           (self.session.get_outputs(), "targets", list(SHAPE), "tensor(float)")):
            if len(nodes) != 1 or (nodes[0].name, nodes[0].shape, nodes[0].type) != (name, shape, dtype):
                raise ValueError(f"incompatible mozi-gap-v1 ONNX {name} contract")
        meta = self.session.get_modelmeta().custom_metadata_map
        if any(meta.get(key) != value for key, value in METADATA.items()):
            raise ValueError("incompatible mozi-gap-v1 ONNX metadata")

    def infer(self, tick):
        if not 0 <= tick < 2**63:
            raise ValueError("expected a nonnegative int64 control tick")
        (block,) = self.session.run(["targets"], {"tick": np.array([tick], dtype=np.int64)})
        if block.shape != SHAPE or block.dtype != np.float32 or not np.isfinite(block).all():
            raise ValueError("invalid mozi-gap-v1 ONNX targets")
        return block[0]


def export(output):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    output = Path(output).resolve()
    blocks = reference_blocks()
    initializers = [numpy_helper.from_array(blocks, "reference"),
                    numpy_helper.from_array(np.array(len(blocks) - 1, dtype=np.int64), "last_tick")]
    graph = helper.make_graph([helper.make_node("Min", ["tick", "last_tick"], ["safe_tick"]),
                               helper.make_node("Gather", ["reference", "safe_tick"], ["targets"])],
                              "mozi-gap-v1", [helper.make_tensor_value_info("tick", TensorProto.INT64, [1])],
                              [helper.make_tensor_value_info("targets", TensorProto.FLOAT, list(SHAPE))], initializers)
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    helper.set_model_props(model, METADATA)
    onnx.checker.check_model(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Do not overwrite a model the user may already be testing.
    with output.open("xb") as stream:
        stream.write(model.SerializeToString())
    return output


def benchmark(model, rounds):
    """Compare every reference block and time CPU inference without any actuator access."""
    runner = JumpSession(model)
    blocks = reference_blocks()
    worst = 0.
    for tick in range(len(blocks) + 1):  # Includes holding the last pose past the trajectory.
        expected = blocks[min(tick, len(blocks) - 1)]
        worst = max(worst, float(np.max(np.abs(runner.infer(tick) - expected))))
    samples = np.empty(rounds, dtype=np.float64)
    for tick in range(rounds):
        start = perf_counter_ns()
        runner.infer(tick % (len(blocks) + 1))
        samples[tick] = (perf_counter_ns() - start) / 1e6
    return dict(layout=METADATA["layout"], model_sha256=runner.sha256, machine=platform.machine(),
                execution_provider="CPUExecutionProvider", control_hz=HZ, rounds=rounds,
                checked_ticks=len(blocks) + 1, max_target_error_rad=worst,
                p50_ms=float(np.median(samples)), p99_ms=float(np.percentile(samples, 99)),
                max_ms=float(samples.max()), over_20ms=int((samples > 1000 / HZ).sum()),
                parity_passed=worst <= 2e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("export")
    make.add_argument("model", type=Path)
    bench = sub.add_parser("benchmark")
    bench.add_argument("model", type=Path)
    bench.add_argument("--rounds", type=int, default=1000)
    args = parser.parse_args()
    try:
        if args.command == "export":
            print(export(args.model))
            return
        if args.rounds < 1:
            bench.error("--rounds must be positive")
        result = benchmark(args.model, args.rounds)
        print(json.dumps(result, indent=2, allow_nan=False))
        if not result["parity_passed"]:
            raise SystemExit(2)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
