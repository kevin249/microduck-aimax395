from hashlib import sha256
import json
import os
import runpy
import subprocess
import sys

import numpy as np
from onnx import TensorProto, helper, save
import pytest

from tiny_sonic.upstream import ROOT, pinned


def test_reference_platform_identity_and_floor():
    from tiny_sonic.mozi_mocap import _reference_step_index, _reference_step_surface

    low = np.array([[0., 0.], [.10, 0.]])
    high = low + .10
    top = np.array([.07, .07])
    sole = np.array([[.09, .05, .07], [.11, .05, .071], [.12, .06, .07]])
    assert _reference_step_index(sole, low, high, top) == 1
    assert _reference_step_surface(sole, low, high, top) == .07
    assert _reference_step_index(sole + [0., 0., .02], low, high, top) is None
    assert _reference_step_index(sole - [0., 0., .07], low, high, top) is None
    floor = sole - [.3, 0., .07]
    assert _reference_step_index(floor, low, high, top) == -1
    assert _reference_step_surface(floor, low, high, top) == 0.


@pytest.fixture(scope="module")
def upstream():
    if not (ROOT / ".upstream/mozi_rl").exists():
        pytest.skip("fetch MOZI assets with python -m tiny_sonic.upstream mozi_rl")
    return pinned("mozi_rl")


def cli(*args, cwd):
    return subprocess.run([sys.executable, "-m", "tiny_sonic", "sim-mozi", *map(str, args)],
                          cwd=cwd, capture_output=True, text=True, check=False)


def test_mozi_rejects_nonpositive_steps():
    result = cli("--steps", 0, cwd=ROOT)
    assert result.returncode == 2
    assert "--steps must be positive" in result.stderr


def test_mozi_headless_preview(upstream):
    result = cli("--upstream", upstream, "--steps", 400, cwd=ROOT)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    from tiny_sonic.mozi_robot import MODEL_ID
    assert report["robot"] == MODEL_ID
    assert report["actuators"] == 19
    assert report["steps"] == report["expected_steps"] == 400
    assert report["simulated_s"] == pytest.approx(2.)
    assert report["finite"] and not report["fell"]
    assert .18 < report["root_height_m"] < .24
    lo, hi = report["head_range_rad"]
    assert lo < -.2 and hi > .2


def test_mozi_bvh_preview_and_free_root(upstream):
    pytest.importorskip("scipy")
    sample = upstream / "tools/sample_motion/freestyle_dance.bvh"
    args = ("--bvh", sample, "--bvh-start", 1, "--bvh-duration", .5)
    preview = cli(*args, cwd=ROOT)
    physics = cli(*args, "--bvh-physics", cwd=ROOT)
    assert preview.returncode == 0, preview.stderr
    assert physics.returncode == 0, physics.stderr
    pose, dynamics = (json.loads(result.stdout) for result in (preview, physics))
    assert pose["mode"] == "kinematic" and dynamics["mode"] == "free_root_servo"
    assert pose["source_start_s"] == dynamics["source_start_s"] == 1.
    assert pose["duration_s"] == dynamics["duration_s"] == pytest.approx(.5)
    assert pose["finite"] and dynamics["finite"]
    assert pose["root_mae_m"] is None
    assert dynamics["root_mae_m"] > .001
    assert dynamics["steps"] == dynamics["expected_steps"] == 100


def test_mozi_jumps_between_boxes(upstream):
    from tiny_sonic.mozi_jump import _platform_scene

    model = _platform_scene(upstream)
    source, target = model.geom("takeoff_box"), model.geom("landing_box")
    assert target.pos[0] - target.size[0] - (source.pos[0] + source.size[0]) == pytest.approx(.10)
    assert source.pos[2] + source.size[2] == pytest.approx(target.pos[2] + target.size[2])
    result = cli("--jump-gap", cwd=ROOT)
    assert result.returncode == 0, result.stderr or result.stdout
    report = json.loads(result.stdout)
    assert report["passed"] and report["finite"] and not report["invalid_contact"]
    assert report["steps"] == 750 and report["gap_m"] == pytest.approx(.10)
    assert 0 < report["takeoff_s"] < report["landing_s"]
    assert report["airborne_s"] >= .08 and report["rise_m"] > .05
    assert report["displacement_m"] > .15 and report["stable_landing_s"] >= .50


def test_mozi_jump_requires_landing(upstream):
    result = cli("--jump-gap", "--steps", 120, cwd=ROOT)
    assert result.returncode == 2
    report = json.loads(result.stdout)
    assert report["finite"] and not report["passed"]
    assert report["landing_s"] is None and report["stable_landing_s"] == 0


def test_mozi_onnx_jump(upstream, tmp_path):
    from onnx import load, numpy_helper
    from tiny_sonic.mozi_jump_onnx import benchmark, export

    model = export(tmp_path / "jump.onnx")
    parity = benchmark(model, rounds=20)
    assert parity["parity_passed"] and parity["max_target_error_rad"] == 0
    with pytest.raises(FileExistsError):
        export(model)
    result = cli("--jump-gap", "--jump-onnx", model, cwd=ROOT)
    assert result.returncode == 0, result.stderr or result.stdout
    report = json.loads(result.stdout)
    assert report["passed"] and report["controller"] == "onnx_joint_jump"
    assert report["control_hz"] == 50 and report["inferences"] == 150
    assert report["model_sha256"] == parity["model_sha256"]
    assert report["stable_landing_s"] >= .50

    # Keep the same contract, but output zero for every joint. The simulator must not
    # fall back to the scripted jump, so this artifact cannot complete the crossing.
    graph = load(model)
    reference = next(tensor for tensor in graph.graph.initializer if tensor.name == "reference")
    reference.CopyFrom(numpy_helper.from_array(np.zeros(tuple(reference.dims), np.float32), "reference"))
    zero_model = tmp_path / "zero.onnx"
    save(graph, zero_model)
    no_jump = cli("--jump-gap", "--jump-onnx", zero_model, cwd=ROOT)
    assert no_jump.returncode == 2, no_jump.stderr
    assert json.loads(no_jump.stdout)["landing_s"] is None

    del graph.metadata_props[:]
    save(graph, zero_model)
    rejected = cli("--jump-gap", "--jump-onnx", zero_model, cwd=ROOT)
    assert rejected.returncode == 2
    assert "incompatible mozi-gap-v1 ONNX metadata" in rejected.stderr


def test_mozi_policy_bridge(upstream, tmp_path, monkeypatch):
    # Exercise the real upstream parser, hash check, ONNX Runtime and BAM without trained weights.
    monkeypatch.setenv("PYTHONPATH", str(ROOT), prepend=os.pathsep)
    robot = runpy.run_path(str(upstream / "rl/tasks/walk/robot.py"))
    model = tmp_path / "policy.onnx"
    output = helper.make_tensor("zero", TensorProto.FLOAT, [1, 18], np.zeros(18, np.float32))
    graph = helper.make_graph([helper.make_node("Constant", [], ["actions"], value=output)], "smoke",
                              [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 63])],
                              [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 18])])
    onnx = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid("", 17)])
    meta = robot["onnx_metadata"]("walk")
    helper.set_model_props(onnx, meta)
    save(onnx, model)
    policy = tmp_path / "policy.json"
    digest = sha256(model.read_bytes()).hexdigest()
    descriptor = dict(schema="mozi.policy/v2", role="velocity", training_contract=meta,
                      onnx=dict(file=model.name, sha256=digest))
    policy.write_text(json.dumps(descriptor), encoding="utf-8")

    result = cli("--policy", policy.name, "--steps", 8, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["recipe"] == "walk" and report["onnx_sha256"] == digest
    assert report["completed_steps"] == 8
    assert np.isfinite(report["mean_velocity"]).all()

    descriptor["onnx"]["sha256"] = "0" * 64
    policy.write_text(json.dumps(descriptor), encoding="utf-8")
    rejection = cli("--policy", policy.name, "--steps", 8, cwd=tmp_path)
    assert rejection.returncode != 0
    assert "ONNX SHA-256 mismatch" in rejection.stderr
