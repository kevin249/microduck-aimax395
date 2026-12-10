import json

import numpy as np
import pytest

from tiny_sonic.mozi_track import N, OBS, PROP, Observation, Physics, Reference, record, replay
from tiny_sonic.upstream import ROOT, pinned


@pytest.fixture
def working_reference(tmp_path):
    if not (ROOT / ".upstream/mozi_rl").exists():
        pytest.skip("fetch MOZI assets first")
    upstream = pinned("mozi_rl")
    path = tmp_path / "jump.json"
    assert record(upstream, path)["passed"]
    return upstream, path


def test_reference_and_observations(working_reference):
    upstream, path = working_reference
    ref = Reference(path)
    assert replay(Physics(upstream), ref)["passed"]
    assert np.max(np.abs(ref.commands[:, 0] - ref.state[:-1, 6:6 + N])) > .1
    pack = Observation()
    a = pack.build(ref.state[0], ref, 0)
    state = ref.state[1] + np.float32(.125)
    b = pack.build(state, ref, 1)
    assert a.shape == (OBS,) and OBS == 358
    np.testing.assert_array_equal(a[:PROP], np.tile(a[:PROP // 4], 4))
    np.testing.assert_array_equal(b[:PROP // 4], a[:PROP // 4])
    np.testing.assert_array_equal(b[PROP - 3 * N - 6:PROP - N], state - ref.state[1])
    obj = json.loads(path.read_text())
    obj["metadata"]["layout"] = "mozi-gap-v1"
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="metadata"):
        Reference(path)


def test_residual_ppo_export_and_replay(working_reference, tmp_path):
    pytest.importorskip("torch")
    from tiny_sonic.mozi_track import evaluate
    from tiny_sonic.mozi_track_train import Agent, Env, LIMIT, LAYOUT, export, train

    upstream, path = working_reference
    ref = Reference(path)
    env = Env(upstream, ref, 42)
    ckpt = tmp_path / "track.pt"
    train(env, (), ckpt, updates=1, horizon=96, minibatch=48, seed=42, lr=5e-5,
          agent_factory=Agent, layout=LAYOUT, action_limit=LIMIT, fingerprint=ref.digest)
    model = tmp_path / "track.onnx"
    export(ckpt, model, ref)
    report = evaluate(upstream, ref, model, [1001])
    assert report["nominal"]["steps"] > 0 and report["scenarios"] == 1
    assert report["reference_sha256"] == ref.digest