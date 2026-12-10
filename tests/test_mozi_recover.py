import json

import numpy as np
import pytest

from tiny_sonic.mozi_recover import (LAYOUT, LIMIT, Session, export, features, infer, matrix, recovery,
                                    restore, rollout, snapshot, start)
from tiny_sonic.mozi_track import N, Physics, Reference, record
from tiny_sonic.upstream import ROOT, pinned


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    if not (ROOT / ".upstream/mozi_rl").exists():
        pytest.skip("fetch MOZI assets first")
    upstream = pinned("mozi_rl")
    path = tmp_path_factory.mktemp("recover") / "reference.json"
    record(upstream, path)
    return upstream, Reference(path)


def test_handoff_and_landing_snapshot(scene):
    upstream, ref = scene
    body = Physics(upstream)
    tick = start(body, ref)
    assert tick == 42 and body.takeoff < body.landing <= body.steps
    saved = snapshot(body, tick)
    x = features(body).copy()
    ordinary, _ = recovery(body, ref, tick, None)
    assert ordinary["passed"] and ordinary["airborne_s"] == pytest.approx(.248)
    assert restore(body, saved) == tick
    np.testing.assert_allclose(features(body), x, atol=2e-7)
    resumed, _ = recovery(body, ref, tick, None)
    assert resumed["passed"] and resumed["stable_landing_s"] == ordinary["stable_landing_s"]


def test_onnx_recovery_observation_and_limits(scene, tmp_path):
    upstream, ref = scene
    gains = np.array([.4, .04, -.1, -.015, .02, .01, -.02, .01, -.3, -.03, .06, .01])
    fit = tmp_path / "fit.json"
    fit.write_text(json.dumps(dict(layout=LAYOUT, reference_sha256=ref.digest, gains=gains.tolist())))
    model = tmp_path / "actor.onnx"
    export(ref, fit, model)
    run = Session(model, ref)
    w = matrix(gains)
    for x in (np.zeros(4, np.float32), np.array([.1, .1, .2, .3], np.float32), np.full(4, 10., np.float32)):
        y = run.infer(x)
        assert y.shape == (N,) and np.max(np.abs(y)) <= LIMIT + 1e-7
        np.testing.assert_allclose(y, infer(w, x), atol=1e-7)
    calls = []

    def policy(x):
        calls.append(x.copy())
        return run.infer(x)

    closed = rollout(Physics(upstream), ref, policy)
    assert closed["handoff_tick"] == 42
    assert len(calls) == closed["recovery_ticks"] > 0
    assert closed["airborne_s"] == pytest.approx(.248)