"""塑料支架的等效弹性、限位和随机种子回归测试。"""
from types import SimpleNamespace

import numpy as np
import pytest

mj = pytest.importorskip("mujoco")

from tiny_sonic.mozi_flex import LEG_JOINTS, LegFlex, case_seed


@pytest.fixture
def scene():
    names = ["head"] + [f"{s}_{j}" for s in ("left", "right") for j in LEG_JOINTS]
    bodies = "".join(f'<body><joint name="{n}" armature=".002"/><geom type="sphere" size=".01" '
                     f'contype="0" conaffinity="0"/></body>' for n in names)
    motors = "".join(f'<position name="{n}" joint="{n}" kp="32" kv=".4" forcerange="-2 2" '
                     f'ctrlrange="-1 1"/>' for n in names)
    model = mj.MjModel.from_xml_string(f'<mujoco><option timestep=".005"/><worldbody>{bodies}'
                                       f'</worldbody><actuator>{motors}</actuator></mujoco>')
    return SimpleNamespace(model=model, lower=model.actuator_ctrlrange[:, 0],
                           upper=model.actuator_ctrlrange[:, 1], substeps=4)


def test_rebound_and_limits(scene):
    flex = LegFlex(scene.model, "soft", 42)
    flex.reset()
    flex.advance(np.zeros(12))
    assert flex.metrics()["peak_deg"] == 0
    flex.noise = 0.
    for _ in range(200):
        flex.advance(np.ones(12))
    np.testing.assert_allclose(flex.angle, 1 / 60)
    trace = []
    for _ in range(200):
        flex.advance(np.zeros(12))
        trace.append(flex.angle[0])
    assert min(trace) < 0 and abs(trace[-1]) < 1e-8
    flex.advance(np.full(12, 100.))
    assert flex.metrics()["clipped"] == 12
    assert flex.metrics()["peak_deg"] == pytest.approx(3.)
    flex.reset()
    assert not flex.count and not flex.velocity.any() and not flex.angle.any()


def test_physics_and_seeding(scene):
    def run(mode, seed):
        data = mj.MjData(scene.model)
        data.ctrl[:] = .06
        flex = LegFlex(scene.model, mode, case_seed(seed, "walk", 12))
        flex.reset()
        flex.step(scene, data)
        assert data.ctrl[0] == .06 and abs(data.actuator_force).max() <= 2
        if mode == "soft":
            assert flex.metrics()["step_rms_deg"] > 0 and flex.count == 48
        return data.qpos.copy()

    baseline = mj.MjData(scene.model)
    baseline.ctrl[:] = .06
    mj.mj_step(scene.model, baseline, nstep=scene.substeps)
    np.testing.assert_array_equal(run("rigid", 42), baseline.qpos)
    a = run("soft", 42)
    np.testing.assert_array_equal(a, run("soft", 42))
    assert a[0] == baseline.qpos[0] and not np.array_equal(a, baseline.qpos)
    assert not np.array_equal(a, run("soft", 43))


def test_random_reset_reproducible(scene):
    a, b = [LegFlex(scene.model, "random", 1234) for _ in range(2)]
    seen = set()
    for _ in range(60):
        a.reset()
        b.reset()
        assert a.actual == b.actual and not np.shares_memory(a.angle, b.angle)
        seen.add(a.actual)
    assert seen == {"rigid", "light", "soft"}
