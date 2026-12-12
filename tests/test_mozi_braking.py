"""覆盖停步前的姿态反馈、静站与腿部指令边界。"""
import numpy as np

from tiny_sonic.mozi_stance_control import braking_envelope, braking_feedback


def test_brake_window():
    v = np.zeros((220, 25))
    st = np.ones((220, 2), dtype=bool)
    assert not braking_envelope(v, st).any()
    v[:120, 0] = .21
    st[:120, 0] = False
    weight = braking_envelope(v, st)
    assert not weight[:35].any() and not weight[165:].any()
    assert weight[100] == 1. and np.all((weight >= 0.) & (weight <= 1.))
    st[135:, 1] = False
    assert not braking_envelope(v, st).any()


def test_brake_feedback():
    legs = np.arange(12).reshape(2, 6)
    initial = np.zeros(19, dtype=np.float32)
    zero = np.zeros(2)
    def apply(tilt, rate, w=1.):
        return braking_feedback(initial, legs, np.array(tilt), zero, np.array(rate), zero, w, .65)
    assert not apply([.01, -.01], zero).any()
    assert not apply([.5, .1], zero, 0.).any()
    result = apply([.4, .0], zero)
    assert np.all(result[legs[:, 0]] > 0.)
    np.testing.assert_allclose(result[legs[:, 0]], -result[legs[:, 4]])
    assert not initial.any() and not result[12:].any()
    assert np.max(abs(result)) <= .220001
    assert np.all(apply(zero, [0., -5.])[legs[:, 4]] < 0.)
    initial[:] = .64
    assert np.max(abs(apply([.5, .4], zero))) <= .650001


def test_speed_deficit():
    from tiny_sonic.mozi_stance_control import braking_speed
    legs = np.arange(12).reshape(2, 6)
    q = np.zeros(19, dtype=np.float32)
    out, memory = braking_speed(q, legs, 0., .4, .1, 1., .65)
    np.testing.assert_allclose(memory, .06)
    np.testing.assert_allclose(out[legs[:, 0]], .00375, atol=1.e-8)
    np.testing.assert_allclose(out[legs[:, 4]], -.00375, atol=1.e-8)
    assert not q.any() and not out[12:].any()
    idle, cleared = braking_speed(q, legs, memory, .4, .1, 0., .65)
    assert idle is q and cleared == 0.
    assert braking_speed(q, legs, 0., .1, .4, 1., .65)[0] is q
    limited, _ = braking_speed(q, legs, 1., .4, .1, 1., .65)
    np.testing.assert_allclose(limited[legs[:, 0]], .036)
