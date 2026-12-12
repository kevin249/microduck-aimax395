"""倾斜恢复只调整腿部残差，并按静站和减速进度渐出。"""
import numpy as np

from tiny_sonic.mozi_stance_control import pitch_recovery, step_recovery, tilt_recovery


LEGS = np.array([[4, 5, 6, 7, 8, 9], [13, 14, 15, 16, 17, 18]])
REF = np.zeros((2, 6), dtype=np.float32)


def run(up, omega=(0., 0.), prev=0., moving=1., braking=0., ref=REF):
    return tilt_recovery(np.zeros(19), LEGS, ref, up, omega, prev, moving, braking, .65)


def test_recovery_envelope():
    for moving, braking in ((0., 0.), (1., 1.)):
        action, _ = run([-.5, .1], moving=moving, braking=braking)
        np.testing.assert_array_equal(action, 0.)
    assert run([0., 0.])[1] == 0.
    _, alarm = run([-.52, 0.])
    assert alarm == 1. and run([0., 0.], prev=alarm)[1] == .91


def test_recovery_direction():
    out, _ = run([-.45, .4])
    np.testing.assert_allclose(out[LEGS[:, 4]], .75 * (-.35 + .55 * .4), atol=1.e-7)
    np.testing.assert_allclose(out[LEGS[:, 5]], .75 * (np.array([.085, -.085]) + .55 * .4),
                               atol=1.e-7)
    assert np.all(out[LEGS[:, 3]] > 0.)
    np.testing.assert_array_equal(out[np.setdiff1d(np.arange(19), LEGS)], 0.)


def test_recovery_prediction():
    assert run([0., 0.], [0., 7.])[1] == 1.
    assert run([-.2, 0.], [0., -3.])[1] == 0.
    out, _ = run([-.45, 0.], braking=.5)
    full, _ = run([-.45, 0.])
    np.testing.assert_allclose(out, .5 * full)


def test_recovery_limits():
    ref = np.full((2, 6), 2., dtype=np.float32)
    out, _ = run([-.6, .7], ref=ref)
    assert np.max(np.abs(out)) == .65
    np.testing.assert_array_equal(ref, 2.)


def test_step_recovery_has_no_effect_when_level():
    for up in ([0., .05], [.04, .02], [0., 0.]):
        action, value = step_recovery(np.zeros(19), LEGS, REF, up, [0., 0.], 0., 1., 0., .65)
        expected, risk = run(up)
        np.testing.assert_array_equal(action, expected)
        assert value == risk


def test_step_recovery_keeps_front_foot():
    ref = np.array([[-.65, 0., 0., .7, -.05, 0.], [-.05, 0., 0., .7, -.65, 0.]], np.float32)
    for source, side in [(ref, 0), (ref[::-1], 1)]:
        zero = np.zeros(19, np.float32)
        out, risk = step_recovery(zero, LEGS, source, [-.42, 0.], [0., 0.], 0., 1., 0., .65)
        old, _ = run([-.42, 0.], ref=source)
        assert risk == 1. and np.max(abs(out)) <= .650001
        def separation(a):
            leg = source + a[LEGS]
            pitch = leg[:, 0] + .5 * leg[:, 3]
            return pitch[1 - side] - pitch[side]
        assert separation(out) > separation(old) > 0.
        np.testing.assert_array_equal(out[np.setdiff1d(np.arange(19), LEGS)], 0.)
        np.testing.assert_array_equal(zero, 0.)


def test_step_recovery_quiet_and_braking():
    for moving, brake in [(0., 0.), (1., 1.)]:
        for pitch in (.22, .6):
            action = np.linspace(-.3, .3, 19, dtype=np.float32)
            y, _ = step_recovery(action, LEGS, REF, [-pitch, 0.], [0., 0.], .8, moving, brake, .65)
            np.testing.assert_array_equal(y, action)


def test_step_recovery_feedback_bounds():
    for pitch in np.linspace(.1, .45, 36):
        a, risk = step_recovery(np.zeros(19), LEGS, REF, [-pitch, .15], [0., 0.], .3, 1., 0., .65)
        assert np.isfinite(a).all() and np.max(abs(a)) <= .65 and 0. <= risk <= 1.


def test_pitch_recovery_changes_only_forward_lean():
    for up, omega, moving, brake in [([.4, .1], [0., 0.], 1., 0.),
                                    ([-.2, 0.], [0., -2.], 1., 0.),
                                    ([-.4, .1], [0., 0.], 0., 0.),
                                    ([-.4, .1], [0., 0.], 1., 1.)]:
        args = (np.ones(19) * .15, LEGS, REF, up, omega, .2, moving, brake, .65)
        x, v = tilt_recovery(*args)
        y, w = pitch_recovery(*args)
        assert v == w
        np.testing.assert_array_equal(x, y)


def test_pitch_recovery_limits_and_symmetry():
    zero = np.zeros(19)
    args = (zero, LEGS, REF, [0., 0.], [0., 4.], .0, 1., 0., .65)
    original, v = tilt_recovery(*args)
    output, w = pitch_recovery(*args)
    assert v == w and abs(output).max() <= .65
    np.testing.assert_allclose((output - original)[LEGS[:, 4]], .28)
    np.testing.assert_array_equal(zero, 0.)
    np.testing.assert_array_equal(output[np.setdiff1d(np.arange(19), LEGS)], 0.)
