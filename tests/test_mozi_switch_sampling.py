"""换脚训练采样边界、提前量及原始轨迹不变性。"""
import numpy as np
import pytest

from tiny_sonic.mozi_switch_sampling import switch_frames, switch_start


def inputs():
    st = np.ones((250, 2), dtype=bool)
    st[:25, 0] = False
    st[50:, 1] = False
    orig = np.zeros((250, 34), dtype=np.float32)
    cmd = orig.copy()
    cmd[23:27, 19:21] = [.09, -.09]
    cmd[49:51, 20] = .3
    return st, orig, cmd


def test_both_sides_and_exact_room():
    x = inputs()
    before = [a.copy() for a in x]
    np.testing.assert_array_equal(switch_frames(*x, 200), [24, 25, 49])
    assert not len(switch_frames(*x, 250))
    for a, b in zip(x, before):
        np.testing.assert_array_equal(a, b)


def test_ignore_yaw_and_small_change():
    st, orig, cmd = inputs()
    cmd[:, 19:21] = .01
    cmd[:, 21] = 2.
    assert not len(switch_frames(st, orig, cmd, 200))


def test_off_and_empty_leave_rng_alone():
    rng = np.random.default_rng(42)
    assert switch_start([42], 0., rng) is None
    assert switch_start([], .3, rng) is None
    assert rng.random() == np.random.default_rng(42).random()


def test_probability_and_lead():
    rng = np.random.default_rng(51)
    picks = [switch_start([25, 40], .3, rng) for _ in range(6000)]
    chosen = [p for p in picks if p is not None]
    assert 1600 < len(chosen) < 2000
    assert 500 < sum(k > 0 for _, k in chosen) < 700
    assert all(t + k in (25, 40) and (k == 0 or 3 <= k <= 9) for t, k in chosen)
    assert switch_start([0], 1., rng) == (0, 0)


def test_invalid_parameters():
    st, orig, cmd = inputs()
    with pytest.raises(ValueError):
        switch_frames(st, orig[:-1], cmd, 200)
    with pytest.raises(ValueError):
        switch_start([10], np.nan, np.random.default_rng())
    cmd[6, 19] = np.inf
    with pytest.raises(ValueError):
        switch_frames(st, orig, cmd, 200)


def test_speed_schedule_uses_collected_steps():
    from tiny_sonic.mozi_switch_sampling import speed_stage
    assert [speed_stage(t, 3840) for t in (0, 959, 960, 1920, 2879, 2880, 3840)] == [0, 0, 1, 2, 2, 3, 3]
    with pytest.raises(ValueError):
        speed_stage(1, 0)


def test_speed_pool_checks_actual_lead_frame():
    from tiny_sonic.mozi_switch_sampling import SPEED_CAPS, curriculum_start, speed_pools
    v = np.zeros((60, 6))
    v[10:20, 0] = .2
    v[20, 1] = .8
    v[30:40, 1] = .9
    v[40, 0] = .2
    original = v.copy()
    pools = speed_pools([20, 40], v)
    assert pools[0][0].tolist() == [40]
    assert pools[0][3].tolist() == [20]
    rng = np.random.default_rng(48)
    for stage, cap in enumerate(SPEED_CAPS):
        for _ in range(200):
            start, lead = curriculum_start(pools, stage, 1., rng)
            assert start + lead in (20, 40) and np.linalg.norm(v[start, :2]) <= cap
    np.testing.assert_array_equal(v, original)


def test_speed_pool_empty_and_full_speed():
    from tiny_sonic.mozi_switch_sampling import curriculum_start, speed_pools
    v = np.ones((50, 2))
    rng = np.random.default_rng(33)
    assert curriculum_start(speed_pools([], v), 3, 1., rng) is None
    pools = speed_pools([0], v)
    assert curriculum_start(pools, 0, 1., rng) is None
    assert curriculum_start(pools, 3, 1., rng) == (0, 0)
    with pytest.raises(ValueError):
        speed_pools([50], v)
