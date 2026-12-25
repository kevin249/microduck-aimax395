"""核对承重触发时钟在固定步态转换时的行为。"""

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("torch")

from tiny_sonic.mozi_contact_clock import ContactClock, WAIT_TICKS


STANCE = np.array([[True, True], [False, True], [False, True]])
YAW = np.full(3, .4)


def test_contact_clock_waits_for_two_loaded_samples():
    clock = ContactClock(0)
    clock.prepare(0, STANCE, YAW, np.array([.45, .55]), True)
    assert clock.holding and clock.next == 0 and clock.shift_m > 0.
    clock.prepare(1, STANCE, YAW, np.array([.05, .8]), True)
    assert clock.holding and clock.next == 0
    clock.prepare(2, STANCE, YAW, np.array([.05, .8]), True)
    assert not clock.holding and clock.next == 1
    assert clock.events[0]["result"] == "release"


def test_contact_clock_timeout_keeps_double_support_phase():
    clock = ContactClock(0)
    for tick in range(WAIT_TICKS + 1):
        clock.prepare(tick, STANCE, YAW, np.array([.5, .5]), True)
    assert clock.timed_out and clock.timeout_tick == WAIT_TICKS
    assert clock.next == 0 and clock.shift_m == 0.
    clock.prepare(WAIT_TICKS + 1, STANCE, YAW, np.array([.01, .9]), True)
    assert clock.next == 0 and clock.events[0]["result"] == "timeout"


def test_contact_clock_leaves_baseline_and_straight_steps_ungated():
    loads = np.array([.5, .5])
    baseline = ContactClock(0)
    baseline.prepare(0, STANCE, YAW, loads, False)
    straight = ContactClock(0)
    straight.prepare(0, STANCE, np.zeros(3), loads, True)
    assert baseline.next == straight.next == 1
    assert not baseline.events and not straight.events


def test_longer_wait_keeps_same_shift_ramp():
    short, long = ContactClock(0), ContactClock(0, 2 * WAIT_TICKS)
    load = np.array([.45, .55])
    for tick in range(WAIT_TICKS):
        short.prepare(tick, STANCE, YAW, load, True)
        long.prepare(tick, STANCE, YAW, load, True)
        assert short.shift_m == long.shift_m
    short.prepare(WAIT_TICKS, STANCE, YAW, load, True)
    long.prepare(WAIT_TICKS, STANCE, YAW, load, True)
    assert short.timed_out and not long.timed_out
