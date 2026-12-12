"""静站区间和单、双脚内扣计数的边界检查。"""
import numpy as np
import pytest

from tiny_sonic.mozi_stance_audit import angle_counts, heading_counts, quiet_intervals


def test_heading_counts_separate_inward_and_outward():
    result = heading_counts([[5., -5.], [-6., -7.], [8., -9.], [0., 0.]])
    assert result["either"] == 1 and result["outside"] == 2
    assert result["peak_deg"] == 8. and result["peak_outward_deg"] == result["abs_peak_deg"] == 9.
    assert heading_counts(np.empty((0, 2)))["abs_peak_deg"] == 0.
    with pytest.raises(ValueError):
        heading_counts([[np.inf, 0.]])


def test_still_intervals_include_edges_without_joining_short_pauses():
    stance = np.ones((80, 2), dtype=bool)
    velocity = np.zeros((80, 6))
    stance[25, 0] = False
    velocity[50:55, 0] = .04
    assert quiet_intervals(velocity, stance) == [(0, 25), (55, 80)]


def test_inward_counts_sides_and_union():
    assert angle_counts([[5., -8.], [6., 7.], [8., 0.], [-9., 11.]]) == dict(
        frames=4, right=2, left=2, both=1, either=3, peak_deg=11.)
    assert angle_counts(np.empty((0, 2)))["frames"] == 0
    with pytest.raises(ValueError):
        angle_counts([[np.nan, 0.]])
    with pytest.raises(ValueError):
        angle_counts([[1., 0.]], threshold=-.5)
