import numpy as np
import pytest

from tiny_sonic.contract import ACTION_LIMIT, HOME, JOINTS, OBS, PROP, Clip, Observation


def test_history_reference_order_and_episode_boundary(tmp_path):
    rows = np.zeros((25, 17), np.float32)
    rows[:, 0] = np.arange(25) / 100
    rows[:, 14:] = 1
    path = tmp_path / "clip.json"
    Clip(rows).save(path)
    clip = Clip.load(path)
    pack = Observation()
    first = pack.build([1, 2, 3], [0, 0, -1], HOME + .1, np.arange(14), clip, 0)
    assert len(first) == OBS
    np.testing.assert_array_equal(first[:192].reshape(4, PROP), np.tile(first[:48], (4, 1)))
    np.testing.assert_allclose(first[6:20], np.full(14, .1), atol=3e-8)
    np.testing.assert_allclose(first[192::17], [.01, .03, .06, .12, .20])
    np.testing.assert_allclose(pack.accept(np.ones(14)), HOME + ACTION_LIMIT)
    later = pack.build([7, 8, 9], [0, 0, -1], HOME, np.zeros(14), clip, 24)
    np.testing.assert_array_equal(later[3*PROP:3*PROP+3], [7, 8, 9])
    np.testing.assert_array_equal(later[3*PROP+34:192], np.ones(14))
    np.testing.assert_array_equal(later[192:].reshape(5, 17)[:, 14:], np.zeros((5, 3)))
    pack.reset()
    np.testing.assert_array_equal(pack.build([1, 2, 3], [0, 0, -1], HOME + .1, np.arange(14), clip, 0), first)


def test_bad_clip_and_sensors(tmp_path):
    with pytest.raises(ValueError):
        Clip(np.zeros((2, 16)))
    with pytest.raises(ValueError):
        Clip(np.full((2, 17), np.nan))
    with pytest.raises(ValueError):
        Clip(np.ones((2, 17)))
    path = tmp_path / "bad.json"
    good = Clip(np.zeros((2, 17)))
    good.save(path)
    path.write_text(path.read_text().replace(JOINTS[0], "mouth"))
    with pytest.raises(ValueError, match="joint order"):
        Clip.load(path)
    with pytest.raises(ValueError):
        Observation().accept([np.nan] * 14)