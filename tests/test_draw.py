import numpy as np
import pytest

from avow.draw import Beacon, defensive_law, successive_sample


def test_successive_sample_draws_distinct_units():
    rng = np.random.default_rng(0)
    units = np.arange(20)
    out = successive_sample(rng, units, 20, weights=np.linspace(1, 2, 20))
    assert sorted(out.tolist()) == units.tolist()


def test_beacon_is_reproducible_and_batch_specific():
    b = Beacon("public-value-a")
    x = b.generator("key", "c0", 0).integers(1 << 30)
    assert x == b.generator("key", "c0", 0).integers(1 << 30)
    assert x != b.generator("key", "c0", 1).integers(1 << 30)


def test_defensive_law():
    pi = defensive_law(np.array([1.0, 2.0, 3.0, 4.0]), 0.5)
    assert pi.sum() == pytest.approx(1.0)
    assert pi.min() >= 0.5 / 4
    with pytest.raises(ValueError):
        defensive_law(np.ones(3), 1.0)
