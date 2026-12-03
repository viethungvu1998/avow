import math

import pytest

from avow.model import Tolerance, acceptable_set, margin_ends, risk_schedule, value_stop_half_width


def test_relative_acceptable_set():
    a = acceptable_set(100.0, Tolerance(rel=0.10))
    assert a.lo == pytest.approx(100.0 / 1.1)
    assert a.hi == pytest.approx(100.0 / 0.9)


def test_floor_widens_small_answers():
    a = acceptable_set(1.0, Tolerance(rel=0.10, floor=0.5))
    assert (a.lo, a.hi) == (0.5, 1.5)


def test_scaled_post_stage():
    a = acceptable_set(100.0, Tolerance(rel=0.10), scale=-2.0)
    assert a.lo == pytest.approx(-100.0 / 0.9 / 2.0)
    assert a.hi == pytest.approx(-100.0 / 1.1 / 2.0)


def test_margin_narrows_certify_and_widens_refute():
    e = margin_ends(acceptable_set(100.0, Tolerance(0.1)), margin=0.01)
    assert e.certify_lo > e.refute_lo and e.certify_hi < e.refute_hi


def test_value_stop_half_width():
    tol = Tolerance(rel=0.10)
    assert value_stop_half_width(110.0, tol) == pytest.approx(10.0)
    assert value_stop_half_width(110.0, tol, margin=0.01) == pytest.approx(10.0 - 2.2)


def test_risk_schedule_sums_below_delta():
    assert sum(risk_schedule(k, 0.05) for k in range(1, 10_000)) < 0.05
    assert risk_schedule(1, 0.05) == pytest.approx(6 * 0.05 / math.pi ** 2)


def test_invalid_tolerance():
    with pytest.raises(ValueError):
        Tolerance(rel=1.0)
