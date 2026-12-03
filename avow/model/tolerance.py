"""Acceptable sets, execution margins and the value-stop half-width (Sec. 3.2, Sec. 4.4)."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Tolerance:
    """|y - f_P(theta)| <= max(rel * |f_P(theta)|, floor), with rel in [0, 1)."""

    rel: float = 0.10
    """Relative tolerance tau_rel (default 10%)."""
    floor: float = 0.0
    """Absolute floor tau_abs, in the answer's units."""

    def __post_init__(self) -> None:
        if not 0.0 <= self.rel < 1.0:
            raise ValueError(f"rel must lie in [0, 1), got {self.rel}")
        if self.floor < 0.0:
            raise ValueError(f"floor must be non-negative, got {self.floor}")

    def half_width(self, theta: float) -> float:
        """tau(theta): distance from theta to the nearer end of the acceptable set of the answer f_P(theta)."""
        return max(self.rel * abs(theta) / (1.0 + self.rel), self.floor)


@dataclass(frozen=True)
class Interval:
    lo: float
    hi: float

    def __contains__(self, value: float) -> bool:
        return self.lo <= value <= self.hi

    @property
    def width(self) -> float:
        return self.hi - self.lo

    @property
    def mid(self) -> float:
        return 0.5 * (self.lo + self.hi)


def _relative_set(y: float, rel: float) -> tuple[float, float]:
    """{theta : |y - theta| <= rel * |theta|}, an interval that contains y."""
    if y >= 0:
        return y / (1.0 + rel), y / (1.0 - rel)
    return y / (1.0 - rel), y / (1.0 + rel)


def acceptable_set(y: float, tol: Tolerance, scale: float = 1.0) -> Interval:
    """The set A of reference values theta that accept the answer y under the post-stage f_P(theta) = scale * theta."""
    if scale == 0.0:
        raise ValueError("the post-stage scale must be non-zero")
    a, b = _relative_set(y, tol.rel)
    lo, hi = min(a, y - tol.floor), max(b, y + tol.floor)
    lo, hi = lo / scale, hi / scale
    return Interval(min(lo, hi), max(lo, hi))


@dataclass(frozen=True)
class MarginEnds:
    """Ends of A narrowed (certify) and widened (refute) by a relative execution margin e."""

    certify_lo: float
    certify_hi: float
    refute_lo: float
    refute_hi: float

    def as_tuple(self) -> tuple[float, float, float, float]:
        return self.certify_lo, self.certify_hi, self.refute_lo, self.refute_hi


def margin_ends(accept: Interval, margin: float = 0.0) -> MarginEnds:
    """Certify only if every execution within |theta_ref - theta| <= e|theta| is accepted; refute only if none is."""
    if not 0.0 <= margin < 1.0:
        raise ValueError(f"margin must lie in [0, 1), got {margin}")
    if margin == 0.0:
        return MarginEnds(accept.lo, accept.hi, accept.lo, accept.hi)

    def up(v: float) -> float:   # smallest theta with theta - e|theta| >= v
        return v / (1.0 - margin) if v >= 0 else v / (1.0 + margin)

    def down(v: float) -> float:  # largest theta with theta + e|theta| <= v
        return v / (1.0 + margin) if v >= 0 else v / (1.0 - margin)

    return MarginEnds(up(accept.lo), down(accept.hi), down(accept.lo), up(accept.hi))


def value_stop_half_width(theta_hat: float, tol: Tolerance, margin: float = 0.0) -> float:
    """tau_hat = tau(theta_hat) - 2 e |theta_hat|, floored at 0 (the value stop's certified half-width)."""
    return max(tol.half_width(theta_hat) - 2.0 * margin * abs(theta_hat), 0.0)


def risk_schedule(k: int, delta: float) -> float:
    """delta_k = 6 delta / (pi^2 k^2) for the k-th stream key of a question, so that sum_k delta_k <= delta."""
    if k < 1:
        raise ValueError(f"key index starts at 1, got {k}")
    return 6.0 * delta / (math.pi ** 2 * k * k)
