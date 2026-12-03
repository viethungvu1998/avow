"""Decision rules on the confidence sequence: certify, refute, census and the empty-sequence stop (Sec. 4.3)."""
from __future__ import annotations

import numpy as np

from ..model import Interval, MarginEnds, Verdict


def census_verdict(total: float, ends: MarginEnds) -> Verdict:
    """After every frame unit is read, the exact total decides; inside the margin band it stays Unknown."""
    if ends.certify_lo <= total <= ends.certify_hi:
        return Verdict.CERTIFIED
    if total < ends.refute_lo or total > ends.refute_hi:
        return Verdict.REFUTED
    return Verdict.UNKNOWN


def sequence_verdict(below: np.ndarray, above: np.ndarray, ends: MarginEnds, sure: Interval) -> Verdict | None:
    """Verdict from the rejection flags of the four tracked ends (certify_lo, certify_hi, refute_lo, refute_hi).

    Certified if C_t lies inside the narrowed set, Refuted if it misses the widened set, None while undecided.
    """
    low_in = bool(below[0]) or sure.lo >= ends.certify_lo
    high_in = bool(above[1]) or sure.hi <= ends.certify_hi
    under = bool(above[2]) or sure.hi < ends.refute_lo
    over = bool(below[3]) or sure.lo > ends.refute_hi
    certify, refute = low_in and high_in, under or over
    if certify and refute:
        return Verdict.UNKNOWN
    if certify:
        return Verdict.CERTIFIED
    if refute:
        return Verdict.REFUTED
    return None


def refuted_side(below: np.ndarray, above: np.ndarray, ends: MarginEnds, sure: Interval) -> int:
    """+1 if C_t lies above the acceptable set (the answer is too low), -1 if below, 0 otherwise."""
    if bool(below[3]) or sure.lo > ends.refute_hi:
        return 1
    if bool(above[2]) or sure.hi < ends.refute_lo:
        return -1
    return 0


def is_empty(thetas: np.ndarray, below: np.ndarray, above: np.ndarray, sure: Interval) -> bool:
    """The tracked candidates show C_t empty, which happens only off the coverage event; the stream then stops."""
    if not len(thetas):
        return False
    a = float(thetas[below].max()) if below.any() else -np.inf
    b = float(thetas[above].min()) if above.any() else np.inf
    return a >= b or a >= sure.hi or b <= sure.lo
