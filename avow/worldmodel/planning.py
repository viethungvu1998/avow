"""The planning heuristic: commit the defensive share with the smallest predicted read bound (Sec. 4.8)."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ..draw import defensive_law


def read_bound(spread: np.ndarray, law: np.ndarray, lo: np.ndarray, hi: np.ndarray, c_lo: np.ndarray,
               c_hi: np.ndarray, distance: float, delta: float, n_bets: int = 16, n_groups: int = 2,
               margin: float = 0.0) -> float:
    """Predicted E[nu] bound (L_Gamma + 1) / r + 2 under a law, capped at the frame size N_+.

    spread holds the predicted residual spread per frame unit, law the law on the frame (summing to 1), [lo, hi] the
    unit boxes and [c_lo, c_hi] the control's boxes. The variance term is sum(spread^2 / pi), capped at Lambda^2 / 4
    (a conservative proxy for the theorem's sum(x^2 / pi) - R^2). Under lazy pairing (margin eps_Q > 0) the distance
    shrinks by 2 eps_Q. Returns N_+ when the grid premise mu >= 5 Lambda 2^-iota_max fails.
    """
    n = len(law)
    log_gamma = math.log(8.0 * n_groups * n_bets / delta)
    width = float(((hi - c_lo) / law).max() - ((lo - c_hi) / law).min()) + 2.0 * margin
    distance = distance - 2.0 * margin
    if width <= 0 or distance <= 0 or distance < 5.0 * width * 2.0 ** -n_bets:
        return float(n)
    sigma2 = min(float((spread * spread / law).sum()), width * width / 4.0)
    rate = min(3.0 * distance ** 2 / (32.0 * (sigma2 + distance ** 2)), distance / (4.0 * width))
    return min(float(n), (log_gamma + 1.0) / rate + 2.0)


def plan_share(spread: np.ndarray, lo: np.ndarray, hi: np.ndarray, c_lo: np.ndarray, c_hi: np.ndarray,
               distance: float, delta: float, shares: Sequence[float] = (0.0, 0.25, 0.5), n_bets: int = 16,
               n_groups: int = 2, margin: float = 0.0) -> tuple[float, dict[float, float]]:
    """The defensive share chi with the smallest predicted bound (ties to the smaller chi), and every bound.

    All arrays cover the frame units only. chi = 0 is always a candidate, so the uniform law is kept when no other
    share predicts fewer reads.
    """
    if 0.0 not in shares:
        raise ValueError("the candidate shares must include 0")
    bounds = {chi: read_bound(spread, defensive_law(spread, chi), lo, hi, c_lo, c_hi, distance, delta,
                              n_bets=n_bets, n_groups=n_groups, margin=margin) for chi in shares}
    return min(shares, key=lambda chi: (bounds[chi], chi)), bounds


def decision_distance(theta: float, certify_lo: float, certify_hi: float, refute_lo: float, refute_hi: float) -> float:
    """mu: distance of a predicted total from the boundary that decides it (0 inside the margin band)."""
    if certify_lo <= theta <= certify_hi:
        return min(theta - certify_lo, certify_hi - theta)
    if theta < refute_lo:
        return refute_lo - theta
    if theta > refute_hi:
        return theta - refute_hi
    return 0.0

