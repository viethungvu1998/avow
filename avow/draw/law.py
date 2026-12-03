"""Sampling laws on the frame and successive sampling without replacement (Sec. 4.2, Sec. 4.8)."""
from __future__ import annotations

import numpy as np


def defensive_law(sigma_hat: np.ndarray, share: float) -> np.ndarray:
    """pi_u = (1 - chi) / N_+ + chi * sigma_u / sum(sigma), over the frame units given (chi < 1 keeps every unit)."""
    if not 0.0 <= share < 1.0:
        raise ValueError(f"the defensive share chi must lie in [0, 1), got {share}")
    s = np.asarray(sigma_hat, dtype=float)
    if np.any(s <= 0):
        raise ValueError("predicted spreads must be positive")
    return (1.0 - share) / len(s) + share * s / s.sum()


def successive_sample(rng: np.random.Generator, units: np.ndarray, n: int,
                      weights: np.ndarray | None = None) -> np.ndarray:
    """Draw n distinct units, each draw with probability proportional to its weight among the units not yet drawn.

    Uniform without weights. With weights this uses exponential keys E_u / w_u, which gives the same law as drawing
    one unit at a time from the renormalised weights.
    """
    units = np.asarray(units, dtype=int)
    n = min(n, len(units))
    if weights is None:
        return rng.permutation(units)[:n]
    w = np.asarray(weights, dtype=float)[units]
    if np.any(w <= 0):
        raise ValueError("every unread unit needs a positive weight")
    keys = rng.exponential(size=len(units)) / w
    return units[np.argsort(keys, kind="stable")[:n]]
