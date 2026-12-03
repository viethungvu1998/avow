"""One anytime-valid confidence sequence for the reference total of a stream (Sec. 4.3, eq. cs)."""
from __future__ import annotations

import math

import numpy as np

from ..model import Interval
from .capital import DrawRecord, grid_log_factors, mixture, plugin_log_factors

_FIELDS = ("z", "z_lo", "z_hi", "lam", "shift", "grid_z", "grid_rate", "grid_shift")


class ConfidenceSequence:
    """Candidate totals survive until either capital reaches 2/delta at some look; survivors form C_t.

    The sequence never restarts: every submission on the stream is judged against it (Thm. 1).
    """

    def __init__(self, delta: float, lambda_max: float = 1.0, n_bets: int = 16) -> None:
        if not 0.0 < delta < 1.0:
            raise ValueError(f"delta must lie in (0, 1), got {delta}")
        if not 0.0 < lambda_max <= 1.0:
            raise ValueError(f"lambda_max must lie in (0, 1], got {lambda_max}")
        if n_bets < 1:
            raise ValueError(f"n_bets must be positive, got {n_bets}")
        self.delta = delta
        self.lambda_max = lambda_max
        self.n_bets = n_bets
        self.threshold = math.log(2.0 / delta)
        self._hist: dict[str, list] = {k: [] for k in _FIELDS}
        self._theta = np.zeros(0)
        self._state: tuple[np.ndarray, ...] | None = None   # log capitals and flags of the tracked candidates

    @property
    def n_draws(self) -> int:
        return len(self._hist["z"])

    def _history(self) -> dict[str, np.ndarray]:
        return {k: np.asarray(v, dtype=float) for k, v in self._hist.items()}

    def _run(self, theta: np.ndarray, draws: dict[str, np.ndarray], start: tuple[np.ndarray, ...] | None):
        """Advance log capitals and rejection flags of candidates theta over the given draws."""
        m = len(theta)
        n_grid = draws["grid_z"].shape[1] * self.n_bets
        if start is None:
            start = (np.zeros(m), np.zeros(m), np.zeros((m, n_grid)), np.zeros((m, n_grid)),
                     np.zeros(m, bool), np.zeros(m, bool))
        p_up, p_dn, g_up, g_dn, rej_below, rej_above = start
        f_up, f_dn, out_lo, out_hi = plugin_log_factors(theta, draws, self.lambda_max)
        h_up, h_dn = grid_log_factors(theta, draws, self.n_bets)
        cp, cm = p_up + np.cumsum(f_up, 0), p_dn + np.cumsum(f_dn, 0)
        gp, gm = g_up + np.cumsum(h_up, 0), g_dn + np.cumsum(h_dn, 0)
        rej_below = rej_below | ((mixture(cp, gp) >= self.threshold) | out_lo).any(0)
        rej_above = rej_above | ((mixture(cm, gm) >= self.threshold) | out_hi).any(0)
        return cp[-1], cm[-1], gp[-1], gm[-1], rej_below, rej_above

    def add(self, draw: DrawRecord) -> None:
        """Record one draw and update the tracked candidates."""
        for k in _FIELDS:
            self._hist[k].append(np.asarray(getattr(draw, k), dtype=float))
        if len(self._theta):
            one = {k: np.asarray([getattr(draw, k)], dtype=float) for k in _FIELDS}
            self._state = self._run(self._theta, one, self._state)

    def track(self, thetas) -> None:
        """Track candidate totals (for example the ends of an acceptable set) from now on."""
        self._theta = np.asarray(thetas, dtype=float)
        self._state = self._run(self._theta, self._history(), None) if self.n_draws else None

    def tracked_flags(self) -> tuple[np.ndarray, np.ndarray]:
        """(rejected as too low, rejected as too high) for every tracked candidate."""
        if self._state is None:
            z = np.zeros(len(self._theta), bool)
            return z, z.copy()
        return self._state[4], self._state[5]

    def flags(self, thetas) -> tuple[np.ndarray, np.ndarray]:
        """Rejection flags of arbitrary candidates, recomputed from the stored draws."""
        theta = np.asarray(thetas, dtype=float)
        if not self.n_draws:
            z = np.zeros(len(theta), bool)
            return z, z.copy()
        state = self._run(theta, self._history(), None)
        return state[4], state[5]

    def interval(self, sure: Interval, iterations: int = 60) -> Interval | None:
        """C_t within the sure range, by bisection on each end (outward, so the result contains C_t); None if empty."""
        if sure.width <= 0.0:
            return sure
        below, above = self.flags([sure.lo, sure.hi])
        if below[1] or above[0]:
            return None                     # every candidate in the sure range is rejected from one side
        below_lo, above_hi = below[:1], above[1:]
        a_lo, a_hi = (sure.lo, sure.hi) if below_lo[0] else (sure.lo, sure.lo)
        b_lo, b_hi = (sure.lo, sure.hi) if above_hi[0] else (sure.hi, sure.hi)
        tol = 1e-12 * max(1.0, abs(sure.hi), abs(sure.lo))
        for _ in range(iterations):
            if a_hi - a_lo <= tol and b_hi - b_lo <= tol:
                break
            ma, mb = 0.5 * (a_lo + a_hi), 0.5 * (b_lo + b_hi)
            below, above = self.flags([ma, mb])
            a_lo, a_hi = (ma, a_hi) if below[0] else (a_lo, ma)
            b_lo, b_hi = (b_lo, mb) if above[1] else (mb, b_hi)
        lo, hi = max(a_lo, sure.lo), min(b_hi, sure.hi)
        if (below_lo[0] and a_lo >= sure.hi) or (above_hi[0] and b_hi <= sure.lo) or lo > hi:
            return None
        return Interval(lo, hi)
