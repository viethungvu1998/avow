"""Controls for the unread total: none, a known vector, or lazy pairing with the agent's program (Sec. 4.2, 4.6)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Control:
    """A control c with boxes [c_lo, c_hi] on every unit, a total over the frame and a lazy-pairing margin.

    A known control (a full record of Q's unit values, or a world-model prediction) has c_lo = c_hi = c and its sum
    over the frame as total. Lazy pairing runs Q only on drawn units, bounds c by Q's boxes elsewhere, takes the
    agent's reported total T(Q) as total (the stream subtracts Q's point units, whose boxes are points) and shifts
    the bets by beta * eps_Q.
    """

    value: Callable[[int], float]
    lo: np.ndarray
    hi: np.ndarray
    total: float
    margin: float = 0.0
    """eps_Q, a declared bound on |T(Q) - sum_u T_u(Q)| (0 for a known control)."""
    includes_points: bool = False
    """True if total also counts the point units (lazy pairing with the reported T(Q))."""

    @classmethod
    def known(cls, c: np.ndarray, in_frame: np.ndarray) -> "Control":
        c = np.array(c, dtype=float)
        if not np.isfinite(c).all():
            raise ValueError("the control must be finite")
        return cls(value=lambda u: float(c[u]), lo=c, hi=c, total=float(c[np.asarray(in_frame, bool)].sum()))

    @classmethod
    def lazy(cls, q_reader: Callable[[int], float], q_lo: np.ndarray, q_hi: np.ndarray,
             reported_total: float, margin: float) -> "Control":
        if margin < 0:
            raise ValueError(f"the lazy-pairing margin must be non-negative, got {margin}")
        return cls(value=q_reader, lo=np.array(q_lo, float), hi=np.array(q_hi, float),
                   total=float(reported_total), margin=float(margin), includes_points=True)
