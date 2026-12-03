"""Units, boxes and the frame of a reference program (Sec. 3 and Sec. 4.2)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

UnitReader = Callable[[int], float]
"""Runs the reference program P on one unit and returns its value T_u(P)."""


@dataclass(frozen=True)
class Frame:
    """Boxes [l_u, h_u] that hold each unit value of P before it is read.

    Units with a point box (h_u = l_u) count as read at l_u; the others form the frame.
    """

    lo: np.ndarray
    hi: np.ndarray

    def __post_init__(self) -> None:
        lo = np.array(self.lo, dtype=float)
        hi = np.array(self.hi, dtype=float)
        if lo.shape != hi.shape or lo.ndim != 1:
            raise ValueError(f"lo and hi must be 1-D arrays of one shape, got {lo.shape} and {hi.shape}")
        if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
            raise ValueError("boxes must be finite")
        if np.any(hi < lo):
            raise ValueError("every box needs lo <= hi")
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "hi", hi)

    @property
    def size(self) -> int:
        return len(self.lo)

    @property
    def in_frame(self) -> np.ndarray:
        """Mask of units whose box has positive width."""
        return (self.hi - self.lo) > 0.0

    @property
    def point_total(self) -> float:
        """Sum of the point units' values."""
        return float(self.lo[~self.in_frame].sum())
