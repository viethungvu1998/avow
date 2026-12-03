"""The witness of non-equivalence, a repair hint after a refutation (Sec. 4.6, component C4)."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..model import UnitReader


def witness_unit(read_units: Sequence[int], p_values: np.ndarray, q_reader: UnitReader,
                 weights: np.ndarray, side: int) -> int | None:
    """The read unit with the largest disagreement per unit weight in the refuted direction.

    side is +1 if the reference lies above the acceptable set (the agent's answer is too low) and -1 if below.
    Returns None if no read unit disagrees in that direction. The witness never enters a verdict.
    """
    if side not in (-1, 1):
        raise ValueError(f"side must be +1 or -1, got {side}")
    units = np.asarray(read_units, dtype=int)
    if not len(units):
        return None
    q_values = np.array([q_reader(int(u)) for u in units], dtype=float)
    score = side * (p_values[units] - q_values) / np.maximum(weights[units], 1e-15)
    j = int(np.argmax(score))
    return int(units[j]) if score[j] > 0 else None
