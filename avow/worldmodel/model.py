"""A rewrite-conditioned world model with episodic memory and the nested overview control (Sec. 4.8)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .ridge import RidgeHead, Standardizer, features, fit_ridge_cv, solve_ridge


@dataclass
class Memory:
    """Episodic memory: one row (state, action, overview control, unit value, group) per unit read before."""

    states: list[np.ndarray] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)
    overview: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    groups: list[str] = field(default_factory=list)

    def add(self, state: np.ndarray, action: np.ndarray, overview: float, value: float, group: str) -> None:
        self.states.append(np.asarray(state, float))
        self.actions.append(np.asarray(action, float).ravel())
        self.overview.append(float(overview))
        self.values.append(float(value))
        self.groups.append(group)

    def __len__(self) -> int:
        return len(self.values)


@dataclass(frozen=True)
class NestedControls:
    """The controls a commitment hands to the stream."""

    first: np.ndarray
    """Control of the plug-in half and the second grid group: the one with the smaller out-of-fold residual."""
    second: np.ndarray
    """The other of the overview control o and the corrected control o + psi_hat (third grid group)."""
    corrected_first: bool


class WorldModel:
    """Predicts each unit's reference value as the overview control plus a shrunk ridge correction.

    The model refits only at a commitment, from reads completed before it, so every control it outputs is
    predictable and the stream stays valid whatever it predicts (Sec. 4.8, validity with any world model).
    """

    def __init__(self, min_rows: int = 50, n_folds: int = 5) -> None:
        self.memory = Memory()
        self.min_rows = min_rows
        self.n_folds = n_folds
        self._std: Standardizer | None = None
        self._head: RidgeHead | None = None
        self._spread: RidgeHead | None = None
        self._mse_overview = np.inf

    def fit(self) -> bool:
        """Refit the correction on the memory; False if there are too few rows or groups."""
        if len(self.memory) < self.min_rows:
            return False
        f = np.vstack([features(s[None, :], a) for s, a in zip(self.memory.states, self.memory.actions)])
        self._std = Standardizer.fit(f)
        y = np.asarray(self.memory.values) - np.asarray(self.memory.overview)
        head = fit_ridge_cv(self._std(f), y, np.asarray(self.memory.groups), self.n_folds)
        if head is None:
            return False
        z = self._std(f)
        residual = y - head.predict(z)
        self._spread = solve_ridge(z, np.log(residual * residual + 1e-12), head.lam)
        self._head = head
        self._mse_overview = float((y * y).mean())
        return True

    def correction(self, states: np.ndarray, action: np.ndarray) -> np.ndarray:
        """psi_hat_u for every unit, zero before a successful fit."""
        if self._head is None or self._std is None:
            return np.zeros(len(states))
        return self._head.predict(self._std(features(states, action)))

    def spread(self, states: np.ndarray, action: np.ndarray, floor: float = 1e-6) -> np.ndarray:
        """sigma_hat_u > 0 from the log squared residual head; ones before a successful fit."""
        if self._spread is None or self._std is None:
            return np.ones(len(states))
        return np.maximum(np.exp(0.5 * self._spread.predict(self._std(features(states, action)))), floor)

    def controls(self, states: np.ndarray, action: np.ndarray, overview: np.ndarray, lo: np.ndarray,
                 hi: np.ndarray) -> NestedControls:
        """The overview control o and o + psi_hat clipped to the boxes, ordered by out-of-fold residual."""
        o = np.asarray(overview, float)
        corrected = np.clip(o + self.correction(states, action), lo, hi)
        use_corrected = self._head is not None and self._head.cv_mse < self._mse_overview
        if use_corrected:
            return NestedControls(corrected, o, True)
        return NestedControls(o, corrected, False)
