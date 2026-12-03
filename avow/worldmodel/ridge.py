"""Ridge heads of the world model, with the penalty chosen by cross-validation over groups (Sec. 4.8)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LAMBDAS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)


def features(state: np.ndarray, action: np.ndarray) -> np.ndarray:
    """phi = (state, action, state x action) for every unit (rows of state)."""
    s = np.asarray(state, dtype=float)
    a = np.asarray(action, dtype=float).ravel()
    n = s.shape[0]
    return np.hstack([s, np.broadcast_to(a, (n, a.size)), (s[:, :, None] * a[None, None, :]).reshape(n, -1)])


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    sd: np.ndarray
    keep: np.ndarray

    @classmethod
    def fit(cls, f: np.ndarray) -> "Standardizer":
        sd = f.std(0)
        keep = sd > 1e-12
        return cls(f.mean(0), np.where(keep, sd, 1.0), keep)

    def __call__(self, f: np.ndarray) -> np.ndarray:
        z = (f - self.mean) / self.sd
        z[:, ~self.keep] = 0.0
        return z


def _gram(z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = z.shape[1]
    g = np.empty((p + 1, p + 1))
    g[:p, :p] = z.T @ z
    s = z.sum(0)
    g[:p, p], g[p, :p], g[p, p] = s, s, len(y)
    return g, np.concatenate([z.T @ y, [y.sum()]])


def _solve(g: np.ndarray, b: np.ndarray, lam: float) -> np.ndarray:
    pen = np.full(g.shape[0], lam)
    pen[-1] = 0.0                                   # the intercept is not shrunk
    return np.linalg.solve(g + np.diag(pen), b)


@dataclass(frozen=True)
class RidgeHead:
    coef: np.ndarray
    """Weights on the standardized features, intercept last."""
    lam: float
    cv_mse: float
    """Out-of-fold mean squared error at the chosen penalty."""

    def predict(self, z: np.ndarray) -> np.ndarray:
        return z @ self.coef[:-1] + self.coef[-1]


def solve_ridge(z: np.ndarray, y: np.ndarray, lam: float) -> RidgeHead:
    """Ridge of y on z at a fixed penalty (no cross-validation)."""
    g, b = _gram(z, y)
    return RidgeHead(_solve(g, b, lam), lam, float("nan"))


def fit_ridge_cv(z: np.ndarray, y: np.ndarray, groups: np.ndarray, n_folds: int = 5,
                 lambdas: tuple[float, ...] = LAMBDAS) -> RidgeHead | None:
    """Ridge of y on z with the penalty that minimizes the out-of-fold error over groups; ties go to more shrinkage.

    Returns None with fewer than two groups, since no out-of-fold error exists then.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be at least 2, got {n_folds}")
    ug = np.unique(groups)
    if len(ug) < 2:
        return None
    fold_of = {g: i % n_folds for i, g in enumerate(ug)}
    folds = np.array([fold_of[g] for g in groups])
    parts = {k: _gram(z[folds == k], y[folds == k]) for k in np.unique(folds)}
    g_all = sum(p[0] for p in parts.values())
    b_all = sum(p[1] for p in parts.values())
    mse = {}
    for lam in lambdas:
        pred = np.empty(len(y))
        for k, (gk, bk) in parts.items():
            coef = _solve(g_all - gk, b_all - bk, lam)
            pred[folds == k] = z[folds == k] @ coef[:-1] + coef[-1]
        mse[lam] = float(((y - pred) ** 2).mean())
    lam = min(lambdas, key=lambda l_: (mse[l_], -l_))
    return RidgeHead(_solve(g_all, b_all, lam), lam, mse[lam])
