"""The two betting capitals K^+ and K^- of a candidate total (Sec. 4.3, eq. capital).

Each capital is half an adaptive plug-in bet and half a fixed grid of bets. All functions work on log capitals,
vectorised over draws (axis 0) and candidates (axis 1).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_TINY = 1e-300
_LOG_HALF = float(np.log(0.5))


@dataclass(frozen=True)
class DrawRecord:
    """Everything a draw contributes to the capitals, fixed before the draw except the estimates."""

    z: float
    """Estimate Z_t of the plug-in half (eq. wor at the coefficient beta_t)."""
    z_lo: float
    z_hi: float
    """Range [z_lo, z_hi] that contains every value Z_t can take."""
    lam: float
    """Predictable plug-in bet size before the cap."""
    shift: float
    """Lazy-pairing shift beta_t * eps_Q of the plug-in factors (0 without lazy pairing)."""
    grid_z: np.ndarray
    """Estimate Z^beta_t of each grid group."""
    grid_rate: np.ndarray
    """1 / (2 Lambda_g) of each grid group; the bets are 2^-iota times this rate."""
    grid_shift: np.ndarray
    """Lazy-pairing shift of each grid group (eps_Q for the lazily paired beta = 1 group, else 0)."""


def plugin_log_factors(theta: np.ndarray, draws: dict[str, np.ndarray], lambda_max: float):
    """Log factors of the plug-in half and the range exclusions, each of shape (T, M)."""
    z, lo, hi, lam, shift = (draws[k] for k in ("z", "z_lo", "z_hi", "lam", "shift"))
    width = np.maximum(hi - lo, _TINY)[:, None]
    m_up = (theta[None, :] + shift[:, None] - lo[:, None]) / width
    m_dn = (theta[None, :] - shift[:, None] - lo[:, None]) / width
    z_t = ((z - lo)[:, None]) / width
    lam_up = np.minimum(lam[:, None], lambda_max / np.clip(m_up, 1e-12, None))
    lam_dn = np.minimum(lam[:, None], lambda_max / np.clip(1.0 - m_dn, 1e-12, None))
    f_up = np.log(np.maximum(1.0 + lam_up * (z_t - m_up), _TINY))
    f_dn = np.log(np.maximum(1.0 - lam_dn * (z_t - m_dn), _TINY))
    return f_up, f_dn, m_up < 0.0, m_dn > 1.0


def grid_log_factors(theta: np.ndarray, draws: dict[str, np.ndarray], n_bets: int):
    """Log factors of the grid half, each of shape (T, M, n_groups * n_bets)."""
    gz, rate, gshift = draws["grid_z"], draws["grid_rate"], draws["grid_shift"]   # (T, G)
    sizes = rate[:, :, None] * 2.0 ** -np.arange(n_bets)[None, None, :]          # (T, G, K)
    up = (gz[:, None, :] - theta[None, :, None] - gshift[:, None, :])[..., None] * sizes[:, None, :, :]
    dn = (gz[:, None, :] - theta[None, :, None] + gshift[:, None, :])[..., None] * sizes[:, None, :, :]
    t, m = up.shape[:2]
    up = up.reshape(t, m, -1)
    dn = dn.reshape(t, m, -1)
    return np.log(np.maximum(1.0 + up, _TINY)), np.log(np.maximum(1.0 - dn, _TINY))


def mixture(log_plugin: np.ndarray, log_grid: np.ndarray) -> np.ndarray:
    """log(K) with K = 1/2 plug-in + 1/(2|Gamma|) sum over the grid."""
    top = log_grid.max(-1)
    log_mean = top + np.log(np.exp(log_grid - top[..., None]).mean(-1))
    return np.logaddexp(_LOG_HALF + log_plugin, _LOG_HALF + log_mean)
