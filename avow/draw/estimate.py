"""The estimate of the reference total from one draw, its range and the bet inputs (Sec. 4.2, eq. wor)."""
from __future__ import annotations

import math

import numpy as np

from ..decide import DrawRecord
from ..model import Frame
from .control import Control


class Estimator:
    """Holds the read sum, the unread control totals and the committed design of a stream.

    Each draw yields Z_t = S_{t-1} + beta_t sum_unread c + (x_U - beta_t c_U) / q_t(U), the grid estimates at
    beta = 0 and beta = 1 (and at the nested second control), the range [z_lo, z_hi] and the plug-in bet size.
    The law is fixed on the stream; controls change only at commitments.
    """

    def __init__(self, frame: Frame, delta: float, law: np.ndarray | None = None, prior_var: float = 0.25,
                 nested: bool = False) -> None:
        if prior_var <= 0:
            raise ValueError(f"prior_var must be positive, got {prior_var}")
        fr = frame.in_frame
        self.frame = frame
        self.n_frame = int(fr.sum())
        self.n_groups = 3 if nested else 2
        self.threshold = math.log(2.0 / delta)
        self.prior_var = prior_var
        self.t = 0
        self.total_read = frame.point_total
        self.unread_lo = float(frame.lo[fr].sum())
        self.unread_hi = float(frame.hi[fr].sum())
        self._zsum = 0.0
        self._r2 = 0.0
        if law is None:
            self.q = None
        else:
            q = np.zeros(frame.size)
            q[fr] = np.asarray(law, dtype=float)[fr]
            if not np.isfinite(q[fr]).all() or np.any(q[fr] <= 0):
                raise ValueError("the law must be positive on every frame unit")
            self.q = q / q[fr].sum()
        self.q_rem = 1.0
        self._commit_none()

    # -- commitments
    def _extremes(self, lo: np.ndarray, hi: np.ndarray) -> tuple[float, float]:
        """min and max over the frame of lo/q and hi/q (lo and hi under the uniform law)."""
        fr = self.frame.in_frame
        if not fr.any():
            return 0.0, 0.0
        if self.q is None:
            return float(lo[fr].min()), float(hi[fr].max())
        return float((lo[fr] / self.q[fr]).min()), float((hi[fr] / self.q[fr]).max())

    def _width(self, lo: np.ndarray, hi: np.ndarray, extra: float = 0.0) -> float:
        """Grid width Lambda: a bound on every later range width under the fixed law."""
        a, b = self._extremes(lo, hi)
        scale = self.n_frame if self.q is None else 1.0
        return scale * (b - a) + extra

    @staticmethod
    def _rate(width: float) -> float:
        """Base bet 1 / (2 Lambda); a zero-width group bets nothing, so its factors are 1."""
        return 1.0 / (2.0 * width) if width > 0 else 0.0

    def _commit_none(self) -> None:
        self.control = None
        self.second = None
        self.c_rem = 0.0
        self.c2_rem = 0.0
        self._reg = np.zeros(5)
        self.lo_min, self.hi_max = self._extremes(self.frame.lo, self.frame.hi)
        self.cl_min = self.ch_max = 0.0
        self.rates = np.full(self.n_groups, self._rate(self._width(self.frame.lo, self.frame.hi)))

    def commit(self, control: Control | None, read_units: list[int], read_values: list[float],
               second: np.ndarray | None = None) -> None:
        """Fix the control, its unread total, the coefficient's data and the grid widths until the next commitment."""
        if second is not None and self.n_groups < 3:
            raise ValueError("a nested second control needs a stream created with nested=True")
        if second is not None and control is not None and control.margin > 0:
            raise ValueError("the nested second control needs a known (not lazily paired) first control")
        self._commit_none()
        if control is None and second is None:
            return
        lo, hi = self.frame.lo, self.frame.hi
        rates = [self._rate(self._width(lo, hi))] * self.n_groups
        if control is not None:
            c_read = np.array([control.value(u) for u in read_units], dtype=float)
            self.control = control
            points = float(control.lo[~self.frame.in_frame].sum()) if control.includes_points else 0.0
            self.c_rem = control.total - points - float(c_read.sum())
            x = np.asarray(read_values, dtype=float)
            self._reg = np.array([len(x), x.sum(), c_read.sum(), (x * c_read).sum(), (c_read * c_read).sum()])
            self.cl_min, self.ch_max = self._extremes(control.lo, control.hi)
            w1 = self._width(lo - control.hi, hi - control.lo, extra=2.0 * control.margin)
            rates[1] = self._rate(w1)
        if second is not None:
            c2 = np.asarray(second, dtype=float)
            self.second = c2
            self.c2_rem = float(c2[self.frame.in_frame].sum() - c2[np.asarray(read_units, dtype=int)].sum())
            w2 = self._width(lo - c2, hi - c2)
            rates[2] = self._rate(w2)
        self.rates = np.asarray(rates)

    # -- one draw
    def coefficient(self) -> float:
        """beta_t: least squares of read values on the control, clipped to [0, 2]; 1 before three reads."""
        if self.control is None:
            return 0.0
        n, sx, sc, sxc, scc = self._reg
        var = scc - sc * sc / max(n, 1.0)
        if n < 3 or var <= 1e-18:
            return 1.0
        return float(np.clip((sxc - sx * sc / n) / var, 0.0, 2.0))

    def record(self, u: int, x: float) -> DrawRecord:
        """The draw record of unit u with value x, then the state update."""
        beta = self.coefficient()
        c_u = self.control.value(u) if self.control is not None else 0.0
        eps = self.control.margin if self.control is not None else 0.0
        if self.q is None:
            mass = float(self.n_frame - self.t)
            inv_q = mass
        else:
            mass = self.q_rem
            inv_q = self.q_rem / self.q[u]
        base = self.total_read + beta * self.c_rem
        z_lo = base + mass * (self.lo_min - beta * self.ch_max)
        z_hi = base + mass * (self.hi_max - beta * self.cl_min)
        z = base + inv_q * (x - beta * c_u)
        z0 = self.total_read + inv_q * x
        z1 = self.total_read + self.c_rem + inv_q * (x - c_u) if self.control is not None else z0
        grid_z = [z0, z1]
        if self.n_groups == 3:
            c2_u = float(self.second[u]) if self.second is not None else 0.0
            grid_z.append(self.total_read + self.c2_rem + inv_q * (x - c2_u) if self.second is not None else z0)
        tt = self.t + 1
        mean = self._zsum / self.t if self.t else 0.5 * (z_lo + z_hi)
        r = (z - mean) / max(z_hi - z_lo, 1e-300)
        s2 = (self.prior_var + self._r2) / tt
        lam = math.sqrt(2.0 * self.threshold / (s2 * tt * math.log1p(tt)))
        shifts = [0.0, eps] + ([0.0] if self.n_groups == 3 else [])
        rec = DrawRecord(z=z, z_lo=z_lo, z_hi=z_hi, lam=lam, shift=beta * eps, grid_z=np.asarray(grid_z),
                         grid_rate=self.rates.copy(), grid_shift=np.asarray(shifts))
        self._zsum += z
        self._r2 += r * r
        self.total_read += x
        self.unread_lo -= float(self.frame.lo[u])
        self.unread_hi -= float(self.frame.hi[u])
        if self.control is not None:
            self.c_rem -= c_u
            self._reg += np.array([1.0, x, c_u, x * c_u, c_u * c_u])
        if self.second is not None:
            self.c2_rem -= float(self.second[u])
        if self.q is not None:
            self.q_rem -= float(self.q[u])
        self.t += 1
        return rec
