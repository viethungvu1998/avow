"""The audit loop: one never-restarted stream per template key, shared by every submission (Alg. 1)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .decide import ConfidenceSequence, census_verdict, is_empty, refuted_side, sequence_verdict, witness_unit
from .draw import Beacon, Control, Estimator, successive_sample
from .model import (
    Decision,
    Frame,
    Interval,
    Tolerance,
    UnitReader,
    Verdict,
    acceptable_set,
    margin_ends,
    risk_schedule,
    value_stop_half_width,
)

Sampler = Callable[[int, np.ndarray, int], np.ndarray]
"""(batch index, unread frame units, batch size) -> units to read, in order."""


@dataclass(frozen=True)
class Submission:
    """An agent's answer y with the user's tolerance, the execution margin and P's post-stage scale."""

    answer: float
    tolerance: Tolerance = Tolerance()
    margin: float = 0.0
    """Relative execution margin e between the tile-read total and the reference execution."""
    scale: float = 1.0
    """Post-stage f_P(theta) = scale * theta (the identity by default)."""
    value_stop: bool = True
    """Return a certified value near the boundary instead of reading on to a verdict (tested after each batch)."""
    max_reads: int | None = None


class Stream:
    """Draws units of one template without replacement and decides every submission on one confidence sequence.

    Parameters follow Sec. 4: delta is the stream's risk (delta_k of its key), batch the draws per commitment,
    lambda_max the plug-in cap, n_bets the bet sizes iota_max per grid group and prior_var the plug-in's variance
    prior. law fixes a sampling law on the stream (uniform if None); nested adds the world model's third grid group.
    """

    def __init__(self, frame: Frame, reader: UnitReader, delta: float, *, key: str = "stream",
                 beacon: Beacon | None = None, batch: int = 8, law: np.ndarray | None = None,
                 lambda_max: float = 1.0, n_bets: int = 16, prior_var: float = 0.25, nested: bool = False,
                 sampler: Sampler | None = None) -> None:
        if batch < 1:
            raise ValueError(f"batch must be positive, got {batch}")
        self.frame = frame
        self.reader = reader
        self.key = key
        self.batch = batch
        self.beacon = beacon if beacon is not None else Beacon("public-beacon")
        self.law = None if law is None else np.array(law, dtype=float)
        self.sequence = ConfidenceSequence(delta, lambda_max, n_bets)
        self.estimator = Estimator(frame, delta, law=law, prior_var=prior_var, nested=nested)
        self._sampler = sampler
        self._read = ~frame.in_frame
        self._values = np.where(self._read, frame.lo, np.nan)
        self._order: list[int] = []
        self._batches = 0
        self._commitment = self._digest(None, None)
        self._ends = None
        self.stopped = False

    # -- state
    @property
    def reads(self) -> int:
        return len(self._order)

    @property
    def read_units(self) -> list[int]:
        return list(self._order)

    @property
    def census(self) -> bool:
        return bool(self._read.all())

    def sure_range(self) -> Interval:
        e = self.estimator
        return Interval(e.total_read + e.unread_lo, e.total_read + e.unread_hi)

    def interval(self) -> Interval | None:
        """The current confidence interval C_t (None if empty)."""
        if self.census:
            t = self.estimator.total_read
            return Interval(t, t)
        return self.sequence.interval(self.sure_range())

    # -- commitments
    def _digest(self, control: Control | None, second: np.ndarray | None) -> str:
        """Hash of the committed design: key, reads so far, boxes, law, batch size, bet settings and controls."""
        seq = self.sequence
        h = hashlib.sha256(f"{self.key}|{self.reads}|{self.batch}|{seq.delta}|{seq.lambda_max}|{seq.n_bets}".encode())
        h.update(self.frame.lo.tobytes() + self.frame.hi.tobytes())
        if self.law is not None:
            h.update(np.asarray(self.law, float).tobytes())
        if control is not None:
            h.update(np.asarray(control.lo).tobytes() + np.asarray(control.hi).tobytes())
            h.update(f"{control.total}|{control.margin}".encode())
        if second is not None:
            h.update(np.asarray(second, float).tobytes())
        return h.hexdigest()

    def commit(self, control: Control | None = None, second: np.ndarray | None = None) -> None:
        """Commit the control (and the nested second control) for the next batches; the capital so far is kept."""
        self.estimator.commit(control, self._order, [float(self._values[u]) for u in self._order], second)
        self._commitment = self._digest(control, second)

    # -- reading
    def _next_units(self, size: int) -> np.ndarray:
        unread = np.nonzero(~self._read)[0]
        if self._sampler is not None:
            units = np.asarray(self._sampler(self._batches, unread, size), dtype=int)
            if len(set(units.tolist())) != len(units) or not np.isin(units, unread).all() or len(units) > size:
                raise ValueError("the sampler must return at most size distinct unread units")
        else:
            rng = self.beacon.generator(self.key, self._commitment, self._batches)
            units = successive_sample(rng, unread, size, self.law)
        self._batches += 1
        return units

    def _status(self) -> tuple[Verdict | None, str]:
        if self.stopped:
            return Verdict.UNKNOWN, "stopped"
        ends = self._ends
        if self.census:
            return census_verdict(self.estimator.total_read, ends), "census"
        below, above = self.sequence.tracked_flags()
        sure = self.sure_range()
        empty = is_empty(np.asarray(ends.as_tuple()), below, above, sure)
        verdict = None if empty else sequence_verdict(below, above, ends, sure)
        if verdict in (Verdict.CERTIFIED, Verdict.REFUTED) and self.sequence.interval(sure) is None:
            empty = True                    # a decisive verdict needs a nonempty C_t, not only at the tracked ends
        if empty:
            self.stopped = True
            return Verdict.UNKNOWN, "empty sequence"
        return verdict, "decided"

    def read_batch(self, size: int | None = None) -> tuple[Verdict | None, str, int]:
        """Read one committed batch; returns the first decision on the tracked submission and the reads then."""
        if self._ends is None:
            raise RuntimeError("read_batch needs a submission to track; call submit first")
        found: tuple[Verdict | None, str, int] = (None, "", 0)
        for u in self._next_units(self.batch if size is None else min(size, self.batch)):
            x = float(self.reader(int(u)))
            if not self.frame.lo[u] <= x <= self.frame.hi[u]:
                self.stopped = True
                return (found if found[0] is not None else (Verdict.UNKNOWN, "box violation", self.reads))
            self.sequence.add(self.estimator.record(int(u), x))
            self._read[u] = True
            self._values[u] = x
            self._order.append(int(u))
            if found[0] is None:
                v, why = self._status()
                if v is not None:
                    found = (v, why, self.reads)
        return found

    def _value_half(self, sub: Submission, theta: float) -> float:
        return value_stop_half_width(sub.scale * theta, sub.tolerance, sub.margin) / abs(sub.scale)

    def submit(self, sub: Submission) -> Decision:
        """Judge a submission on the stream, reading batches until a verdict, a value stop, census or the budget."""
        accept = acceptable_set(sub.answer, sub.tolerance, sub.scale)
        self._ends = margin_ends(accept, sub.margin)
        self.sequence.track(self._ends.as_tuple())
        if sub.max_reads is not None and sub.max_reads < 0:
            raise ValueError(f"max_reads must be non-negative, got {sub.max_reads}")
        start = self.reads
        v, why = self._status()
        while v is None:
            if sub.value_stop:
                stop = self._value_stop(sub)
                if stop is not None:
                    return stop
            left = None if sub.max_reads is None else sub.max_reads - (self.reads - start)
            if left is not None and left <= 0:
                return Decision(Verdict.UNKNOWN, self.reads, "budget")
            v, why, at = self.read_batch(left)
            if v is not None:
                return Decision(v, at, why)
        return Decision(v, self.reads, why)

    def _value_stop(self, sub: Submission) -> Decision | None:
        """Unknown_eta with the certified value once C_t is nonempty and at most 2 tau_hat wide (no read needed)."""
        iv = self.interval()
        if iv is None:
            return None
        half = self._value_half(sub, iv.mid)
        if iv.width > 2.0 * half:
            return None
        return Decision(Verdict.VALUE, self.reads, "value stop", iv, iv.mid, half, sub.scale * iv.mid)

    def read_on(self, sub: Submission) -> Decision:
        """After a refutation, read on until C_t fits inside the acceptable set of its own midpoint, with the margin."""
        while not self.stopped:
            iv = self.interval()
            if iv is None:
                self.stopped = True
                break
            ends = margin_ends(acceptable_set(sub.scale * iv.mid, sub.tolerance, sub.scale), sub.margin)
            if ends.certify_lo <= iv.lo and iv.hi <= ends.certify_hi:
                return Decision(Verdict.VALUE, self.reads, "read-on", iv, iv.mid, iv.width / 2.0, sub.scale * iv.mid)
            if self.census:
                break
            self.read_batch()
        return Decision(Verdict.UNKNOWN, self.reads, "stopped")

    def witness(self, q_reader: UnitReader, weights: np.ndarray) -> int | None:
        """The witness tile of the last refuted submission (None if C_t does not miss its acceptable set)."""
        if self._ends is None:
            raise RuntimeError("witness needs a submission first")
        below, above = self.sequence.tracked_flags()
        side = refuted_side(below, above, self._ends, self.sure_range())
        if self.census:
            t = self.estimator.total_read
            side = 1 if t > self._ends.refute_hi else (-1 if t < self._ends.refute_lo else 0)
        if side == 0:
            return None
        return witness_unit(self._order, self._values, q_reader, np.asarray(weights, float), side)


class Question:
    """A user's question: one risk budget delta split over its stream keys as delta_k = 6 delta / (pi^2 k^2)."""

    def __init__(self, delta: float) -> None:
        if not 0.0 < delta < 1.0:
            raise ValueError(f"delta must lie in (0, 1), got {delta}")
        self.delta = delta
        self._streams: dict[str, Stream] = {}

    def stream(self, key: str, frame: Frame, reader: UnitReader, **options) -> Stream:
        """The stream of a template key, registered at first use and never restarted."""
        if key not in self._streams:
            k = len(self._streams) + 1
            self._streams[key] = Stream(frame, reader, risk_schedule(k, self.delta), key=key, **options)
        return self._streams[key]
