"""Verdicts and audit outcomes."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .tolerance import Interval


class Verdict(str, Enum):
    CERTIFIED = "certified"
    REFUTED = "refuted"
    VALUE = "value"
    """Unknown_eta: a certified value instead of a verdict (value stop or read-on value)."""
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Decision:
    """Outcome of one submission on a stream."""

    verdict: Verdict
    reads: int
    """Units read on the stream when the decision was reached."""
    reason: str
    """'decided', 'census', 'value stop', 'read-on', 'empty sequence', 'box violation', 'budget' or 'zero read'."""
    interval: Interval | None = None
    """The confidence interval C_t at the decision, if one was computed."""
    value: float | None = None
    """Certified value theta_hat (Verdict.VALUE) with |T(P) - value| <= half_width on the coverage event."""
    half_width: float | None = None
    answer: float | None = None
    """The certified answer f_P(value) in the answer's units."""
