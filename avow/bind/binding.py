"""Bind (component C1): the checked parse, the Regime-1 template, answer flags and the zero-read decision."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable, Mapping, Protocol, Sequence

from ..model import Interval, Verdict
from .graph import ExprGraph, StageVector, compile_stages, graph_check


class Proposer(Protocol):
    """Suggests a stage vector for the agent's code; it never decides (an LLM in deployment)."""

    def propose(self, code: str, feedback: Sequence[str]) -> StageVector: ...


class RuleParser:
    """A deterministic proposer for code written as 'stage = value' lines, values in JSON."""

    def propose(self, code: str, feedback: Sequence[str]) -> StageVector:
        out: dict[str, object] = {}
        for line in code.splitlines():
            if "=" in line:
                key, raw = (part.strip() for part in line.split("=", 1))
                out[key] = json.loads(raw)
        return out


def checked_parse(proposer: Proposer, code: str, q_graph: ExprGraph, order: Sequence[str],
                  max_rounds: int = 3) -> tuple[StageVector | None, int]:
    """The first proposal that passes the graph check, retried with the differing stages as feedback."""
    feedback: list[str] = []
    for round_ in range(1, max_rounds + 1):
        proposal = proposer.propose(code, feedback)
        if graph_check(proposal, q_graph, order):
            return proposal, round_
        try:
            feedback = compile_stages(proposal, order).differing_stages(q_graph)
        except ValueError as err:
            feedback = [str(err)]
    return None, max_rounds


def canon(accepted: StageVector, fixed: Mapping[str, object]) -> dict[str, object]:
    """Regime-1 template: the accepted stage vector with the fixed rules' choices (e.g. native scale) applied."""
    unknown = sorted(set(fixed) - set(accepted))
    if unknown:
        raise ValueError(f"rules name stages the program lacks: {unknown}")
    return {**accepted, **fixed}


def equivalent(q: StageVector, p: StageVector, exact: Mapping[str, Callable[[object, object], bool]]) -> bool:
    """True if the stage vectors differ only by exact rewrites (no change on any scene)."""
    if set(q) != set(p):
        return False
    return all(q[s] == p[s] or (s in exact and exact[s](q[s], p[s])) for s in q)


@dataclass(frozen=True)
class AnswerFlags:
    provenance: bool
    """The declared post-stage applied to Q's recorded outputs reproduces y to its stated rounding."""
    conformance: bool
    """Q's post-stage equals P's."""


def answer_flags(y: float, recorded: float, post_q: Callable[[float], float], rounding: float,
                 same_post_stage: bool) -> AnswerFlags:
    return AnswerFlags(provenance=abs(post_q(recorded) - y) <= rounding, conformance=same_post_stage)


def zero_read_verdict(theta_rec: float, accept: Interval, margin: float = 0.0) -> Verdict:
    """Decide from a recorded execution of P with no read.

    Every reference value consistent with the record (each within the relative margin of the same tile sum) must
    give the same verdict; otherwise the audit samples.
    """
    if margin < 0 or margin >= 1:
        raise ValueError(f"margin must lie in [0, 1), got {margin}")
    if margin == 0.0:
        lo = hi = theta_rec
    else:
        a, b = ((theta_rec / (1 + margin), theta_rec / (1 - margin)) if theta_rec >= 0
                else (theta_rec / (1 - margin), theta_rec / (1 + margin)))
        lo, hi = a - margin * abs(a), b + margin * abs(b)
    if accept.lo <= lo and hi <= accept.hi:
        return Verdict.CERTIFIED
    if hi < accept.lo or lo > accept.hi:
        return Verdict.REFUTED
    return Verdict.UNKNOWN
