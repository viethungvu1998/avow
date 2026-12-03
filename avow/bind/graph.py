"""Normalized expression graphs of stage vectors and the deterministic graph check (Sec. 4.1, rule T0)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

StageVector = Mapping[str, Any]
"""A program's choice for each stage, e.g. {'selection': 'S2_SR', 'scale': 10, 'index': 'NBR', 'threshold': 0.27}."""


@dataclass(frozen=True)
class Node:
    stage: str
    choice: str
    """Canonical JSON of the stage's choice."""
    parent: int
    """Index of the input node (-1 for the source)."""


@dataclass(frozen=True)
class ExprGraph:
    """A chain of stage nodes in a fixed stage order, with canonical choices so equal programs hash equally."""

    nodes: tuple[Node, ...]

    def digest(self) -> str:
        payload = json.dumps([(n.stage, n.choice, n.parent) for n in self.nodes], separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    def differing_stages(self, other: "ExprGraph") -> list[str]:
        """Stages whose nodes differ, the feedback a proposer sees after a rejected parse."""
        mine = {n.stage: n for n in self.nodes}
        theirs = {n.stage: n for n in other.nodes}
        return sorted(s for s in mine.keys() | theirs.keys() if mine.get(s) != theirs.get(s))


def _canonical(value: Any) -> str:
    if isinstance(value, float):
        value = float(repr(value))
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def compile_stages(stages: StageVector, order: Sequence[str]) -> ExprGraph:
    """Compile a stage vector into its normalized graph; every stage in order must be present."""
    missing = [s for s in order if s not in stages]
    if missing:
        raise ValueError(f"stage vector lacks stages {missing}")
    extra = sorted(set(stages) - set(order))
    if extra:
        raise ValueError(f"stage vector has stages outside the order: {extra}")
    return ExprGraph(tuple(Node(s, _canonical(stages[s]), i - 1) for i, s in enumerate(order)))


def graph_check(proposal: StageVector, q_graph: ExprGraph, order: Sequence[str]) -> bool:
    """Accept a proposed stage vector only if it compiles to the same normalized graph as the agent's program Q."""
    try:
        return compile_stages(proposal, order).digest() == q_graph.digest()
    except ValueError:
        return False
