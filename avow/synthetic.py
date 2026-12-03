"""A seeded synthetic burned-area scene for examples and tests."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import Frame


@dataclass(frozen=True)
class Scene:
    """Unit values of a reference program P and of a coarsened agent program Q on a square grid of tiles."""

    frame: Frame
    """Boxes [0, w_u]: a tile's burned area lies between none and all of its area share."""
    reference: np.ndarray
    """T_u(P): burned area share of each tile at native resolution."""
    agent: np.ndarray
    """T_u(Q): the same at a coarse scale, which drops small burned patches."""
    overview: np.ndarray
    """o_u: P run on a coarse overview of the tile (a cheap control)."""
    states: np.ndarray
    """Per-tile state features (overview share and two noisy embedding-like features)."""


def _smooth(field: np.ndarray, passes: int) -> np.ndarray:
    for _ in range(passes):
        field = (field + np.roll(field, 1, 0) + np.roll(field, -1, 0) + np.roll(field, 1, 1) + np.roll(field, -1, 1)) / 5
    return field


def burned_area_scene(side: int = 16, event_share: float = 0.25, coarsening: float = 0.3, seed: int = 0) -> Scene:
    """A side x side grid of tiles with a spatially correlated burn scar; tile values are area shares summing to at
    most 1. coarsening is the share of each tile's small patches that the coarse agent misses."""
    if side < 2:
        raise ValueError(f"side must be at least 2, got {side}")
    if not 0.0 < event_share < 1.0:
        raise ValueError(f"event_share must lie in (0, 1), got {event_share}")
    if not 0.0 <= coarsening < 1.0:
        raise ValueError(f"coarsening must lie in [0, 1), got {coarsening}")
    rng = np.random.default_rng(seed)
    n = side * side
    weight = np.full(n, 1.0 / n)
    field = _smooth(rng.standard_normal((side, side)), 6).ravel()
    cut = np.quantile(field, 1.0 - event_share)
    burned = np.clip(0.5 + (field - cut) / (4.0 * field.std()), 0.0, 1.0)
    fragmented = np.clip(1.0 - np.abs(field - cut) / field.std(), 0.0, 1.0)   # patchy near the scar's edge
    reference = weight * burned
    agent = weight * burned * (1.0 - coarsening * fragmented)
    overview = weight * np.clip(_smooth(burned.reshape(side, side), 2).ravel(), 0.0, 1.0)
    states = np.column_stack([overview / weight, field + 0.3 * rng.standard_normal(n), fragmented])
    return Scene(Frame(np.zeros(n), weight), reference, agent, overview, states)
