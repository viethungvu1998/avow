"""Public randomness for committed batches (Sec. 4.2, rule T3)."""
from __future__ import annotations

import hashlib

import numpy as np


class Beacon:
    """Derives each batch's random stream from a public beacon value published after the batch's commitment.

    In deployment the value comes from a public randomness beacon; here any string stands in for it. The generator of
    batch j depends only on the beacon value, the stream key and the commitment digest, so a checker can replay it.
    """

    def __init__(self, value: str) -> None:
        if not value:
            raise ValueError("the beacon value must be a non-empty string")
        self.value = value

    def generator(self, stream_key: str, commitment: str, batch: int) -> np.random.Generator:
        digest = hashlib.sha256(f"{self.value}|{stream_key}|{commitment}|{batch}".encode()).digest()
        return np.random.default_rng(int.from_bytes(digest[:16], "big"))
