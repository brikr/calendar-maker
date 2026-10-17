"""The Scorer protocol: one pluggable quality signal per implementation.

Selection combines scorer outputs with weights from config, so a new signal (faces,
composition, a different aesthetic model) is added by writing a Scorer, not by
changing the pipeline.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Scorer(Protocol):
    name: str

    def score(self, frames: np.ndarray) -> np.ndarray:
        """Score a batch of RGB frames shaped (N, H, W, 3) uint8.

        Returns shape (N,) float32, higher is better, roughly normalised to [0, 1].
        """
        ...
