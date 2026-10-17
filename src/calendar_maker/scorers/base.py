"""The Scorer protocol: one pluggable quality signal per implementation.

Selection combines scorer outputs with weights from config, so a new signal (faces,
composition, a different aesthetic model) is added by writing a Scorer and listing it
in `scorers.build_scorers`, not by changing the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from calendar_maker.scorers.metrics import FrameMetrics


@dataclass(frozen=True)
class FrameBatch:
    images: np.ndarray
    """RGB frames shaped (N, H, W, 3) uint8, letterbox already cropped."""
    embeddings: np.ndarray
    """L2-normalised CLIP image embeddings shaped (N, D) float32, computed once per
    frame and shared by every scorer."""
    metrics: list[FrameMetrics]
    """Cheap image statistics measured when the frame was sampled."""


class Scorer(Protocol):
    name: str

    def params(self) -> Any:
        """JSON-serialisable settings that affect the output. Changing them re-scores
        this scorer only."""
        ...

    def score(self, batch: FrameBatch) -> np.ndarray:
        """Returns shape (N,) float32, higher is better, roughly normalised to [0, 1]."""
        ...
