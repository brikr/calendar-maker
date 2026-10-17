"""Cheap classical image-quality scorers built on the per-frame metrics (no models)."""

from __future__ import annotations

from typing import Any

import numpy as np

from calendar_maker.config import ScoreConfig
from calendar_maker.scorers.base import FrameBatch


class SharpnessScorer:
    """Log-scaled Laplacian variance: `sharpness_range[0]` maps to 0, `[1]` to 1."""

    name = "sharpness"

    def __init__(self, cfg: ScoreConfig) -> None:
        self.low, self.high = cfg.sharpness_range

    def params(self) -> Any:
        return [self.low, self.high]

    def score(self, batch: FrameBatch) -> np.ndarray:
        v = np.array([m.sharpness for m in batch.metrics], dtype=np.float32)
        lo, hi = np.log10(self.low), np.log10(self.high)
        return np.clip((np.log10(v + 1e-6) - lo) / (hi - lo), 0, 1).astype(np.float32)


class ColorfulnessScorer:
    """Colourfulness relative to `colorfulness_max`, saturating at 1."""

    name = "colorfulness"

    def __init__(self, cfg: ScoreConfig) -> None:
        self.max = cfg.colorfulness_max

    def params(self) -> Any:
        return self.max

    def score(self, batch: FrameBatch) -> np.ndarray:
        v = np.array([m.colorfulness for m in batch.metrics], dtype=np.float32)
        return np.clip(v / self.max, 0, 1).astype(np.float32)


class ExposureScorer:
    """Rewards mean luma near `exposure_target` and penalises crushed/blown pixels."""

    name = "exposure"

    def __init__(self, cfg: ScoreConfig) -> None:
        self.target = cfg.exposure_target

    def params(self) -> Any:
        return self.target

    def score(self, batch: FrameBatch) -> np.ndarray:
        mean = np.array([m.brightness for m in batch.metrics], dtype=np.float32)
        clipped = np.array([m.clipped_fraction for m in batch.metrics], dtype=np.float32)
        span = np.where(mean < self.target, self.target, 255 - self.target)
        level = 1 - np.abs(mean - self.target) / span
        return np.clip(level * (1 - clipped), 0, 1).astype(np.float32)
