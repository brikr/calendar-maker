"""Pluggable frame-quality scorers. See `base.Scorer`."""

from __future__ import annotations

from calendar_maker.config import Config
from calendar_maker.scorers.base import Scorer


def build_scorers(cfg: Config) -> list[Scorer]:
    """Every scorer the score stage runs. Selection weights them by name."""
    from calendar_maker.scorers.aesthetic import AestheticScorer
    from calendar_maker.scorers.cv import ColorfulnessScorer, ExposureScorer, SharpnessScorer

    return [
        AestheticScorer(cfg.score, cfg.device),
        SharpnessScorer(cfg.score),
        ExposureScorer(cfg.score),
        ColorfulnessScorer(cfg.score),
    ]
