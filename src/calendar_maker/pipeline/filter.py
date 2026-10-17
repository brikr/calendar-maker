"""filter: cheaply reject black, faded, blurry and credit/title-card frames.

Works purely from the metrics the sample stage measured, so it's instant and never
touches the GPU. Most rules judge one frame at a time. Text is judged in context:
credits and title sequences run for minutes, while text that's part of the film (a
terminal, a letter) is on screen for seconds, so only sustained runs of text-like
frames are rejected. Scoring doesn't depend on it, which means filter thresholds can be
tuned without re-scoring; rejected frames still get scores, shown in the debug report.
"""

from __future__ import annotations

from pydantic import BaseModel

from calendar_maker.config import Config, FilterConfig
from calendar_maker.pipeline import sample as sample_stage
from calendar_maker.pipeline.sample import Candidate, SampleResult
from calendar_maker.scorers.metrics import FrameMetrics
from calendar_maker.workdir import WorkDir, make_key

STAGE = "filter"
VERSION = 1


class FilterResult(BaseModel):
    rejected: dict[int, str]
    """Candidate id -> reason, for every rejected candidate."""


def run(wd: WorkDir, cfg: Config) -> FilterResult:
    sample, sample_key = wd.require(sample_stage.STAGE, SampleResult)
    key = make_key(STAGE, VERSION, cfg.filter, sample_key)
    if (cached := wd.load(STAGE, FilterResult, key)) is not None:
        return cached

    # Checked first: credits are usually also dark enough to fail the brightness test,
    # and the more specific reason is more useful when tuning.
    rejected = dict.fromkeys(sustained_text(sample.candidates, cfg.filter), "text on black")
    for c in sample.candidates:
        if c.id not in rejected and (reason := reject_reason(c.metrics, cfg.filter)):
            rejected[c.id] = reason
    result = FilterResult(rejected=rejected)
    wd.save(STAGE, key, result)
    return result


def looks_like_text(m: FrameMetrics, f: FilterConfig) -> bool:
    """Mostly dark with very dense sharp edges: text on a dark background."""
    return m.dark_fraction > f.text_dark_fraction and m.sharpness > f.text_min_sharpness


def sustained_text(candidates: list[Candidate], f: FilterConfig) -> list[int]:
    """Ids of text-like frames in runs lasting at least `text_min_run_seconds`.

    A run continues across gaps of up to `text_max_gap_seconds`, so the blank frames
    between title cards, or a few seconds of footage within the credits, don't split
    it.
    """
    runs: list[list[Candidate]] = []
    for c in candidates:
        if not looks_like_text(c.metrics, f):
            continue
        if runs and c.t - runs[-1][-1].t <= f.text_max_gap_seconds:
            runs[-1].append(c)
        else:
            runs.append([c])
    return [c.id for run in runs if run[-1].t - run[0].t >= f.text_min_run_seconds for c in run]


def reject_reason(m: FrameMetrics, f: FilterConfig) -> str | None:
    """Why a frame is unusable on its own merits, or None if it passes. Text is
    handled separately by `sustained_text`."""
    if m.brightness < f.min_brightness:
        return "too dark"
    if m.brightness > f.max_brightness:
        return "too bright"
    if m.contrast < f.min_contrast:
        return "flat"
    if m.sharpness < f.min_sharpness:
        return "blurry"
    return None
