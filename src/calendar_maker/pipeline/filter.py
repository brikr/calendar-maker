"""filter: cheaply reject black, faded, blurry and credit/title-card frames.

Works purely from the metrics the sample stage measured, so it's instant and never
touches the GPU. Scoring doesn't depend on it, which means filter thresholds can be
tuned without re-scoring; rejected frames still get scores, shown in the debug report.
"""

from __future__ import annotations

from pydantic import BaseModel

from calendar_maker.config import Config, FilterConfig
from calendar_maker.pipeline import sample as sample_stage
from calendar_maker.pipeline.sample import SampleResult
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

    rejected = {}
    for c in sample.candidates:
        if (reason := reject_reason(c.metrics, cfg.filter)) is not None:
            rejected[c.id] = reason
    result = FilterResult(rejected=rejected)
    wd.save(STAGE, key, result)
    return result


def reject_reason(m: FrameMetrics, f: FilterConfig) -> str | None:
    """Why a frame is unusable, or None if it passes."""
    # Checked first: credits are usually also dark enough to fail the brightness test,
    # and the more specific reason is more useful when tuning.
    if (
        m.dark_fraction > f.text_dark_fraction
        and m.bright_fraction > f.text_bright_fraction
        and m.colorfulness < f.text_max_colorfulness
    ):
        return "text on black"
    if m.brightness < f.min_brightness:
        return "too dark"
    if m.brightness > f.max_brightness:
        return "too bright"
    if m.contrast < f.min_contrast:
        return "flat"
    if m.sharpness < f.min_sharpness:
        return "blurry"
    return None
