"""Compare candidate frames the way selection's duplicate rules see them.

A tuning aid: given frame ids from the report, shows their CLIP similarity, the
duplicate threshold that applies at their distance in time under the *current*
config, and the `nearby_similarity` value at which the verdict would flip.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from calendar_maker.config import Config, SelectConfig
from calendar_maker.pipeline import filter as filter_stage
from calendar_maker.pipeline import sample as sample_stage
from calendar_maker.pipeline import select as select_stage
from calendar_maker.pipeline.filter import FilterResult
from calendar_maker.pipeline.sample import SampleResult
from calendar_maker.pipeline.score import load_embeddings
from calendar_maker.pipeline.select import SelectResult, similarity_limit
from calendar_maker.workdir import WorkDir


@dataclass(frozen=True)
class Frame:
    id: int
    t: float
    shot: int
    score: float | None
    status: str
    """e.g. "pick #12" or the reason it was rejected or blocked, from the last select."""


@dataclass(frozen=True)
class Pair:
    a: int
    b: int
    similarity: float
    seconds_apart: float
    threshold: float
    """Similarity above which the two count as duplicates at this distance in time."""
    verdict: str
    """"near-duplicate", "same beat" or "distinct" under the current config."""
    flip_at: float | None
    """The `nearby_similarity` at which the verdict would flip, or None if changing it
    can't (the pair is above `max_similarity`, or too far apart for it to matter)."""


@dataclass(frozen=True)
class Comparison:
    frames: dict[int, Frame]
    pairs: list[Pair]


def compare(wd: WorkDir, cfg: Config, ids: list[int], top: int = 5) -> Comparison:
    """Compare every pair of `ids`; with a single id, compare it to the `top` most
    similar picks from the last selection."""
    sample, _ = wd.require(sample_stage.STAGE, SampleResult)
    n = len(sample.candidates)
    unknown = [i for i in ids if not 0 <= i < n]
    if unknown:
        raise ValueError(f"no candidate {', '.join(f'#{i}' for i in unknown)} (ids are 0-{n - 1})")
    emb = load_embeddings(wd)
    selection = wd.load(select_stage.STAGE, SelectResult)
    filt = wd.load(filter_stage.STAGE, FilterResult)

    if len(ids) == 1:
        if selection is None:
            raise ValueError("no selection yet; run `calendar-maker select` first")
        picks = np.array([p.id for p in selection.picks if p.id != ids[0]], dtype=int)
        sims = emb[picks] @ emb[ids[0]]
        nearest = picks[np.argsort(-sims)[:top]]
        pair_ids = [(ids[0], int(j)) for j in nearest]
    else:
        pair_ids = list(combinations(dict.fromkeys(ids), 2))

    times = {c.id: c.t for c in sample.candidates}
    pairs = [
        _pair(a, b, float(emb[a] @ emb[b]), abs(times[a] - times[b]), cfg.select)
        for a, b in pair_ids
    ]

    frames = {}
    for i in dict.fromkeys(i for p in pairs for i in (p.a, p.b)):
        c = sample.candidates[i]
        score = selection.combined[i] if selection else None
        status = selection.status(i, filt)[1] if selection and filt else "not selected yet"
        frames[i] = Frame(id=i, t=c.t, shot=c.shot, score=score, status=status)
    return Comparison(frames=frames, pairs=pairs)


def _pair(a: int, b: int, sim: float, dt: float, sel: SelectConfig) -> Pair:
    threshold = float(similarity_limit(np.array(dt), sel))
    if sim > sel.max_similarity:
        verdict = "near-duplicate"
    elif sim > threshold:
        verdict = "same beat"
    else:
        verdict = "distinct"

    # Solve similarity_limit(dt) == sim for nearby_similarity.
    flip_at = None
    if sim <= sel.max_similarity:
        decay = math.exp(-dt / sel.nearby_seconds)
        candidate = sel.max_similarity - (sel.max_similarity - sim) / decay
        if 0 <= candidate <= sel.max_similarity:
            flip_at = candidate
    return Pair(a, b, sim, dt, threshold, verdict, flip_at)
