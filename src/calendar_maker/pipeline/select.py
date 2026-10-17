"""select: choose frames by count (best N) or threshold (all good), with diversity rules.

Diversity rules shared by both modes: per-shot caps, minimum time spacing, and
de-duplication by CLIP embedding similarity (MMR). The similarity threshold is
time-aware: strict near a pick, relaxing to `max_similarity` further away.

Selection is greedy maximal marginal relevance: each step takes the eligible
candidate maximising `(1 - diversity) * score - diversity * max_similarity_to_picks`,
then blocks whatever the new pick makes ineligible. The reason each candidate was
blocked is kept for the debug report.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, PrivateAttr

from calendar_maker.config import Config, SelectConfig
from calendar_maker.pipeline import filter as filter_stage
from calendar_maker.pipeline import sample as sample_stage
from calendar_maker.pipeline import score as score_stage
from calendar_maker.pipeline.filter import FilterResult
from calendar_maker.pipeline.sample import SampleResult
from calendar_maker.pipeline.score import ScoreResult, load_embeddings
from calendar_maker.workdir import WorkDir, make_key

STAGE = "select"
VERSION = 1


class Pick(BaseModel):
    id: int
    t: float
    shot: int
    score: float
    order: int
    """1 for the first frame chosen, 2 for the second, and so on."""


class SelectResult(BaseModel):
    mode: str
    """"count" (best N) or "threshold" (everything above min_score)."""
    requested: int | None
    min_score: float | None
    combined: list[float]
    """Weighted combined score for every candidate, in candidate order."""
    picks: list[Pick]
    """Chosen frames in movie order."""
    blocked: dict[int, str]
    """Candidate id -> why a diversity rule blocked it."""
    _pick_order: dict[int, int] | None = PrivateAttr(default=None)

    @property
    def shortfall(self) -> int:
        return max(0, (self.requested or 0) - len(self.picks))

    def status(self, candidate_id: int, filt: FilterResult) -> tuple[str, str]:
        """(status, reason) for a candidate: status is "pick", "rejected" (by the
        filter), "blocked" (by a diversity rule) or "unused"."""
        if self._pick_order is None:
            self._pick_order = {p.id: p.order for p in self.picks}
        if candidate_id in self._pick_order:
            return "pick", f"pick #{self._pick_order[candidate_id]}"
        if candidate_id in filt.rejected:
            return "rejected", filt.rejected[candidate_id]
        if candidate_id in self.blocked:
            return "blocked", self.blocked[candidate_id]
        return "unused", "not reached"


def run(wd: WorkDir, cfg: Config) -> SelectResult:
    sample, _ = wd.require(sample_stage.STAGE, SampleResult)
    filt, filter_key = wd.require(filter_stage.STAGE, FilterResult)
    scores, score_key = wd.require(score_stage.STAGE, ScoreResult)
    key = make_key(STAGE, VERSION, cfg.select, filter_key, score_key)
    sel = cfg.select
    cands = sample.candidates
    assert all(c.id == i for i, c in enumerate(cands)), "candidate ids must be 0..N-1"

    combined = combine(scores, sel.weights)
    eligible = np.array([c.id not in filt.rejected for c in cands])
    picked, blocked = choose(
        combined,
        times=np.array([c.t for c in cands]),
        shots=np.array([c.shot for c in cands]),
        embeddings=load_embeddings(wd),
        eligible=eligible,
        sel=sel,
    )
    picks = [
        Pick(id=i, t=cands[i].t, shot=cands[i].shot, score=float(combined[i]), order=n + 1)
        for n, i in enumerate(picked)
    ]
    picks.sort(key=lambda p: p.t)
    result = SelectResult(
        mode="count" if sel.count is not None else "threshold",
        requested=sel.count,
        min_score=sel.min_score if sel.count is None else None,
        combined=np.round(combined, 5).tolist(),
        picks=picks,
        blocked=blocked,
    )
    wd.save(STAGE, key, result)
    return result


def combine(scores: ScoreResult, weights: dict[str, float]) -> np.ndarray:
    """Weighted mean of the scorers named in `weights`."""
    missing = [name for name in weights if name not in scores.scorers]
    if missing:
        raise KeyError(f"select.weights names unknown scorers: {', '.join(missing)}")
    names = [n for n, w in weights.items() if w]
    w = np.array([weights[n] for n in names], dtype=np.float32)
    return (w @ scores.matrix(names)) / w.sum()


def choose(
    scores: np.ndarray,
    *,
    times: np.ndarray,
    shots: np.ndarray,
    embeddings: np.ndarray,
    eligible: np.ndarray,
    sel: SelectConfig,
) -> tuple[list[int], dict[int, str]]:
    """Greedy MMR. Returns picked indices in pick order, and blocked index -> reason."""
    alive = eligible.copy()
    blocked: dict[int, str] = {}

    def block(mask: np.ndarray, reason: str = "") -> list[int]:
        """Make `mask` ineligible; returns the newly blocked indices."""
        new = [int(j) for j in np.flatnonzero(mask & alive)]
        for j in new:
            blocked[j] = reason
        alive[mask] = False
        return new

    if sel.count is None:
        block(scores < sel.min_score, f"below min score {sel.min_score}")
    limit = sel.count if sel.count is not None else len(scores)

    max_sim = np.zeros(len(scores), dtype=np.float32)
    per_shot: dict[int, int] = {}
    picked: list[int] = []
    while len(picked) < limit and alive.any():
        mmr = (1 - sel.diversity) * scores - sel.diversity * max_sim
        i = int(np.argmax(np.where(alive, mmr, -np.inf)))
        picked.append(i)
        alive[i] = False

        sims = embeddings @ embeddings[i]
        max_sim = np.maximum(max_sim, sims)
        dt = np.abs(times - times[i])
        sim_limit = similarity_limit(dt, sel)
        for j in block(sims > sel.max_similarity):
            blocked[j] = f"near-duplicate of #{i} (similarity {sims[j]:.2f})"
        for j in block(sims > sim_limit):
            blocked[j] = (
                f"same beat as #{i} (similarity {sims[j]:.2f} > {sim_limit[j]:.2f} "
                f"at {dt[j]:.0f} s)"
            )
        block(dt < sel.min_spacing_seconds, f"too close in time to #{i}")
        shot = int(shots[i])
        per_shot[shot] = per_shot.get(shot, 0) + 1
        if per_shot[shot] >= sel.max_per_shot:
            block(shots == shot, f"shot {shot} already has {sel.max_per_shot}")
    return picked, blocked


def similarity_limit(dt: np.ndarray, sel: SelectConfig) -> np.ndarray:
    """Duplicate threshold for candidates `dt` seconds from a pick: `nearby_similarity`
    at dt=0, decaying exponentially towards `max_similarity`."""
    gap = sel.max_similarity - sel.nearby_similarity
    return sel.max_similarity - gap * np.exp(-dt / sel.nearby_seconds)
