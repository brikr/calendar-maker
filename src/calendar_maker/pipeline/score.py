"""score: embed every candidate with CLIP and run the Scorers over them in batches.

Every sampled candidate is scored, filtered or not, so filter thresholds can be tuned
without touching the GPU. Embeddings and each scorer are cached separately: changing
one scorer's settings (or adding a scorer) re-runs only that scorer.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from pydantic import BaseModel

from calendar_maker.config import Config
from calendar_maker.pipeline import sample as sample_stage
from calendar_maker.pipeline.sample import Candidate, SampleResult
from calendar_maker.progress import console, progress_bar
from calendar_maker.scorers import build_scorers
from calendar_maker.scorers.base import FrameBatch, Scorer
from calendar_maker.workdir import WorkDir, make_key

STAGE = "score"
VERSION = 1
EMBEDDINGS_FILE = "embeddings.npy"


class ScorerOutput(BaseModel):
    key: str
    values: list[float]


class ScoreResult(BaseModel):
    embedding_key: str
    scorers: dict[str, ScorerOutput]
    """Scorer name -> one value per candidate, in candidate order."""

    def matrix(self, names: list[str]) -> np.ndarray:
        """(len(names), N) float32 array of the named scorers' values."""
        return np.array([self.scorers[n].values for n in names], dtype=np.float32)


def load_embeddings(wd: WorkDir) -> np.ndarray:
    return np.load(wd.path(EMBEDDINGS_FILE))


def run(wd: WorkDir, cfg: Config, *, force: bool = False) -> ScoreResult:
    sample, sample_key = wd.require(sample_stage.STAGE, SampleResult)
    sc = cfg.score
    embedding_key = make_key("clip", VERSION, sc.clip_model, sc.clip_pretrained, sample_key)
    stored = None if force else wd.load(STAGE, ScoreResult)
    have_embeddings = (
        stored is not None
        and stored.embedding_key == embedding_key
        and wd.path(EMBEDDINGS_FILE).is_file()
    )

    scorers = build_scorers(cfg)
    keys = {s.name: make_key(s.name, s.params(), embedding_key) for s in scorers}
    outputs: dict[str, ScorerOutput] = {}
    if have_embeddings and stored is not None:
        outputs = {
            name: out
            for name, out in stored.scorers.items()
            if name in keys and out.key == keys[name]
        }
    todo = [s for s in scorers if s.name not in outputs]

    if todo or not have_embeddings:
        embeddings = load_embeddings(wd) if have_embeddings else None
        if embeddings is None:
            console.print(f"loading CLIP {sc.clip_model} ({sc.clip_pretrained})")
        new_embeddings, values = _score(wd, cfg, sample, todo, embeddings)
        if embeddings is None:
            tmp = wd.path(EMBEDDINGS_FILE + ".tmp.npy")
            np.save(tmp, new_embeddings)
            os.replace(tmp, wd.path(EMBEDDINGS_FILE))
        for s in todo:
            outputs[s.name] = ScorerOutput(
                key=keys[s.name], values=np.round(values[s.name], 5).tolist()
            )

    result = ScoreResult(embedding_key=embedding_key, scorers=outputs)
    key = make_key(STAGE, VERSION, embedding_key, sorted(keys.values()))
    wd.save(STAGE, key, result)
    return result


def _score(
    wd: WorkDir,
    cfg: Config,
    sample: SampleResult,
    todo: list[Scorer],
    embeddings: np.ndarray | None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    from PIL import Image

    from calendar_maker.scorers.clip import ClipEmbedder

    embedder = ClipEmbedder(cfg.score, cfg.device) if embeddings is None else None
    chunk = cfg.score.chunk_size
    cands = sample.candidates

    def load(c: Candidate) -> np.ndarray:
        with Image.open(wd.path(c.file)) as img:
            return np.asarray(img.convert("RGB"))

    emb_parts: list[np.ndarray] = []
    values: dict[str, list[np.ndarray]] = {s.name: [] for s in todo}
    starts = list(range(0, len(cands), chunk))
    with (
        ThreadPoolExecutor(max_workers=8) as decoders,
        ThreadPoolExecutor(max_workers=1) as prefetch,
        progress_bar("score", total=len(cands)) as advance,
    ):

        def load_chunk(start: int) -> np.ndarray:
            return np.stack(list(decoders.map(load, cands[start : start + chunk])))

        pending = prefetch.submit(load_chunk, starts[0])
        for i, start in enumerate(starts):
            images = pending.result()
            # Decode the next chunk of JPEGs while the GPU works on this one.
            if i + 1 < len(starts):
                pending = prefetch.submit(load_chunk, starts[i + 1])
            part = cands[start : start + chunk]
            if embedder is not None:
                emb = embedder.embed(images)
                emb_parts.append(emb)
            else:
                assert embeddings is not None
                emb = embeddings[start : start + len(part)]
            batch = FrameBatch(images=images, embeddings=emb, metrics=[c.metrics for c in part])
            for s in todo:
                values[s.name].append(s.score(batch))
            advance(len(part))

    final_embeddings = np.concatenate(emb_parts) if embedder is not None else embeddings
    assert final_embeddings is not None
    return final_embeddings, {name: np.concatenate(v) for name, v in values.items()}
