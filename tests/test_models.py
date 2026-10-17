"""Scoring with the real CLIP and aesthetic models. Skipped unless their weights are
already downloaded (run `calendar-maker analyze` on any video once to fetch them)."""

from __future__ import annotations

import numpy as np
import pytest

from calendar_maker.config import Config, ScoreConfig
from calendar_maker.pipeline import probe, sample, score
from calendar_maker.workdir import WorkDir
from conftest import SCENES

CLIP_REPO = "timm/vit_large_patch14_clip_224.openai"


def _weights_cached() -> bool:
    from huggingface_hub import try_to_load_from_cache

    clip = try_to_load_from_cache(CLIP_REPO, "open_clip_model.safetensors")
    cfg = ScoreConfig()
    aesthetic = cfg.model_dir / cfg.aesthetic_weights_url.rsplit("/", 1)[-1]
    return isinstance(clip, str) and aesthetic.is_file()


pytestmark = pytest.mark.skipif(not _weights_cached(), reason="model weights not downloaded")


def test_real_scorers(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    wd = WorkDir(cfg.work_dir, SCENES)
    probe.run(SCENES, wd, cfg)
    s = sample.run(SCENES, wd, cfg)
    result = score.run(wd, cfg)

    assert set(result.scorers) == {"aesthetic", "sharpness", "exposure", "colorfulness"}
    aesthetic = np.array(result.scorers["aesthetic"].values)
    assert ((aesthetic >= 0) & (aesthetic <= 1)).all()

    emb = score.load_embeddings(wd)
    assert emb.shape == (len(s.candidates), 768)
    np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1, atol=1e-3)
    # Consecutive frames of the static SMPTE bars shot embed almost identically.
    bars = [c.id for c in s.candidates if 5.0 <= c.t < 7.0]
    assert float(emb[bars[0]] @ emb[bars[1]]) > 0.98
