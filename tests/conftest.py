from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from calendar_maker.config import Config, load_config
from calendar_maker.workdir import WorkDir

FIXTURES = Path(__file__).parent / "fixtures"
SCENES = FIXTURES / "scenes.mp4"
HDR = FIXTURES / "hdr.mkv"


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    return load_config(
        overrides={"work_dir": str(tmp_path / "work"), "output_dir": str(tmp_path / "out")}
    )


@pytest.fixture
def scenes_wd(cfg: Config) -> WorkDir:
    return WorkDir(cfg.work_dir, SCENES)


class FakeEmbedder:
    """Stands in for CLIP without weights: a normalised colour histogram, so frames
    from the same shot come out similar and different shots don't."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def embed(self, images: np.ndarray) -> np.ndarray:
        out = []
        for img in images:
            hist = np.concatenate(
                [np.histogram(img[..., c], bins=16, range=(0, 256))[0] for c in range(3)]
            ).astype(np.float32)
            out.append(hist / (np.linalg.norm(hist) + 1e-6))
        return np.stack(out)


@pytest.fixture
def no_models(monkeypatch: pytest.MonkeyPatch, cfg: Config) -> Config:
    """Run scoring with the CV scorers and a fake embedder: no GPU or weights needed."""
    import calendar_maker.pipeline.score as score_stage
    import calendar_maker.scorers.clip as clip
    from calendar_maker.scorers.cv import ColorfulnessScorer, ExposureScorer, SharpnessScorer

    monkeypatch.setattr(clip, "ClipEmbedder", FakeEmbedder)
    monkeypatch.setattr(
        score_stage,
        "build_scorers",
        lambda c: [SharpnessScorer(c.score), ExposureScorer(c.score), ColorfulnessScorer(c.score)],
    )
    cfg.select.weights = {"sharpness": 1.0, "exposure": 1.0, "colorfulness": 1.0}
    return cfg
