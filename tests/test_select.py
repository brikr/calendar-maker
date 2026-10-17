from __future__ import annotations

import numpy as np

from calendar_maker.config import SelectConfig
from calendar_maker.pipeline.score import ScoreResult, ScorerOutput
from calendar_maker.pipeline.select import choose, combine


def _orthogonal(n: int) -> np.ndarray:
    return np.eye(n, dtype=np.float32)


def _choose(scores: list[float], sel: SelectConfig, **overrides: np.ndarray):
    n = len(scores)
    args = {
        "times": np.arange(n, dtype=float) * 10,
        "scenes": np.arange(n),
        "embeddings": _orthogonal(n),
        "eligible": np.ones(n, dtype=bool),
    }
    args.update(overrides)
    return choose(np.array(scores, dtype=np.float32), sel=sel, **args)


def test_count_mode_takes_best() -> None:
    picked, _ = _choose([0.1, 0.9, 0.5, 0.7], SelectConfig(count=2, diversity=0))
    assert picked == [1, 3]


def test_count_mode_reports_shortfall_instead_of_padding() -> None:
    eligible = np.array([True, False, True])
    picked, _ = _choose([0.5, 0.9, 0.1], SelectConfig(count=5), eligible=eligible)
    assert sorted(picked) == [0, 2]


def test_threshold_mode() -> None:
    picked, blocked = _choose([0.2, 0.8, 0.6, 0.4], SelectConfig(count=None, min_score=0.5))
    assert sorted(picked) == [1, 2]
    assert blocked[0].startswith("below min score")


def test_near_duplicates_are_blocked() -> None:
    emb = np.array([[1, 0], [0.99, 0.141], [0, 1]], dtype=np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    picked, blocked = _choose([0.9, 0.85, 0.3], SelectConfig(count=3), embeddings=emb)
    assert picked == [0, 2]
    assert blocked[1] == "near-duplicate of #0"


def test_similar_frames_blocked_only_when_close_in_time() -> None:
    # Three frames at similarity ~0.85: duplicates of the pick when 30 s away, but
    # allowed back 20 minutes later.
    emb = np.array([[1, 0], [0.85, 0.527], [0.85, -0.527]], dtype=np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    times = np.array([0.0, 30.0, 1200.0])
    picked, blocked = _choose([0.9, 0.8, 0.7], SelectConfig(count=3), embeddings=emb, times=times)
    assert sorted(picked) == [0, 2]
    assert blocked[1] == "same beat as #0"


def test_spacing_and_scene_cap() -> None:
    times = np.array([0.0, 1.0, 50.0, 60.0, 70.0])
    scenes = np.array([0, 0, 1, 1, 1])
    sel = SelectConfig(count=5, min_spacing_seconds=5, max_per_scene=2, diversity=0)
    picked, blocked = _choose([0.9, 0.8, 0.7, 0.6, 0.5], sel, times=times, scenes=scenes)
    assert sorted(picked) == [0, 2, 3]
    assert blocked[1] == "too close in time to #0"
    assert blocked[4] == "scene 1 already has 2"


def test_diversity_prefers_novel_frames() -> None:
    emb = np.array([[1, 0], [0.9, 0.436], [0, 1]], dtype=np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    sel = SelectConfig(count=2, diversity=0.5, max_similarity=1.0)
    picked, _ = _choose([0.9, 0.85, 0.6], sel, embeddings=emb)
    assert picked == [0, 2]


def test_combine_weights() -> None:
    scores = ScoreResult(
        embedding_key="x",
        scorers={
            "a": ScorerOutput(key="a", values=[1.0, 0.0]),
            "b": ScorerOutput(key="b", values=[0.0, 1.0]),
        },
    )
    np.testing.assert_allclose(combine(scores, {"a": 3, "b": 1}), [0.75, 0.25])
