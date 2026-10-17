from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

from calendar_maker.config import Config
from calendar_maker.pipeline import export, filter, probe, sample, score, select
from calendar_maker.report import write_report
from calendar_maker.workdir import WorkDir
from conftest import HDR, SCENES


def test_probe_detects_letterbox(scenes_wd: WorkDir, cfg: Config) -> None:
    p = probe.run(SCENES, scenes_wd, cfg)
    assert p.duration == 11.0
    assert (p.width, p.height) == (640, 360)
    assert not p.hdr
    # The fixture's picture is 640x272 at y=44; allow a few pixels of trimmed edge.
    assert p.crop.x == 0 and p.crop.w == 640
    assert 44 <= p.crop.y <= 48
    assert 316 - 4 <= p.crop.y + p.crop.h <= 316


def test_probe_flags_hdr(cfg: Config) -> None:
    p = probe.run(HDR, WorkDir(cfg.work_dir, HDR), cfg)
    assert p.hdr
    assert p.color.transfer == "smpte2084"


def test_sample_finds_shot_cuts(scenes_wd: WorkDir, cfg: Config) -> None:
    probe.run(SCENES, scenes_wd, cfg)
    s = sample.run(SCENES, scenes_wd, cfg)
    assert len(s.candidates) == 22  # 11 s at 2 fps
    assert s.shots == 5
    starts = [c.t for prev, c in pairwise(s.candidates) if c.shot != prev.shot]
    assert starts == [2.0, 4.0, 5.0, 8.0]
    assert all(scenes_wd.path(c.file).is_file() for c in s.candidates)
    # Letterbox is cropped before scaling, so frames keep the picture's aspect ratio.
    assert s.width == 512 and abs(s.width / s.height - 640 / 270) < 0.05


def test_hdr_is_tone_mapped(cfg: Config) -> None:
    wd = WorkDir(cfg.work_dir, HDR)
    probe.run(HDR, wd, cfg)
    s = sample.run(HDR, wd, cfg)
    # Without tone mapping, PQ-encoded test bars decode as a dim, washed-out image.
    assert s.candidates[0].metrics.brightness > 60


def test_filter_rejects_black_shot(scenes_wd: WorkDir, cfg: Config) -> None:
    probe.run(SCENES, scenes_wd, cfg)
    s = sample.run(SCENES, scenes_wd, cfg)
    f = filter.run(scenes_wd, cfg)
    black = {c.id for c in s.candidates if 4.0 <= c.t < 5.0}
    assert set(f.rejected) == black
    assert set(f.rejected.values()) == {"too dark"}


def test_stage_cache(scenes_wd: WorkDir, cfg: Config) -> None:
    probe.run(SCENES, scenes_wd, cfg)
    sample.run(SCENES, scenes_wd, cfg)
    key = scenes_wd.key("sample")
    mtime = scenes_wd.path("sample.json").stat().st_mtime_ns

    sample.run(SCENES, scenes_wd, cfg)
    assert scenes_wd.path("sample.json").stat().st_mtime_ns == mtime

    cfg.sample.fps = 1.0
    s = sample.run(SCENES, scenes_wd, cfg)
    assert scenes_wd.key("sample") != key
    assert len(s.candidates) == 11


def test_pipeline_end_to_end(no_models: Config) -> None:
    cfg = no_models
    cfg.select.count = 3
    wd = WorkDir(cfg.work_dir, SCENES)
    probe.run(SCENES, wd, cfg)
    sample.run(SCENES, wd, cfg)
    scores = score.run(wd, cfg)
    assert set(scores.scorers) == {"sharpness", "exposure", "colorfulness"}
    assert all(len(o.values) == 22 for o in scores.scorers.values())

    filter.run(wd, cfg)
    result = select.run(wd, cfg)
    assert len(result.picks) == 3
    assert len({p.shot for p in result.picks}) == 3
    assert [p.t for p in result.picks] == sorted(p.t for p in result.picks)

    report = write_report(wd, cfg)
    html = report.read_text()
    assert "frames/000000.jpg" in html and "</script>" in html

    out = export.run(SCENES, wd, cfg)
    files = [Path(out.dir) / f.file for f in out.frames]
    assert len(files) == 3 and all(f.is_file() for f in files)

    from PIL import Image

    with Image.open(files[0]) as img:
        assert img.size == (640, wd.load("probe", probe.ProbeResult).crop.h)  # type: ignore[union-attr]


def test_similarity_compare(no_models: Config) -> None:
    from calendar_maker.similarity import compare

    cfg = no_models
    wd = WorkDir(cfg.work_dir, SCENES)
    probe.run(SCENES, wd, cfg)
    sample.run(SCENES, wd, cfg)
    score.run(wd, cfg)
    filter.run(wd, cfg)
    result = select.run(wd, cfg)

    # Consecutive samples of the static SMPTE bars shot are duplicates.
    pair = compare(wd, cfg, [11, 12]).pairs[0]
    assert (pair.a, pair.b, pair.seconds_apart) == (11, 12, 0.5)
    assert pair.similarity > 0.99 and pair.verdict == "near-duplicate"

    # A single id is compared against its most similar picks.
    nearest = compare(wd, cfg, [0], top=2)
    assert len(nearest.pairs) == 2
    assert {p.b for p in nearest.pairs} <= {p.id for p in result.picks}
    assert nearest.frames[nearest.pairs[0].b].status.startswith("pick #")


def test_rescoring_reuses_embeddings(no_models: Config) -> None:
    cfg = no_models
    wd = WorkDir(cfg.work_dir, SCENES)
    probe.run(SCENES, wd, cfg)
    sample.run(SCENES, wd, cfg)
    score.run(wd, cfg)
    emb_mtime = wd.path(score.EMBEDDINGS_FILE).stat().st_mtime_ns
    before = json.loads(wd.path("score.json").read_text())["data"]["scorers"]

    cfg.score.colorfulness_max = 40.0
    score.run(wd, cfg)
    after = json.loads(wd.path("score.json").read_text())["data"]["scorers"]
    assert wd.path(score.EMBEDDINGS_FILE).stat().st_mtime_ns == emb_mtime
    assert after["sharpness"] == before["sharpness"]
    assert after["colorfulness"]["key"] != before["colorfulness"]["key"]
