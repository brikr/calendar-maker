from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import numpy as np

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


def test_text_detection(cfg: Config) -> None:
    from PIL import Image, ImageDraw

    from calendar_maker.pipeline.filter import looks_like_text
    from calendar_maker.scorers.metrics import measure

    # Rows of small grey names on black, like a scrolling credits list.
    img = Image.new("RGB", (512, 214), "black")
    draw = ImageDraw.Draw(img)
    names = "John Smith * Jane Doe * Peter Jackson * Mary Clark * Ian Holm"
    for y in range(4, 214, 12):
        draw.text((8, y), names, fill=(170, 170, 170))
    assert looks_like_text(measure(np.asarray(img)), cfg.filter)

    # A dark but photographic frame (soft gradient with a bright blob) is not text.
    yy, xx = np.mgrid[0:214, 0:512]
    dark = np.exp(-((xx - 256) ** 2 + (yy - 107) ** 2) / 2000.0) * 220
    frame = np.repeat(dark[..., None], 3, axis=2).astype(np.uint8)
    assert not looks_like_text(measure(frame), cfg.filter)


def test_only_sustained_text_is_rejected(cfg: Config) -> None:
    from calendar_maker.pipeline.filter import sustained_text
    from calendar_maker.pipeline.sample import Candidate
    from calendar_maker.scorers.metrics import FrameMetrics

    def frame(i: int, text: bool) -> Candidate:
        metrics = FrameMetrics(
            brightness=40,
            contrast=50,
            sharpness=8000 if text else 300,
            colorfulness=20,
            dark_fraction=0.75 if text else 0.2,
            bright_fraction=0.01,
            clipped_fraction=0.1,
        )
        return Candidate(id=i, t=i / 2, shot=0, file="", cut_score=0, metrics=metrics)

    # At 2 fps: footage, a 10 s on-screen terminal (kept), footage, then 60 s of
    # credits with a 4 s blank in the middle (the blank doesn't split the run).
    pattern = [False] * 40 + [True] * 20 + [False] * 40 + [True] * 50 + [False] * 8 + [True] * 70
    cands = [frame(i, text) for i, text in enumerate(pattern)]
    rejected = set(sustained_text(cands, cfg.filter))
    assert rejected == {c.id for c in cands[100:] if pattern[c.id]}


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
