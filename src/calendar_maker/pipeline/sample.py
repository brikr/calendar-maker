"""sample: decode low-res candidate frames in one pass and group them into scenes.

The movie is decoded once by ffmpeg at `sample.fps`, already cropped, scaled and
tone-mapped. Every sampled frame becomes a candidate: it's saved as a JPEG and its
cheap image metrics are measured while it's in memory. A jump in colour histogram
between consecutive samples starts a new scene. Detecting cuts on the sampled frames
rather than on every frame keeps this to a single cheap decode, at the cost of
placing cuts only to the nearest sample.
"""

from __future__ import annotations

import shutil
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from calendar_maker.config import Config
from calendar_maker.ffmpeg import build_filters, stream_frames
from calendar_maker.pipeline import probe as probe_stage
from calendar_maker.pipeline.probe import ProbeResult
from calendar_maker.progress import progress_bar
from calendar_maker.scorers.metrics import FrameMetrics, measure
from calendar_maker.workdir import WorkDir, make_key

STAGE = "sample"
VERSION = 1
FRAMES_DIR = "frames"

_HIST_SIZE = (96, 54)
_HIST_BINS = [8, 4, 8]


class Candidate(BaseModel):
    id: int
    t: float
    """Seconds from the start of the movie."""
    scene: int
    file: str
    """Path relative to the work dir."""
    cut_score: float
    """Histogram distance to the previous sample; high values started a new scene."""
    metrics: FrameMetrics


class SampleResult(BaseModel):
    width: int
    height: int
    fps: float
    scenes: int
    candidates: list[Candidate]


def run(video: Path, wd: WorkDir, cfg: Config, *, force: bool = False) -> SampleResult:
    probe, probe_key = wd.require(probe_stage.STAGE, ProbeResult)
    key = make_key(STAGE, VERSION, cfg.sample, probe_key)
    if not force and (cached := wd.load(STAGE, SampleResult, key)) is not None:
        return cached

    result = _sample(video, wd, cfg, probe)
    wd.save(STAGE, key, result)
    return result


def _sample(video: Path, wd: WorkDir, cfg: Config, probe: ProbeResult) -> SampleResult:
    import cv2
    from PIL import Image

    sc = cfg.sample
    size = probe.display_size(sc.width)
    filters = build_filters(
        fps=sc.fps,
        crop=probe.crop.to_crop(),
        size=size,
        hdr=probe.hdr_info,
        tonemap=sc.tonemap,
    )

    frames_dir = wd.path(FRAMES_DIR)
    shutil.rmtree(frames_dir, ignore_errors=True)
    frames_dir.mkdir()

    def save_and_measure(frame: np.ndarray, path: Path) -> FrameMetrics:
        Image.fromarray(frame).save(path, quality=sc.jpeg_quality)
        return measure(frame)

    candidates: list[Candidate] = []
    metrics: list[Future[FrameMetrics]] = []
    prev_hist: np.ndarray | None = None
    scene = 0
    expected = int(probe.duration * sc.fps) + 1
    with (
        ThreadPoolExecutor(max_workers=4) as pool,
        progress_bar("sample", total=expected) as advance,
    ):
        for i, frame in enumerate(
            stream_frames(video, filters=filters, size=size, hwaccel=sc.hwaccel)
        ):
            small = cv2.resize(frame, _HIST_SIZE, interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
            hist = cv2.calcHist([hsv], [0, 1, 2], None, _HIST_BINS, [0, 180, 0, 256, 0, 256])
            cv2.normalize(hist, hist)
            cut = 1.0
            if prev_hist is not None:
                cut = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                if cut > sc.cut_threshold:
                    scene += 1
            prev_hist = hist

            rel = f"{FRAMES_DIR}/{i:06d}.jpg"
            metrics.append(pool.submit(save_and_measure, frame, wd.path(rel)))
            candidates.append(
                Candidate.model_construct(
                    id=i, t=round(i / sc.fps, 3), scene=scene, file=rel, cut_score=cut
                )
            )
            # Wait on stragglers so a fast decoder can't queue unbounded frames in memory.
            if len(metrics) > 64:
                metrics[-65].result()
            advance(1)
        for c, fut in zip(candidates, metrics, strict=True):
            c.metrics = fut.result()

    if not candidates:
        raise RuntimeError(f"ffmpeg decoded no frames from {video}")
    return SampleResult(
        width=size[0], height=size[1], fps=sc.fps, scenes=scene + 1, candidates=candidates
    )
