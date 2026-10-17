"""probe: read duration, fps, resolution and HDR flag; detect letterbox bars."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from calendar_maker.config import Config
from calendar_maker.ffmpeg import (
    HDR_TRANSFERS,
    ColorInfo,
    Crop,
    FFmpegError,
    build_filters,
    ffprobe,
    grab_frame,
)
from calendar_maker.workdir import WorkDir, make_key

STAGE = "probe"
VERSION = 1

_LETTERBOX_WIDTH = 480
_MIN_BAR_FRACTION = 0.01


class CropBox(BaseModel):
    x: int
    y: int
    w: int
    h: int

    def to_crop(self) -> Crop:
        return Crop(self.x, self.y, self.w, self.h)


class Color(BaseModel):
    transfer: str
    primaries: str
    matrix: str
    range: str

    def to_info(self) -> ColorInfo:
        return ColorInfo(self.transfer, self.primaries, self.matrix, self.range)


class ProbeResult(BaseModel):
    duration: float
    fps: float
    width: int
    height: int
    sar: float
    """Sample aspect ratio; 1.0 for square pixels."""
    codec: str
    pix_fmt: str
    color: Color
    hdr: bool
    crop: CropBox
    """The picture area inside any letterbox/pillarbox bars, in source pixels."""
    warnings: list[str] = []

    @property
    def hdr_info(self) -> ColorInfo | None:
        return self.color.to_info() if self.hdr else None

    def display_size(self, width: int) -> tuple[int, int]:
        """Size of the cropped picture scaled to `width`, with square pixels, even height."""
        aspect = self.crop.w * self.sar / self.crop.h
        height = max(2, round(width / aspect / 2) * 2)
        return width, height


def run(video: Path, wd: WorkDir, cfg: Config, *, force: bool = False) -> ProbeResult:
    key = make_key(STAGE, VERSION, cfg.probe)
    if not force and (cached := wd.load(STAGE, ProbeResult, key)) is not None:
        return cached

    result = _probe(video, cfg)
    wd.save(STAGE, key, result)
    return result


def _probe(video: Path, cfg: Config) -> ProbeResult:
    info = ffprobe(video)
    streams = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
    streams = [s for s in streams if not s.get("disposition", {}).get("attached_pic")]
    if not streams:
        raise ValueError(f"{video} has no video stream")
    s = streams[0]

    duration = float(s.get("duration") or info.get("format", {}).get("duration") or 0)
    if duration <= 0:
        raise ValueError(f"couldn't determine the duration of {video}")
    fps = float(Fraction(s.get("avg_frame_rate") or s.get("r_frame_rate") or "0/1") or 0)
    if fps <= 0:
        fps = float(Fraction(s.get("r_frame_rate", "24/1")))
    sar_str = s.get("sample_aspect_ratio", "1:1")
    sar = float(Fraction(sar_str.replace(":", "/"))) if sar_str not in ("0:1", "N/A") else 1.0

    color = Color(
        transfer=s.get("color_transfer", "unknown"),
        primaries=s.get("color_primaries", "unknown"),
        matrix=s.get("color_space", "unknown"),
        range=s.get("color_range", "tv"),
    )
    hdr = color.transfer in HDR_TRANSFERS
    warnings: list[str] = []
    for side in s.get("side_data_list", []):
        if side.get("dv_profile") == 5:
            warnings.append(
                "Dolby Vision profile 5 has no HDR10 base layer; colours will be wrong."
            )

    width, height = int(s["width"]), int(s["height"])
    result = ProbeResult(
        duration=duration,
        fps=fps,
        width=width,
        height=height,
        sar=sar,
        codec=s.get("codec_name", "unknown"),
        pix_fmt=s.get("pix_fmt", "unknown"),
        color=color,
        hdr=hdr,
        crop=CropBox(x=0, y=0, w=width, h=height),
        warnings=warnings,
    )
    result.crop = _detect_letterbox(video, result, cfg)
    return result


def _detect_letterbox(video: Path, probe: ProbeResult, cfg: Config) -> CropBox:
    """Find the picture area as every row/column that's bright in at least one sample.

    Taking the maximum over many frames means dark scenes can't shrink the crop, and
    films that switch aspect ratio keep their widest picture.
    """
    n = cfg.probe.letterbox_samples
    # Skip the very start and end, where logos and credits sit on black.
    times = np.linspace(probe.duration * 0.05, probe.duration * 0.95, n)
    w, h = _LETTERBOX_WIDTH, max(2, round(_LETTERBOX_WIDTH * probe.height / probe.width))
    filters = build_filters(size=(w, h), hdr=probe.hdr_info, tonemap=cfg.sample.tonemap)

    def luma(t: float) -> np.ndarray | None:
        try:
            frame = grab_frame(video, float(t), filters=filters, keyframes_only=True)
        except FFmpegError:
            return None  # one bad seek shouldn't sink the whole probe
        return frame.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)

    with ThreadPoolExecutor(max_workers=4) as pool:
        frames = [f for f in pool.map(luma, times) if f is not None]
    if not frames:
        raise FFmpegError(f"couldn't decode any frames from {video}")

    rows = np.max([f.mean(axis=1) for f in frames], axis=0) > cfg.probe.letterbox_threshold
    cols = np.max([f.mean(axis=0) for f in frames], axis=0) > cfg.probe.letterbox_threshold
    if not rows.any() or not cols.any():
        return CropBox(x=0, y=0, w=probe.width, h=probe.height)

    top, bottom = _span(rows, probe.height)
    left, right = _span(cols, probe.width)
    return CropBox(x=left, y=top, w=right - left, h=bottom - top)


def _span(mask: np.ndarray, full: int) -> tuple[int, int]:
    """Map the first/last true index of a downscaled mask to even source coordinates,
    ignoring bars too thin to matter."""
    idx = np.flatnonzero(mask)
    scale = full / len(mask)
    # Edge rows of the downscaled frame blend bar and picture, so drop them: losing a
    # few picture pixels is better than keeping a sliver of black bar.
    start = int(np.ceil((idx[0] + 1) * scale / 2) * 2)
    end = int(np.floor(idx[-1] * scale / 2) * 2)
    if start < full * _MIN_BAR_FRACTION:
        start = 0
    if full - end < full * _MIN_BAR_FRACTION:
        end = full
    return start, end
