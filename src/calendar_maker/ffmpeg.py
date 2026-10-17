"""Thin wrappers around the ffmpeg and ffprobe binaries.

Decoding goes through ffmpeg subprocesses rather than Python bindings: it handles
hardware decoding, letterbox cropping, scaling and HDR tone mapping in one filter
graph, and a multi-hour 4K movie only has to be decoded once.
"""

from __future__ import annotations

import io
import json
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HDR_TRANSFERS = {"smpte2084", "arib-std-b67"}


class FFmpegError(RuntimeError):
    pass


@dataclass(frozen=True)
class Crop:
    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True)
class ColorInfo:
    """Source colour tags, needed to tone-map HDR correctly."""

    transfer: str
    primaries: str
    matrix: str
    range: str


def ffprobe(video: Path) -> dict:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-of", "json", "-show_format", "-show_streams", str(video)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise FFmpegError(f"ffprobe failed on {video}: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def _tonemap_filters(color: ColorInfo, algorithm: str) -> list[str]:
    # zscale can't infer the input colour space after other filters touch the frame, so
    # pass the source tags explicitly.
    matrix = color.matrix if color.matrix != "unknown" else "bt2020nc"
    primaries = color.primaries if color.primaries != "unknown" else "bt2020"
    rng = "pc" if color.range == "pc" else "tv"
    return [
        f"zscale=tin={color.transfer}:min={matrix}:pin={primaries}:rin={rng}:t=linear:npl=100",
        "format=gbrpf32le",
        "zscale=p=bt709",
        f"tonemap={algorithm}:desat=0",
        "zscale=t=bt709:m=bt709:r=pc",
    ]


def build_filters(
    *,
    fps: float | None = None,
    crop: Crop | None = None,
    size: tuple[int, int] | None = None,
    hdr: ColorInfo | None = None,
    tonemap: str = "hable",
) -> str:
    """A `-vf` chain: drop frames first, then crop and scale, then tone map (cheapest
    at the smallest size), ending in rgb24."""
    filters: list[str] = []
    if fps is not None:
        filters.append(f"fps={fps}")
    if crop is not None:
        filters.append(f"crop={crop.w}:{crop.h}:{crop.x}:{crop.y}")
    if size is not None:
        filters.append(f"scale={size[0]}:{size[1]}:flags=area")
    filters.append("setsar=1")
    if hdr is not None:
        filters.extend(_tonemap_filters(hdr, tonemap))
    filters.append("format=rgb24")
    return ",".join(filters)


def _input_args(
    video: Path, hwaccel: str | None, start: float | None, keyframes_only: bool = False
) -> list[str]:
    args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]
    if hwaccel:
        args += ["-hwaccel", hwaccel]
    if start is not None:
        if keyframes_only:
            args += ["-noaccurate_seek"]
        args += ["-ss", f"{start:.3f}"]
    return [*args, "-i", str(video), "-map", "0:v:0", "-an", "-sn", "-dn"]


def stream_frames(
    video: Path,
    *,
    filters: str,
    size: tuple[int, int],
    hwaccel: str | None = None,
) -> Iterator[np.ndarray]:
    """Yield decoded frames as (H, W, 3) uint8 arrays. `size` must match `filters`' output."""
    w, h = size
    frame_bytes = w * h * 3
    cmd = [
        *_input_args(video, hwaccel, None),
        "-vf",
        filters,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None and proc.stderr is not None
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
    finally:
        proc.stdout.close()
        stderr = proc.stderr.read().decode(errors="replace")
        proc.stderr.close()
        code = proc.wait()
    if code != 0:
        raise FFmpegError(f"ffmpeg failed decoding {video}: {stderr.strip()}")


def grab_frame(
    video: Path,
    t: float,
    *,
    filters: str,
    hwaccel: str | None = None,
    keyframes_only: bool = False,
) -> np.ndarray:
    """Decode the frame at `t` seconds as (H, W, 3) uint8.

    With `keyframes_only`, returns the keyframe the seek lands on (at or before `t`)
    instead of decoding forward to `t`: much faster for long-GOP sources when the exact
    frame doesn't matter.
    """
    from PIL import Image

    cmd = [
        *_input_args(video, hwaccel, t, keyframes_only),
        "-frames:v",
        "1",
        "-vf",
        filters,
        "-f",
        "image2pipe",
        "-c:v",
        "png",
        "-compression_level",
        "1",
        "pipe:",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        msg = proc.stderr.decode(errors="replace").strip() or "no frame decoded"
        raise FFmpegError(f"ffmpeg failed grabbing {t:.3f}s from {video}: {msg}")
    with Image.open(io.BytesIO(proc.stdout)) as img:
        return np.asarray(img.convert("RGB"))
