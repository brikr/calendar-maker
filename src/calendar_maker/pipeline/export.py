"""export: re-decode chosen timestamps at full resolution and write image files."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel

from calendar_maker.config import Config
from calendar_maker.ffmpeg import build_filters, grab_frame
from calendar_maker.pipeline import probe as probe_stage
from calendar_maker.pipeline import select as select_stage
from calendar_maker.pipeline.probe import ProbeResult
from calendar_maker.pipeline.select import Pick, SelectResult
from calendar_maker.progress import progress_bar
from calendar_maker.workdir import WorkDir, make_key

STAGE = "export"
VERSION = 1


class ExportedFrame(BaseModel):
    id: int
    t: float
    file: str


class ExportResult(BaseModel):
    dir: str
    frames: list[ExportedFrame]


def run(
    video: Path,
    wd: WorkDir,
    cfg: Config,
    *,
    force: bool = False,
) -> ExportResult:
    probe, _ = wd.require(probe_stage.STAGE, ProbeResult)
    selection, select_key = wd.require(select_stage.STAGE, SelectResult)
    out_dir = cfg.output_dir / video.stem
    key = make_key(STAGE, VERSION, cfg.export, select_key, out_dir)
    previous = wd.load(STAGE, ExportResult)
    if (
        not force
        and previous is not None
        and wd.key(STAGE) == key
        and all((out_dir / f.file).is_file() for f in previous.frames)
    ):
        return previous

    # Clear out what the last export wrote, but nothing else in the directory.
    if previous is not None:
        for f in previous.frames:
            (Path(previous.dir) / f.file).unlink(missing_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    filters = full_res_filters(probe, cfg)
    ec = cfg.export

    def write(item: tuple[int, Pick]) -> ExportedFrame:
        from PIL import Image

        n, pick = item
        name = f"{n:03d}_{_timestamp(pick.t)}.{ec.format}"
        frame = grab_frame(video, pick.t, filters=filters, hwaccel=ec.hwaccel)
        img = Image.fromarray(frame)
        if ec.format == "jpg":
            img.save(out_dir / name, quality=ec.jpeg_quality, subsampling=0)
        else:
            img.save(out_dir / name)
        return ExportedFrame(id=pick.id, t=pick.t, file=name)

    frames: list[ExportedFrame] = []
    with (
        ThreadPoolExecutor(max_workers=ec.workers) as pool,
        progress_bar("export", total=len(selection.picks)) as advance,
    ):
        for frame in pool.map(write, enumerate(selection.picks, start=1)):
            frames.append(frame)
            advance(1)

    result = ExportResult(dir=str(out_dir), frames=frames)
    wd.save(STAGE, key, result)
    return result


def full_res_filters(probe: ProbeResult, cfg: Config) -> str:
    """ffmpeg filters for a full-resolution still: letterbox cropped and tone-mapped.

    Anamorphic sources are stretched to square pixels; nothing else is resized.
    """
    size = probe.display_size(round(probe.crop.w * probe.sar)) if probe.sar != 1 else None
    return build_filters(
        crop=probe.crop.to_crop(), size=size, hdr=probe.hdr_info, tonemap=cfg.sample.tonemap
    )


def _timestamp(t: float) -> str:
    s = int(t)
    return f"{s // 3600}h{s // 60 % 60:02d}m{s % 60:02d}s"
