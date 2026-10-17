"""Command-line entry point (`calendar-maker` / `calmaker`)."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer

from calendar_maker import __version__

if TYPE_CHECKING:
    from calendar_maker.config import Config
    from calendar_maker.workdir import WorkDir

app = typer.Typer(
    help="Turn a movie into a page-a-day calendar's worth of great frames.",
    no_args_is_help=True,
)

VideoArg = Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Input video file.")]
ConfigOpt = Annotated[
    Path | None,
    typer.Option(
        "--config",
        "-c",
        exists=True,
        dir_okay=False,
        help="TOML config file. Defaults to ./calmaker.toml if it exists.",
    ),
]
ForceOpt = Annotated[
    bool, typer.Option("--force", help="Recompute cached analysis even if it looks current.")
]
CountOpt = Annotated[
    int | None, typer.Option("-n", "--count", min=1, help="Pick the best N frames.")
]
AllGoodOpt = Annotated[
    bool,
    typer.Option("--all-good", help="Keep every good, diverse frame instead of a fixed count."),
]
MinScoreOpt = Annotated[
    float | None,
    typer.Option("--min-score", help="Keep every diverse frame scoring at least this."),
]


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"calendar-maker {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version_callback, is_eager=True, help="Show version."),
    ] = False,
) -> None:
    pass


def _setup(
    video: Path,
    config: Path | None,
    count: int | None = None,
    all_good: bool = False,
    min_score: float | None = None,
) -> tuple[Config, WorkDir]:
    from calendar_maker.config import load_config
    from calendar_maker.workdir import WorkDir

    select: dict[str, Any] = {}
    if count is not None:
        select["count"] = count
    if all_good or min_score is not None:
        select["count"] = None
    if min_score is not None:
        select["min_score"] = min_score
    cfg = load_config(config, {"select": select} if select else None)
    return cfg, WorkDir(cfg.work_dir, video)


def _guard(fn: Callable[[], None]) -> None:
    """Turn expected failures into a one-line error instead of a traceback."""
    from calendar_maker.ffmpeg import FFmpegError
    from calendar_maker.workdir import StageMissingError

    try:
        fn()
    except (FFmpegError, StageMissingError, ValueError, KeyError) as e:
        typer.secho(f"error: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from e


def _analyze(video: Path, wd: WorkDir, cfg: Config, force: bool) -> None:
    from calendar_maker.pipeline import probe, sample, score
    from calendar_maker.progress import console

    p = probe.run(video, wd, cfg, force=force)
    hdr = " HDR (tone-mapped)" if p.hdr else ""
    console.print(
        f"[bold]{video.name}[/]: {p.width}x{p.height} {p.codec}{hdr}, "
        f"{p.duration / 60:.1f} min, picture {p.crop.w}x{p.crop.h} at +{p.crop.x}+{p.crop.y}"
    )
    for warning in p.warnings:
        console.print(f"[yellow]warning:[/] {warning}")
    s = sample.run(video, wd, cfg, force=force)
    console.print(f"{len(s.candidates)} candidates in {s.scenes} scenes")
    score.run(wd, cfg, force=force)


def _select(wd: WorkDir, cfg: Config) -> None:
    from calendar_maker.pipeline import filter as filter_stage
    from calendar_maker.pipeline import select as select_stage
    from calendar_maker.progress import console
    from calendar_maker.report import write_report

    rejected = filter_stage.run(wd, cfg).rejected
    result = select_stage.run(wd, cfg)
    console.print(f"filter rejected {len(rejected)} candidates")
    if result.mode == "count":
        line = f"picked {len(result.picks)} of {result.requested} requested frames"
        if result.shortfall:
            line += f" [yellow](short by {result.shortfall}: not enough good, distinct frames)[/]"
    else:
        line = f"picked {len(result.picks)} frames scoring at least {result.min_score}"
    console.print(line)
    console.print(f"report: {write_report(wd, cfg).resolve()}")


def _export(video: Path, wd: WorkDir, cfg: Config, force: bool) -> None:
    from calendar_maker.pipeline import export
    from calendar_maker.progress import console

    result = export.run(video, wd, cfg, force=force)
    console.print(f"wrote {len(result.frames)} frames to {Path(result.dir).resolve()}")


@app.command()
def run(
    video: VideoArg,
    count: CountOpt = None,
    all_good: AllGoodOpt = False,
    min_score: MinScoreOpt = None,
    config: ConfigOpt = None,
    force: ForceOpt = False,
) -> None:
    """Run the whole pipeline on VIDEO."""
    cfg, wd = _setup(video, config, count, all_good, min_score)

    def go() -> None:
        _analyze(video, wd, cfg, force)
        _select(wd, cfg)
        _export(video, wd, cfg, force)

    _guard(go)


@app.command()
def analyze(video: VideoArg, config: ConfigOpt = None, force: ForceOpt = False) -> None:
    """Probe, sample and score VIDEO, caching results in the work dir."""
    cfg, wd = _setup(video, config)
    _guard(lambda: _analyze(video, wd, cfg, force))


@app.command()
def select(
    video: VideoArg,
    count: CountOpt = None,
    all_good: AllGoodOpt = False,
    min_score: MinScoreOpt = None,
    config: ConfigOpt = None,
) -> None:
    """Filter and choose frames from VIDEO's cached analysis, and write the HTML report.

    Analysis is re-run first only for stages whose settings changed.
    """
    cfg, wd = _setup(video, config, count, all_good, min_score)

    def go() -> None:
        _analyze(video, wd, cfg, force=False)
        _select(wd, cfg)

    _guard(go)


@app.command()
def export(video: VideoArg, config: ConfigOpt = None, force: ForceOpt = False) -> None:
    """Write VIDEO's selected frames at full resolution."""
    cfg, wd = _setup(video, config)
    _guard(lambda: _export(video, wd, cfg, force))


@app.command()
def doctor() -> None:
    """Check that ffmpeg and the GPU stack are available."""
    ok = True

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        first_line = subprocess.run(
            [ffmpeg, "-version"], capture_output=True, text=True, check=False
        ).stdout.splitlines()[0]
        typer.echo(f"[ok]   ffmpeg: {first_line}")
        filters = subprocess.run(
            [ffmpeg, "-hide_banner", "-filters"], capture_output=True, text=True, check=False
        ).stdout
        if " zscale " in filters and " tonemap " in filters:
            typer.echo("[ok]   ffmpeg: zscale and tonemap available for HDR sources")
        else:
            typer.echo("[warn] ffmpeg: built without zscale/tonemap; HDR sources will fail")
    else:
        typer.echo("[fail] ffmpeg: not found on PATH")
        ok = False

    import torch

    from calendar_maker.device import describe_device, get_device

    typer.echo(f"[ok]   torch: {torch.__version__}")
    device = get_device()
    if device.type == "cpu":
        typer.echo("[warn] device: no GPU found, scoring will run on CPU (slow)")
    else:
        typer.echo(f"[ok]   device: {describe_device(device)}")

    if not ok:
        raise typer.Exit(code=1)
