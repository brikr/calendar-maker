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
    console.print(f"{len(s.candidates)} candidates in {s.shots} shots")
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
def site(
    calendar: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, help="Calendar file (YAML)."),
    ],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write the site here instead of the file's `output`."),
    ] = None,
    config: ConfigOpt = None,
    force: Annotated[
        bool, typer.Option("--force", help="Regenerate every image, even if it looks current.")
    ] = False,
) -> None:
    """Build the static calendar website described by a CALENDAR file.

    The site shows one frame a day and cycles through every frame before repeating.
    Copy frame lists for the file from the report's "Selected" tab.
    """
    from calendar_maker.config import load_calendar, load_config
    from calendar_maker.progress import console
    from calendar_maker.render import site as site_render

    def go() -> None:
        cal = load_calendar(calendar)
        if output is not None:
            cal.output = output.resolve()
        cfg = load_config(config)
        result = site_render.build(cal, cfg, force=force)
        days = result.frames
        console.print(
            f"site: {days} frames ({result.images_written} new) with template "
            f"[bold]{Path(result.template).name}[/], starting {result.start.isoformat()}; "
            f"repeats every {days} day{'s' if days != 1 else ''}"
        )
        index = Path(result.dir) / "index.html"
        console.print(f"open: {index}")
        console.print(f"preview a day: {index}?date=2027-01-01  (arrow keys step through days)")

    _guard(go)


@app.command()
def similarity(
    video: VideoArg,
    frames: Annotated[
        list[str], typer.Argument(help="Frame ids from the report, e.g. 3231 or #3231.")
    ],
    top: Annotated[
        int, typer.Option(help="With one frame, how many of the most similar picks to show.")
    ] = 5,
    config: ConfigOpt = None,
) -> None:
    """Show how similar frames are and whether selection treats them as duplicates.

    Pass two or more frame ids to compare every pair, or one id to compare it with
    its most similar picks. Thresholds use the current config, so you can see what a
    setting would do before re-running select.
    """
    try:
        ids = [int(f.removeprefix("#")) for f in frames]
    except ValueError as e:
        raise typer.BadParameter("frame ids must be numbers like 3231 or #3231") from e
    cfg, wd = _setup(video, config)
    _guard(lambda: _print_similarity(wd, cfg, ids, top))


def _print_similarity(wd: WorkDir, cfg: Config, ids: list[int], top: int) -> None:
    from rich.table import Table

    from calendar_maker.progress import console
    from calendar_maker.similarity import compare

    result = compare(wd, cfg, ids, top)

    def fmt_t(t: float) -> str:
        s = int(t)
        return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"

    frames = Table(box=None, pad_edge=False)
    for col in ("frame", "time", "shot", "score", "last select"):
        frames.add_column(col)
    for f in result.frames.values():
        score = f"{f.score:.3f}" if f.score is not None else "-"
        frames.add_row(f"#{f.id}", fmt_t(f.t), str(f.shot), score, f.status)
    console.print(frames)
    console.print()

    colors = {"near-duplicate": "red", "same beat": "yellow", "distinct": "green"}
    pairs = Table(box=None, pad_edge=False)
    columns = ("pair", "similarity", "apart", "threshold", "verdict", "to flip it")
    for col in columns:
        pairs.add_column(col)
    for p in result.pairs:
        if p.flip_at is None:
            flip = "-"
        elif p.verdict == "distinct":
            flip = f"nearby_similarity < {p.flip_at:.3f}"
        else:
            flip = f"nearby_similarity > {p.flip_at:.3f}"
        pairs.add_row(
            f"#{p.a} ~ #{p.b}",
            f"{p.similarity:.3f}",
            f"{p.seconds_apart:.0f} s",
            f"{p.threshold:.3f}",
            f"[{colors[p.verdict]}]{p.verdict}[/]",
            flip,
        )
    console.print(pairs)
    sel = cfg.select
    console.print(
        f"\nthreshold = {sel.nearby_similarity} (nearby_similarity) at 0 s, relaxing to "
        f"{sel.max_similarity} (max_similarity) with time constant {sel.nearby_seconds:g} s "
        "(nearby_seconds)",
        style="dim",
    )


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
