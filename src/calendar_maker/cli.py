"""Command-line entry point (`calendar-maker` / `calmaker`)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Annotated

import typer

from calendar_maker import __version__

app = typer.Typer(
    help="Turn a movie into a page-a-day calendar's worth of great frames.",
    no_args_is_help=True,
)

VideoArg = Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Input video file.")]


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


def _not_implemented(command: str) -> None:
    typer.echo(f"`{command}` is not implemented yet.", err=True)
    raise typer.Exit(code=2)


@app.command()
def run(
    video: VideoArg,
    count: Annotated[int, typer.Option("-n", "--count", help="Number of frames to pick.")] = 365,
    all_good: Annotated[
        bool,
        typer.Option("--all-good", help="Keep every good, diverse frame instead of a fixed count."),
    ] = False,
) -> None:
    """Run the whole pipeline on VIDEO."""
    _not_implemented("run")


@app.command()
def analyze(video: VideoArg) -> None:
    """Probe, sample, filter and score VIDEO, caching results in the work dir."""
    _not_implemented("analyze")


@app.command()
def select(video: VideoArg) -> None:
    """Choose frames from VIDEO's cached scores."""
    _not_implemented("select")


@app.command()
def export(video: VideoArg) -> None:
    """Write VIDEO's selected frames at full resolution."""
    _not_implemented("export")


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
