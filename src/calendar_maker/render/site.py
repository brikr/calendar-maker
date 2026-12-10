"""site: render a calendar file into a static website that shows one frame a day.

The output is plain files (no server code), ready for any static host such as
Vercel or Netlify, or to open straight from disk:

    index.html     the template, rendered with the calendar's data inlined
    calendar.js    the shared runtime: picks today's frame and fills in the date
    manifest.json  the same data, re-fetched each day so a redeploy shows up
                   without reloading the page
    img/           every frame at each configured width (uncropped; templates crop
                   with CSS so one set of images suits any screen)
    robots.txt     asks search engines to stay away

Today's frame is worked out in the browser from the device's date: the number of
days since `start`, modulo the number of frames. Every frame is shown once before
the rotation repeats, however many frames there are.

Frames are grabbed from the movies at full resolution, so any candidate can be used,
not only the ones `export` wrote. Images already in `img/` are reused when their
settings haven't changed.
"""

from __future__ import annotations

import json
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from pydantic import BaseModel

from calendar_maker.config import CalendarConfig, CalendarFrame, CalendarSource, Config
from calendar_maker.ffmpeg import grab_frame
from calendar_maker.pipeline import probe as probe_stage
from calendar_maker.pipeline import select as select_stage
from calendar_maker.pipeline.export import full_res_filters
from calendar_maker.pipeline.select import SelectResult
from calendar_maker.progress import progress_bar
from calendar_maker.workdir import StageMissingError, WorkDir, make_key

VERSION = 1
TEMPLATES_DIR = Path(__file__).parent / "templates"
RUNTIME_FILE = "calendar.js"
MANIFEST_FILE = "manifest.json"
IMAGES_DIR = "img"
_TEMPLATE_PAGE = "index.html"
_ROBOTS = "User-agent: *\nDisallow: /\n"


class SiteFrame(BaseModel):
    src: str
    srcset: str
    width: int
    height: int
    focus: str
    """CSS `object-position`, e.g. "50% 50%"."""
    caption: str | None
    source: str
    """The movie's label."""
    t: float


class SiteManifest(BaseModel):
    version: int = VERSION
    title: str
    start: date
    locale: str | None
    sleep: tuple[str, str] | None
    frames: list[SiteFrame]
    """In rotation order: frames[0] shows on `start`."""
    image_key: str
    """Hash of the image settings; images are regenerated when it changes."""
    assets: list[str] = []
    """Template files copied into the site, so a template switch can remove them."""


class SiteResult(BaseModel):
    dir: str
    template: str
    start: date
    frames: int
    images_written: int


@dataclass
class _Job:
    source: CalendarSource
    frame: CalendarFrame
    filters: str
    stem: str
    """File name prefix shared by this frame's images."""
    sizes: list[tuple[int, int]]
    """(width, height) of each image to write, smallest first."""


def builtin_templates() -> list[str]:
    return sorted(p.name for p in TEMPLATES_DIR.iterdir() if (p / _TEMPLATE_PAGE).is_file())


def resolve_template(name: str) -> Path:
    """A template dir from a built-in name or a path."""
    path = Path(name)
    if path.is_dir():
        if not (path / _TEMPLATE_PAGE).is_file():
            raise ValueError(f"template {path} has no {_TEMPLATE_PAGE}")
        return path
    if name in builtin_templates():
        return TEMPLATES_DIR / name
    raise ValueError(
        f"unknown template {name!r}: use one of {', '.join(builtin_templates())} "
        "or a path to a template directory"
    )


def build(cal: CalendarConfig, cfg: Config, *, force: bool = False) -> SiteResult:
    template_dir = resolve_template(cal.template)
    out = cal.output
    previous = _load_manifest(out)

    jobs, filters_by_source = _plan(cal, cfg)
    image_key = make_key("site-images", VERSION, cal.images.quality, filters_by_source)

    if cal.order == "shuffle":
        random.Random(cal.seed).shuffle(jobs)

    img_dir = out / IMAGES_DIR
    img_dir.mkdir(parents=True, exist_ok=True)
    reuse = not force and previous is not None and previous.image_key == image_key
    todo = [
        j
        for j in {j.stem: j for j in jobs}.values()  # a frame listed twice is grabbed once
        if not reuse or not all((img_dir / _image_name(j.stem, w)).is_file() for w, _ in j.sizes)
    ]
    _write_images(todo, img_dir, cal)

    frames = [_site_frame(j) for j in jobs]
    keep = {_image_name(j.stem, w) for j in jobs for w, _ in j.sizes}
    for f in img_dir.iterdir():
        if f.is_file() and f.name not in keep:
            f.unlink()

    start = cal.start or (previous.start if previous else date.today())
    assets = _copy_template_assets(template_dir, out, previous)
    manifest = SiteManifest(
        title=cal.title,
        start=start,
        locale=cal.locale,
        sleep=cal.sleep,
        frames=frames,
        image_key=image_key,
        assets=assets,
    )
    shutil.copyfile(TEMPLATES_DIR / RUNTIME_FILE, out / RUNTIME_FILE)
    (out / "robots.txt").write_text(_ROBOTS)
    _write_page(template_dir, out, cal, manifest)
    # Written last: a manifest on disk means the rest of the site is complete.
    (out / MANIFEST_FILE).write_text(manifest.model_dump_json(indent=1))

    return SiteResult(
        dir=str(out),
        template=cal.template,
        start=start,
        frames=len(frames),
        images_written=len(todo),
    )


def _plan(cal: CalendarConfig, cfg: Config) -> tuple[list[_Job], dict[str, str]]:
    """One job per calendar frame, in source order (and film order within a source when
    `order` is "movie")."""
    jobs: list[_Job] = []
    filters_by_source: dict[str, str] = {}
    for src in cal.sources:
        if not src.video.is_file():
            raise ValueError(f"video not found: {src.video}")
        wd = WorkDir(cfg.work_dir, src.video)
        probe = probe_stage.run(src.video, wd, cfg)
        filters = full_res_filters(probe, cfg)
        filters_by_source[wd.root.name] = filters

        if src.frames == "picks":
            try:
                selection, _ = wd.require(select_stage.STAGE, SelectResult)
            except StageMissingError:
                raise ValueError(
                    f"{src.video.name} has no selection yet: run `calendar-maker select` on "
                    "it, or list its frames in the calendar file"
                ) from None
            frames = [CalendarFrame(t=p.t) for p in selection.picks]
        else:
            frames = list(src.frames)
        if cal.order == "movie":
            frames.sort(key=lambda f: f.t)

        # Output size: the cropped picture with square pixels, as `export` writes it.
        if probe.sar != 1:
            full_w, full_h = probe.display_size(round(probe.crop.w * probe.sar))
        else:
            full_w, full_h = probe.crop.w, probe.crop.h
        widths = sorted({min(w, full_w) for w in cal.images.widths})
        sizes = [(w, max(2, round(full_h * w / full_w))) for w in widths]

        for f in frames:
            if not 0 <= f.t < probe.duration:
                raise ValueError(
                    f"{src.video.name}: frame at {f.t:.1f} s is outside the movie "
                    f"(0-{probe.duration:.1f} s)"
                )
            stem = f"{wd.root.name[:10]}-{round(f.t * 1000):09d}"
            jobs.append(_Job(src, f, filters, stem, sizes))
    return jobs, filters_by_source


def _image_name(stem: str, width: int) -> str:
    return f"{stem}-{width}.jpg"


def _write_images(jobs: list[_Job], img_dir: Path, cal: CalendarConfig) -> None:
    if not jobs:
        return

    def write(job: _Job) -> None:
        from PIL import Image

        frame = Image.fromarray(grab_frame(job.source.video, job.frame.t, filters=job.filters))
        for w, h in job.sizes:
            img = frame if (w, h) == frame.size else frame.resize((w, h), Image.LANCZOS)
            img.save(
                img_dir / _image_name(job.stem, w),
                quality=cal.images.quality,
                optimize=True,
                progressive=True,
            )

    with (
        ThreadPoolExecutor(max_workers=cal.images.workers) as pool,
        progress_bar("site", total=len(jobs)) as advance,
    ):
        for _ in pool.map(write, jobs):
            advance(1)


def _site_frame(job: _Job) -> SiteFrame:
    names = [(f"{IMAGES_DIR}/{_image_name(job.stem, w)}", w) for w, _ in job.sizes]
    x, y = job.frame.focus or (0.5, 0.5)
    width, height = job.sizes[-1]
    return SiteFrame(
        src=names[-1][0],
        srcset=", ".join(f"{name} {w}w" for name, w in names),
        width=width,
        height=height,
        focus=f"{x * 100:g}% {y * 100:g}%",
        caption=job.frame.caption,
        source=job.source.display_label,
        t=job.frame.t,
    )


def _copy_template_assets(
    template_dir: Path, out: Path, previous: SiteManifest | None
) -> list[str]:
    """Copy everything in the template except its page; remove what an earlier
    template copied that this one doesn't have."""
    assets: list[str] = []
    for f in sorted(template_dir.rglob("*")):
        rel = f.relative_to(template_dir)
        if not f.is_file() or rel.as_posix() == _TEMPLATE_PAGE or rel.name.startswith("."):
            continue
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, target)
        assets.append(rel.as_posix())
    if previous is not None:
        for stale in set(previous.assets) - set(assets):
            (out / stale).unlink(missing_ok=True)
    return assets


def _write_page(template_dir: Path, out: Path, cal: CalendarConfig, m: SiteManifest) -> None:
    from jinja2 import Environment, FileSystemLoader, select_autoescape
    from markupsafe import Markup

    env = Environment(
        loader=FileSystemLoader(template_dir),
        autoescape=select_autoescape(["html"]),
        keep_trailing_newline=True,
    )
    data = m.model_dump(mode="json", exclude={"image_key", "assets"})
    # Keep `</script>` inside strings (titles, captions) from closing the data block.
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    calendar = Markup(
        f'<script id="calendar-data" type="application/json">{blob}</script>\n'
        f'<script src="{RUNTIME_FILE}"></script>'
    )
    page = env.get_template(_TEMPLATE_PAGE).render(
        title=cal.title,
        lang=cal.locale or "en",
        options=cal.options,
        calendar=calendar,
    )
    (out / _TEMPLATE_PAGE).write_text(page)


def _load_manifest(out: Path) -> SiteManifest | None:
    path = out / MANIFEST_FILE
    if not path.is_file():
        return None
    try:
        return SiteManifest.model_validate_json(path.read_text())
    except ValueError:
        return None  # an older or hand-edited manifest: rebuild everything
