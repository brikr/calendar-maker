"""Configuration.

Pipeline settings: defaults live here. A TOML file overrides them, then CLI flags
override that. Each stage's cache key is derived from its own section, so changing
e.g. `[filter]` only re-runs the filter (and selection), not decoding or scoring.

Calendar files: a YAML file describing one finished calendar (which movies and
frames, the template, and the site's settings). See `CalendarConfig`.
"""

from __future__ import annotations

import re
import tomllib
from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

DEFAULT_CONFIG_FILE = Path("calmaker.toml")


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProbeConfig(_Section):
    letterbox_samples: int = Field(default=24, ge=1)
    """Frames spread over the movie used to find letterbox/pillarbox bars."""
    letterbox_threshold: float = 18.0
    """A row/column counts as picture if its mean luma (0-255) exceeds this in any sample."""


class SampleConfig(_Section):
    fps: float = Field(default=2.0, gt=0)
    """Candidate frames decoded per second of movie."""
    width: int = Field(default=512, ge=64)
    """Candidate frame width in pixels (after letterbox crop). Height follows aspect."""
    jpeg_quality: int = Field(default=92, ge=1, le=100)
    hwaccel: str | None = None
    """ffmpeg `-hwaccel` value, e.g. "cuda". Off by default: copying every decoded 4K
    frame back from the GPU made sampling ~3x slower than software decoding on a
    many-core CPU. Worth trying on machines with few cores."""
    tonemap: str = "hable"
    """ffmpeg `tonemap` algorithm used to bring HDR sources down to SDR."""
    cut_threshold: float = Field(default=0.35, ge=0, le=1)
    """Bhattacharyya distance between consecutive samples' HSV histograms that starts a
    new shot."""


class FilterConfig(_Section):
    min_brightness: float = 22.0
    max_brightness: float = 235.0
    min_contrast: float = 14.0
    """Minimum luma standard deviation; rejects fades and washed-out frames."""
    min_sharpness: float = 12.0
    """Minimum variance of the Laplacian at candidate resolution."""
    text_dark_fraction: float = 0.6
    text_min_sharpness: float = 2000.0
    """Frames at least `text_dark_fraction` dark *and* this sharp are text on black:
    credits, title cards, on-screen terminals. Crisp glyph edges push the Laplacian
    variance far above anything photographic. On LOTR and Matrix Reloaded, credits
    measured ~3000-10000 (of any text colour), while no dark film frame exceeded
    ~1000. The sharpness scale depends on `sample.width`."""
    text_min_run_seconds: float = 30.0
    """Text-like frames are only rejected in runs at least this long, so credits and
    title sequences go but brief in-film text (e.g. a hacking scene's terminal,
    ~15 s) stays in the running. Credits measured from ~45 s to 25 min."""
    text_max_gap_seconds: float = 10.0
    """Longest gap between text-like frames that still counts as the same run."""


class ScoreConfig(_Section):
    clip_model: str = "ViT-L-14"
    clip_pretrained: str = "openai"
    batch_size: int = Field(default=64, ge=1)
    """Frames per GPU batch for CLIP. 64 at fp16 needs about 2 GB of VRAM."""
    chunk_size: int = Field(default=512, ge=1)
    """Frames decoded into memory at once while scoring."""
    aesthetic_weights_url: str = (
        "https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/"
        "sac+logos+ava1-l14-linearMSE.pth"
    )
    aesthetic_low: float = 3.5
    aesthetic_high: float = 7.0
    """Raw LAION aesthetic ratings (1-10) mapped linearly onto [0, 1] and clipped."""
    sharpness_range: tuple[float, float] = (10.0, 1000.0)
    """Laplacian variances mapped (log-scaled) to sharpness scores 0 and 1."""
    colorfulness_max: float = 80.0
    """Colourfulness that earns a full colorfulness score."""
    exposure_target: float = 110.0
    """Mean luma (0-255) that earns a full exposure score."""
    model_dir: Path = Path("~/.cache/calendar-maker").expanduser()
    """Where downloaded weights (other than open_clip's own HF cache) are stored."""


class SelectConfig(_Section):
    """How frames are chosen from the scored candidates.

    Exactly one mode applies: `count` picks the best N; when `count` is None, every
    candidate scoring at least `min_score` that survives the diversity rules is kept.
    """

    count: int | None = Field(default=365, ge=1)
    min_score: float = 0.5
    max_per_shot: int = Field(default=2, ge=1)
    min_spacing_seconds: float = Field(default=2.0, ge=0)
    diversity: float = Field(default=0.3, ge=0, le=1)
    """MMR trade-off: 0 ranks purely by score, 1 purely by novelty."""
    max_similarity: float = Field(default=0.92, ge=0, le=1)
    """Candidates whose CLIP cosine similarity to a pick exceeds this are duplicates,
    however far apart in the movie they are."""
    nearby_similarity: float = Field(default=0.72, ge=0, le=1)
    """The stricter duplicate threshold for candidates right next to a pick. It relaxes
    towards `max_similarity` with time distance, so one beat of a scene (e.g. several
    close-ups of the same character in the same room) yields one frame, while that
    character can still be picked again later in the film. For reference, random frame
    pairs from a feature film sit around 0.7."""
    nearby_seconds: float = Field(default=120.0, gt=0)
    """Time constant of that relaxation: at this distance from a pick, the threshold
    has moved ~63% of the way from `nearby_similarity` to `max_similarity`."""
    weights: dict[str, float] = {
        "aesthetic": 0.6,
        "sharpness": 0.15,
        "exposure": 0.1,
        "colorfulness": 0.15,
    }
    """Scorer name -> weight in the combined score."""


class ExportConfig(_Section):
    format: Literal["jpg", "png"] = "jpg"
    jpeg_quality: int = Field(default=95, ge=1, le=100)
    workers: int = Field(default=4, ge=1)
    hwaccel: str | None = None
    """Seeking single frames is usually faster in software than via the GPU."""


class Config(_Section):
    work_dir: Path = Path(".calmaker")
    output_dir: Path = Path("output")
    device: str | None = None
    probe: ProbeConfig = ProbeConfig()
    sample: SampleConfig = SampleConfig()
    filter: FilterConfig = FilterConfig()
    score: ScoreConfig = ScoreConfig()
    select: SelectConfig = SelectConfig()
    export: ExportConfig = ExportConfig()


def load_config(path: Path | None = None, overrides: dict[str, Any] | None = None) -> Config:
    """Load defaults, then `path` (or ./calmaker.toml if present), then `overrides`.

    `overrides` is nested like the TOML, e.g. {"select": {"count": 20}}.
    """
    data: dict[str, Any] = {}
    if path is None and DEFAULT_CONFIG_FILE.is_file():
        path = DEFAULT_CONFIG_FILE
    if path is not None:
        with path.open("rb") as f:
            data = tomllib.load(f)
    if overrides:
        data = _deep_merge(data, overrides)
    return Config.model_validate(data)


def _deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


# --- Calendar files (YAML) -------------------------------------------------------


def parse_time(value: str | float) -> float:
    """Seconds from "h:mm:ss(.s)", "mm:ss(.s)" or a plain number of seconds."""
    if isinstance(value, int | float):
        return float(value)
    parts = value.strip().split(":")
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"not a time: {value!r} (expected h:mm:ss, mm:ss or seconds)")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        raise ValueError(f"not a time: {value!r} (expected h:mm:ss, mm:ss or seconds)") from None
    seconds = 0.0
    for n in nums:
        seconds = seconds * 60 + n
    return seconds


def format_time(t: float) -> str:
    """ "h:mm:ss" with a decimal only when needed, e.g. 5208.5 -> "1:26:48.5"."""
    t = round(t, 3)
    whole = int(t)
    frac = f"{t - whole:.3f}".rstrip("0").rstrip(".").removeprefix("0")
    return f"{whole // 3600}:{whole // 60 % 60:02d}:{whole % 60:02d}{frac}"


class CalendarFrame(_Section):
    """One frame of a calendar. In YAML, either just a time or a mapping:

    - "1:26:48.5"
    - {t: "0:14:18", focus: [0.3, 0.5], caption: "Fly, you fools"}
    """

    t: float
    """Seconds from the start of the movie (h:mm:ss strings are accepted)."""
    focus: tuple[float, float] | None = None
    """Point to keep in view when CSS crops the image, as x, y fractions (0-1).
    Templates use it as `object-position`. Default: the centre."""
    caption: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _bare_time(cls, data: Any) -> Any:
        return {"t": data} if isinstance(data, str | int | float) else data

    @field_validator("t", mode="before")
    @classmethod
    def _parse_t(cls, v: Any) -> float:
        return parse_time(v)

    @field_validator("focus")
    @classmethod
    def _check_focus(cls, v: tuple[float, float] | None) -> tuple[float, float] | None:
        if v is not None and not all(0 <= x <= 1 for x in v):
            raise ValueError("focus values must be between 0 and 1")
        return v


class CalendarSource(_Section):
    video: Path
    """Relative paths are resolved against the calendar file's directory."""
    frames: Literal["picks"] | list[CalendarFrame] = "picks"
    """Frames to use: a list (copy it from the report's selection), or "picks" for
    the movie's last `select` result."""
    label: str | None = None
    """Shown by templates that credit the movie. Default: the file name without its
    year and anything after it, e.g. "The Matrix Reloaded"."""

    @property
    def display_label(self) -> str:
        if self.label is not None:
            return self.label
        return re.sub(r"\s*\(\d{4}\).*$", "", self.video.stem).strip() or self.video.stem


class SiteImageConfig(_Section):
    widths: list[int] = Field(default=[1280, 1920], min_length=1)
    """Image widths written for each frame. The browser picks one per screen via
    `srcset`. Widths above the source's are capped at the source width."""
    quality: int = Field(default=85, ge=1, le=100)
    workers: int = Field(default=4, ge=1)


class CalendarConfig(_Section):
    """A calendar file: which frames to show and how. Rendered by `calendar-maker site`.

    The site shows one frame per day and goes through every frame (in `order`)
    before repeating, so it runs for as many days as there are frames.
    """

    title: str = "Calendar"
    sources: list[CalendarSource] = Field(min_length=1)
    template: str = "default"
    """A built-in template name ("default", "overlay") or a path to a template dir."""
    options: dict[str, Any] = {}
    """Passed to the template, e.g. {fit: contain, accent: "#c62828"}."""
    locale: str | None = None
    """BCP 47 locale for dates, e.g. "en-GB". Default: the viewing device's."""
    start: date | None = None
    """The day the first frame in the rotation shows. Default: kept from the site
    already in `output`, otherwise the day the site is first built."""
    order: Literal["shuffle", "movie"] = "shuffle"
    """"shuffle" mixes frames (and movies) in a fixed random order; "movie" shows
    each source's frames in film order, one source after another."""
    seed: int = 1
    """Shuffle seed. Change it for a different, still repeatable, order."""
    sleep: tuple[str, str] | None = None
    """Blank the screen between these local times, e.g. ["23:00", "07:00"]."""
    output: Path = Path("output/site")
    """Relative paths are resolved against the calendar file's directory."""
    images: SiteImageConfig = SiteImageConfig()

    @field_validator("sleep")
    @classmethod
    def _check_sleep(cls, v: tuple[str, str] | None) -> tuple[str, str] | None:
        if v is not None:
            for hhmm in v:
                if not re.fullmatch(r"([01]?\d|2[0-3]):[0-5]\d", hhmm):
                    raise ValueError(f"sleep times must be HH:MM, got {hhmm!r}")
        return v


def load_calendar(path: Path) -> CalendarConfig:
    """Load a YAML calendar file, resolving relative paths against its directory."""
    import yaml

    with path.open() as f:
        try:
            data = yaml.safe_load(f) or {}
        except yaml.YAMLError as e:
            raise ValueError(f"{path}: {e}") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    try:
        cal = CalendarConfig.model_validate(data)
    except ValidationError as e:
        raise ValueError(f"{path}:\n" + _describe_errors(e)) from None
    base = path.parent
    for src in cal.sources:
        src.video = (base / src.video.expanduser()).resolve()
    cal.output = (base / cal.output.expanduser()).resolve()
    if (base / cal.template).is_dir():
        cal.template = str((base / cal.template).resolve())
    return cal


def _describe_errors(e: ValidationError) -> str:
    """One line per problem, e.g. "  sources.0.frames.2: not a time: '1:2:3:4'".

    Union fields (like `frames`, a list or "picks") report a failure per branch; the
    "should be 'picks'" branch is dropped when the list branch has a real error.
    """
    lines: list[str] = []
    for err in e.errors():
        # Union branch names like "list[CalendarFrame]" aren't part of the YAML path.
        loc = [str(p) for p in err["loc"] if not (isinstance(p, str) and "[" in p)]
        if err["type"] == "literal_error" and len(e.errors()) > 1:
            continue
        msg = err["msg"].removeprefix("Value error, ")
        if loc[-1:] == ["frames"] and err["type"] == "list_type":
            msg = 'should be "picks" or a list of frame times'
        lines.append(f"  {'.'.join(loc) or '(top level)'}: {msg}")
    return "\n".join(dict.fromkeys(lines))
