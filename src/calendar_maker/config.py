"""Pipeline configuration.

Defaults live here. A TOML file overrides them, then CLI flags override that. Each
stage's cache key is derived from its own section, so changing e.g. `[filter]` only
re-runs the filter (and selection), not decoding or scoring.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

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
