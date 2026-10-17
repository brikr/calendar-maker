"""Pipeline configuration.

Defaults live here; a TOML file and CLI flags will override them. Fields are added as
the stages that use them are implemented.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field


class SelectConfig(BaseModel):
    """How frames are chosen from the scored candidates.

    Exactly one mode applies: `count` picks the best N; when `count` is None, every
    candidate scoring at least `min_score` that survives the diversity rules is kept.
    """

    count: int | None = Field(default=365, ge=1)
    min_score: float = 0.5
    max_per_scene: int = Field(default=2, ge=1)
    min_spacing_seconds: float = Field(default=2.0, ge=0)


class Config(BaseModel):
    work_dir: Path = Path(".calmaker")
    output_dir: Path = Path("output")
    device: str | None = None
    select: SelectConfig = SelectConfig()
