"""Per-video work directory and the stage cache.

Each stage writes `<stage>.json` holding a cache `key` and its `data`. The key hashes
the stage's version, the config it depends on, and the keys of its upstream stages,
so a change anywhere upstream invalidates everything downstream of it.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel

_FINGERPRINT_CHUNK = 1 << 20


def video_fingerprint(video: Path) -> str:
    """A stable id for a video without hashing all of a 50 GB file.

    Hashes the size plus 1 MiB from the start, middle and end.
    """
    size = video.stat().st_size
    h = hashlib.sha256(str(size).encode())
    with video.open("rb") as f:
        for offset in (0, max(0, size // 2 - _FINGERPRINT_CHUNK // 2), size - _FINGERPRINT_CHUNK):
            f.seek(max(0, offset))
            h.update(f.read(_FINGERPRINT_CHUNK))
    return h.hexdigest()[:16]


def make_key(*parts: Any) -> str:
    """Hash JSON-serialisable parts (pydantic models allowed) into a cache key."""

    def default(obj: Any) -> Any:
        if isinstance(obj, BaseModel):
            return obj.model_dump(mode="json")
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f"can't hash {type(obj).__name__}")

    blob = json.dumps(parts, sort_keys=True, default=default)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


class WorkDir:
    def __init__(self, base: Path, video: Path) -> None:
        self.video = video.resolve()
        self.root = base / video_fingerprint(video)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "video.txt").write_text(f"{self.video}\n")

    def path(self, name: str) -> Path:
        return self.root / name

    def key(self, stage: str) -> str | None:
        """The cache key of `stage`'s stored result, or None if it has none."""
        stored = self._read(stage)
        return stored["key"] if stored else None

    def load[M: BaseModel](self, stage: str, model: type[M], key: str | None = None) -> M | None:
        """Load `stage`'s result; if `key` is given, only when it matches."""
        stored = self._read(stage)
        if stored is None or (key is not None and stored["key"] != key):
            return None
        return model.model_validate(stored["data"])

    def require[M: BaseModel](self, stage: str, model: type[M]) -> tuple[M, str]:
        """Load `stage`'s result and key, or fail telling the user what to run."""
        stored = self._read(stage)
        if stored is None:
            raise StageMissingError(stage)
        return model.model_validate(stored["data"]), stored["key"]

    def save(self, stage: str, key: str, data: BaseModel) -> None:
        payload = {"key": key, "data": data.model_dump(mode="json")}
        target = self.path(f"{stage}.json")
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload))
        os.replace(tmp, target)

    def _read(self, stage: str) -> dict[str, Any] | None:
        target = self.path(f"{stage}.json")
        if not target.is_file():
            return None
        return json.loads(target.read_text())


class StageMissingError(RuntimeError):
    def __init__(self, stage: str) -> None:
        super().__init__(f"no cached `{stage}` results; run `calendar-maker analyze` first")
        self.stage = stage
