"""Cheap per-frame image statistics, shared by the filter stage and the CV scorers."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel

_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


class FrameMetrics(BaseModel):
    brightness: float
    """Mean luma, 0-255."""
    contrast: float
    """Luma standard deviation."""
    sharpness: float
    """Variance of the Laplacian of luma."""
    colorfulness: float
    """Hasler & Süsstrunk (2003) colourfulness; ~15 slight, ~45 average, 80+ high."""
    dark_fraction: float
    """Share of pixels with luma below 25."""
    bright_fraction: float
    """Share of pixels with luma above 200."""
    clipped_fraction: float
    """Share of pixels crushed to black (<6) or blown to white (>249)."""


def measure(frame: np.ndarray) -> FrameMetrics:
    """Compute FrameMetrics for one (H, W, 3) uint8 RGB frame."""
    import cv2

    rgb = frame.astype(np.float32)
    luma = rgb @ _LUMA
    return FrameMetrics(
        brightness=float(luma.mean()),
        contrast=float(luma.std()),
        sharpness=float(cv2.Laplacian(luma, cv2.CV_32F).var()),
        colorfulness=colorfulness(rgb),
        dark_fraction=float((luma < 25).mean()),
        bright_fraction=float((luma > 200).mean()),
        clipped_fraction=float(((luma < 6) | (luma > 249)).mean()),
    )


def colorfulness(rgb: np.ndarray) -> float:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg = r - g
    yb = 0.5 * (r + g) - b
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))
