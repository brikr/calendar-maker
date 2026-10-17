"""Single place that decides which torch device models run on.

All model loading must go through `get_device()` so the CPU/GPU choice stays consistent
and overridable. torch is imported lazily to keep CLI startup fast.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def get_device(preferred: str | None = None) -> torch.device:
    """Return the best available device: CUDA, then Apple MPS, then CPU.

    `preferred` (e.g. "cpu", "cuda:1") overrides auto-detection.
    """
    import torch

    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_device(device: torch.device) -> str:
    """Human-readable device name, e.g. 'cuda (NVIDIA GeForce RTX 3080, 10.0 GiB)'."""
    import torch

    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        return f"cuda ({props.name}, {props.total_memory / 2**30:.1f} GiB)"
    return device.type
