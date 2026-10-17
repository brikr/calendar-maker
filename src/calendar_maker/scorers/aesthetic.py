"""LAION "improved aesthetic predictor": a small MLP over CLIP ViT-L/14 embeddings.

https://github.com/christophschuhmann/improved-aesthetic-predictor. It rates images
1-10 like the AVA dataset's human raters; we map that onto [0, 1].
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from calendar_maker.config import ScoreConfig
from calendar_maker.device import get_device
from calendar_maker.scorers.base import FrameBatch

EMBED_DIM = 768


def _download(url: str, model_dir: Path) -> Path:
    import torch

    target = model_dir / url.rsplit("/", 1)[-1]
    if not target.is_file():
        model_dir.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(url, str(target), progress=True)
    return target


class AestheticScorer:
    name = "aesthetic"

    def __init__(self, cfg: ScoreConfig, device: str | None = None) -> None:
        if cfg.clip_model != "ViT-L-14":
            raise ValueError("the LAION aesthetic predictor needs clip_model = 'ViT-L-14'")
        self.low, self.high = cfg.aesthetic_low, cfg.aesthetic_high
        self.url = cfg.aesthetic_weights_url
        self.model_dir = cfg.model_dir
        self.device_name = device
        self._mlp: Any = None

    def _load(self) -> Any:
        """Build the MLP on first use, so constructing the scorer (e.g. to compute cache
        keys) doesn't import torch."""
        import torch
        from torch import nn

        # Layer layout must match the checkpoint's `layers.N.*` keys.
        mlp = nn.Sequential(
            nn.Linear(EMBED_DIM, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )
        weights = _download(self.url, self.model_dir)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        mlp.load_state_dict({k.removeprefix("layers."): v for k, v in state.items()})
        return mlp.to(get_device(self.device_name)).eval()

    def params(self) -> Any:
        return [self.url, self.low, self.high]

    def raw(self, embeddings: np.ndarray) -> np.ndarray:
        """Unnormalised 1-10 ratings."""
        import torch

        if self._mlp is None:
            self._mlp = self._load()
        device = next(self._mlp.parameters()).device
        with torch.inference_mode():
            x = torch.from_numpy(embeddings).to(device, torch.float32)
            return self._mlp(x).squeeze(-1).cpu().numpy()

    def score(self, batch: FrameBatch) -> np.ndarray:
        rating = self.raw(batch.embeddings)
        return np.clip((rating - self.low) / (self.high - self.low), 0, 1).astype(np.float32)
