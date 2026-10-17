"""CLIP image embeddings, computed once per frame and shared by scorers and selection."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from calendar_maker.config import ScoreConfig
from calendar_maker.device import get_device

if TYPE_CHECKING:
    import torch


class ClipEmbedder:
    def __init__(self, cfg: ScoreConfig, device: str | None = None) -> None:
        import open_clip
        import torch

        self.device = get_device(device)
        self.batch_size = cfg.batch_size
        model = open_clip.create_model(
            cfg.clip_model,
            pretrained=cfg.clip_pretrained,
            device=self.device,
            # OpenAI's original weights were trained with QuickGELU activations.
            force_quick_gelu=cfg.clip_pretrained == "openai",
        )
        model.eval()
        self.model = model
        size = model.visual.image_size
        self.image_size = size[0] if isinstance(size, tuple | list) else int(size)
        self.mean = torch.tensor(model.visual.image_mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(model.visual.image_std, device=self.device).view(1, 3, 1, 1)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32

    def embed(self, images: np.ndarray) -> np.ndarray:
        """(N, H, W, 3) uint8 -> (N, D) float32, L2-normalised."""
        import torch

        out = []
        with torch.inference_mode(), torch.autocast(self.device.type, dtype=self.dtype):
            for start in range(0, len(images), self.batch_size):
                x = self._preprocess(images[start : start + self.batch_size])
                feats = self.model.encode_image(x).float()
                out.append(torch.nn.functional.normalize(feats, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 0), dtype=np.float32)

    def _preprocess(self, images: np.ndarray) -> torch.Tensor:
        """Resize the short side and centre-crop, like CLIP's own preprocessing, on GPU.

        Note this crops the sides off wide frames; the aesthetic model was trained on
        square crops, so that's the most faithful input for now.
        """
        import torch
        from torchvision.transforms.v2 import functional as F

        x = torch.from_numpy(images).to(self.device).permute(0, 3, 1, 2)
        x = F.resize(x, [self.image_size], antialias=True)
        x = F.center_crop(x, [self.image_size, self.image_size])
        return (x.float() / 255 - self.mean) / self.std
