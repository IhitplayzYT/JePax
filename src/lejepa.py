"""A small, configurable image LeJEPA training and inference pipeline."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


@dataclass
class LeJEPAConfig:
    image_size: int = 224
    embed_dim: int = 256
    batch_size: int = 64
    epochs: int = 100
    lr: float = 1e-3
    weight_decay: float = 1e-6
    sigreg_weight: float = 0.02
    sigreg_slices: int = 256
    sigreg_t_max: float = 3.0
    sigreg_t_points: int = 17
    num_workers: int = 4
    seed: int = 42
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.image_size < 32: raise ValueError("image_size must be atleast 32")
        if self.embed_dim < 1 or self.batch_size < 1 or self.epochs < 1: raise ValueError("embed_dim, batch_size, and epochs must be > 0")
        if not 0.0 <= self.sigreg_weight <= 1.0: raise ValueError("sigreg_weight must be between 0 and 1")
        if self.sigreg_slices < 1 or self.sigreg_t_points < 3: raise ValueError("Sigreg needs positive slices and atleast 3 integration points")
        if self.sigreg_t_max <= 0 or self.num_workers < 0: raise ValueError("sigreg_t_max must be positive and num_workers can't be negative")
        if self.sigreg_t_points % 2 == 0: raise ValueError("sigreg_t_points must be odd")


class TwoViewImageDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Load images and produce two augmented views."""
    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    def __init__(self, root: str | Path, image_size: int) -> None:
        self.root = Path(root)
        if not self.root.is_dir(): raise FileNotFoundError(f"Training image directory does not exist: {self.root}")
        self.paths = sorted(path for path in self.root.rglob("*") if path.is_file() and path.suffix.lower() in self.EXTENSIONS)
        if not self.paths: raise ValueError(f"No supported images found under {self.root}")
        self.view_transform = transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.5, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    def __len__(self) -> int: return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        with Image.open(self.paths[index]) as image:
            image = image.convert("RGB")
            return self.view_transform(image), self.view_transform(image)

