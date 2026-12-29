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
from torch.utils.data import DataLoader
from torchvision import models, transforms

from .helper import TwoViewImageDataset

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


class ProjectionHead(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 2048),
            nn.LayerNorm(2048),
            nn.GELU(),
            nn.Linear(2048, output_dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor: return self.layers(x)

class Predictor(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim)
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor: return self.layers(x)

