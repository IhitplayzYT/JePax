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

class LeJEPAModel(nn.Module):

    def __init__(self, config: LeJEPAConfig | None = None) -> None:
        super().__init__()
        self.config = config or LeJEPAConfig()
        self.encoder = models.resnet18(weights=None) 
        features = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity()
        self.projector = ProjectionHead(features, self.config.embed_dim)
        self.predictor = Predictor(self.config.embed_dim)
        self.register_buffer("sigreg_t",torch.linspace(0.0, self.config.sigreg_t_max, self.config.sigreg_t_points))
        self.register_buffer("sigreg_weights",self._trapezoid_weights(self.config.sigreg_t_points, self.config.sigreg_t_max))

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Projectd image representation """
        return self.projector(self.encoder(images))

    @staticmethod
    def _trapezoid_weights(points: int, t_max: float) -> torch.Tensor:
        """ Integral from -inf to inf using trapezoid rule for symmetric fns"""
        """ dt * (v(t) + 2 * (k=2 -> k=M-1)sum(v(k)) + v(M))"""
        M = t_max / (points - 1) # No of cross sectional trapezoids
        w = torch.full((points,), 2.0 * M)
        w[0] = w[-1] = M 
        return w 

    def sigreg(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Epps Pulley gaussian test over rand sampled dirs """
        # Choose random normalised directionsn to do the test 
        dirs = torch.randn(self.config.sigreg_slices,embeddings.shape[-1],device=embeddings.device,dtype=embeddings.dtype) # Create multivariate gaussian tensors
        dirs = F.normalize(dirs, dim=1) # Normalise so that on projection we get univariate gaussainn distrib behavior
        proj = embeddings @ dirs.T 
        tX = proj.unsqueeze(-1) * self.sigreg_t.to(embeddings)
        real = tX.cos().mean(dim=0) # charecteristic fn of dirstib = E|e^tX| = E|cos(tX)| + i * E[sin(tx)]
        imag = tX.sin().mean(dim=0)
        target = torch.exp(-0.5 * self.sigreg_t.to(embeddings).square()) # gaussian charecteriustic = e ^ (-0.5 * t^2)
        diffs = (real - target).square() + imag.square()
        integrand = diffs * target * self.sigreg_weights.to(embeddings)
        return integrand.sum(dim=-1).mean() * embeddings.shape[0]

    def objective(self, a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """ a and b are augemented same images we check losses between their resp encoded info fromt he two diff augemntatins and add 2 way loss"""
        z_a = self.encode(a)
        z_b = self.encode(b)
        pred = 0.5 * (F.mse_loss(self.predictor(z_a), z_b) + F.mse_loss(self.predictor(z_b), z_a))
        reg = self.sigreg(torch.cat((z_a, z_b), dim=0))
        loss = (1.0 - self.config.sigreg_weight) * pred + self.config.sigreg_weight * reg # L = L_pred * (1 - w) + L_reg * w
        return loss, {"prediction": pred.detach(), "sigreg": reg.detach()}

    def forward(self, images: torch.Tensor) -> torch.Tensor: return self.encode(images)

