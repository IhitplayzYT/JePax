from torch.utils.data import Dataset
from .lejepa import LeJEPAConfig
from PIL import Image
import torch
from torchvision import transforms
from pathlib import Path

class TwoViewImageDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Load images and produce two augmented views"""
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

# Load the LeJepa conf from toml file
def load_config(overrides: dict | None = None) -> LeJEPAConfig:
    vals: dict = {}
    pth = Path("lejepa.toml")
    if pth.exists():
        import tomllib
        with pth.open("rb") as handle: vals.update(tomllib.load(handle).get("lejepa", {}))
    if overrides: vals.update({k:v for k,v in overrides.items() if v is not None})
    return LeJEPAConfig(**vals)