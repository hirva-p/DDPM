"""
Dataset loader for the chest X-ray images. Expects a flat-ish directory tree
of images (the Kaggle "Chest X-Ray Images (Pneumonia)" layout, e.g.
data/chest_xray/train/**/*.jpeg) — we don't use the pneumonia/normal labels
since this is unconditional generation, just every image found recursively.

Images are converted to single-channel grayscale, resized to a fixed square
resolution, and scaled to [-1, 1] to match the Gaussian prior used at
sampling time (x_T ~ N(0, I)).
"""
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGE_EXTENSIONS = {".jpeg", ".jpg", ".png", ".bmp"}


class ImageFolderFlat(Dataset):
    def __init__(self, root: str, image_size: int = 64):
        self.paths = sorted(
            p for p in Path(root).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.paths:
            raise FileNotFoundError(f"No images found under {root}")

        self.transform = transforms.Compose(
            [
                transforms.Grayscale(num_output_channels=1),
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),  # -> [0, 1]
                transforms.Normalize([0.5], [0.5]),  # -> [-1, 1]
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = Image.open(self.paths[idx]).convert("L")
        return self.transform(img)
