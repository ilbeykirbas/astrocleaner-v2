import os
import yaml
import pandas as pd
from pathlib import Path
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2
from torchvision import tv_tensors
from src.utils import load_config

__all__ = ["load_eurosat", "CustomNoisyImageDataset", "dataset_path", "splits"]

config = load_config()

dataset_path = Path(config["data"]["paths"]["eurosat_dataset"])
splits = {split: dataset_path / fname \
        for split, fname in config["data"]["paths"]["annotations"].items()}

class CustomNoisyImageDataset(Dataset):
    def __init__(self, csv_file: Path, img_dir: Path, noise_transform: v2.Compose, base_transform: v2.Compose | None = None) -> None:
        self.annotations = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.noise_transform = noise_transform
        self.base_transform = base_transform

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, index) -> tuple[tv_tensors.Image, tv_tensors.Image]:
        img_id = self.annotations.iloc[index, 1]
        img_path = self.img_dir / img_id

        clean_image = Image.open(img_path).convert("RGB")
        
        if self.base_transform:
            clean_image = self.base_transform(clean_image)

        noisy_image = self.noise_transform(clean_image)
        
        return noisy_image, clean_image


def load_eurosat(split: str = "train", transform: v2.Compose | None = None) -> CustomNoisyImageDataset:
    if split.lower() in ["train", "test", "validation"]:
        return CustomNoisyImageDataset(
            csv_file=splits[split],
            img_dir=dataset_path,
            noise_transform=transform,
            base_transform=transform
        )
    else:
        raise ValueError(f"Invalid option: {split}. Use one of these options: ['train', 'test', 'validation']")
