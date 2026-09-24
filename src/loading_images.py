import torch
import pandas as pd
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2
import torchvision.transforms.v2.functional as F
from torchvision import tv_tensors
from src.utils import load_config
from src.preprocessing.base_preprocessing import set_base_transform
from src.preprocessing.noise_preprocessing import satellite_degradation_transform

__all__ = [
    "load_eurosat",
    "CustomNoisyImageDataset",
    "StaticNoisyDataset",
    "ensure_split_cached",
    "dataset_path",
    "splits",
]

config = load_config()

dataset_path = Path(config["data"]["paths"]["eurosat_dataset"])
splits = {split: dataset_path / fname \
        for split, fname in config["data"]["paths"]["annotations"].items()}

noise_transform_params = config["data"]["transforms"]["parameters"]["noise_transform"]

train_base_transform = set_base_transform(data_augmentation=True)
eval_base_transform = set_base_transform(data_augmentation=False)
noise_transform = satellite_degradation_transform(**noise_transform_params)

def get_base_transform_for_split(split: str) -> v2.Compose:
    return train_base_transform if split.lower() == "train" else eval_base_transform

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
        
        return noisy_image, clean_image # type: ignore

class StaticNoisyDataset(Dataset):
    def __init__(self, metadata_csv: Path, to_tensor_transform: v2.Compose | None = None) -> None:
        self.df = pd.read_csv(metadata_csv)
        self.to_tensor = to_tensor_transform or v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> tuple[tv_tensors.Image, tv_tensors.Image]:
        row = self.df.iloc[index]
        noisy_img = Image.open(row["noisy_path"]).convert("RGB")
        clean_img = Image.open(row["clean_path"]).convert("RGB")

        return self.to_tensor(noisy_img), self.to_tensor(clean_img)

def ensure_split_cached(split: str, target_dir: Path, raw_csv: Path, raw_img_dir: Path) -> Path:
    split_dir = target_dir / split
    metadata_dir = target_dir / "metadata" 
    meta_csv_path = metadata_dir / f"{split}.csv"

    if meta_csv_path.exists():
        return meta_csv_path

    metadata_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)
    noisy_dir = split_dir / "noisy"
    clean_dir = split_dir / "clean"
    noisy_dir.mkdir(exist_ok=True)
    clean_dir.mkdir(exist_ok=True)

    df = pd.read_csv(raw_csv)
    records = []

    base_transform = get_base_transform_for_split(split)

    for _, row in df.iterrows():
        img_id = row.iloc[1]
        src_path = raw_img_dir / img_id
        img = Image.open(src_path).convert("RGB")

        clean = base_transform(img) if base_transform else img
        noisy = noise_transform(clean)

        out_name = f"{Path(img_id).stem}.png"
        clean_save_path = clean_dir / out_name
        noisy_save_path = noisy_dir / out_name

        F.to_pil_image(clean).save(clean_save_path, format="PNG")
        F.to_pil_image(noisy).save(noisy_save_path, format="PNG")
        
        records.append({"clean_path": str(clean_save_path), "noisy_path": str(noisy_save_path)})

    pd.DataFrame(records).to_csv(meta_csv_path, index=False)
    return meta_csv_path

def load_eurosat(split: str = "train", dynamic_train: bool = False) -> Dataset:
    if split.lower() == "train" and dynamic_train:
        return CustomNoisyImageDataset(
            csv_file=splits["train"],
            img_dir=dataset_path,
            noise_transform=noise_transform,
            base_transform=train_base_transform
        )

    cached_meta_path = ensure_split_cached(
        split=split,
        target_dir=Path(config["data"]["paths"]["cached_splits"]),
        raw_csv=splits[split],
        raw_img_dir=dataset_path
    )

    return StaticNoisyDataset(metadata_csv=cached_meta_path)