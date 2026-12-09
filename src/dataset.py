from pathlib import Path
from PIL import Image
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2

from src.preprocessing.base_preprocessing import set_base_transform
from src.preprocessing.noise_preprocessing import satellite_degradation_transform
from src.utils import load_config, get_project_path


class CustomNoisyImageDataset(Dataset):
    def __init__(
        self,
        csv_file: str | Path,
        img_dir: str | Path,
        noise_transform: v2.Compose,
        base_transform: v2.Compose | None = None,
        seed: int = 42
    ):
        self.annotations = pd.read_csv(csv_file)
        self.img_dir = Path(img_dir)
        self.noise_transform = noise_transform
        self.base_transform = base_transform
        self.seed = seed

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, index: int) -> tuple[tv_tensors.Image, tv_tensors.Image]:
        img_id = self.annotations.iloc[index, 1]
        img_path = self.img_dir / img_id

        clean_image = Image.open(img_path).convert("RGB")
        if self.base_transform:
            clean_image = self.base_transform(clean_image)

        item_seed = self.seed + index
        torch.manual_seed(item_seed)

        noisy_image = self.noise_transform(clean_image)
        return noisy_image, clean_image  # type: ignore


class StaticNoisyDataset(Dataset):
    def __init__(
        self,
        metadata_csv: str | Path,
        img_dir: str | Path,
        transform: v2.Compose | None = None,
    ) -> None:
        self.df = pd.read_csv(metadata_csv)
        self.img_dir = Path(img_dir)
        self.transform = transform or v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ])

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> tuple[tv_tensors.Image, tv_tensors.Image]:
        row = self.df.iloc[index]
        noisy_img = Image.open(self.img_dir / row["noisy_path"]).convert("RGB")
        clean_img = Image.open(self.img_dir / row["clean_path"]).convert("RGB")

        noisy_tensor, clean_tensor = self.transform(noisy_img, clean_img)
        return noisy_tensor, clean_tensor


def create_dataset(
    split: str = "train",
    dynamic_train: bool = False,
    config: dict | None = None,
    data_from_kaggle: bool = False,
    augment: bool | None = None,
    dynamic_seed: int | None = 42
) -> Dataset:
    cfg = config or load_config()
    split = split.lower()
    is_train = split == "train"
    should_augment = (is_train if augment is None else augment) if is_train else False

    if is_train and dynamic_train:
        raw_dataset_path = cfg.get("data", {}).get("paths", {}).get("eurosat_dataset", "")
        if not raw_dataset_path:
            raise ValueError("Raw dataset path not found in config file!")

        dataset_path_obj = get_project_path(raw_dataset_path)
        train_csv_name = cfg.get("data", {}).get("paths", {}).get("annotations", {}).get("train", "train.csv")
        train_csv_path = dataset_path_obj / train_csv_name

        noise_params = cfg.get("data", {}).get("transforms", {}).get("parameters", {}).get("noise_transform", {})
        if not noise_params:
            raise ValueError("Noise parameters not found in config file!")

        return CustomNoisyImageDataset(
            csv_file=train_csv_path,
            img_dir=dataset_path_obj,
            noise_transform=satellite_degradation_transform(**noise_params),
            base_transform=set_base_transform(data_augmentation=should_augment),
            seed=dynamic_seed if dynamic_seed is not None else 42
        )

    paths_cfg = cfg.get("data", {}).get("paths", {})
    data_dir = Path(paths_cfg.get("dir_name", "data"))

    if data_from_kaggle:
        source_cfg = paths_cfg.get("benchmark_data", {})
        default_dir = "eurosat_denoising_benchmark"
    else:
        source_cfg = paths_cfg.get("cache", {})
        default_dir = "cached_splits"

    source_dir_name = Path(source_cfg.get("dir_name", default_dir))

    target_folder = get_project_path(data_dir / source_dir_name)
    meta_csv = target_folder / "metadata" / f"{split}.csv"

    if not meta_csv.exists():
        raise FileNotFoundError(
            f"Cache not found for '{split}': {meta_csv}\n"
            f"Please create the dataset using: `python scripts/create_dataset.py` "
            f"or download via: `python scripts/download_data.py`"
        )

    return StaticNoisyDataset(
        metadata_csv=meta_csv,
        img_dir=target_folder,
        transform=set_base_transform(data_augmentation=should_augment),
    )