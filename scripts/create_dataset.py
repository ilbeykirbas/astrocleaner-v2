import argparse
from pathlib import Path
from src.utils import load_config, get_project_path
from src.preprocessing.base_preprocessing import set_base_transform
from src.preprocessing.noise_preprocessing import satellite_degradation_transform
from src.preprocessing.cache_builder import build_split_cache

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Rebuilds cache by overwriting the existing one.")
    parser.add_argument("--augment", action="store_true", help="Whether to use data augmentation for dataset creation or not.")

    args = parser.parse_args()
    config = load_config()

    raw_dataset_path = config.get("data", {}).get("paths", {}).get("eurosat_dataset", "")
    if not raw_dataset_path:
        raise ValueError("Raw dataset path not found in config file!")

    dataset_path_obj = get_project_path(raw_dataset_path)

    data_dir_name = Path(config.get("data", {}).get("paths", {}).get("dir_name", "data"))
    cached_splits_name = Path(config.get("data", {}).get("paths", {}).get("cached_splits_path", "cached_splits"))
    cached_splits_path = get_project_path(data_dir_name / cached_splits_name)

    csv_annotations = config.get("data", {}).get("paths", {}).get("annotations", {})
    if not csv_annotations:
        raise ValueError("CSV annotation file names not found in config file!")

    annotation_paths = {
        split: dataset_path_obj / fname
        for split, fname in csv_annotations.items()
    }

    noise_params = config.get("data", {}).get("transforms", {}).get("parameters", {}).get("noise_transform", {})
    if not noise_params:
        raise ValueError("Noise parameters not found for noise transform in config file!")

    noise_transform = satellite_degradation_transform(**noise_params)

    train_base_transform = set_base_transform(data_augmentation=args.augment)
    eval_base_transform = set_base_transform(data_augmentation=False)

    splits = ("train", "test", "validation")

    for split in splits:
        base_tf = train_base_transform if split == "train" else eval_base_transform
        
        csv_path = build_split_cache(
            split=split,
            target_dir=cached_splits_path,
            raw_csv=annotation_paths[split],
            raw_img_dir=dataset_path_obj,
            base_transform=base_tf,
            noise_transform=noise_transform,
            force_rebuild=args.force,
        )
        print(f"'{split}' dataset split saved as: {csv_path}")

if __name__ == "__main__":
    main()