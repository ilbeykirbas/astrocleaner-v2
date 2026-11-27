from pathlib import Path
from PIL import Image
import pandas as pd
from torchvision.transforms import v2
import torchvision.transforms.v2.functional as F


def process_and_save_split(
    raw_csv: Path,
    raw_img_dir: Path,
    split_dir: Path,
    base_transform: v2.Compose | None,
    noise_transform: v2.Compose,
) -> list[dict[str, str]]:
    noisy_dir = split_dir / "noisy"
    clean_dir = split_dir / "clean"
    noisy_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_csv)
    records = []

    for _, row in df.iterrows():
        img_id = row.iloc[1]
        src_path = raw_img_dir / img_id
        img = Image.open(src_path).convert("RGB")

        clean = base_transform(img) if base_transform else img
        noisy = noise_transform(clean)

        out_name = f"{Path(img_id).stem}.png"
        clean_save_path = clean_dir / out_name
        noisy_save_path = noisy_dir / out_name

        rel_clean_path = clean_save_path.relative_to(split_dir.parent)
        rel_noisy_path = noisy_save_path.relative_to(split_dir.parent)

        F.to_pil_image(clean).save(clean_save_path, format="PNG")
        F.to_pil_image(noisy).save(noisy_save_path, format="PNG")

        records.append({
            "clean_path": str(rel_clean_path),
            "noisy_path": str(rel_noisy_path),
        })

    return records


def build_split_cache(
    split: str,
    target_dir: str | Path,
    raw_csv: str | Path,
    raw_img_dir: str | Path,
    base_transform: v2.Compose | None,
    noise_transform: v2.Compose,
    force_rebuild: bool = False,
) -> Path:
    target_dir = Path(target_dir)
    metadata_dir = target_dir / "metadata"
    meta_csv_path = metadata_dir / f"{split}.csv"

    if meta_csv_path.exists() and not force_rebuild:
        return meta_csv_path

    metadata_dir.mkdir(parents=True, exist_ok=True)
    split_dir = target_dir / split

    records = process_and_save_split(
        raw_csv=Path(raw_csv),
        raw_img_dir=Path(raw_img_dir),
        split_dir=split_dir,
        base_transform=base_transform,
        noise_transform=noise_transform,
    )

    pd.DataFrame(records).to_csv(meta_csv_path, index=False)
    return meta_csv_path