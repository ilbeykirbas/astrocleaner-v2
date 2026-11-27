from pathlib import Path
import subprocess
from src.utils import load_config, get_project_path

def download_benchmark(target_dir: str | Path, dataset_slug: str):
    path = Path(target_dir)
    if path.exists() and any(path.iterdir()):
        print("Dataset already exists.")
        return

    path.mkdir(parents=True, exist_ok=True)
    
    print("Downloading benchmark dataset from Kaggle...")
    subprocess.run([
        "kaggle", "datasets", "download", 
        "-d", dataset_slug, 
        "-p", str(path), 
        "--unzip"
    ], check=True)
    print("Downloading and extracting have been completed.")

if __name__ == "__main__":
    config = load_config()
    dir_name = "data"
    data_dir = Path(dir_name)
    benchmark_data_dir = Path(config.get("data", {}).get("paths", {}).get("benchmark_data", {}).get("dir_name", "benchmark_data"))

    benchmark_data_path = get_project_path(data_dir / benchmark_data_dir)

    dataset_slug = config.get("data", {}).get("paths", {}).get("benchmark_data", {}).get("dataset_slug", "llbeykirbas/eurosat-denoising-benchmark")

    download_benchmark(
        target_dir=benchmark_data_path, 
        dataset_slug=dataset_slug
    )