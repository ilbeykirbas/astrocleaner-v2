import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
import executorch.extension.pybindings.portable_lib
import executorch.kernels.quantized
from torch.utils.data import DataLoader
from src.config import TestConfig
from src.dataset import create_dataset
from src.experiment_tracking import get_tracker, BaseTracker
from src.utils import (
    load_config, 
    get_metrics, 
    load_model_with_info, 
    get_project_path, 
    get_plot_filename, 
    get_dataset_name, 
    get_model_tag,  
    resolve_model_source,
    get_test_tracking_name,
    format_model_name,
    str_eq,
    str_contains
)

def evaluate_model(
    model: nn.Module, 
    test_dataloader: torch.utils.data.DataLoader, 
    metrics: dict[str, nn.Module], 
    device: str,
    tracker: BaseTracker | None = None,
    plot_per_num_batches: int = 10,
    plot_progress: bool = True,
    plot_dir: str | Path | None = "plots",
    model_name: str = "model"
) -> None:
    if plot_dir is None:
        plot_dir = "plots"

    plot_dir_obj = Path(plot_dir)
    rel_log_dir = plot_dir_obj / "test"
    local_plot_dir = get_project_path(plot_dir_obj / model_name / "test") 
    local_plot_dir.mkdir(parents=True, exist_ok=True)
    
    test_metrics = {k.lower(): 0.0 for k in metrics.keys()}
    num_metrics = len(test_metrics)
    total_samples =  0  

    with torch.no_grad():
        for batch_idx, (noisy_imgs, clean_imgs) in enumerate(test_dataloader):
            noisy_imgs = noisy_imgs.to(device)
            clean_imgs = clean_imgs.to(device)
            
            outputs = model(noisy_imgs)  
            batch_size = noisy_imgs.size(0)

            avg_metrics = {}
            for metric_name, metric_fn in metrics.items():
                metric_key = metric_name.lower()
                metric_fn.to(device)
                metric_val = metric_fn(outputs, clean_imgs)
                avg_metrics[metric_name] = metric_val.item()
                test_metrics[metric_key] += metric_val.item() * batch_size
            
            if plot_progress and batch_idx % plot_per_num_batches == 0:
                for i in range(min(5, batch_size)): 
                    fig, axes = plt.subplots(1, 3, figsize=(15, 6))

                    axes[0].imshow(TF.to_pil_image(noisy_imgs[i]))
                    axes[0].set_title("Noisy Image", fontsize=14)
                    axes[0].axis("off")  

                    axes[1].imshow(TF.to_pil_image(outputs[i]))
                    axes[1].set_title("Resulting Output", fontsize=14)
                    axes[1].axis("off")
                    
                    axes[2].imshow(TF.to_pil_image(clean_imgs[i]))
                    axes[2].set_title("Ground Truth", fontsize=14)
                    axes[2].axis("off")
                    
                    plt.suptitle(
                        f"Image Denoising Result First {min(5, batch_size)} Samples of Batch {batch_idx}",
                        fontsize=18,
                        fontweight="bold",
                        y=0.98
                    )

                    positions = torch.linspace(0.15, 0.85, steps=num_metrics)
                    for (m_name, m_val), pos in zip(avg_metrics.items(), positions):
                        fig.text(
                            pos.item(),
                            0.02,
                            f"{m_name.upper()}: {m_val:.3f}",
                            ha="center",
                            fontsize=12,
                            style="italic",
                        )
                    
                    plt.tight_layout(rect=[0, 0.05, 1, 0.95]) # type: ignore
     
                    sample_name = f"sample_{i+1}"
                    plot_filename = get_plot_filename(sample_name, local_plot_dir, batch_idx)
                    plt.savefig(plot_filename)

                    if tracker:
                        tracker.log_figure(sample_name, str(rel_log_dir), fig, batch_idx)
                    
                    plt.close(fig)
            
            total_samples += batch_size

    test_metrics = {k: v / total_samples for k, v in test_metrics.items()}
    
    results = [f"Average {k.upper()}: {v:.3f}" for k, v in test_metrics.items()]
    print(" | ".join(results))

    test_metrics = {f"test_{k}": v for k, v in test_metrics.items()}

    if tracker:
        tracker.log_metrics(test_metrics) 
        tracker.finish()
        
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_info",
        type=str,
        required=True,
        help=(
            "Model identifier for evaluation. Supported formats:\n"
            "  - FP32: [model_name]-[model_version]-fp32 (e.g., unet_depth_3-latest-fp32)\n"
            "  - INT8: [model_name]-int8-eval (e.g., mobile_unet_depth_3-latest-int8-eval)\n"
            "NOTE: 'deploy' (.pte) models are static batch=1 and cannot be used with DataLoader (batch_size=32). "
            "Use '-eval' (.pt2) for evaluation."
        ),
    )

    parser.add_argument(
        "--data_from_kaggle",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Whether to use benchmark denoising dataset from kaggle or from local cached splits."
    )

    parser.add_argument(
        "--no_plot",
        action="store_true",
        help="No test progress are plotted when used."
    )

    parser.add_argument(
        "--model_source",
        choices=["local", "mlflow", "hf"], 
        default=None,
        help="Model source to load model from. Can be 'local', 'mlflow' or 'hf'."
    )

    parser.add_argument(
        "--model_run_id",
        type=str, 
        default=None,
        help="MLflow train run id to load model from MLflow."
    )

    parser.add_argument(
        "--hf_repo",
        type=str,
        default=None,
        help="HF Hub repo id (e.g. user/astrocleaner-v2). When given, the model is loaded from HF instead of local models directory."
    )

    parser.add_argument(
        "--hf_revision",
        type=str,
        default=None,
        help="Optional HF revision (commit hash / tag / branch) to pin the downloaded model."
    )

    args = parser.parse_args()
    
    model_info = args.model_info.lower().strip()
    parts = model_info.split("-")

    if len(parts) < 2:
        raise ValueError(f"Invalid model name format: {model_info}. Correct format: [model_name]-[model_version]-fp32 or [model_name]-int8-eval")

    model_name = format_model_name(parts[0])
    plot_progress = not args.no_plot

    config = load_config()

    if plot_progress:
        plot_dir = config.get("plots", {}).get("paths", {}).get("dir_name", "plots")
    else:
        plot_dir = None

    test_params = config.get("test_params", {})
    if not test_params:
        raise ValueError("Test parameters was not found in config file!")

    if args.data_from_kaggle is not None:
        test_params["data_from_kaggle"] = args.data_from_kaggle

    data_from_kaggle = test_params.get("data_from_kaggle", True)

    if args.model_source is not None:
        test_params["model_source"] = args.model_source

    model_source = test_params.get("model_source", "local")

    hf_repo, hf_revision, model_run_id = resolve_model_source(
        config, model_name, model_source=model_source, hf_repo=args.hf_repo, hf_revision=args.hf_revision, model_run_id=args.model_run_id
    )

    model_tag = get_model_tag(model_info, hf_repo, model_run_id)

    dataset_name = get_dataset_name(data_from_kaggle=data_from_kaggle)

    test_config = TestConfig(**test_params)

    if str_contains(model_info, "int8"):
        if (len(parts) == 3 and str_eq(parts[2].lower(), "deploy")) or len(parts) == 2:
            raise ValueError(
                f"Cannot evaluate deploy model '{model_info}' with batch_size={test_config.batch_size}! "
                f"ExecuTorch (.pte) deploy models are compiled with static batch=1 for edge inference. "
                f"Please specify '-eval' target to load the dynamic batch .pt2 model instead. "
                f"Example: {parts[0]}-int8-eval"
            )
        precision = "int8"
    else:
        precision = "fp32"

    if str_eq(precision, "fp32"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_version = parts[1]
    else:
        device = "cpu"
        model_version = None

    ssim_sigma = config.get("combined_loss_params", {}).get("ssim_sigma", 0.5)

    metrics = get_metrics(test_config, ssim_sigma=ssim_sigma)

    test_data = create_dataset(split="test", data_from_kaggle=data_from_kaggle)

    test_dataloader = DataLoader(
        dataset=test_data,
        batch_size=test_config.batch_size,
        shuffle=False
    )

    if test_config.tracker:
        tracker_type = test_config.tracker
        tracker_params = config.get("tracker_params", {}).get(tracker_type, {})
    else: 
        tracker_type = None
        tracker_params = None

    model, _ = load_model_with_info(
        model_info=model_info,
        hf_repo=hf_repo,          
        hf_revision=hf_revision,
        model_run_id=model_run_id,
        tracker_params=tracker_params,
        device=device
    )

    if tracker_type and tracker_params:
        run_name = get_test_tracking_name(model_tag, dataset_name)
        tracker = get_tracker(tracker_type, run_name=run_name, **tracker_params)
        params = {f"test_{k}": v for k, v in test_params.items()}
        params.update({"model_name": model_name})
        params.update({"test_dataset": dataset_name})
        params.update({"model_source": "hf" if hf_repo else ("mlflow" if model_run_id else "local")})
        if hf_repo:
            params.update({"hf_repo": hf_repo, "hf_revision": hf_revision or "main"})
        if model_run_id:
            params.update({"model_run_id": model_run_id})
        if model_version is not None:
            params.update({"model_version": model_version})

        tracker.log_params(params)
    else:
        tracker = None

    evaluate_model(
        model=model,
        test_dataloader=test_dataloader,
        metrics=metrics,
        tracker=tracker,
        device=device,
        plot_progress=plot_progress,
        plot_dir=plot_dir,
        model_name=model_tag 
    )