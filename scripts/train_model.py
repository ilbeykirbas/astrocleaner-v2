import argparse
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import asdict
from torch.utils.data import DataLoader
from src.config import TrainingConfig, CombinedLossConfig
from src.dataset import create_dataset
from src.experiment_tracking import get_tracker, BaseTracker
from src.utils import (
    load_config, 
    build_model,
    get_optimizer, 
    get_criterion, 
    get_project_path, 
    get_number_of_suggested_workers,
    get_loss_from_filename,
    get_plot_filename,
    get_dataset_name,
    is_dir_empty,
    clear_dir,
    get_metrics,
    format_model_name,
    str_eq
)


def train_model(
    model: nn.Module, 
    train_dataloader: torch.utils.data.DataLoader, 
    val_dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module, 
    metrics: dict[str, nn.Module],
    optimizer: torch.optim.Optimizer, 
    device: str,
    tracker: BaseTracker | None = None,
    num_epochs: int = 25, 
    model_name: str = "model",
    plot_progress: bool = True,
    save_all_checkpoints: bool = False,
) -> None:
    model_path_obj = get_project_path("models") / model_name / "fp32"

    model_path_obj.mkdir(parents=True, exist_ok=True)

    if not is_dir_empty(model_path_obj):
        clear_dir(model_path_obj)

    if plot_progress:
        plot_dir_obj = Path("plots")
        rel_log_dir = plot_dir_obj / "train"
        local_plot_dir = get_project_path(plot_dir_obj / model_name / "train") 
        local_plot_dir.mkdir(parents=True, exist_ok=True)

        if not is_dir_empty(local_plot_dir):
            clear_dir(local_plot_dir)
    else:
        local_plot_dir = None
        rel_log_dir = None

    num_metrics = len(metrics)
    training_losses = []
    validation_losses = []
    best_val_loss = float("inf") 
    
    for epoch in range(num_epochs):
        val_metrics = {k.lower(): 0.0 for k in metrics.keys()}
        model.train()
        running_loss = 0.0
        total_samples = 0
        
        for batch_idx, (noisy_imgs, clean_imgs) in enumerate(train_dataloader):
            optimizer.zero_grad()
            
            noisy_imgs = noisy_imgs.to(device)
            clean_imgs = clean_imgs.to(device)
            
            outputs = model(noisy_imgs)
            loss = criterion(outputs, clean_imgs)

            batch_size = noisy_imgs.size(0)
            running_loss += loss.item() * batch_size
            total_samples += batch_size
            loss.backward()
            optimizer.step()

        training_epoch_loss = running_loss / total_samples
        training_losses.append(training_epoch_loss)
        
        running_loss = 0.0
        total_samples = 0
        
        model.eval()
        with torch.no_grad():
            for batch_idx, (noisy_imgs, clean_imgs) in enumerate(val_dataloader):
                noisy_imgs = noisy_imgs.to(device)
                clean_imgs = clean_imgs.to(device)
                
                outputs = model(noisy_imgs)
                loss = criterion(outputs, clean_imgs)
                        
                batch_size = noisy_imgs.size(0)
                running_loss += loss.item() * batch_size
    
                avg_metrics = {}
                for metric_name, metric_fn in metrics.items():
                    metric_key = metric_name.lower()
                    metric_fn.to(device)
                    metric_val = metric_fn(outputs, clean_imgs)
                    avg_metrics[metric_name] = metric_val.item()
                    val_metrics[metric_key] += metric_val.item() * batch_size

                if plot_progress and batch_idx == 0:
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
                        
                        plt.suptitle(f"Image Denoising Result {i+1} Epoch {epoch}", fontsize=22, fontweight="bold", y=0.98)

                        positions = [0.5] if num_metrics == 1 else torch.linspace(0.15, 0.85, steps=num_metrics).tolist()
                        for (m_name, m_val), pos in zip(avg_metrics.items(), positions):
                            fig.text(
                                pos,
                                0.06,
                                f"{m_name.upper()}: {m_val:.3f}",
                                ha="center",
                                fontsize=12,
                                style="italic",
                            )

                        fig.text(
                            0.5, 0.02,
                            f"Total Combined Loss: {loss.item():.5f}",
                            ha="center", fontsize=12, style="italic"
                        )

                        plt.tight_layout(rect=(0, 0.10, 1, 0.95))  

                        sample_name = f"sample_{i+1}"
                        plot_filename = get_plot_filename(sample_name, str(local_plot_dir), epoch) 

                        plt.savefig(plot_filename)

                        if tracker:
                            tracker.log_figure(sample_name, str(rel_log_dir), fig, epoch)
                            
                        plt.close(fig)
                                                
                total_samples += batch_size
        
        val_metrics = {k: v / total_samples for k, v in val_metrics.items()}
    
        val_epoch_loss = running_loss / total_samples
        validation_losses.append(val_epoch_loss)

        if val_epoch_loss < best_val_loss:
            best_val_loss = val_epoch_loss
            
            if not save_all_checkpoints:
                for old_ckpt in model_path_obj.glob(f"{model_name}_best_*.pt"):
                    try:
                        old_ckpt.unlink()
                    except Exception as e:
                        print(f"Old checkpoint could not be deleted {old_ckpt}: {e}")

            best_filename = f"{model_name}_best_epoch-{epoch:02d}_loss-{val_epoch_loss:.4f}.pt"
            best_filepath = model_path_obj / best_filename
            torch.save(model.state_dict(), best_filepath)

        if tracker:
            metrics_dict = {
                "train_loss": training_epoch_loss,
                "val_loss": val_epoch_loss,
            }
            if val_metrics:
                metrics_dict.update(val_metrics)
            tracker.log_metrics(
                metrics_dict,
                step=epoch,
            )
        
        print(f"Epoch {epoch + 1}/{num_epochs} | Train loss -> {training_epoch_loss:.5f} | Validation loss -> {val_epoch_loss:.5f}", end=" ") 

        if val_metrics:
            print(f"| Validation metrics ->", end=" ")
            
            for metric, value in val_metrics.items():
                print(f"{metric.upper()}: {value:.5f}", end=" ")
            
        print()

    if tracker:
        best_files = list(model_path_obj.glob(f"{model_name}_best_*.pt"))
        if best_files:
            best_filepath = min(best_files, key=get_loss_from_filename)
            tracker.log_artifact(str(best_filepath), artifact_name="best_checkpoints")

    last_epoch_loss = validation_losses[-1]
    model_filename = f"{model_name}_latest_loss-{last_epoch_loss:.4f}.pt"
    model_local_path = model_path_obj / model_filename
    torch.save(model.state_dict(), model_local_path)
    print(f"Trained model saved as: {model_local_path}")

    if tracker:
        tracker.log_artifact(str(model_local_path), artifact_name="models")
    
    fig = plt.figure()
    plt.title("Training/Validation Losses vs. Epoch")
    plt.plot(training_losses, label="Training Loss")
    plt.plot(validation_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    if plot_progress and local_plot_dir:
        results_plot_fname = get_plot_filename("loss_curves", local_plot_dir)
        plt.savefig(results_plot_fname)

    if tracker:
        tracker.log_figure("loss_curves", str(rel_log_dir), fig)
        
    plt.close(fig)

    if tracker:
        tracker.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="Name of the model that will be trained."
    )
    
    parser.add_argument(
        "--dynamic_training",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Whether to use dynamic training or not."
    )

    parser.add_argument(
        "--dynamic_seed",
        type=int,
        default=None,
        help="Dynamic training dataset seed for reproducability."
    )

    parser.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Whether to use data augmentation or not."
    )

    parser.add_argument(
        "--data_from_kaggle",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Whether to use benchmark denoising dataset from kaggle or local cached splits."
    )

    parser.add_argument(
        "--save_all_checkpoints",
        action="store_true",
        help="Stores all of the old best checkpoints without any deletion."
    )

    parser.add_argument(
        "--no_plot",
        action="store_true",
        help="No training progress are plotted on a graph when used."
    )

    args = parser.parse_args()

    model_name = format_model_name(args.model_name)
    plot_progress = not args.no_plot

    config = load_config()

    model_params = config.get("models", {}).get("params", {}).get(model_name, {})

    if not model_params:
        raise ValueError(f"Model parameters was not found for {model_name} in config file!")

    model_type_name = model_params.get("type_name", "")

    if not model_type_name:
        raise ValueError(f"Model type was not found for {model_name} in config file!")

    training_params = config.get("training_params", {})

    if not training_params:
        raise ValueError(f"Model training parameters was not found for {model_name} in config file!")

    if args.dynamic_training is not None:
        training_params["dynamic_training"] = args.dynamic_training
    
    if args.augment is not None:
        training_params["augment"] = args.augment

    if args.data_from_kaggle is not None:
        training_params["data_from_kaggle"] = args.data_from_kaggle

    dynamic_training = training_params.get("dynamic_training", False)
    augment = training_params.get("augment", False)
    data_from_kaggle = training_params.get("data_from_kaggle", True)

    dataset_name = get_dataset_name(data_from_kaggle=data_from_kaggle)
    train_dataset_name = "dynamic" if dynamic_training else dataset_name

    if str_eq(training_params.get("device", ""), "cuda") and torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    if str_eq(training_params.get("criterion", ""), "l1_ssim"):
        loss_params = config.get("combined_loss_params", {})
        alpha = loss_params.get("ssim_alpha", 0.35)
        sigma = loss_params.get("ssim_sigma", 0.5)
        data_range = loss_params.get("data_range", 1.0)
            
        loss_config = CombinedLossConfig(ssim_alpha=alpha, ssim_sigma=sigma, data_range=data_range)
    else:
        loss_config = None

    if args.dynamic_seed is not None and dynamic_training:
        training_params["dynamic_seed"] = args.dynamic_seed
        
    dynamic_seed = training_params.get("dynamic_seed", 42)

    model = build_model(
        model_type_name=model_type_name,
        depth=model_params.get("depth", 3),
        kernel_size=model_params.get("kernel_size", 3),
        start_features=model_params.get("start_features", 64),
        device=device
    )

    training_config = TrainingConfig(**training_params)

    train_data = create_dataset(split="train", dynamic_train=dynamic_training, augment=augment, data_from_kaggle=data_from_kaggle, dynamic_seed=dynamic_seed)

    val_data = create_dataset(split="validation", data_from_kaggle=data_from_kaggle)

    suggested_workers = get_number_of_suggested_workers()

    train_dataloader = DataLoader(
        dataset=train_data,
        batch_size=training_config.batch_size,
        shuffle=True,
        num_workers=suggested_workers,
        pin_memory=training_config.pin_memory 
        if training_config.pin_memory is not None else False,
        persistent_workers=training_config.persistent_workers
        if training_config.persistent_workers is not None else False
    )

    val_dataloader = DataLoader(
        dataset=val_data,
        batch_size=training_config.batch_size,
        shuffle=False
    )

    optimizer = get_optimizer(model.parameters(), training_config)
    criterion = get_criterion(cfg=training_config, combined_loss_cfg=loss_config).to(device)

    tracker_type = training_config.tracker if training_config.tracker is not None else "json"  
    tracker_params = config.get("tracker_params", {}).get(tracker_type, {})

    tracker = get_tracker(tracker_type=tracker_type, run_name=model_name, **tracker_params)

    ssim_sigma = config.get("combined_loss_params", {}).get("ssim_sigma", 0.5)

    metrics = get_metrics(training_config, ssim_sigma=ssim_sigma)

    if tracker:
        params = {}
        params.update({"model_name": model_name})
        params.update({f"model_{k}": v for k, v in model_params.items()})
        params.update({f"train_{k}": v for k, v in training_params.items()})
        params.update({"train_dataset": train_dataset_name})
        params.update({"validation_dataset": dataset_name})

        if loss_config:
            params.update({f"train_{k}": v for k, v in asdict(loss_config).items()})

        tracker.log_params(params)

    train_model(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        optimizer=optimizer,
        criterion=criterion,
        metrics=metrics,
        device=device,
        tracker=tracker,
        num_epochs=training_config.epochs,
        model_name=model_name,
        save_all_checkpoints=args.save_all_checkpoints,
        plot_progress=plot_progress
    )