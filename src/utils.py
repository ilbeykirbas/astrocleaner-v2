import yaml
from pathlib import Path
import random
import torch
import torch.nn as nn
from torchmetrics.image import StructuralSimilarityIndexMeasure, PeakSignalNoiseRatio
from src.config import TrainingConfig, TestConfig
from src.metrics import CombinedL1SSIMLoss

__all__ = ["get_project_root", "load_config"]

def get_project_root() -> Path:
    return Path(__file__).parent.parent

# Define a constructor that converts the parsed list into a tuple
def tuple_constructor(loader, node):
    return tuple(loader.construct_sequence(node))

# Register the constructor with the SafeLoader
yaml.SafeLoader.add_constructor('!tuple', tuple_constructor)

def load_config(file_name: str = "config.yaml") -> dict:
    config_path = get_project_root() / file_name
    if not config_path.is_file():
        raise FileNotFoundError(f"The config file with path {config_path} was not found! " + 
        "Make sure you have created and located the config file in project root.")

    with open(config_path, "r") as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError as e:
            raise ValueError(f"Error parsing YAML file: {e}") 

    return config 

def randomized_pass(p : float) -> bool:
    if p < 0.0 or p > 1.0:
        raise ValueError(f"Expected probability between 0.0 and 1.0, got {p:.1f}.")
    return random.random() < p

def get_optimizer(model_params, cfg: TrainingConfig) -> torch.optim.Optimizer:
    optim_type = cfg.optimizer.lower()
    if optim_type == "adam":
        return torch.optim.Adam(model_params, lr=cfg.learning_rate)
    elif optim_type == "sgd":
        return torch.optim.SGD(model_params, lr=cfg.learning_rate, momentum=0.9)
    elif optim_type == "adamw":
        return torch.optim.AdamW(model_params, lr=cfg.learning_rate)
    else:
        raise ValueError(f"Unsupported optimizer type: {optim_type}")

def get_criterion(cfg: TrainingConfig) -> nn.Module:
    criterion_type = cfg.criterion.lower()
    if criterion_type == "l1":
        return nn.L1Loss()
    elif criterion_type == "mse":
        return nn.MSELoss()
    elif criterion_type == "l1_ssim":
        return CombinedL1SSIMLoss()
    else:
        raise ValueError(f"Unsupported criterion type: {criterion_type}")

def get_metrics(cfg: TestConfig) -> dict[str, nn.Module]:
    metric_dict = {}
    for metric in cfg.metrics:
        metric = metric.lower()
        if metric == "psnr":
            metric_dict[metric] = PeakSignalNoiseRatio(data_range=1.0)
        elif metric == "ssim":
            metric_dict[metric] = StructuralSimilarityIndexMeasure(data_range=1.0)
        elif metric == "l1":
            metric_dict[metric] = nn.L1Loss()
        elif metric == "mse":
            metric_dict[metric] = nn.MSELoss()
        else:
            raise ValueError(f"Unsupported metric type: {metric}")

    return metric_dict