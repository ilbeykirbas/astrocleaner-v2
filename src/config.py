from dataclasses import dataclass, asdict
import json

@dataclass
class ModelConfig:
    type_name: str
    
    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(asdict(self), f, indent=4)

@dataclass
class MobileUNetModelConfig(ModelConfig):
    depth: int = 3
    kernel_size: int = 3
    start_features: int = 64

    def save(self, path: str):
        super().save(path)    

@dataclass
class UNetModelConfig(ModelConfig):
    depth: int = 3
    kernel_size: int = 3
    start_features: int = 64

    def save(self, path: str):
        super().save(path)

@dataclass
class CombinedLossConfig:
    ssim_alpha: float = 0.25
    ssim_sigma: float = 0.5
    data_range: float = 1.0

@dataclass
class TrainingConfig:
    tracker: str | None 
    learning_rate: float = 1e-4 
    batch_size: int = 64 
    epochs: int = 25    
    metrics: tuple[str] | None = None
    pin_memory: bool | None = None
    persistent_workers: bool | None = None
    optimizer: str = "adam"
    criterion: str = "l1_ssim"
    device: str = "cuda"
    dynamic_training: bool = False
    augment: bool = False
    data_from_kaggle: bool = True
    dynamic_seed: int | None = 42

    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(asdict(self), f, indent=4)

@dataclass
class TestConfig:
    tracker: str | None
    metrics: tuple[str]
    batch_size: int = 32
    data_from_kaggle: bool = True
    model_source: str = "local"

    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(asdict(self), f, indent=4)