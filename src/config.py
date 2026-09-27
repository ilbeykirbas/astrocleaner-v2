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
class TrainingConfig:
    model: ModelConfig 
    tracker: str | None 
    learning_rate: float = 1e-4
    batch_size: int = 64
    epochs: int = 25
    optimizer: str = "adam"
    criterion: str = "l1_ssim"

    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(asdict(self), f, indent=4)

@dataclass
class TestConfig:
    tracker: str | None
    metrics: tuple[str]
    batch_size: int = 32
    num_workers: int | None = None
    pin_memory: bool | None = None
    
    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(asdict(self), f, indent=4)