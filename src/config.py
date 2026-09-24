from dataclasses import dataclass, asdict
import json

@dataclass
class ModelConfig:
    tracker: str | None

    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(asdict(self), f, indent=4)

@dataclass
class AstroCleanerCustomModelConfig(ModelConfig):
    pass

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
    metrics: list[str]
    batch_size: int = 32

    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(asdict(self), f, indent=4)