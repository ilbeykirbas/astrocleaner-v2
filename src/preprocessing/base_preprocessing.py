from torchvision.transforms import v2
import torch
from src.utils import load_config

def set_base_transform(data_augmentation: bool) -> v2.Compose:
    config = load_config()
    data_augmentation_params = config.get("data", {}).get("transforms", {}).get("parameters", {}).get("data_augmentation", {})

    if not data_augmentation_params:
        raise ValueError("Data augmentation parameters are not found in config file.")

    steps = []
    steps.append(v2.ToImage())                      # Converts PIL Image/NumPy array to a Tensor representation
    if data_augmentation:
        steps.extend(add_data_augmentation(**data_augmentation_params))
        
    steps.append(v2.ToDtype(torch.float32, scale=True))  # Scales uint8 [0, 255] to float32 [0.0, 1.0]
    return v2.Compose(steps)

def add_data_augmentation(
    horizontal_flip: float = 0.25,
    vertical_flip: float = 0.25,
    random_rotation_range: tuple = (-30, 30),
    pad_size: int = 40,
    reflection_mode: bool = True,
    image_size: tuple = (64, 64)
) -> list:
    steps = []
    if reflection_mode:
        steps.append(v2.Pad(padding=pad_size, padding_mode="reflect"))
        steps.append(v2.RandomHorizontalFlip(p=horizontal_flip))
        steps.append(v2.RandomVerticalFlip(p=vertical_flip))
        steps.append(v2.RandomRotation(degrees=random_rotation_range))
        steps.append(v2.CenterCrop(size=image_size))
    
    return steps