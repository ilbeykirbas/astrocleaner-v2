from torchvision.transforms import v2
import torch

def set_base_transform(
    is_training: bool = True,
    horizontal_flip: float = 0.25,
    vertical_flip: float = 0.25,
    random_rotation_range: tuple = (-30, 30),
    pad_size: int = 40,
    reflection_mode: bool = True,
    image_size: tuple = (64, 64)
) -> v2.Compose:
    steps = []
    steps.append(v2.ToImage())                      # Converts PIL Image/NumPy array to a Tensor representation
    if is_training:
        if reflection_mode:
            steps.append(v2.Pad(padding=pad_size, padding_mode="reflect"))
        steps.append(v2.RandomHorizontalFlip(p=horizontal_flip))
        steps.append(v2.RandomVerticalFlip(p=vertical_flip))
        steps.append(v2.RandomRotation(degrees=random_rotation_range))
        if reflection_mode:
            steps.append(v2.CenterCrop(size=image_size))
        
    steps.append(v2.ToDtype(torch.float32, scale=True))  # Scales uint8 [0, 255] to float32 [0.0, 1.0]
    return v2.Compose(steps)
