from torchvision import tv_tensors
from src.utils import random_value_from_uniform
import torch

def speckle(x: tv_tensors.Image, sigma_range: tuple) -> tv_tensors.Image:  
    sigma = random_value_from_uniform(*sigma_range)
    out = (x + x * torch.randn_like(x) * sigma).clamp(0, 1)
    return tv_tensors.wrap(out, like=x) # type: ignore

def row_stripe(x: tv_tensors.Image, sigma_range: tuple) -> tv_tensors.Image:                   
    sigma = random_value_from_uniform(*sigma_range)
    out = (x + torch.randn(1, x.shape[1], 1, device=x.device) * sigma).clamp(0, 1)
    return tv_tensors.wrap(out, like=x) # type: ignore

def poisson(x: tv_tensors.Image, peak_range: tuple) -> tv_tensors.Image:
    peak = random_value_from_uniform(*peak_range)
    out = (torch.poisson(x * peak) / peak).clamp(0, 1)
    return tv_tensors.wrap(out, like=x) # type: ignore

def salt_pepper(x: tv_tensors.Image, amount_range: tuple) -> tv_tensors.Image:
    r = torch.rand_like(x)
    out = x.clone()
    amount = random_value_from_uniform(*amount_range)
    out[r < amount / 2] = 0.0
    out[r > 1 - amount / 2] = 1.0
    return tv_tensors.wrap(out, like=x) # type: ignore

def cosmic_ray(x: tv_tensors.Image) -> tv_tensors.Image:
    _, h, w = x.shape
    x1, y1 = torch.randint(0, w, (1,)).item(), torch.randint(0, h, (1,)).item()
    x2 = x1 + torch.randint(-5, 5, (1,)).item()
    y2 = y1 + torch.randint(-5, 5, (1,)).item()
    n = int(max(abs(x2 - x1), abs(y2 - y1))) + 1
    xs = torch.linspace(x1, x2, n).round().long().clamp(0, w - 1)
    ys = torch.linspace(y1, y2, n).round().long().clamp(0, h - 1)
    out = x.clone()
    out[:, ys, xs] = 1.0
    return tv_tensors.wrap(out, like=x) # type: ignore