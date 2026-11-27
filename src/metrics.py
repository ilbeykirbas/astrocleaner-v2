import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.image import StructuralSimilarityIndexMeasure

class CombinedL1SSIMLoss(nn.Module):
    def __init__(self, ssim_alpha: float = 0.5, ssim_sigma: float = 0.5, data_range: float = 1.0) -> None:
        super().__init__()
        self.alpha = ssim_alpha
        self.ssim = StructuralSimilarityIndexMeasure(data_range=data_range, sigma=ssim_sigma)
        self.l1 = nn.L1Loss()

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ssim_val = self.ssim(prediction, target)
        ssim_loss = 1.0 - ssim_val
        l1_loss = self.l1(prediction, target)
        
        return self.alpha * ssim_loss + (1.0 - self.alpha) * l1_loss
