import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.image import StructuralSimilarityIndexMeasure

class CombinedL1SSIMLoss(nn.Module):
    def __init__(self, alpha: float = 0.84, data_range: float = 1.0) -> None:
        super().__init__()
        self.alpha = alpha
        # data_range [0, 1] aralığı için 1.0 olmalı
        self.ssim = StructuralSimilarityIndexMeasure(data_range=data_range)
        self.l1 = nn.L1Loss()

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # SSIM 1'e yaklaştıkça kayıp 0 olur
        ssim_val = self.ssim(prediction, target)
        ssim_loss = 1.0 - ssim_val
        l1_loss = self.l1(prediction, target)
        
        return self.alpha * l1_loss + (1.0 - self.alpha) * ssim_loss

