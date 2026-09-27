import torch
import torch.nn as nn
import torch.nn.functional as F
from src.config import UNetModelConfig, MobileUNetModelConfig

class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, padding: int = 1, bias: bool = False) -> None:
        super(DoubleConv, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)
        
class InvertedResidual(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, expand_ratio: int = 4, stride: int = 1):
        super().__init__()
        self.stride = stride
        self.use_residual = self.stride == 1 and in_channels == out_channels
        hidden_dim = int(in_channels * expand_ratio)

        layers = []
        # 1. Expansion (1x1 Conv) - Only required when expand_ratio > 1
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            ])
        else:
            hidden_dim = in_channels

        # 2. Depthwise Conv (3x3)
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # 3. Linear Bottleneck / Projection (1x1 Conv - Without Activation)
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        ])
        
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_residual:
            return x + self.conv(x)
        return self.conv(x)

class LightDecoderConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            # 1x1 conv that initally reduces the number of the channels
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
            # Depthwise 3x3 conv that establishes the spatial relationship 
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, groups=out_channels, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
            # Channel-mixing pointwise 1x1 conv
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class DownsamplingLayer(nn.Module):
    def __init__(self, depth: int = 3, start_features: int = 64, kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__()
        self.convs = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        for i in range(depth):
            in_feat = start_features << i
            out_feat = in_feat * 2
            self.convs.append(
                DoubleConv(in_channels=in_feat, out_channels=out_feat, kernel_size=kernel_size, stride=stride)
            )

    def forward(self, x: torch.Tensor):
        skips = []
        for conv in self.convs:
            x = self.pool(x)
            x = conv(x)
            skips.append(x)

        return skips[-1], skips[:-1]
        
class UpsamplingLayer(nn.Module):
    def __init__(self, depth: int = 3, start_features: int = 64, kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__()
        self.up_convs = nn.ModuleList()
        self.double_convs = nn.ModuleList()

        features = [(start_features << (i + 1)) for i in reversed(range(depth))]

        for in_feat in features:
            out_feat = in_feat // 2
            self.up_convs.append(
                nn.ConvTranspose2d(in_channels=in_feat, out_channels=out_feat, kernel_size=2, stride=2)
            )
            # Concatenates upsampled tensor (out_feat) + skip connection (out_feat) = in_feat
            self.double_convs.append(
                DoubleConv(in_channels=in_feat, out_channels=out_feat, kernel_size=kernel_size, stride=stride)
            )

    def forward(self, x: torch.Tensor, skips: list[torch.Tensor]) -> torch.Tensor:
        for up, double_conv, skip in zip(self.up_convs, self.double_convs, reversed(skips)):
            x = up(x)

            if x.shape[-2:] != skip.shape[-2:]:
                diff_y = skip.size(2) - x.size(2)
                diff_x = skip.size(3) - x.size(3)
                x = F.pad(x, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])

            x = torch.cat([skip, x], dim=1)
            x = double_conv(x)

        return x
        
class LightDownsamplingLayer(nn.Module):
    def __init__(self, depth: int = 3, start_features: int = 64) -> None:
        super().__init__()
        self.stages = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        current_feats = start_features
        for _ in range(depth):
            next_feats = current_feats * 2
            # 1. blok kanalı genişletir, 2. blok residual bağlantıyı çalıştırır
            stage = nn.Sequential(
                InvertedResidual(current_feats, next_feats, expand_ratio=4),
                InvertedResidual(next_feats, next_feats, expand_ratio=4)
            )
            self.stages.append(stage)
            current_feats = next_feats

    def forward(self, x: torch.Tensor):
        skips = []
        for stage in self.stages:
            x = self.pool(x)
            x = stage(x)
            skips.append(x)
        # skips[-1] bottleneck/en alt katmandır
        return skips[-1], skips[:-1]

class LightUpsamplingLayer(nn.Module):
    def __init__(self, depth: int = 3, start_features: int = 64) -> None:
        super().__init__()
        self.up_blocks = nn.ModuleList()
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        # Derinlik 3 için kanal akışı: 512 -> 256 -> 128 -> 64
        current_feats = start_features << depth  # Örn: 64 * 8 = 512

        for _ in range(depth):
            skip_feats = current_feats // 2
            out_feats = skip_feats
            
            # Upsample kanal değiştirmez (current_feats kalır). 
            # Skip eklendiğinde giriş kanalı: current_feats + skip_feats
            self.up_blocks.append(
                LightDecoderConv(
                    in_channels=current_feats + skip_feats, 
                    out_channels=out_feats
                )
            )
            current_feats = out_feats

    def forward(self, x: torch.Tensor, skips: list[torch.Tensor]) -> torch.Tensor:
        for block, skip in zip(self.up_blocks, reversed(skips)):
            x = self.upsample(x)

            if x.shape[-2:] != skip.shape[-2:]:
                diff_y = skip.size(2) - x.size(2)
                diff_x = skip.size(3) - x.size(3)
                x = F.pad(x, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])

            x = torch.cat([skip, x], dim=1)
            x = block(x)

        return x

class CustomMobileUNet(nn.Module):
    def __init__(self, 
                 cfg: MobileUNetModelConfig,
                 in_channels: int = 3, 
                 out_channels: int = 3, 
                 stride: int = 1) -> None:
        super(CustomMobileUNet, self).__init__()
        depth = cfg.depth
        start_features = cfg.start_features
        kernel_size = cfg.kernel_size

        self.inc = DoubleConv(in_channels, start_features, kernel_size=kernel_size, stride=stride)
        self.down_layer = LightDownsamplingLayer(depth=depth, start_features=start_features)
        self.up_layer = LightUpsamplingLayer(depth=depth, start_features=start_features)
        self.outc = nn.Conv2d(start_features, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.inc(x)
        bottleneck, skips = self.down_layer(x0)

        all_skips = [x0] + skips
        x = self.up_layer(bottleneck, all_skips)
        out = self.outc(x)
        return torch.sigmoid(out)

class FlexibleUNet(nn.Module):
    def __init__(self, 
                 cfg: UNetModelConfig,
                 in_channels: int = 3, 
                 out_channels: int = 3, 
                 stride: int = 1) -> None:
        super(FlexibleUNet, self).__init__()
        depth = cfg.depth
        kernel_size = cfg.kernel_size
        start_features = cfg.start_features

        self.inc = DoubleConv(in_channels, start_features, kernel_size=kernel_size, stride=stride)
        self.down_layer = DownsamplingLayer(depth=depth, start_features=start_features, kernel_size=kernel_size, stride=stride)
        self.up_layer = UpsamplingLayer(depth=depth, start_features=start_features, kernel_size=kernel_size, stride=stride)
        self.outc = nn.Conv2d(start_features, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.inc(x)
        bottleneck, skips = self.down_layer(x0)

        all_skips = [x0] + skips
        x = self.up_layer(bottleneck, all_skips)
        out = self.outc(x)
        return torch.sigmoid(out)