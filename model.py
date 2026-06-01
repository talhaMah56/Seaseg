"""BH-UNet model described in the accompanying paper."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SingleConv(nn.Module):
    """Bias-free 3x3 convolution followed by GroupNorm and ReLU."""

    def __init__(self, in_channels: int, out_channels: int, groups: int) -> None:
        super().__init__()
        if out_channels % groups != 0:
            raise ValueError("out_channels must be divisible by GroupNorm groups")
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ChannelAttention(nn.Module):
    """Channel gate: sigmoid(W * GAP(features) + b) * features."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gate = nn.Sequential(nn.Linear(channels, channels), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, _, _ = x.shape
        weights = self.pool(x).view(batch_size, channels)
        weights = self.gate(weights).view(batch_size, channels, 1, 1)
        return x * weights


class EncoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, groups: int) -> None:
        super().__init__()
        self.conv = SingleConv(in_channels, out_channels, groups)
        self.attention = ChannelAttention(out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        skip = self.attention(self.conv(x))
        return skip, self.pool(skip)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, groups: int) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.compress = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.conv = SingleConv(out_channels * 2, out_channels, groups)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.compress(self.up(x))
        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)
        x = F.pad(
            x,
            [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2],
        )
        return self.conv(torch.cat([skip, x], dim=1))


class BHUNet(nn.Module):
    """Lightweight semantic segmentation network for 8-band WorldView imagery."""

    def __init__(
        self,
        in_channels: int = 8,
        num_classes: int = 7,
        base_channels: int = 8,
        groups: int = 8,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4, c5 = [base_channels * (2**index) for index in range(5)]
        self.encoder1 = EncoderBlock(in_channels, c1, groups)
        self.encoder2 = EncoderBlock(c1, c2, groups)
        self.encoder3 = EncoderBlock(c2, c3, groups)
        self.encoder4 = EncoderBlock(c3, c4, groups)
        self.bottleneck = SingleConv(c4, c5, groups)
        self.decoder1 = DecoderBlock(c5, c4, groups)
        self.decoder2 = DecoderBlock(c4, c3, groups)
        self.decoder3 = DecoderBlock(c3, c2, groups)
        self.decoder4 = DecoderBlock(c2, c1, groups)
        self.classifier = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip1, x = self.encoder1(x)
        skip2, x = self.encoder2(x)
        skip3, x = self.encoder3(x)
        skip4, x = self.encoder4(x)
        x = self.bottleneck(x)
        x = self.decoder1(x, skip4)
        x = self.decoder2(x, skip3)
        x = self.decoder3(x, skip2)
        x = self.decoder4(x, skip1)
        return self.classifier(x)


BH_UNet = BHUNet
