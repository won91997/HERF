"""Fusion networks of HERF and the pixel-wise gating baseline.

HERF corrects the mean of K frozen expert predictions with a bounded residual,

    m_hat = mean_k(m_k) + tanh(f_theta([m_1, ..., m_K, mean, std])),

where f_theta is a small U-Net whose last layer is initialised to zero, so that training
starts from the plain mean. The gating baseline uses the same trunk and input but predicts
softmax weights over the experts, so its output stays inside the range of the experts.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset


class FusionPredictionDataset(Dataset):
    """Cached expert predictions of one split: <root>/<split>/<expert>_pred_norm.npy, target_norm.npy, target_phys.npy."""

    def __init__(self, root, split, experts):
        self.root = Path(root)
        self.split = split
        self.split_dir = self.root / split
        self.experts = experts
        self.pred = [
            np.load(self.split_dir / f"{expert}_pred_norm.npy", mmap_mode="r")
            for expert in experts
        ]
        self.target_norm = np.load(self.split_dir / "target_norm.npy", mmap_mode="r")
        self.target_phys = np.load(self.split_dir / "target_phys.npy", mmap_mode="r")
        lengths = {arr.shape[0] for arr in self.pred}
        lengths.add(self.target_norm.shape[0])
        if len(lengths) != 1:
            raise ValueError(f"Length mismatch for split={split}: {lengths}")
        self.length = self.target_norm.shape[0]

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        x = np.concatenate([arr[index] for arr in self.pred], axis=0).astype(np.float32)
        y_norm = np.array(self.target_norm[index], dtype=np.float32, copy=True)
        y_phys = np.array(self.target_phys[index], dtype=np.float32, copy=True)
        return torch.from_numpy(x), torch.from_numpy(y_norm), torch.from_numpy(y_phys)


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class FusionUNet(nn.Module):
    def __init__(self, in_channels, base_channels=32, residual=False, mean_channel=None):
        super().__init__()
        self.residual = residual
        self.mean_channel = mean_channel
        c = base_channels
        self.enc1 = ConvBlock(in_channels, c)
        self.enc2 = ConvBlock(c, c * 2)
        self.enc3 = ConvBlock(c * 2, c * 4)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(c * 4, c * 8)
        self.up3 = nn.Conv2d(c * 8 + c * 4, c * 4, 1)
        self.dec3 = ConvBlock(c * 4, c * 4)
        self.up2 = nn.Conv2d(c * 4 + c * 2, c * 2, 1)
        self.dec2 = ConvBlock(c * 2, c * 2)
        self.up1 = nn.Conv2d(c * 2 + c, c, 1)
        self.dec1 = ConvBlock(c, c)
        self.out = nn.Conv2d(c, 1, 1)
        if self.residual:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        y = nn.functional.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        y = self.dec3(self.up3(torch.cat([y, e3], dim=1)))
        y = nn.functional.interpolate(y, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        y = self.dec2(self.up2(torch.cat([y, e2], dim=1)))
        y = nn.functional.interpolate(y, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        y = self.dec1(self.up1(torch.cat([y, e1], dim=1)))
        output = torch.tanh(self.out(y))
        if self.residual:
            return x[:, self.mean_channel : self.mean_channel + 1] + output
        return output


class GateUNet(FusionUNet):
    def __init__(self, in_channels, base_channels, n_experts):
        super().__init__(in_channels, base_channels, residual=False)
        self.n = n_experts
        self.out = nn.Conv2d(base_channels, n_experts, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        y = nn.functional.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        y = self.dec3(self.up3(torch.cat([y, e3], dim=1)))
        y = nn.functional.interpolate(y, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        y = self.dec2(self.up2(torch.cat([y, e2], dim=1)))
        y = nn.functional.interpolate(y, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        y = self.dec1(self.up1(torch.cat([y, e1], dim=1)))
        w = torch.softmax(self.out(y).float(), dim=1)
        return (w * x[:, : self.n].float()).sum(dim=1, keepdim=True)


def build_fusion_input(expert_predictions, fusion_mode):
    """Return the network input: the K predictions, followed by their pixel-wise mean and std unless mode is 'direct'."""
    if fusion_mode == "direct":
        return expert_predictions
    mean = expert_predictions.mean(dim=1, keepdim=True)
    std = expert_predictions.std(dim=1, keepdim=True, unbiased=False)
    return torch.cat([expert_predictions, mean, std], dim=1)
