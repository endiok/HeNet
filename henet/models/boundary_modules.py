#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
边界相关模块：
- PagFM：P/I 选择性融合
- Bag：边界注意力融合（边界处偏细节，平坦处偏语义）
- BoundaryBranch：轻量 D 支路
- BoundaryHead：边界 logits
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dual_branch_backbone import ConvBNReLU


class PagFM(nn.Module):
    """Pixel-attention-guided fusion：按像素选择细节或语义特征。"""

    def __init__(self, in_channels, mid_channels):
        super().__init__()
        self.f_x = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
        )
        self.f_y = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
        )

    def forward(self, x, y):
        # x: P(细节)  y: I(语义)，空间对齐到 x
        y_q = F.interpolate(self.f_y(y), size=x.shape[2:], mode='bilinear', align_corners=False)
        x_k = self.f_x(x)
        sim = torch.sigmoid(torch.sum(x_k * y_q, dim=1, keepdim=True))
        y = F.interpolate(y, size=x.shape[2:], mode='bilinear', align_corners=False)
        return (1 - sim) * x + sim * y


class Bag(nn.Module):
    """Boundary-attention-guided fusion：d 作边界注意力门控 P/I。"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        )

    def forward(self, p, i, d):
        if i.shape[2:] != p.shape[2:]:
            i = F.interpolate(i, size=p.shape[2:], mode='bilinear', align_corners=False)
        if d.shape[2:] != p.shape[2:]:
            d = F.interpolate(d, size=p.shape[2:], mode='bilinear', align_corners=False)
        edge_att = torch.sigmoid(d)
        return self.conv(edge_att * p + (1 - edge_att) * i)


class BoundaryBranch(nn.Module):
    """
    D 支路：从 Detail 出发，吸收 Semantic 中层差分。
    输入: feat_d(128), feat3(32), feat4(64) → 输出 128 通道边界特征
    """

    def __init__(self):
        super().__init__()
        self.stem = ConvBNReLU(128, 64, 3, stride=1)
        self.diff3 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
        )
        self.diff4 = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
        )
        self.block = ConvBNReLU(64, 64, 3, stride=1)
        self.out = ConvBNReLU(64, 128, 3, stride=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, feat_d, feat3, feat4):
        size = feat_d.shape[2:]
        x = self.stem(feat_d)
        x = x + F.interpolate(self.diff3(feat3), size=size, mode='bilinear', align_corners=False)
        x = self.block(self.relu(x))
        x = x + F.interpolate(self.diff4(feat4), size=size, mode='bilinear', align_corners=False)
        return self.out(self.relu(x))


class BoundaryHead(nn.Module):
    """预测单通道边界图（logits）。"""

    def __init__(self, in_chan=128, mid_chan=64, up_factor=8):
        super().__init__()
        self.conv = ConvBNReLU(in_chan, mid_chan, 3, stride=1)
        self.pred = nn.Conv2d(mid_chan, 1, 1, bias=True)
        self.up = nn.Upsample(scale_factor=up_factor, mode='bilinear', align_corners=False)

    def forward(self, x):
        return self.up(self.pred(self.conv(x)))
