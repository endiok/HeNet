#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
Group-wise Attention：按可通行组做多组空间注意力。

- heads = 可通行组数，让每个 head 专注一类通行属性
- 先把融合特征缩放到固定 canon_size，再池化到 attn_size，
  使注意力格子表示整图布局，而不是随输入分辨率改变的像素块
- Q/K 做 L2 归一化后再算相似度，分数有界，供 GroupAttLoss 监督
- 返回增强特征 + 每组空间注意力图
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupAttention(nn.Module):
    def __init__(self, dim, num_groups=6, attn_size=(32, 32),
                 canon_size=(64, 64), dim_head=32):
        super().__init__()
        self.dim = dim
        self.num_groups = num_groups
        self.attn_size = tuple(attn_size)
        self.canon_size = tuple(canon_size)
        self.dim_head = dim_head
        inner = num_groups * dim_head  # 保证可整除，不要求 dim % groups == 0

        self.to_qkv = nn.Conv2d(dim, inner * 3, kernel_size=1, bias=False)
        # CLIP 式温度：cosine * exp(logit_scale)，初值 10，便于 BCE 拉开正负样本
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.proj = nn.Sequential(
            nn.Conv2d(inner, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        """
        x: (B, C, H, W)
        returns:
          out: (B, C, H, W)
          attn_maps: (B, G, h, w)  — 每组归一化相似度对角线，作组监督
        """
        b, c, h, w = x.shape
        identity = x
        g, dh = self.num_groups, self.dim_head

        if (h, w) != self.canon_size:
            x_canon = F.interpolate(
                x, size=self.canon_size, mode='bilinear', align_corners=False)
        else:
            x_canon = x
        x_small = F.adaptive_avg_pool2d(x_canon, self.attn_size)
        ah, aw = self.attn_size
        n = ah * aw

        qkv = self.to_qkv(x_small)
        q, k, v = qkv.chunk(3, dim=1)
        # (B, G, N, Dh)
        q = q.view(b, g, dh, n).permute(0, 1, 3, 2)
        k = k.view(b, g, dh, n).permute(0, 1, 3, 2)
        v = v.view(b, g, dh, n).permute(0, 1, 3, 2)

        # 注意力在 fp32 里算：fp16 下 QK^T 容易冲到数值上限，
        # 一旦 Inf 写进后续 BN 滑动统计量，推理就会整图 NaN。
        out_dtype = q.dtype
        with torch.autocast(device_type=q.device.type, enabled=False):
            q_f = F.normalize(q.float(), dim=-1)
            k_f = F.normalize(k.float(), dim=-1)
            v_f = v.float()
            scale = self.logit_scale.float().exp().clamp(1.0, 100.0)
            sim = torch.matmul(q_f, k_f.transpose(-2, -1)) * scale
            attn = sim.softmax(dim=-1)
            out = torch.matmul(attn, v_f)
        out = out.to(dtype=out_dtype)
        out = out.permute(0, 1, 3, 2).contiguous().view(b, g * dh, ah, aw)
        out = self.proj(out)
        out = F.interpolate(out, size=(h, w), mode='bilinear', align_corners=False)
        out = self.bottleneck(torch.cat([identity, out], dim=1))

        diag = torch.diagonal(sim, dim1=-2, dim2=-1)  # B,G,N  fp32
        attn_maps = diag.view(b, g, ah, aw)
        return out, attn_maps
