#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""分组注意力监督损失：让第 g 张注意力图对齐「该位置是否属于组 g」。"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupAttLoss(nn.Module):
    """按组监督注意力图：第 g 张图应对齐「该像素是否属于组 g」。

    输入为 Q/K 归一化后的相似度对角线，按 logits 做逐组 BCE。
    归一化后分数有界，避免无约束 QK 把 BN 统计量推爆。
    这里用 BCEWithLogits，监督目标是「该位置是否属于组 g」。
    """

    def __init__(self, ignore_index=255, loss_weight=1.0):
        super().__init__()
        self.ignore_index = ignore_index
        self.loss_weight = loss_weight

    def forward(self, attn_maps, labels):
        """
        attn_maps: (B, G, h, w) softmax 前相似度对角线
        labels: (B, H, W) 组标签
        """
        attn_maps = attn_maps.float()
        if attn_maps.shape[-2:] != labels.shape[-2:]:
            attn_maps = F.interpolate(
                attn_maps, size=labels.shape[-2:],
                mode='bilinear', align_corners=False)

        n_groups = attn_maps.shape[1]
        valid = labels != self.ignore_index
        if not torch.any(valid):
            return attn_maps.sum() * 0.0

        safe = labels.clone()
        safe = safe.masked_fill(~valid, 0)
        target = F.one_hot(safe.long(), num_classes=n_groups)
        target = target.permute(0, 3, 1, 2).to(dtype=attn_maps.dtype)

        loss = F.binary_cross_entropy_with_logits(
            attn_maps, target, reduction='none')
        loss = loss.mean(dim=1)
        loss = loss[valid].mean()
        return self.loss_weight * loss
