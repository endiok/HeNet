#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""边界损失 + 从分割标签生成边界 GT。"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def labels_to_boundary(labels, ignore_index=255):
    """
    labels: (B, H, W) long
    return: (B, 1, H, W) float {0,1}，忽略区为 0
    """
    b, h, w = labels.shape
    # 与右/下邻域比较
    right = F.pad(labels, (0, 1, 0, 0), value=ignore_index)[:, :, 1:]
    down = F.pad(labels, (0, 0, 0, 1), value=ignore_index)[:, 1:, :]
    edge = (labels != right) | (labels != down)
    valid = (labels != ignore_index) & (right != ignore_index) & (down != ignore_index)
    bd = (edge & valid).float().unsqueeze(1)
    return bd


def _weighted_bce(bd_pre, target):
    n, c, h, w = bd_pre.size()
    log_p = bd_pre.permute(0, 2, 3, 1).contiguous().view(1, -1)
    target_t = target.view(1, -1).float()

    pos = target_t == 1
    neg = target_t == 0
    weight = torch.zeros_like(log_p)
    pos_num = pos.sum().clamp(min=1)
    neg_num = neg.sum().clamp(min=1)
    sum_num = pos_num + neg_num
    weight[pos] = neg_num * 1.0 / sum_num
    weight[neg] = pos_num * 1.0 / sum_num
    return F.binary_cross_entropy_with_logits(log_p, target_t, weight, reduction='mean')


class BoundaryLoss(nn.Module):
    def __init__(self, coeff_bce=10.0):
        super().__init__()
        self.coeff_bce = coeff_bce

    def forward(self, bd_logits, bd_gt):
        if bd_logits.shape[-2:] != bd_gt.shape[-2:]:
            bd_logits = F.interpolate(
                bd_logits, size=bd_gt.shape[-2:], mode='bilinear', align_corners=False)
        return self.coeff_bce * _weighted_bce(bd_logits, bd_gt)
