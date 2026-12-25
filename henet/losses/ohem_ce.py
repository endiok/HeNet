#!/usr/bin/env python
# -*- encoding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F


class OhemCELoss(nn.Module):
    def __init__(self, thresh=0.7, ignore_index=255, weight=None):
        super().__init__()
        self.thresh = float(-torch.log(torch.tensor(thresh, dtype=torch.float32)))
        self.ignore_index = ignore_index
        if weight is None:
            self.register_buffer('class_weight', None)
        else:
            self.register_buffer(
                'class_weight', torch.as_tensor(weight, dtype=torch.float32))

    def forward(self, logits, labels):
        w = None if self.class_weight is None else self.class_weight.to(logits.device)
        n_min = max(labels[labels != self.ignore_index].numel() // 16, 1)
        loss = F.cross_entropy(
            logits, labels, weight=w,
            ignore_index=self.ignore_index, reduction='none').view(-1)
        loss_hard = loss[loss > self.thresh]
        if loss_hard.numel() < n_min:
            loss_hard, _ = loss.topk(n_min)
        return torch.mean(loss_hard)
