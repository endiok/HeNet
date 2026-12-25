#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
HeNet = 细节分支 P + 语义分支 I
        + 边界融合（PagFM + BoundaryBranch=D + Bag + BoundaryLoss）
        + 多组注意力 GroupAttention（group6 可通行分组）

训练返回: logits, attn_maps, bd_logits, aux2, aux3, aux4, aux5_4
推理返回: (logits,) 或 pred
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dual_branch_backbone import (
    DetailBranch, SegmentBranch, SegmentHead,
    init_backbone_modules, load_pretrained_backbone,
)
from .group_attention import GroupAttention
from .boundary_modules import Bag, BoundaryBranch, BoundaryHead, PagFM


class HeNet(nn.Module):
    def __init__(self, n_classes=6, aux_mode='train', attn_size=(32, 32),
                 attn_canon_size=(64, 64), load_backbone_pretrain=True,
                 use_boundary=True):
        super().__init__()
        self.aux_mode = aux_mode
        self.n_classes = n_classes
        self.use_boundary = use_boundary

        # P / I 双分支
        self.detail = DetailBranch()      # P
        self.segment = SegmentBranch()    # I 多尺度

        # 边界融合：Pag + D + Bag
        self.pag = PagFM(in_channels=128, mid_channels=32)
        self.bd_branch = BoundaryBranch()
        self.bag = Bag(in_channels=128, out_channels=128)
        self.bd_head = BoundaryHead(in_chan=128, mid_chan=64, up_factor=8)

        # 多组注意力
        self.group_attn = GroupAttention(
            dim=128, num_groups=n_classes, attn_size=attn_size,
            canon_size=attn_canon_size)
        self.head = SegmentHead(128, 256, n_classes, up_factor=8, aux=False)

        if self.aux_mode == 'train':
            self.aux2 = SegmentHead(16, 128, n_classes, up_factor=4)
            self.aux3 = SegmentHead(32, 128, n_classes, up_factor=8)
            self.aux4 = SegmentHead(64, 128, n_classes, up_factor=16)
            self.aux5_4 = SegmentHead(128, 128, n_classes, up_factor=32)

        init_backbone_modules(self)
        if load_backbone_pretrain:
            # 仅加载 Detail/Segment 预训练；边界头与分组注意力随机初始化
            load_pretrained_backbone(self.detail, self.segment, bga=None)

    def forward(self, x):
        feat_p = self.detail(x)                                   # P: 1/8, 128
        feat2, feat3, feat4, feat5_4, feat_i = self.segment(x)    # I: feat_i 1/32, 128

        feat_i_up = F.interpolate(
            feat_i, size=feat_p.shape[2:], mode='bilinear', align_corners=False)
        feat_d = self.bd_branch(feat_p, feat3, feat4)             # D
        feat_pi = self.pag(feat_p, feat_i_up)                     # PagFM(P,I)
        feat_fuse = self.bag(feat_pi, feat_i_up, feat_d)          # Bag
        feat_ga, attn_maps = self.group_attn(feat_fuse)
        logits = self.head(feat_ga)
        bd_logits = self.bd_head(feat_d)

        if self.aux_mode == 'train':
            return (
                logits,
                attn_maps,
                bd_logits,
                self.aux2(feat2),
                self.aux3(feat3),
                self.aux4(feat4),
                self.aux5_4(feat5_4),
            )
        if self.aux_mode == 'eval':
            return logits,
        if self.aux_mode == 'pred':
            return logits.argmax(dim=1)
        raise NotImplementedError(self.aux_mode)

    def get_params(self):
        def collect(mod, wd, nowd):
            for p in mod.parameters():
                # 0 维标量（如 GA logit_scale）和 1 维 BN/bias 不加 weight decay
                if p.dim() <= 1:
                    nowd.append(p)
                elif p.dim() == 4 or p.dim() == 2:
                    wd.append(p)
                else:
                    raise RuntimeError(
                        f'未分组参数 dim={p.dim()} shape={tuple(p.shape)}')

        wd, nowd, lr_wd, lr_nowd = [], [], [], []
        head_names = (
            'head', 'group_attn', 'pag', 'bag', 'bd_branch', 'bd_head',
        )
        for name, child in self.named_children():
            if name in head_names or name.startswith('aux'):
                collect(child, lr_wd, lr_nowd)
            else:
                collect(child, wd, nowd)
        collected = {id(p) for p in wd + nowd + lr_wd + lr_nowd}
        missing = [n for n, p in self.named_parameters() if id(p) not in collected]
        if missing:
            raise RuntimeError('优化器漏参: ' + ', '.join(missing))
        return wd, nowd, lr_wd, lr_nowd


def build_henet(n_classes=6, aux_mode='train', **kwargs):
    return HeNet(n_classes=n_classes, aux_mode=aux_mode, **kwargs)
