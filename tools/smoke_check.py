#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""不依赖数据：检查 HeNet forward / 参数量 / 损失连通（group6）。"""
import os.path as osp
import sys

import torch

ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from henet.losses import BoundaryLoss, GroupAttLoss, OhemCELoss, labels_to_boundary
from henet.models import build_henet


def _check_once(net, crit, ga, bd_loss, device, n_classes, hw, train=True):
    h, w = hw
    if train:
        net.train()
    else:
        net.eval()
    x = torch.randn(2, 3, h, w, device=device)
    lb = torch.randint(0, n_classes, (2, h, w), device=device)
    lb[:, :10, :10] = 255
    if train:
        logits, attn, bd, *aux = net(x)
        print(
            f'train {h}x{w} logits', tuple(logits.shape),
            'attn', tuple(attn.shape),
            'attn_range',
            (round(float(attn.min()), 3), round(float(attn.max()), 3)),
        )
        bd_gt = labels_to_boundary(lb, 255)
        loss = crit(logits, lb) + ga(attn, lb) + bd_loss(bd, bd_gt) + sum(
            crit(a, lb) for a in aux)
        loss.backward()
        net.zero_grad(set_to_none=True)
        print(f'train {h}x{w} loss={loss.item():.4f}  backward ok')
    else:
        with torch.no_grad():
            logits = net(x)[0]
        if not torch.isfinite(logits).all():
            raise RuntimeError(f'eval {h}x{w} 输出非有限值')
        print(f'eval {h}x{w} logits', tuple(logits.shape), 'finite ok')


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    n_classes = 6
    net = build_henet(
        n_classes=n_classes, aux_mode='train',
        attn_size=(32, 32), attn_canon_size=(64, 64),
        load_backbone_pretrain=False)
    net.to(device).train()
    n_params = sum(p.numel() for p in net.parameters()) / 1e6
    print(f'HeNet params: {n_params:.2f}M  device={device} n_classes={n_classes}')

    wd, nowd, lr_wd, lr_nowd = net.get_params()
    grouped = wd + nowd + lr_wd + lr_nowd
    if len(grouped) != sum(1 for _ in net.parameters()):
        raise RuntimeError('get_params 漏掉了部分参数')
    if not any(p is net.group_attn.logit_scale for p in lr_nowd):
        raise RuntimeError('logit_scale 未进入头部无 weight decay 参数组')
    scale_before = float(net.group_attn.logit_scale.detach())

    w = None
    crit = OhemCELoss(0.7, 255, weight=w).to(device)
    ga = GroupAttLoss(255, 0.5)
    bd_loss = BoundaryLoss(10.0)

    for hw in ((384, 384), (512, 512), (640, 640)):
        _check_once(net, crit, ga, bd_loss, device, n_classes, hw, train=True)

    # 再反传一次并走优化器，确认 logit_scale 真的会被更新
    net.train()
    x = torch.randn(2, 3, 512, 512, device=device)
    lb = torch.randint(0, n_classes, (2, 512, 512), device=device)
    logits, attn, bd, *aux = net(x)
    loss = crit(logits, lb) + ga(attn, lb) + bd_loss(bd, labels_to_boundary(lb, 255))
    loss = loss + sum(crit(a, lb) for a in aux)
    loss.backward()
    if net.group_attn.logit_scale.grad is None:
        raise RuntimeError('logit_scale 没有梯度')
    optim = torch.optim.SGD(lr_nowd, lr=0.1, momentum=0.0)
    optim.step()
    scale_after = float(net.group_attn.logit_scale.detach())
    if abs(scale_after - scale_before) < 1e-12:
        raise RuntimeError('logit_scale 优化后没有变化')
    print(f'logit_scale {scale_before:.6f} -> {scale_after:.6f}  grad ok')

    net_eval = build_henet(
        n_classes=n_classes, aux_mode='eval',
        attn_size=(32, 32), attn_canon_size=(64, 64),
        load_backbone_pretrain=False)
    net_eval.to(device).eval()
    for hw in ((512, 512), (768, 1024), (1024, 1024)):
        _check_once(net_eval, crit, ga, bd_loss, device, n_classes, hw, train=False)

    print('SMOKE CHECK PASS')


if __name__ == '__main__':
    main()
