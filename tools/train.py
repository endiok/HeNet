#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
HeNet 单卡训练（Windows 友好，无 DDP）。
用法（在 HeNet 根目录）:
  python tools/train.py --config configs/henet_rellis_group6.py
  python tools/train.py --config configs/henet_rellis_rugd_group6.py
  python tools/train.py --config configs/henet_rellis_group6_smoke.py
  python tools/train.py --resume res/henet_rellis_group6/ckpt_iter_5000.pth
"""
import argparse
import logging
import os
import os.path as osp
import random
import sys
import time

import torch
import torch.cuda.amp as amp
from torch.utils.data import DataLoader

ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from henet.data import RellisGroupDataset, TransformationTrain, get_label_scheme
from henet.losses import BoundaryLoss, GroupAttLoss, OhemCELoss, labels_to_boundary
from henet.models import build_henet
from henet.utils import WarmupPolyLrScheduler, set_cfg_from_file, setup_logger


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/henet_rellis_rugd_group6.py')
    ap.add_argument('--max-iter', type=int, default=None)
    ap.add_argument('--resume', type=str, default=None)
    ap.add_argument('--log-interval', type=int, default=50)
    ap.add_argument('--save-interval', type=int, default=5000)
    return ap.parse_args()


def _resolve(path):
    if path is None:
        return path
    return path if osp.isabs(path) else osp.join(ROOT, path)


def _nonfinite_names(state):
    bad = []
    for name, val in state.items():
        if torch.is_tensor(val) and val.is_floating_point() and (not torch.isfinite(val).all()):
            bad.append(name)
    return bad


def _assert_finite_state(net, where):
    bad = _nonfinite_names(net.state_dict())
    if bad:
        preview = ', '.join(bad[:8])
        more = '' if len(bad) <= 8 else f' 等 {len(bad)} 项'
        raise RuntimeError(
            f'{where} 出现非有限权重/BN 统计量: {preview}{more}。'
            f'请改用更早的正常 checkpoint，不要拿这份权重做 demo。'
        )


def _as_hw_list(values, default):
    if not values:
        values = default
    out = []
    for item in values:
        if isinstance(item, (int, float)):
            h = w = int(item)
        else:
            h, w = int(item[0]), int(item[1])
        if h % 32 != 0 or w % 32 != 0:
            raise ValueError(f'尺寸 {(h, w)} 必须是 32 的倍数')
        out.append((h, w))
    return out


def _bn_var_max(net):
    max_var = 0.0
    max_name = ''
    for name, module in net.named_modules():
        if isinstance(module, torch.nn.BatchNorm2d) and module.running_var is not None:
            cur = float(module.running_var.detach().max())
            if cur > max_var:
                max_var = cur
                max_name = name
    return max_var, max_name


def _assert_bn_var(net, limit, where):
    max_var, max_name = _bn_var_max(net)
    if max_var > float(limit):
        raise RuntimeError(
            f'{where} BatchNorm 滑动方差过大: {max_name} max={max_var:.1f} '
            f'> {float(limit):.1f}。请停止并检查 GA / 学习率，不要继续保存权重。'
        )
    return max_var, max_name


def _assert_eval_finite(net, img_mean, img_std, sizes):
    was_training = net.training
    net.eval()
    mean = torch.as_tensor(img_mean, device='cuda', dtype=torch.float32)[None, :, None, None]
    std = torch.as_tensor(img_std, device='cuda', dtype=torch.float32)[None, :, None, None]
    with torch.no_grad():
        for h, w in sizes:
            dummy = torch.zeros(2, 3, h, w, device='cuda')
            dummy = (dummy - mean) / std
            logits = net(dummy)[0]
            if not torch.isfinite(logits).all():
                if was_training:
                    net.train()
                raise RuntimeError(
                    f'eval 模式在 {h}x{w} 输出含 NaN/Inf。'
                    '常见原因是 BatchNorm 滑动统计量已损坏，'
                    '训练 loss 仍可能看起来正常。请改用更早的正常 checkpoint。'
                )
    if was_training:
        net.train()


def main():
    args = parse_args()
    cfg_path = _resolve(args.config)
    cfg = set_cfg_from_file(cfg_path)
    if args.max_iter is not None:
        cfg.max_iter = args.max_iter

    cfg.im_root = _resolve(cfg.im_root)
    cfg.train_im_anns = _resolve(cfg.train_im_anns)
    cfg.val_im_anns = _resolve(cfg.val_im_anns)
    respth = _resolve(cfg.respth)
    os.makedirs(respth, exist_ok=True)
    setup_logger('henet-rellis-group6', respth)
    logger = logging.getLogger()
    logger.info(f'config={cfg_path} max_iter={cfg.max_iter} n_cats={cfg.n_cats}')
    logger.info(f'im_root={cfg.im_root}')
    logger.info(f'train_list={cfg.train_im_anns}')

    if not osp.isdir(cfg.im_root):
        raise FileNotFoundError(
            f'数据目录不存在: {cfg.im_root}\n'
            f'应指向项目根 datasets/（配置默认 ../../datasets）。'
            f'可运行: python tools/prepare_data.py 以及 python tools/prepare_rugd.py'
        )

    label_mode = cfg.get('label_mode', 'group6')
    scheme_n = get_label_scheme(label_mode)['n_cats']
    if int(cfg.n_cats) != int(scheme_n):
        raise ValueError(
            f'n_cats={cfg.n_cats} 与 label_mode={label_mode} 的类数 {scheme_n} 不一致')

    cropsizes = _as_hw_list(cfg.get('cropsizes', None), [cfg.cropsize])
    eval_check_sizes = _as_hw_list(
        cfg.get('eval_check_sizes', None), [(512, 512), (768, 768), (1024, 1024)])
    bn_var_max = float(cfg.get('bn_var_max', 1e6))
    trans = TransformationTrain(cfg.scales, cropsizes[0], cfg.img_mean, cfg.img_std)
    ds = RellisGroupDataset(
        cfg.im_root, cfg.train_im_anns, trans_func=trans, mode='train',
        label_mode=label_mode,
    )
    assert len(ds) > 0, f'训练集为空: {cfg.train_im_anns}'
    dl = DataLoader(
        ds, batch_size=cfg.ims_per_gpu, shuffle=True, drop_last=True,
        num_workers=0, pin_memory=True,
    )
    logger.info(
        f'train images={len(ds)} batch={cfg.ims_per_gpu} '
        f'label_mode={label_mode} n_cats={cfg.n_cats} '
        f'scales={list(cfg.scales)} cropsizes={cropsizes}'
    )

    net = build_henet(
        n_classes=cfg.n_cats,
        aux_mode='train',
        attn_size=tuple(cfg.attn_size),
        attn_canon_size=tuple(cfg.get('attn_canon_size', (64, 64))),
        load_backbone_pretrain=cfg.get('load_backbone_pretrain', True),
    )
    net.cuda().train()

    class_weights = cfg.get('class_weights', None)
    criteria_pre = OhemCELoss(0.7, ds.lb_ignore, weight=class_weights)
    criteria_aux = [
        OhemCELoss(0.7, ds.lb_ignore, weight=class_weights)
        for _ in range(cfg.num_aux_heads)
    ]
    criteria_ga = GroupAttLoss(ignore_index=ds.lb_ignore, loss_weight=cfg.ga_loss_weight)
    criteria_bd = BoundaryLoss(coeff_bce=cfg.get('bd_loss_coeff', 10.0))

    wd, nowd, lr_wd, lr_nowd = net.get_params()
    n_opt = sum(len(g) for g in (wd, nowd, lr_wd, lr_nowd))
    n_all = sum(1 for _ in net.parameters())
    if n_opt != n_all:
        raise RuntimeError(f'优化器参数组不完整: grouped={n_opt} model={n_all}')
    logger.info(f'optim groups wd={len(wd)} nowd={len(nowd)} lr_wd={len(lr_wd)} lr_nowd={len(lr_nowd)}')
    optim = torch.optim.SGD(
        [
            {'params': wd},
            {'params': nowd, 'weight_decay': 0},
            {'params': lr_wd, 'lr': cfg.lr_start * 10},
            {'params': lr_nowd, 'weight_decay': 0, 'lr': cfg.lr_start * 10},
        ],
        lr=cfg.lr_start, momentum=0.9, weight_decay=cfg.weight_decay,
    )
    scaler = amp.GradScaler(enabled=cfg.use_fp16)

    start_it = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location='cpu', weights_only=False)
        net.load_state_dict(ckpt['model'])
        optim.load_state_dict(ckpt['optim'])
        scaler.load_state_dict(ckpt['scaler'])
        start_it = int(ckpt.get('iter', 0))
        logger.info(f'resume from {args.resume} @ iter {start_it}')

    lr_schdr = WarmupPolyLrScheduler(
        optim, power=0.9, max_iter=cfg.max_iter,
        warmup_iter=min(cfg.warmup_iters, max(cfg.max_iter // 10, 1)),
        warmup_ratio=0.1, warmup='exp', last_epoch=start_it - 1,
    )

    it = start_it
    data_iter = iter(dl)
    t0 = time.time()
    while it < cfg.max_iter:
        trans.set_cropsize(random.choice(cropsizes))
        try:
            im, lb = next(data_iter)
        except StopIteration:
            data_iter = iter(dl)
            im, lb = next(data_iter)

        im = im.cuda(non_blocking=True)
        lb = lb.cuda(non_blocking=True).squeeze(1)

        optim.zero_grad(set_to_none=True)
        with amp.autocast(enabled=cfg.use_fp16):
            logits, attn_maps, bd_logits, *logits_aux = net(im)
            loss_pre = criteria_pre(logits, lb)
            loss_ga = criteria_ga(attn_maps, lb)
            bd_gt = labels_to_boundary(lb, ignore_index=ds.lb_ignore)
            loss_bd = criteria_bd(bd_logits, bd_gt)
            loss_aux = [c(a, lb) for c, a in zip(criteria_aux, logits_aux)]
            loss = loss_pre + loss_ga + loss_bd + sum(loss_aux)

        if (not torch.isfinite(loss)) or (not torch.isfinite(logits).all()):
            raise RuntimeError(
                f'iter {it + 1}: loss/logits 非有限值 '
                f'(loss={loss.detach().float().item() if torch.isfinite(loss) else "nan/inf"})。'
                f'已停止训练，避免把损坏的 BN 统计量存进最终权重。'
            )

        scaler.scale(loss).backward()
        scaler.step(optim)
        scaler.update()
        lr_schdr.step()
        it += 1

        if it % args.log_interval == 0 or it == start_it + 1:
            _assert_finite_state(net, f'iter {it}')
            bn_var, bn_name = _assert_bn_var(net, bn_var_max, f'iter {it}')
            lr = sum(lr_schdr.get_lr()) / len(lr_schdr.get_lr())
            done = max(it - start_it, 1)
            speed = done / max(time.time() - t0, 1e-6)
            eta_h = (cfg.max_iter - it) / max(speed, 1e-6) / 3600
            logger.info(
                f'iter {it}/{cfg.max_iter}  loss={loss.item():.4f}  '
                f'pre={loss_pre.item():.4f}  ga={loss_ga.item():.4f}  '
                f'bd={loss_bd.item():.4f}  '
                f'lr={lr:.6f}  scale={float(scaler.get_scale()):.1f}  '
                f'bn_var={bn_var:.1f}  crop={tuple(im.shape[-2:])}  '
                f'{speed:.2f} it/s  ETA={eta_h:.1f}h'
            )

        if it % args.save_interval == 0:
            _assert_finite_state(net, f'iter {it} save')
            _assert_bn_var(net, bn_var_max, f'iter {it} save')
            _assert_eval_finite(net, cfg.img_mean, cfg.img_std, eval_check_sizes)
            ckpt_path = osp.join(respth, f'ckpt_iter_{it}.pth')
            torch.save({
                'iter': it,
                'model': net.state_dict(),
                'optim': optim.state_dict(),
                'scaler': scaler.state_dict(),
            }, ckpt_path)
            logger.info(f'saved {ckpt_path}')

    _assert_finite_state(net, 'final')
    _assert_bn_var(net, bn_var_max, 'final')
    _assert_eval_finite(net, cfg.img_mean, cfg.img_std, eval_check_sizes)
    final_path = osp.join(respth, 'model_final.pth')
    torch.save(net.state_dict(), final_path)
    torch.save({
        'iter': it,
        'model': net.state_dict(),
        'optim': optim.state_dict(),
        'scaler': scaler.state_dict(),
    }, osp.join(respth, 'ckpt_final.pth'))
    logger.info(f'saved {final_path}')
    logger.info('HeNet TRAIN DONE')


if __name__ == '__main__':
    main()
