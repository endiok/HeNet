#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
单图推理可视化。
用法（在 HeNet 根目录）:
  python tools/demo.py --config configs/henet_rellis_rugd_group6.py --weight-path res/henet_rellis_rugd_group6/model_final.pth
"""
import argparse
import math
import os.path as osp
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from henet.data import ToTensor, get_label_scheme
from henet.models import build_henet
from henet.utils import set_cfg_from_file

torch.set_grad_enabled(False)


def imread_unicode(path: str):
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f'无法读取图片: {path}')
    return img


def load_weights(net, weight_path: str):
    state = torch.load(weight_path, map_location='cpu', weights_only=False)
    if isinstance(state, dict) and 'model' in state:
        state = state['model']
    ckpt_n = None
    for key, val in state.items():
        if key.endswith('head.conv_out.1.weight'):
            ckpt_n = int(val.shape[0])
            break
    if ckpt_n is not None and ckpt_n != int(net.n_classes):
        raise RuntimeError(
            f'权重是 {ckpt_n} 类，当前网络是 {net.n_classes} 类。'
            f'请使用 group6 配置，例如 configs/henet_rellis_rugd_group6.py。'
        )
    missing, unexpected = net.load_state_dict(state, strict=False)
    print(f'load ok; missing={len(missing)} unexpected={len(unexpected)}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/henet_rellis_rugd_group6.py')
    ap.add_argument('--weight-path', required=True)
    ap.add_argument('--img-path', default='frame.jpg')
    ap.add_argument('--out-dir', default='./res/demo')
    ap.add_argument('--alpha', type=float, default=0.55)
    args = ap.parse_args()

    def _resolve(path):
        return path if osp.isabs(path) else osp.join(ROOT, path)

    cfg_path = _resolve(args.config)
    cfg = set_cfg_from_file(cfg_path)
    label_mode = cfg.get('label_mode', 'group6')
    scheme = get_label_scheme(label_mode)
    names, palette = scheme['names'], scheme['palette']

    def colorize(p):
        return palette[np.clip(p, 0, len(palette) - 1)][:, :, ::-1]

    def legend_bar(width, n_cats):
        legend = np.full((40, width, 3), 30, dtype=np.uint8)
        cell = max(width // n_cats, 1)
        for i, name in enumerate(names):
            x0 = i * cell
            cv2.rectangle(legend, (x0 + 2, 4), (x0 + 18, 20),
                          tuple(int(c) for c in palette[i][::-1]), -1)
            cv2.putText(legend, name, (x0 + 22, 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (240, 240, 240), 1, cv2.LINE_AA)
        return legend

    out_dir = Path(_resolve(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    img_path = _resolve(args.img_path)
    weight_path = _resolve(args.weight_path)

    net = build_henet(
        n_classes=cfg.n_cats, aux_mode='eval',
        attn_size=tuple(cfg.attn_size),
        attn_canon_size=tuple(cfg.get('attn_canon_size', (64, 64))),
        load_backbone_pretrain=False,
    )
    load_weights(net, weight_path)
    net.eval().cuda()

    im_bgr = imread_unicode(img_path)
    im_rgb = im_bgr[:, :, ::-1]
    ten = ToTensor(cfg.img_mean, cfg.img_std)(dict(im=im_rgb.copy(), lb=None))['im']
    ten = ten.unsqueeze(0).cuda()
    org_size = ten.shape[2:]
    new_size = [math.ceil(el / 32) * 32 for el in org_size]
    ten_in = F.interpolate(ten, size=new_size, mode='bilinear', align_corners=False)
    logits = net(ten_in)[0]
    logits = F.interpolate(logits, size=org_size, mode='bilinear', align_corners=False)
    if not torch.isfinite(logits).all():
        raise RuntimeError(
            '模型输出含 NaN/Inf，结果会显示成全黑背景。'
            '这通常是训练中 BatchNorm 滑动统计量损坏，请改用更早的正常 checkpoint。'
        )
    pred = logits.argmax(dim=1).squeeze().cpu().numpy().astype(np.int32)

    stem = Path(img_path).stem
    color_bgr = colorize(pred)
    overlay = cv2.addWeighted(im_bgr, 1 - args.alpha, color_bgr, args.alpha, 0)
    row = np.hstack([im_bgr, color_bgr, overlay])
    panel = np.vstack([row, legend_bar(row.shape[1], cfg.n_cats)])
    out_path = out_dir / f'{stem}_henet_{label_mode}.png'

    cv2.imencode('.png', panel)[1].tofile(str(out_path))
    print(f'saved {out_path}  label_mode={label_mode}')
    print('classes:', ', '.join(f'{i}:{n}' for i, n in enumerate(names)))


if __name__ == '__main__':
    main()
