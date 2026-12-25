#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
HeNet 视频推理。
用法:
  python tools/demo_video.py --config configs/henet_rellis_rugd_group6.py \
      --weight-path res/henet_rellis_rugd_group6/model_final.pth --video-path demo.mp4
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


def _unwrap_state(weight_path: str):
    state = torch.load(weight_path, map_location='cpu', weights_only=False)
    if isinstance(state, dict) and 'model' in state:
        state = state['model']
    return state


def _ckpt_n_cats(state):
    for key, val in state.items():
        if key.endswith('head.conv_out.1.weight'):
            return int(val.shape[0])
    return None


def load_weights(net, weight_path: str):
    state = _unwrap_state(weight_path)
    ckpt_n = _ckpt_n_cats(state)
    if ckpt_n is not None and ckpt_n != int(net.n_classes):
        raise RuntimeError(
            f'权重是 {ckpt_n} 类，当前网络是 {net.n_classes} 类。'
            f'请使用 group6 配置，例如 configs/henet_rellis_rugd_group6.py。'
        )
    missing, unexpected = net.load_state_dict(state, strict=False)
    print(f'load ok; missing={len(missing)} unexpected={len(unexpected)}')


def predict_frame(net, im_bgr, mean, std, alpha, palette):
    im_rgb = im_bgr[:, :, ::-1]
    ten = ToTensor(mean, std)(dict(im=im_rgb.copy(), lb=None))['im']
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
    color_bgr = palette[np.clip(pred, 0, len(palette) - 1)][:, :, ::-1]
    overlay = cv2.addWeighted(im_bgr, 1 - alpha, color_bgr, alpha, 0)
    return color_bgr, overlay


def make_panel(im_bgr, color_bgr, overlay, mode, names, palette):
    if mode == 'overlay':
        row = overlay
    elif mode == 'mask':
        row = color_bgr
    else:
        row = np.hstack([im_bgr, color_bgr, overlay])
    legend = np.full((36, row.shape[1], 3), 30, dtype=np.uint8)
    cell = max(row.shape[1] // len(names), 1)
    for i, name in enumerate(names):
        x0 = i * cell
        cv2.rectangle(
            legend, (x0 + 2, 4), (x0 + 16, 20),
            tuple(int(c) for c in palette[i][::-1]), -1)
        cv2.putText(
            legend, name, (x0 + 20, 18), cv2.FONT_HERSHEY_SIMPLEX,
            0.4, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack([row, legend])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/henet_rellis_rugd_group6.py')
    ap.add_argument('--weight-path', required=True)
    ap.add_argument('--video-path', required=True)
    ap.add_argument('--out-dir', default='./res/demo_video')
    ap.add_argument('--alpha', type=float, default=0.55)
    ap.add_argument('--mode', default='overlay', choices=['overlay', 'side', 'mask'])
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--max-frames', type=int, default=0)
    args = ap.parse_args()

    def _resolve(path):
        return path if osp.isabs(path) else osp.join(ROOT, path)

    cfg = set_cfg_from_file(_resolve(args.config))
    label_mode = cfg.get('label_mode', 'group6')
    scheme = get_label_scheme(label_mode)
    names, palette = scheme['names'], scheme['palette']

    out_dir = Path(_resolve(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = _resolve(args.video_path)
    weight_path = _resolve(args.weight_path)
    print(f'label_mode={label_mode}')

    if not osp.isfile(video_path):
        raise FileNotFoundError(f'视频不存在: {video_path}')

    net = build_henet(
        n_classes=cfg.n_cats, aux_mode='eval',
        attn_size=tuple(cfg.attn_size),
        attn_canon_size=tuple(cfg.get('attn_canon_size', (64, 64))),
        load_backbone_pretrain=False,
    )
    load_weights(net, weight_path)
    net.eval().cuda()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f'无法打开视频: {video_path}')

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    print(f'video={video_path} fps={fps:.2f} frames≈{total} mode={args.mode}')

    writer = None
    out_path = out_dir / f'{Path(video_path).stem}_henet_{label_mode}.mp4'
    last_color = None
    idx = 0
    written = 0
    stride = max(args.stride, 1)
    print(f'out_fps={fps:.2f} (stride={stride})')

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if args.max_frames > 0 and written >= args.max_frames:
            break

        if idx % stride == 0 or last_color is None:
            last_color, _ = predict_frame(
                net, frame, cfg.img_mean, cfg.img_std, args.alpha, palette)

        overlay = cv2.addWeighted(frame, 1 - args.alpha, last_color, args.alpha, 0)
        panel = make_panel(frame, last_color, overlay, args.mode, names, palette)

        if writer is None:
            h, w = panel.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
            if not writer.isOpened():
                raise RuntimeError(f'无法创建输出视频: {out_path}')

        writer.write(panel)
        written += 1
        idx += 1
        if written % 50 == 0:
            print(f'  processed {written} frames...')

    cap.release()
    if writer is not None:
        writer.release()
    print(f'saved {out_path} ({written} frames)')
    print('classes:', ', '.join(f'{i}:{n}' for i, n in enumerate(names)))


if __name__ == '__main__':
    main()
