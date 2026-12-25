#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
多检查点分割评估：mIoU / mAcc / aAcc，并按类、RELLIS、RUGD 拆开。

在 HeNet 根目录运行:
  python tools/eval.py --config configs/henet_rellis_rugd_group6.py ^
      --weights res/henet_rellis_rugd_group6_10000_resrobust/ckpt_iter_40000.pth

  python tools/eval.py --config configs/henet_rellis_rugd_group6.py ^
      --weight-dir res/henet_rellis_rugd_group6_10000_resrobust --split val

  python tools/eval.py --config configs/henet_rellis_rugd_group6.py ^
      --weights ckpt_a.pth ckpt_b.pth --split test --max-samples 20
"""
import argparse
import csv
import math
import os.path as osp
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from henet.data import (
    IGNORE_LABEL, RellisGroupDataset, TransformationVal, get_label_scheme,
)
from henet.data.rellis_group import decode_group_label
from henet.models import build_henet
from henet.utils import set_cfg_from_file

torch.set_grad_enabled(False)


def _resolve(path):
    if path is None:
        return path
    return path if osp.isabs(path) else osp.join(ROOT, path)


def _iter_from_name(path):
    name = Path(path).name
    m = re.search(r'ckpt_iter_(\d+)\.pth$', name)
    if m:
        return int(m.group(1))
    if name == 'ckpt_final.pth':
        return 10 ** 12
    if name == 'model_final.pth':
        return 10 ** 12 + 1
    return 10 ** 12 + 2


def collect_weights(weight_list, weight_dir):
    paths = []
    for item in weight_list or []:
        p = Path(_resolve(item))
        if not p.exists():
            raise FileNotFoundError(f'权重不存在: {p}')
        paths.append(p)
    if weight_dir:
        d = Path(_resolve(weight_dir))
        if not d.is_dir():
            raise FileNotFoundError(f'权重目录不存在: {d}')
        found = sorted(d.glob('ckpt_iter_*.pth'), key=_iter_from_name)
        if not found:
            for name in ('ckpt_final.pth', 'model_final.pth'):
                cand = d / name
                if cand.exists():
                    found.append(cand)
        paths.extend(found)
    uniq = []
    seen = set()
    for p in paths:
        key = str(p.resolve())
        if key not in seen:
            seen.add(key)
            uniq.append(p)
    if not uniq:
        raise ValueError('请用 --weights 或 --weight-dir 指定至少一份权重')
    return uniq


def load_weights(net, weight_path):
    state = torch.load(str(weight_path), map_location='cpu', weights_only=False)
    if isinstance(state, dict) and 'model' in state:
        state = state['model']
    ckpt_n = None
    for key, val in state.items():
        if key.endswith('head.conv_out.1.weight'):
            ckpt_n = int(val.shape[0])
            break
    if ckpt_n is not None and ckpt_n != int(net.n_classes):
        raise RuntimeError(
            f'{weight_path} 是 {ckpt_n} 类，当前配置是 {net.n_classes} 类'
        )
    missing, unexpected = net.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(
            f'{weight_path} 与当前结构不匹配，缺少 {len(missing)} 个参数，'
            f'例如: {missing[:5]}'
        )
    return len(unexpected)


def split_ann_path(cfg, split, ann_override):
    if ann_override:
        return _resolve(ann_override)
    if split == 'train':
        return _resolve(cfg.train_im_anns)
    if split == 'val':
        return _resolve(cfg.val_im_anns)
    val_path = Path(_resolve(cfg.val_im_anns))
    test_path = val_path.with_name('test.txt')
    if not test_path.exists():
        raise FileNotFoundError(f'找不到测试列表: {test_path}')
    return str(test_path)


def source_of(img_path):
    text = str(img_path).replace('\\', '/')
    if '/RUGD/' in text or text.startswith('RUGD/'):
        return 'rugd'
    return 'rellis'


class ConfusionMeter:
    def __init__(self, n_classes):
        self.n_classes = n_classes
        self.hist = np.zeros((n_classes, n_classes), dtype=np.int64)

    def update(self, pred, label):
        valid = label != IGNORE_LABEL
        if not np.any(valid):
            return
        pred = pred[valid].astype(np.int64)
        label = label[valid].astype(np.int64)
        keep = (label >= 0) & (label < self.n_classes) & (pred >= 0) & (pred < self.n_classes)
        if not np.any(keep):
            return
        idx = self.n_classes * label[keep] + pred[keep]
        self.hist += np.bincount(idx, minlength=self.n_classes ** 2).reshape(
            self.n_classes, self.n_classes
        )

    def scores(self):
        hist = self.hist.astype(np.float64)
        tp = np.diag(hist)
        gt = hist.sum(axis=1)
        pred = hist.sum(axis=0)
        union = gt + pred - tp
        iou = np.divide(tp, union, out=np.full_like(tp, np.nan), where=union > 0)
        acc = np.divide(tp, gt, out=np.full_like(tp, np.nan), where=gt > 0)
        total = hist.sum()
        aacc = float(tp.sum() / total) if total > 0 else float('nan')
        return dict(
            miou=float(np.nanmean(iou)) if np.any(~np.isnan(iou)) else float('nan'),
            macc=float(np.nanmean(acc)) if np.any(~np.isnan(acc)) else float('nan'),
            aacc=aacc,
            iou=iou,
            acc=acc,
            pixels=int(total),
        )


def infer_one(net, image, img_mean, img_std, device, use_fp16, infer_size):
    rgb = image[:, :, ::-1].copy()
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1).astype(np.float32)).div_(255.0)
    mean = torch.as_tensor(img_mean, dtype=tensor.dtype)[:, None, None]
    std = torch.as_tensor(img_std, dtype=tensor.dtype)[:, None, None]
    tensor = tensor.sub_(mean).div_(std).unsqueeze(0).to(device, non_blocking=True)

    org_size = tensor.shape[2:]
    if infer_size is not None:
        work = F.interpolate(tensor, size=infer_size, mode='bilinear', align_corners=False)
    else:
        work = tensor
    pad_h = math.ceil(work.shape[2] / 32) * 32
    pad_w = math.ceil(work.shape[3] / 32) * 32
    if (pad_h, pad_w) != tuple(work.shape[2:]):
        work = F.interpolate(work, size=(pad_h, pad_w), mode='bilinear', align_corners=False)

    with torch.cuda.amp.autocast(enabled=use_fp16):
        logits = net(work)[0]
    logits = F.interpolate(logits.float(), size=org_size, mode='bilinear', align_corners=False)
    if not torch.isfinite(logits).all():
        raise RuntimeError('模型输出含 NaN/Inf')
    return logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.int32)


def evaluate_weight(net, weight_path, dataset, cfg, device, use_fp16, infer_size,
                    log_interval):
    unexpected = load_weights(net, weight_path)
    net.eval()
    n_classes = dataset.n_classes
    meters = {
        'all': ConfusionMeter(n_classes),
        'rellis': ConfusionMeter(n_classes),
        'rugd': ConfusionMeter(n_classes),
    }
    t0 = time.time()
    n = len(dataset)
    for i in range(n):
        img_path = dataset.img_paths[i]
        image = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f'无法读取图片: {img_path}')
        lb_raw = cv2.imdecode(np.fromfile(dataset.lb_paths[i], dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if lb_raw is None:
            raise FileNotFoundError(f'无法读取标签: {dataset.lb_paths[i]}')
        label = decode_group_label(lb_raw, dataset.lb_map, dataset.rugd_lb_map)
        pred = infer_one(
            net, image, cfg.img_mean, cfg.img_std, device, use_fp16, infer_size,
        )
        if pred.shape != label.shape:
            pred = cv2.resize(pred, (label.shape[1], label.shape[0]), interpolation=cv2.INTER_NEAREST)
        meters['all'].update(pred, label)
        meters[source_of(img_path)].update(pred, label)
        done = i + 1
        if done % log_interval == 0 or done == n:
            speed = done / max(time.time() - t0, 1e-6)
            eta = (n - done) / max(speed, 1e-6)
            print(
                f'  [{done}/{n}] {speed:.2f} img/s  ETA={eta/60:.1f} min',
                flush=True,
            )
    scores = {k: v.scores() for k, v in meters.items()}
    scores['seconds'] = time.time() - t0
    scores['unexpected'] = unexpected
    return scores


def _fmt_pct(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return '  nan'
    return f'{100.0 * x:6.2f}'


def print_one(weight_path, names, scores):
    all_s = scores['all']
    print(f'\n=== {weight_path} ===')
    print(
        f"all    mIoU={_fmt_pct(all_s['miou'])}  "
        f"mAcc={_fmt_pct(all_s['macc'])}  "
        f"aAcc={_fmt_pct(all_s['aacc'])}  "
        f"n_pix={all_s['pixels']}"
    )
    for src in ('rellis', 'rugd'):
        s = scores[src]
        if s['pixels'] == 0:
            continue
        print(
            f"{src:<6} mIoU={_fmt_pct(s['miou'])}  "
            f"mAcc={_fmt_pct(s['macc'])}  "
            f"aAcc={_fmt_pct(s['aacc'])}"
        )
    print('per-class IoU / Acc:')
    for i, name in enumerate(names):
        print(
            f"  {i}:{name:<12} IoU={_fmt_pct(all_s['iou'][i])}  "
            f"Acc={_fmt_pct(all_s['acc'][i])}"
        )


def write_csv(path, rows, names):
    fieldnames = [
        'weight', 'split', 'n_images', 'mIoU', 'mAcc', 'aAcc',
        'rellis_mIoU', 'rugd_mIoU', 'seconds',
    ]
    for name in names:
        fieldnames.append(f'IoU_{name}')
        fieldnames.append(f'Acc_{name}')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as fw:
        writer = csv.DictWriter(fw, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_args():
    ap = argparse.ArgumentParser(description='评估一份或多份 HeNet 权重的分割分数')
    ap.add_argument('--config', default='configs/henet_rellis_rugd_group6.py')
    ap.add_argument('--weights', nargs='*', default=[], help='一份或多份 .pth')
    ap.add_argument('--weight-dir', default=None, help='目录内全部 ckpt_iter_*.pth')
    ap.add_argument('--split', choices=('val', 'test', 'train'), default='val')
    ap.add_argument('--ann', default=None, help='自定义列表，覆盖 --split')
    ap.add_argument('--max-samples', type=int, default=0, help='只评前 N 张，0 表示全部')
    ap.add_argument('--size', type=int, nargs=2, default=None, metavar=('H', 'W'),
                    help='可选，先缩放到 HxW 再推理；默认按原图尺寸')
    ap.add_argument('--fp16', action='store_true')
    ap.add_argument('--log-interval', type=int, default=50)
    ap.add_argument('--out', default=None, help='结果 CSV 路径')
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = set_cfg_from_file(_resolve(args.config))
    cfg.im_root = _resolve(cfg.im_root)
    label_mode = cfg.get('label_mode', 'group6')
    scheme = get_label_scheme(label_mode)
    names = scheme['names']
    if int(cfg.n_cats) != int(scheme['n_cats']):
        raise ValueError(f'n_cats={cfg.n_cats} 与 label_mode={label_mode} 不一致')

    weights = collect_weights(args.weights, args.weight_dir)
    ann_path = split_ann_path(cfg, args.split, args.ann)
    trans = TransformationVal(cfg.img_mean, cfg.img_std)
    dataset = RellisGroupDataset(
        cfg.im_root, ann_path, trans_func=trans, mode=args.split if not args.ann else 'val',
        label_mode=label_mode,
    )
    if args.max_samples and args.max_samples > 0:
        dataset.img_paths = dataset.img_paths[:args.max_samples]
        dataset.lb_paths = dataset.lb_paths[:args.max_samples]
        dataset.len = len(dataset.img_paths)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        print('警告: 未检测到 CUDA，将在 CPU 上评估，速度会很慢')
        args.fp16 = False

    net = build_henet(
        n_classes=cfg.n_cats,
        aux_mode='eval',
        attn_size=tuple(cfg.attn_size),
        attn_canon_size=tuple(cfg.get('attn_canon_size', (64, 64))),
        load_backbone_pretrain=False,
    )
    net.to(device)

    infer_size = tuple(args.size) if args.size else None
    print(f'config={_resolve(args.config)}')
    print(f'split={args.split}  list={ann_path}  images={len(dataset)}')
    print(f'label_mode={label_mode}  n_cats={cfg.n_cats}  device={device}  fp16={args.fp16}')
    print(f'infer_size={"original" if infer_size is None else infer_size}')
    print(f'weights={len(weights)}')

    rows = []
    ranking = []
    for wi, weight_path in enumerate(weights, 1):
        print(f'\n[{wi}/{len(weights)}] loading {weight_path}')
        scores = evaluate_weight(
            net, weight_path, dataset, cfg, device, args.fp16, infer_size,
            args.log_interval,
        )
        print_one(weight_path, names, scores)
        all_s = scores['all']
        row = {
            'weight': str(weight_path),
            'split': args.split,
            'n_images': len(dataset),
            'mIoU': f"{100.0 * all_s['miou']:.4f}",
            'mAcc': f"{100.0 * all_s['macc']:.4f}",
            'aAcc': f"{100.0 * all_s['aacc']:.4f}",
            'rellis_mIoU': f"{100.0 * scores['rellis']['miou']:.4f}" if scores['rellis']['pixels'] else '',
            'rugd_mIoU': f"{100.0 * scores['rugd']['miou']:.4f}" if scores['rugd']['pixels'] else '',
            'seconds': f"{scores['seconds']:.1f}",
        }
        for i, name in enumerate(names):
            row[f'IoU_{name}'] = f"{100.0 * all_s['iou'][i]:.4f}"
            row[f'Acc_{name}'] = f"{100.0 * all_s['acc'][i]:.4f}"
        rows.append(row)
        ranking.append((all_s['miou'], str(weight_path)))

    print('\n===== ranking by mIoU =====')
    for miou, path in sorted(ranking, key=lambda x: (-(x[0] if x[0] == x[0] else -1.0), x[1])):
        print(f'{_fmt_pct(miou)}  {path}')

    out_path = args.out
    if out_path is None:
        out_dir = Path(_resolve(cfg.respth))
        out_path = out_dir / f'eval_{args.split}.csv'
    else:
        out_path = Path(_resolve(out_path))
    write_csv(out_path, rows, names)
    print(f'\nsaved {out_path}')


if __name__ == '__main__':
    main()
