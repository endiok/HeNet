#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
根据公开 RUGD 划分生成 HeNet 训练列表，并写出 RELLIS+RUGD 混合列表。

用法（在 HeNet 根目录）:
  python tools/prepare_rugd.py
  python tools/prepare_rugd.py --datasets-root ../../datasets
"""
import argparse
import os
import os.path as osp

ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..'))

# 原公开划分里 train 与 test 有 8 张重名；测试集去掉这些样本，避免泄漏
TRAIN_TEST_OVERLAP_DROP_FROM_TEST = True


def _posix(path):
    return path.replace('\\', '/')


def _read_names(path):
    with open(path, 'r', encoding='utf-8') as f:
        return [ln.strip() for ln in f if ln.strip()]


def _write_pairs(out_path, pairs):
    os.makedirs(osp.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8', newline='\n') as f:
        for img_rel, lb_rel in pairs:
            f.write(f'{_posix(img_rel)},{_posix(lb_rel)}\n')


def _rugd_pair(seq, data_root):
    seq = seq.strip().replace('\\', '/')
    if seq.endswith('.png'):
        seq = seq[:-4]
    seq_dir, name = osp.split(seq)
    img_rel = f'RUGD/RUGD_frames-with-annotations/{seq_dir}/{name}.png'
    lb_rel = f'RUGD/RUGD_annotations/{seq_dir}/{name}.png'
    img_abs = osp.join(data_root, img_rel.replace('/', osp.sep))
    lb_abs = osp.join(data_root, lb_rel.replace('/', osp.sep))
    if not osp.isfile(img_abs):
        raise FileNotFoundError(f'缺少图像: {img_abs}')
    if not osp.isfile(lb_abs):
        raise FileNotFoundError(f'缺少标注: {lb_abs}')
    return img_rel, lb_rel


def _load_rellis_list(path):
    pairs = []
    with open(path, 'r', encoding='utf-8') as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            img_rel, lb_rel = ln.split(',', 1)
            pairs.append((img_rel.strip(), lb_rel.strip()))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets-root', default='../../datasets')
    ap.add_argument(
        '--split-dir',
        default=osp.join(ROOT, 'datasets', 'rugd', 'splits'),
        help='含 train_ours.txt / val_ours.txt / test_ours.txt 的目录',
    )
    args = ap.parse_args()

    data_root = args.datasets_root
    if not osp.isabs(data_root):
        data_root = osp.abspath(osp.join(ROOT, data_root))

    frames = osp.join(data_root, 'RUGD', 'RUGD_frames-with-annotations')
    anns = osp.join(data_root, 'RUGD', 'RUGD_annotations')
    cmap = osp.join(anns, 'RUGD_annotation-colormap.txt')
    for p in (frames, anns, cmap):
        if not osp.exists(p):
            raise FileNotFoundError(f'缺少 RUGD 数据: {p}')

    split_dir = args.split_dir
    train_names = _read_names(osp.join(split_dir, 'train_ours.txt'))
    val_names = _read_names(osp.join(split_dir, 'val_ours.txt'))
    test_names = _read_names(osp.join(split_dir, 'test_ours.txt'))

    train_set, val_set, test_set = set(train_names), set(val_names), set(test_names)
    overlap_tt = sorted(train_set & test_set)
    overlap_tv = sorted(train_set & val_set)
    overlap_vt = sorted(val_set & test_set)
    if overlap_tv or overlap_vt:
        raise RuntimeError(
            f'划分互相泄漏: train∩val={overlap_tv} val∩test={overlap_vt}')
    if overlap_tt and TRAIN_TEST_OVERLAP_DROP_FROM_TEST:
        test_names = [n for n in test_names if n not in train_set]
        print(f'[fix] 从 test 去掉与 train 重复的 {len(overlap_tt)} 张: {overlap_tt}')

    rugd_dir = osp.join(ROOT, 'datasets', 'rugd')
    splits = {
        'train': train_names,
        'val': val_names,
        'test': test_names,
    }
    rugd_pairs = {}
    for split, names in splits.items():
        pairs = [_rugd_pair(n, data_root) for n in names]
        rugd_pairs[split] = pairs
        out = osp.join(rugd_dir, f'{split}.txt')
        _write_pairs(out, pairs)
        print(f'[rugd] {split}: {len(pairs)} -> {out}')

    rellis_dir = osp.join(ROOT, 'datasets', 'rellis_full')
    mixed_dir = osp.join(ROOT, 'datasets', 'rellis_rugd')
    for split in ('train', 'val', 'test'):
        rellis_pairs = _load_rellis_list(osp.join(rellis_dir, f'{split}.txt'))
        mixed = rellis_pairs + rugd_pairs[split]
        out = osp.join(mixed_dir, f'{split}.txt')
        _write_pairs(out, mixed)
        print(
            f'[mixed] {split}: rellis={len(rellis_pairs)} + '
            f'rugd={len(rugd_pairs[split])} = {len(mixed)} -> {out}'
        )

    print('\nRUGD 列表已写入 HeNet/datasets/rugd/')
    print('混合列表已写入 HeNet/datasets/rellis_rugd/')
    print('训练: python tools/train.py --config configs/henet_rellis_rugd_group6.py')


if __name__ == '__main__':
    main()
