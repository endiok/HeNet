#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
检查训练列表与项目根 datasets/ 是否对齐（不再把数据拷进 HeNet）。

用法（在 HeNet 根目录）:
  python tools/prepare_data.py
  python tools/prepare_data.py --datasets-root ../../datasets
"""
import argparse
import os.path as osp
import sys

ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        '--datasets-root', default='../../datasets',
        help='相对 HeNet 根目录，或绝对路径；默认项目根 datasets/',
    )
    args = ap.parse_args()

    data_root = args.datasets_root
    if not osp.isabs(data_root):
        data_root = osp.abspath(osp.join(ROOT, data_root))

    need = [
        'Rellis_3D_pylon_camera_node',
        'Rellis_3D_pylon_camera_node_label_id',
        'RUGD/RUGD_frames-with-annotations',
        'RUGD/RUGD_annotations',
    ]
    for name in need:
        p = osp.join(data_root, *name.split('/'))
        if not osp.isdir(p):
            raise FileNotFoundError(f'缺少: {p}')
        print(f'[ok] {p}')

    def _check_list(list_path, tag):
        if not osp.isfile(list_path):
            print(f'[skip] 尚未生成 {tag}: {list_path}')
            return
        with open(list_path, 'r', encoding='utf-8') as f:
            sample = f.readline().strip()
        img_rel, lb_rel = sample.split(',', 1)
        img_p = osp.join(data_root, img_rel.strip())
        lb_p = osp.join(data_root, lb_rel.strip())
        if not osp.isfile(img_p):
            raise FileNotFoundError(f'{tag} 列表与数据对不上: {img_p}')
        if not osp.isfile(lb_p):
            raise FileNotFoundError(f'{tag} 列表与标签对不上: {lb_p}')
        n = sum(1 for ln in open(list_path, encoding='utf-8') if ln.strip())
        print(f'[check] {tag} n={n} img={img_p}')
        print(f'[check] {tag} lb ={lb_p}')

    _check_list(osp.join(ROOT, 'datasets', 'rellis_full', 'train.txt'), 'rellis-train')
    _check_list(osp.join(ROOT, 'datasets', 'rugd', 'train.txt'), 'rugd-train')
    _check_list(osp.join(ROOT, 'datasets', 'rellis_rugd', 'train.txt'), 'mixed-train')
    print('\n数据在项目根 datasets/；RELLIS 为灰度 ID，RUGD 为 RGB 彩色标注。')
    print('生成 RUGD / 混合列表: python tools/prepare_rugd.py')
    print('混合训练: python tools/train.py --config configs/henet_rellis_rugd_group6.py')


if __name__ == '__main__':
    main()
