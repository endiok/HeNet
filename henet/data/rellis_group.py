#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
RELLIS-3D / RUGD 混合数据集。

每行: rel_img,rel_lb（相对 im_root=项目根 datasets/）
- RELLIS 标签：灰度 ID PNG → 按 rellis lb_map 映射
- RUGD 标签：RGB 彩色 PNG → colormap 转 ID → 按 rugd_lb_map 映射
"""
import os.path as osp

import cv2
import numpy as np
from torch.utils.data import Dataset

from .navigability import IGNORE_LABEL, get_label_scheme, rugd_color_to_id


def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise FileNotFoundError(f'无法读取: {path}')
    return img


def decode_group_label(lb_raw, rellis_lb_map, rugd_lb_map):
    """细类标注 → 组标签。2 维按 RELLIS ID；3 维按 RUGD 彩色图。"""
    if lb_raw.ndim == 2:
        return rellis_lb_map[lb_raw]
    if lb_raw.ndim == 3:
        if lb_raw.shape[2] == 4:
            lb_raw = lb_raw[:, :, :3]
        if lb_raw.shape[2] != 3:
            raise ValueError(f'不支持的标签通道数: {lb_raw.shape}')
        rgb = lb_raw[:, :, ::-1]
        ids = rugd_color_to_id(rgb)
        return rugd_lb_map[ids]
    raise ValueError(f'不支持的标签维度: {lb_raw.shape}')


class RellisGroupDataset(Dataset):
    """ann 每行: rel_img,rel_lb （相对 im_root）。兼容 RELLIS 与 RUGD。"""

    def __init__(self, dataroot, annpath, trans_func, mode='train', label_mode='group6'):
        super().__init__()
        assert mode in ('train', 'val', 'test')
        self.mode = mode
        self.trans_func = trans_func
        self.lb_ignore = IGNORE_LABEL
        self.label_mode = label_mode
        scheme = get_label_scheme(label_mode)
        self.n_classes = scheme['n_cats']
        self.lb_map = scheme['lb_map']
        self.rugd_lb_map = scheme['rugd_lb_map']
        self.group_names = scheme['names']

        with open(annpath, 'r', encoding='utf-8') as fr:
            pairs = [ln.strip() for ln in fr if ln.strip()]
        self.img_paths, self.lb_paths = [], []
        for pair in pairs:
            if ',' in pair:
                imgpth, lbpth = pair.split(',', 1)
            else:
                imgpth, lbpth = pair.split()
            self.img_paths.append(osp.join(dataroot, imgpth.strip()))
            self.lb_paths.append(osp.join(dataroot, lbpth.strip()))
        self.len = len(self.img_paths)

    def __getitem__(self, idx):
        img = imread_unicode(self.img_paths[idx], cv2.IMREAD_COLOR)[:, :, ::-1].copy()
        lb_raw = imread_unicode(self.lb_paths[idx], cv2.IMREAD_UNCHANGED)
        label = decode_group_label(lb_raw, self.lb_map, self.rugd_lb_map)
        im_lb = self.trans_func(dict(im=img, lb=label))
        return im_lb['im'].detach(), im_lb['lb'].unsqueeze(0).detach()

    def __len__(self):
        return self.len
