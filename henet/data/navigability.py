#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
RELLIS-3D / RUGD 细类 → group6 可通行标签。

group6：材料代理分级（smooth / rough / bumpy / forbidden / obstacle / background）；
可视化配色为禁行红、障碍蓝。

RUGD 官方标注是 RGB 彩色图，训练时按 colormap 转成 ID，再映射到组。
"""
import numpy as np

IGNORE_LABEL = 255

# ---------------------------------------------------------------------------
# group6：材料代理分级
# ---------------------------------------------------------------------------
GROUP6_NAMES = [
    'background',
    'L1_smooth',
    'L2_rough',
    'L3_bumpy',
    'forbidden',
    'obstacle',
]
GROUP6_N = 6
# group6 可视化配色：禁行红、障碍蓝
GROUP6_PALETTE = np.array([
    [0, 0, 0],        # background — 黑
    [0, 128, 0],      # L1_smooth — 绿
    [255, 255, 0],    # L2_rough — 黄
    [255, 128, 0],    # L3_bumpy — 橙
    [255, 0, 0],      # forbidden — 红
    [0, 0, 128],      # obstacle — 蓝（树也是蓝色）
], dtype=np.uint8)

_RAW_TO_GROUP6 = {
    0: 0, 1: 2, 3: 2, 4: 5, 5: 5, 6: 4, 7: 0, 8: 5, 9: 5,
    10: 1, 12: 5, 15: 5, 17: 5, 18: 5, 19: 4, 23: 1, 27: 5,
    31: 4, 33: 3, 34: 3, 29: 2, 30: 2,
}

GROUP6_NAV_CLASSES = (1, 2, 3)
GROUP6_FORBIDDEN = 4
GROUP6_OBSTACLE = 5
GROUP6_GROUND = (1, 2, 3, 4, 5)

# RUGD colormap ID（见 RUGD_annotation-colormap.txt）→ group6
# forbidden = water + bushes；bush 标成 forbidden=4，与 RELLIS 一致
_RUGD_TO_GROUP6 = {
    0: 0,    # void
    1: 2,    # dirt
    2: 2,    # sand
    3: 2,    # grass
    4: 5,    # tree
    5: 5,    # pole
    6: 4,    # water
    7: 0,    # sky
    8: 5,    # vehicle
    9: 5,    # container
    10: 1,   # asphalt
    11: 2,   # gravel
    12: 5,   # building
    13: 2,   # mulch
    14: 3,   # rock-bed
    15: 5,   # log
    16: 5,   # bicycle
    17: 5,   # person
    18: 5,   # fence
    19: 4,   # bush → forbidden
    20: 0,   # sign
    21: 3,   # rock
    22: 5,   # bridge
    23: 1,   # concrete
    24: 5,   # picnic-table
}

# RGB（官方 colormap）→ RUGD ID（0=void … 24=picnic-table）
RUGD_COLOR_TO_ID = {
    (0, 0, 0): 0,
    (108, 64, 20): 1,
    (255, 229, 204): 2,
    (0, 102, 0): 3,
    (0, 255, 0): 4,
    (0, 153, 153): 5,
    (0, 128, 255): 6,
    (0, 0, 255): 7,
    (255, 255, 0): 8,
    (255, 0, 127): 9,
    (64, 64, 64): 10,
    (255, 128, 0): 11,
    (255, 0, 0): 12,
    (153, 76, 0): 13,
    (102, 102, 0): 14,
    (102, 0, 0): 15,
    (0, 255, 128): 16,
    (204, 153, 255): 17,
    (102, 0, 204): 18,
    (255, 153, 204): 19,
    (0, 102, 102): 20,
    (153, 204, 255): 21,
    (102, 255, 255): 22,
    (101, 101, 11): 23,
    (114, 85, 47): 24,
}

GROUP_NAMES = GROUP6_NAMES
GROUP_PALETTE = GROUP6_PALETTE
N_GROUPS = GROUP6_N


def _build_map(raw_to_group):
    lb_map = np.full(256, IGNORE_LABEL, dtype=np.uint8)
    for src, dst in raw_to_group.items():
        lb_map[src] = dst
    return lb_map


def _build_rugd_packed_lut():
    lut = np.full(1 << 24, IGNORE_LABEL, dtype=np.uint8)
    for (r, g, b), cid in RUGD_COLOR_TO_ID.items():
        lut[(int(r) << 16) | (int(g) << 8) | int(b)] = cid
    return lut


_RUGD_PACKED_LUT = _build_rugd_packed_lut()


def rugd_color_to_id(ann_rgb):
    """RUGD RGB 标注 → uint8 ID 图；未知颜色 → 255。"""
    if ann_rgb.ndim != 3 or ann_rgb.shape[2] < 3:
        raise ValueError(f'RUGD 标注应为 HxWx3 RGB，实际 shape={ann_rgb.shape}')
    packed = (
        ann_rgb[:, :, 0].astype(np.uint32) << 16
        | ann_rgb[:, :, 1].astype(np.uint32) << 8
        | ann_rgb[:, :, 2].astype(np.uint32)
    )
    return _RUGD_PACKED_LUT[packed]


def get_label_scheme(mode='group6'):
    """返回当前标签体系的名称/调色板/类数/查找表/后处理类集合。"""
    mode = (mode or 'group6').lower()
    if mode != 'group6':
        raise ValueError(f'未知 label_mode={mode!r}，当前仅支持 group6')
    return dict(
        mode='group6',
        names=GROUP6_NAMES,
        palette=GROUP6_PALETTE,
        n_cats=GROUP6_N,
        lb_map=_build_map(_RAW_TO_GROUP6),
        rugd_lb_map=_build_map(_RUGD_TO_GROUP6),
        nav_classes=GROUP6_NAV_CLASSES,
        forbidden=GROUP6_FORBIDDEN,
        obstacle=GROUP6_OBSTACLE,
        ground_classes=GROUP6_GROUND,
        fallback_nav=2,  # L2
    )


def build_group_lb_map(mode='group6'):
    """兼容旧接口：返回 256 查找表。"""
    return get_label_scheme(mode)['lb_map']


def navigable_mask(pred, mode='group6'):
    """pred → bool：是否可通行并集。"""
    sch = get_label_scheme(mode)
    return np.isin(pred, sch['nav_classes'])
