#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""训练/验证图像变换。"""
import math

import cv2
import numpy as np
import torch

from .navigability import IGNORE_LABEL


class RandomResizedCrop(object):
    def __init__(self, scales=(0.5, 1.0), size=(512, 512)):
        self.scales = scales
        self.size = size

    def __call__(self, im_lb):
        im, lb = im_lb['im'], im_lb['lb']
        crop_h, crop_w = self.size
        scale = np.random.uniform(min(self.scales), max(self.scales))
        im_h, im_w = [math.ceil(el * scale) for el in im.shape[:2]]
        im = cv2.resize(im, (im_w, im_h))
        lb = cv2.resize(lb, (im_w, im_h), interpolation=cv2.INTER_NEAREST)

        if (im_h, im_w) == (crop_h, crop_w):
            return dict(im=im, lb=lb)
        pad_h = (crop_h - im_h) // 2 + 1 if im_h < crop_h else 0
        pad_w = (crop_w - im_w) // 2 + 1 if im_w < crop_w else 0
        if pad_h > 0 or pad_w > 0:
            im = np.pad(im, ((pad_h, pad_h), (pad_w, pad_w), (0, 0)))
            lb = np.pad(lb, ((pad_h, pad_h), (pad_w, pad_w)),
                        'constant', constant_values=IGNORE_LABEL)
        im_h, im_w, _ = im.shape
        sh = int(np.random.random() * (im_h - crop_h))
        sw = int(np.random.random() * (im_w - crop_w))
        return dict(
            im=im[sh:sh + crop_h, sw:sw + crop_w, :].copy(),
            lb=lb[sh:sh + crop_h, sw:sw + crop_w].copy(),
        )


class RandomHorizontalFlip(object):
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, im_lb):
        if np.random.random() < self.p:
            return im_lb
        im, lb = im_lb['im'], im_lb['lb']
        return dict(im=im[:, ::-1, :], lb=lb[:, ::-1])


class ColorJitter(object):
    def __init__(self, brightness=0.4, contrast=0.4, saturation=0.4):
        self.brightness = [max(1 - brightness, 0), 1 + brightness]
        self.contrast = [max(1 - contrast, 0), 1 + contrast]
        self.saturation = [max(1 - saturation, 0), 1 + saturation]

    def __call__(self, im_lb):
        im, lb = im_lb['im'], im_lb['lb']
        im = self._adj_brightness(im, np.random.uniform(*self.brightness))
        im = self._adj_contrast(im, np.random.uniform(*self.contrast))
        im = self._adj_saturation(im, np.random.uniform(*self.saturation))
        return dict(im=im, lb=lb)

    @staticmethod
    def _adj_saturation(im, rate):
        m = np.float32([
            [1 + 2 * rate, 1 - rate, 1 - rate],
            [1 - rate, 1 + 2 * rate, 1 - rate],
            [1 - rate, 1 - rate, 1 + 2 * rate],
        ])
        out = np.matmul(im.reshape(-1, 3), m).reshape(im.shape) / 3
        return np.clip(out, 0, 255).astype(np.uint8)

    @staticmethod
    def _adj_brightness(im, rate):
        table = np.array([i * rate for i in range(256)]).clip(0, 255).astype(np.uint8)
        return table[im]

    @staticmethod
    def _adj_contrast(im, rate):
        table = np.array([74 + (i - 74) * rate for i in range(256)]).clip(0, 255).astype(np.uint8)
        return table[im]


class ToTensor(object):
    def __init__(self, mean=(0, 0, 0), std=(1., 1., 1.)):
        self.mean = mean
        self.std = std

    def __call__(self, im_lb):
        im, lb = im_lb['im'], im_lb['lb']
        im = torch.from_numpy(im.transpose(2, 0, 1).astype(np.float32)).div_(255)
        mean = torch.as_tensor(self.mean, dtype=im.dtype)[:, None, None]
        std = torch.as_tensor(self.std, dtype=im.dtype)[:, None, None]
        im = im.sub_(mean).div_(std).clone()
        if lb is not None:
            lb = torch.from_numpy(lb.astype(np.int64).copy()).clone()
        return dict(im=im, lb=lb)


class Compose(object):
    def __init__(self, do_list):
        self.do_list = do_list

    def __call__(self, im_lb):
        for fn in self.do_list:
            im_lb = fn(im_lb)
        return im_lb


class TransformationTrain(object):
    def __init__(self, scales, cropsize, img_mean, img_std):
        self.crop = RandomResizedCrop(scales, cropsize)
        self.trans = Compose([
            self.crop,
            RandomHorizontalFlip(),
            ColorJitter(),
            ToTensor(img_mean, img_std),
        ])

    def set_cropsize(self, size):
        self.crop.size = tuple(int(v) for v in size)

    def __call__(self, im_lb):
        return self.trans(im_lb)


class TransformationVal(object):
    def __init__(self, img_mean, img_std):
        self.to_tensor = ToTensor(img_mean, img_std)

    def __call__(self, im_lb):
        return self.to_tensor(im_lb)
