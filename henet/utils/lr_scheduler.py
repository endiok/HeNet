#!/usr/bin/env python
# -*- encoding: utf-8 -*-
import torch


class WarmupLrScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup_iter=500, warmup_ratio=5e-4,
                 warmup='exp', last_epoch=-1):
        self.warmup_iter = warmup_iter
        self.warmup_ratio = warmup_ratio
        self.warmup = warmup
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        return [self.get_lr_ratio() * lr for lr in self.base_lrs]

    def get_lr_ratio(self):
        if self.last_epoch < self.warmup_iter:
            return self.get_warmup_ratio()
        return self.get_main_ratio()

    def get_main_ratio(self):
        raise NotImplementedError

    def get_warmup_ratio(self):
        alpha = self.last_epoch / max(self.warmup_iter, 1)
        if self.warmup == 'linear':
            return self.warmup_ratio + (1 - self.warmup_ratio) * alpha
        return self.warmup_ratio ** (1. - alpha)


class WarmupPolyLrScheduler(WarmupLrScheduler):
    def __init__(self, optimizer, power, max_iter, warmup_iter=500,
                 warmup_ratio=5e-4, warmup='exp', last_epoch=-1):
        self.power = power
        self.max_iter = max_iter
        super().__init__(optimizer, warmup_iter, warmup_ratio, warmup, last_epoch)

    def get_main_ratio(self):
        real_iter = self.last_epoch - self.warmup_iter
        real_max = max(self.max_iter - self.warmup_iter, 1)
        return (1 - real_iter / real_max) ** self.power
