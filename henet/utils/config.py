#!/usr/bin/env python
# -*- encoding: utf-8 -*-
import importlib.util


class cfg_dict(object):
    def __init__(self, d):
        self.__dict__ = d
        self.get = d.get


def set_cfg_from_file(cfg_path):
    spec = importlib.util.spec_from_file_location('cfg_file', cfg_path)
    cfg_file = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg_file)
    return cfg_dict(cfg_file.cfg)
