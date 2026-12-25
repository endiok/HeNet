#!/usr/bin/env python
# -*- encoding: utf-8 -*-
import logging
import os.path as osp
import time


def setup_logger(name, logpth):
    logfile = osp.join(logpth, '{}-{}.log'.format(name, time.strftime('%Y-%m-%d-%H-%M-%S')))
    fmt = '%(levelname)s %(filename)s(%(lineno)d): %(message)s'
    try:
        logging.basicConfig(level=logging.INFO, format=fmt, filename=logfile, force=True)
    except Exception:
        for hl in logging.root.handlers:
            logging.root.removeHandler(hl)
        logging.basicConfig(level=logging.INFO, format=fmt, filename=logfile)
    logging.root.addHandler(logging.StreamHandler())
