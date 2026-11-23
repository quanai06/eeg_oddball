"""Chay M3 (Random Forest tren dac trung thu cong).  python -m models.m3_random_forest.train"""
import argparse
from pathlib import Path

import numpy as np

from common import config
from common.evaluate import run_experiment
from common.load_data import TIMES as TIMES_AXIS
from common.load_data import load_subject, valid_subjects
from models.m3_random_forest.input import make_features
from models.m3_random_forest.model import build_model

OUT = Path(__file__).parent / "output"
TIMES = TIMES_AXIS
_CH = {"names": None}


def channel_names():
    if _CH["names"] is None:
        _CH["names"] = load_subject(valid_subjects()[0])[3]
    return _CH["names"]


def fit_predict(Xtr, ytr, gtr, Xte, seed, setting, groups=None):
    kw = {} if groups is None else {"groups": groups}
    Ftr = make_features(Xtr, TIMES, channel_names(), **kw)[0]
    Fte = make_features(Xte, TIMES, channel_names(), **kw)[0]
    return build_model(seed).fit(Ftr, ytr).predict_proba(Fte)[:, 1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="*", default=["within", "cross"])
    ap.add_argument("--subjects", type=int, nargs="*", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=[config.SEED])
    a = ap.parse_args()
    run_experiment("M3_RandomForest", fit_predict, OUT, a.settings, seeds=tuple(a.seeds), subjects=a.subjects)
