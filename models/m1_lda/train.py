"""Chay M1 (LDA tren bien do ERP theo cua so).  python -m models.m1_lda.train [--settings within cross]"""
import argparse
from pathlib import Path

import numpy as np

from common import config
from common.evaluate import run_experiment
from common.load_data import TIMES as TIMES_AXIS
from models.m1_lda.input import make_features
from models.m1_lda.model import build_model

OUT = Path(__file__).parent / "output"
TIMES = TIMES_AXIS


def fit_predict(Xtr, ytr, gtr, Xte, seed, setting, times=None):
    times = TIMES if times is None else times
    model = build_model().fit(make_features(Xtr, times), ytr)
    return model.predict_proba(make_features(Xte, times))[:, 1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="*", default=["within", "cross"])
    ap.add_argument("--subjects", type=int, nargs="*", default=None)
    a = ap.parse_args()
    run_experiment("M1_LDA", fit_predict, OUT, a.settings, subjects=a.subjects, deterministic=True)
