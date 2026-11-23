"""Chay M2 (xDAWN + Riemann).  python -m models.m2_xdawn_riemann.train"""
import argparse
from pathlib import Path

from common.evaluate import run_experiment
from models.m2_xdawn_riemann.input import make_input
from models.m2_xdawn_riemann.model import build_model

OUT = Path(__file__).parent / "output"


def fit_predict(Xtr, ytr, gtr, Xte, seed, setting):
    model = build_model(seed).fit(make_input(Xtr), ytr)
    return model.predict_proba(make_input(Xte))[:, 1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="*", default=["within", "cross"])
    ap.add_argument("--subjects", type=int, nargs="*", default=None)
    a = ap.parse_args()
    run_experiment("M2_XdawnRiemann", fit_predict, OUT, a.settings, subjects=a.subjects, deterministic=True)
