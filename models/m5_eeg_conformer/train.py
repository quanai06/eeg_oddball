"""Chay M5 (EEG-Conformer).  python -m models.m5_eeg_conformer.train [--seeds ...] [--device cpu|mps]"""
import argparse
from pathlib import Path

from common import config
from common.dl_train import train_dl
from common.evaluate import run_experiment
from models.m5_eeg_conformer.input import augment, fit_input
from models.m5_eeg_conformer.model import build_model

OUT = Path(__file__).parent / "output"
DEVICE = {"name": None}


def fit_predict(Xtr, ytr, gtr, Xte, seed, setting, *, validation=None, device=None):
    return train_dl(build_model, fit_input, Xtr, ytr, gtr, Xte, seed, setting, augment=augment, lr=5e-4,
                    weight_decay=1e-2, batch_size=64, max_epochs=100, patience=15,
                    device=device or DEVICE["name"], validation=validation)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="*", default=["within", "cross"])
    ap.add_argument("--subjects", type=int, nargs="*", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=config.SEEDS)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    DEVICE["name"] = a.device
    run_experiment("M5_EEGConformer", fit_predict, OUT, a.settings, seeds=tuple(a.seeds), subjects=a.subjects)
