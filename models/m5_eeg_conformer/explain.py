"""RQ3 cho EEGConformer: Integrated Gradients + kiem tra hop le + thi nghiem che (cac fold cross-subject).
Chay: python -m models.m5_eeg_conformer.explain [--device cpu|mps] [--folds 0 1 ...]"""
import argparse
import logging
from pathlib import Path

from common import config
from common.evaluate import setup_logging
from common.explain_dl import run_explanation
from models.m5_eeg_conformer.input import fit_input, augment
from models.m5_eeg_conformer.model import build_model

OUT = Path(__file__).parent / "output"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    a = ap.parse_args()
    setup_logging(OUT, "explain_EEGConformer")
    kw = dict(lr=5e-4, weight_decay=1e-2, batch_size=64, max_epochs=100, patience=15)
    run_explanation("EEGConformer", build_model, fit_input, OUT, kw, augment=augment, device=a.device, folds=a.folds)
