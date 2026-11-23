"""Danh gia DUNG CHUNG cho ca 5 mo hinh.

Hop dong (contract) cua moi mo hinh: mot ham
    fit_predict(Xtr, ytr, gtr, Xte, seed, setting) -> diem so (xac suat lop target) cho Xte
  Xtr, Xte : (n_trial, n_kenh, n_mau) microvolt;  ytr: 0/1;  gtr: id nguoi cua tap train.
  Moi mo hinh tu xu ly input rieng ben trong ham nay (chuan hoa chi fit tren Xtr -> khong ro ri du lieu).

Metric (chot): ROC-AUC (chinh), balanced accuracy, F1 cua lop target, sensitivity/specificity
(ghi them precision, MCC, accuracy de doi chieu). Nguong quyet dinh co dinh = 0.5 tren diem so
da can bang lop (class weight), KHONG tinh chinh tren tap test.

Ket qua: models/<ten>/output/results/{setting}_metrics.csv va {setting}_preds.csv.gz
"""
import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, roc_auc_score)

from common import config
from common.load_data import load_all
from common.splits import cross_subject_folds, within_subject_folds

THRESHOLD = 0.5


def compute_metrics(y_true, score, threshold=THRESHOLD):
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "auc": roc_auc_score(y_true, score) if len(set(y_true)) == 2 else np.nan,
        "bal_acc": balanced_accuracy_score(y_true, pred),
        "f1_target": f1_score(y_true, pred, pos_label=1, zero_division=0),
        "sensitivity": tp / (tp + fn) if (tp + fn) else np.nan,
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "precision": precision_score(y_true, pred, pos_label=1, zero_division=0),
        "mcc": matthews_corrcoef(y_true, pred),
        "acc": float(np.mean(pred == y_true)),
    }


def setup_logging(out_dir, model_name):
    log_dir = Path(out_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{model_name}_{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True,
                        handlers=[logging.FileHandler(path), logging.StreamHandler()])


def _folds(setting, y, groups, seed):
    """Sinh (fold_id, train_idx, test_idx) tren toan bo du lieu."""
    if setting == "within":
        for s in sorted(set(groups)):
            idx = np.where(groups == s)[0]
            for k, (tr, te) in enumerate(within_subject_folds(y[idx], seed=config.SEED)):
                yield k, idx[tr], idx[te]
    else:
        for k, (tr, te) in enumerate(cross_subject_folds(groups, seed=config.SEED)):
            yield k, tr, te


def run_experiment(model_name, fit_predict, out_dir, settings=("within", "cross"), seeds=(config.SEED,),
                   subjects=None, deterministic=False):
    """Chay mo hinh tren cac kich ban chia du lieu va ghi CSV ket qua.

    seeds: seed cua MO HINH (khoi tao/trong so). Cach chia fold luon co dinh (config.SEED) de moi mo hinh
           duoc so sanh tren dung cac fold giong nhau. Mo hinh tat dinh (LDA...) chi can 1 seed.
    """
    out_dir = Path(out_dir)
    res_dir = out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir, model_name)
    X, y, groups, times, ch_names = load_all(subjects)
    logging.info("%s: %d trial, %d nguoi, X=%s, target=%.1f%%", model_name, len(y), len(set(groups)),
                 X.shape, 100 * y.mean())
    seeds = seeds[:1] if deterministic else seeds
    for setting in settings:
        rows, preds = [], []
        for seed in seeds:
            for k, tr, te in _folds(setting, y, groups, seed):
                t0 = time.time()
                score = np.asarray(fit_predict(X[tr], y[tr], groups[tr], X[te], seed, setting)).ravel()
                for s in sorted(set(groups[te])):
                    m = groups[te] == s
                    rows.append({"subject": int(s), "setting": setting, "model": model_name, "seed": seed,
                                 "fold": k, "n_test": int(m.sum()), "n_target": int(y[te][m].sum()),
                                 **compute_metrics(y[te][m], score[m])})
                preds.append(pd.DataFrame({"subject": groups[te], "setting": setting, "seed": seed, "fold": k,
                                           "y_true": y[te], "score": score}))
                logging.info("%s | %s | seed %s | fold %d | %.1fs | AUC(fold)=%.3f", model_name, setting, seed,
                             k, time.time() - t0, compute_metrics(y[te], score)["auc"])
        df = pd.DataFrame(rows)
        df.to_csv(res_dir / f"{setting}_metrics.csv", index=False)
        pd.concat(preds).to_csv(res_dir / f"{setting}_preds.csv.gz", index=False)
        per_sub = df.groupby("subject")[["auc", "bal_acc", "f1_target", "sensitivity", "specificity"]].mean()
        logging.info("== %s | %s | trung binh qua %d nguoi: %s", model_name, setting, len(per_sub),
                     per_sub.mean().round(3).to_dict())
