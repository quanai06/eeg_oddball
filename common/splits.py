"""Cach chia du lieu DUNG CHUNG cho ca 5 mo hinh (seed co dinh -> chia y het nhau).

within-subject : trong tung nguoi, StratifiedKFold(5) theo trial (giu ty le standard/target moi fold).
cross-subject  : GroupKFold theo NGUOI (xao tron co seed): nguoi o tap test khong bao gio xuat hien o tap train.
Validation (cho hoc sau / chon sieu tham so) luon tach tu tap TRAIN, khong bao gio dung tap test.
"""
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

from common import config


def within_subject_folds(y, n_splits=config.N_FOLDS, seed=config.SEED):
    """Tra ve list (train_idx, test_idx) cho MOT nguoi (y la nhan cua nguoi do)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def cross_subject_folds(groups, n_splits=config.N_FOLDS, seed=config.SEED):
    """Chia NGUOI vao n_splits fold (can bang so nguoi). Tra ve list (train_idx, test_idx) tren toan bo trial."""
    subjects = np.array(sorted(set(groups)))
    rng = np.random.RandomState(seed)
    rng.shuffle(subjects)
    parts = np.array_split(subjects, n_splits)
    out = []
    for p in parts:
        test = np.isin(groups, p)
        out.append((np.where(~test)[0], np.where(test)[0]))
    return out


def train_val_split(y, groups, setting, frac=config.VAL_FRACTION, seed=config.SEED):
    """Tach validation tu tap train. within: theo trial (stratified). cross: theo nguoi."""
    idx = np.arange(len(y))
    if setting == "within":
        tr, va = train_test_split(idx, test_size=frac, stratify=y, random_state=seed)
    else:
        subs = np.array(sorted(set(groups)))
        rng = np.random.RandomState(seed)
        rng.shuffle(subs)
        n_val = max(1, int(round(frac * len(subs))))
        va_mask = np.isin(groups, subs[:n_val])
        tr, va = idx[~va_mask], idx[va_mask]
    return tr, va
