"""Vong lap huan luyen PyTorch DUNG CHUNG cho M4 (EEGNet) va M5 (EEG-Conformer).

Quy trinh moi lan fit (1 fold, 1 seed):
  1. Tach validation tu tap train (within: theo trial stratified; cross: theo nguoi) -> test KHONG bi dung.
  2. input.fit_input(X_train_part) hoc thong ke chuan hoa CHI tu phan train (khong ro ri).
  3. Loss cross-entropy co trong so lop (ty le nghich voi so mau) de xu ly mat can bang standard/target.
  4. AdamW, early stopping theo validation loss (co trong so), giu trong so tot nhat.
  5. Tra ve xac suat target cho tap test.
"""
import copy
import logging

import numpy as np
import torch
import torch.nn as nn

from common import config
from common.splits import train_val_split


def get_device(prefer=None):
    if prefer:
        return torch.device(prefer)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def _predict(model, X, device, batch=512):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(X[i:i + batch]).to(device)
            out.append(torch.softmax(model(xb), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def train_dl(build_model, fit_input, Xtr, ytr, gtr, Xte, seed, setting, augment=None, lr=1e-3, weight_decay=1e-2,
             batch_size=64, max_epochs=100, patience=15, device=None, return_model=False, verbose=False,
             *, validation=None):
    set_seed(seed)
    device = get_device(device)
    if validation is None:
        tr, va = train_val_split(ytr, gtr, setting, seed=seed)
        Xfit, ya, Xval, yv = Xtr[tr], ytr[tr], Xtr[va], ytr[va]
    else:
        Xfit, ya = Xtr, ytr
        Xval, yv = validation
    transform = fit_input(Xfit)
    Xa, Xv, Xt = transform(Xfit), transform(Xval), transform(Xte)

    model = build_model(Xa.shape[1], Xa.shape[2]).to(device)
    counts = np.bincount(ya, minlength=2).astype(float)
    w = torch.tensor(len(ya) / (2 * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    Xv_t, yv_t = torch.from_numpy(Xv).to(device), torch.from_numpy(yv).long().to(device)

    best, best_state, bad = np.inf, None, 0
    rng = np.random.RandomState(seed)
    for epoch in range(max_epochs):
        model.train()
        perm = rng.permutation(len(Xa))
        batches = np.split(perm, np.arange(batch_size, len(perm), batch_size))
        if validation is not None and len(batches[-1]) == 1 and len(batches) > 1:
            # BatchNorm requires two examples. Keep every explicitly budgeted trial.
            batches[-1] = np.concatenate([batches[-2][-1:], batches[-1]])
            batches[-2] = batches[-2][:-1]
        for b in batches:
            if len(b) < 2:
                continue
            xb = Xa[b]
            if augment is not None:
                xb = augment(xb, rng)
            xb = torch.from_numpy(np.ascontiguousarray(xb)).to(device)
            yb = torch.from_numpy(ya[b]).long().to(device)
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = criterion(model(Xv_t), yv_t).item()
        if v < best - 1e-4:
            best, bad = v, 0
            best_epoch = epoch + 1
            best_state = copy.deepcopy({k: t.detach().cpu() for k, t in model.state_dict().items()})
        else:
            bad += 1
            if bad >= patience:
                break
        if verbose:
            logging.info("epoch %d val_loss %.4f best %.4f", epoch, v, best)
    model.load_state_dict(best_state)
    if validation is not None:
        logging.info("DL train=%d validation=%d epochs=%d best_epoch=%d best_val_loss=%.6f last_val_loss=%.6f",
                     len(ya), len(yv), epoch + 1, best_epoch, best, v)
    score = _predict(model, Xt, device)
    if return_model:
        return score, model.cpu(), transform
    return score
