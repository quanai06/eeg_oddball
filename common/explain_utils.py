"""Cong cu giai thich mo hinh hoc sau (RQ3) dung chung cho M4 va M5.

Ba loai bang chung (do 3 phuong phap khac nhau, ket luan dua tren su nhat quan):
  1. Integrated Gradients (captum): ban do dong gop theo kenh x thoi gian cho lop target.
  2. Kiem tra hop le cua saliency (Adebayo et al., 2018): cung phuong phap tren mo hinh KHOI TAO NGAU NHIEN;
     neu ban do van giong ERP thi ban do chi phan anh dau vao, khong phan anh dieu mo hinh da hoc.
  3. Thi nghiem che (occlusion): dat 0 mot cua so thoi gian / mot nhom kenh o tap test, do AUC giam bao nhieu.
     Day la bang chung NHAN QUA ve viec mo hinh dua vao vung nao (z-score -> 0 = muc trung binh cua kenh).
So sanh voi song hieu ERP (target - standard) bang tuong quan va ty le "khoi luong dong gop" trong 300-600 ms.
"""
import numpy as np
import torch
from captum.attr import IntegratedGradients
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

P300_WIN = (0.30, 0.60)
ROI_PARIETAL = ["Pz", "P3", "P4", "CPz", "CP1", "CP2", "POz", "PO3", "PO4", "P1", "P2", "CPP1h", "CPP2h", "PPO1h", "PPO2h"]
ROI_FRONTAL = ["Fz", "F3", "F4", "F1", "F2", "AFz", "AF3", "AF4", "FFC1h", "FFC2h", "AFF1h", "AFF2h", "F5", "F6", "FCz"]


@torch.no_grad()
def predict_scores(model, X, device="cpu", batch=256):
    model.eval().to(device)
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch])).float().to(device)
        out.append(torch.softmax(model(xb), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def integrated_gradients(model, X, n_steps=24, device="cpu", batch=16):
    """Dong gop (Integrated Gradients, baseline = 0) cho lop target. X da z-score. Tra ve (n, kenh, mau)."""
    model.eval().to(device)
    ig = IntegratedGradients(model)
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch])).float().to(device).requires_grad_(True)
        a = ig.attribute(xb, baselines=torch.zeros_like(xb), target=1, n_steps=n_steps, internal_batch_size=batch)
        out.append(a.detach().cpu().numpy())
    return np.concatenate(out)


def randomize_weights(model, seed=0):
    """Ban sao mo hinh voi trong so khoi tao lai ngau nhien (kiem tra hop le cua saliency)."""
    import copy
    m = copy.deepcopy(model)
    torch.manual_seed(seed)
    for mod in m.modules():
        if hasattr(mod, "reset_parameters") and mod is not m:
            mod.reset_parameters()
    return m


def occlusion_time(model, X, y, times, win=0.10, step=0.05, device="cpu"):
    """AUC khi che tung cua so thoi gian (dat 0). Tra ve (tam cua so, AUC, AUC goc)."""
    base = roc_auc_score(y, predict_scores(model, X, device))
    centers, aucs = [], []
    start = times[0]
    while start + win <= times[-1] + 1e-9:
        m = (times >= start) & (times < start + win)
        Xo = X.copy()
        Xo[:, :, m] = 0.0
        aucs.append(roc_auc_score(y, predict_scores(model, Xo, device)))
        centers.append(start + win / 2)
        start += step
    return np.array(centers), np.array(aucs), base


def occlusion_channels(model, X, y, ch_names, device="cpu", n_random=20, seed=0):
    """AUC khi che nhom kenh dinh/chum, nhom kenh tran, va nhom kenh ngau nhien cung kich thuoc (de lam moc)."""
    rs = np.random.RandomState(seed)
    base = roc_auc_score(y, predict_scores(model, X, device))
    idx = {"parietal": [ch_names.index(c) for c in ROI_PARIETAL if c in ch_names],
           "frontal": [ch_names.index(c) for c in ROI_FRONTAL if c in ch_names]}
    res = {"base": base}
    for k, ii in idx.items():
        Xo = X.copy()
        Xo[:, ii, :] = 0.0
        res[k] = roc_auc_score(y, predict_scores(model, Xo, device))
        res[f"{k}_n"] = len(ii)
    n = len(idx["parietal"])
    rand = []
    for _ in range(n_random):
        ii = rs.choice(len(ch_names), n, replace=False)
        Xo = X.copy()
        Xo[:, ii, :] = 0.0
        rand.append(roc_auc_score(y, predict_scores(model, Xo, device)))
    res["random_mean"], res["random_sd"] = float(np.mean(rand)), float(np.std(rand))
    return res


def map_stats(attr, diff_grand, times, ch_names):
    """So sanh ban do dong gop voi song hieu ERP. attr (n, kenh, mau); diff_grand (kenh, mau).
    Tra ve dict: khoi luong dong gop trong 300-600 ms, tuong quan thoi gian, tuong quan khong gian."""
    A = np.abs(attr).mean(0)                      # (kenh, mau)  do lon dong gop trung binh
    D = np.abs(diff_grand)
    t = (times >= P300_WIN[0]) & (times <= P300_WIN[1])
    time_attr, time_erp = A.sum(0), D.sum(0)      # tong theo kenh -> duong cong thoi gian
    mass_win = time_attr[t].sum() / time_attr.sum()
    chance = t.sum() / len(times)                 # ty le neu dong gop trai deu theo thoi gian
    spat_attr, spat_erp = A[:, t].sum(1), D[:, t].sum(1)
    par = [ch_names.index(c) for c in ROI_PARIETAL if c in ch_names]
    return {
        "mass_300_600": float(mass_win), "mass_chance": float(chance), "mass_ratio": float(mass_win / chance),
        "time_corr_pearson": float(pearsonr(time_attr, time_erp)[0]),
        "time_corr_spearman": float(spearmanr(time_attr, time_erp)[0]),
        "space_corr_pearson": float(pearsonr(spat_attr, spat_erp)[0]),
        "space_corr_spearman": float(spearmanr(spat_attr, spat_erp)[0]),
        "parietal_share_300_600": float(spat_attr[par].sum() / spat_attr.sum()),
        "parietal_share_chance": float(len(par) / len(ch_names)),
        "peak_time_ms": float(times[time_attr.argmax()] * 1000),
        "peak_time_erp_ms": float(times[time_erp.argmax()] * 1000),
    }
