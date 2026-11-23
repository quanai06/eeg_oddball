"""Input rieng cua M3: dac trung thu cong (hand-crafted) tren cac kenh ROI.

Moi kenh ROI (21 kenh giua/dinh/chum - noi P300 manh nhat) -> 13 dac trung chia 4 nhom (de lam ablation):
  bandpower : log cong suat delta, theta, alpha, beta (Welch, cua so 0-800 ms)              4 dac trung
  wavelet   : log nang luong chi tiet D3 (8-16 Hz), D4 (4-8 Hz) va xap xi A4 (0-4 Hz), db4    3 dac trung
  p300      : bien do dinh, do tre dinh (250-600 ms), bien do trung binh 300-500 ms          3 dac trung
  hjorth    : activity, mobility, complexity (0-800 ms)                                      3 dac trung
"""
import numpy as np
import pywt
from scipy.signal import welch

from common import config

ROI = ["Fz", "FCz", "Cz", "CPz", "Pz", "POz", "Oz", "F3", "F4", "C3", "C4", "P3", "P4", "P7", "P8",
       "FC1", "FC2", "CP1", "CP2", "PO3", "PO4"]
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
GROUPS = ("bandpower", "wavelet", "p300", "hjorth")
EPS = 1e-12


def roi_index(ch_names):
    return [ch_names.index(c) for c in ROI]


def _post(X, times):
    """Chi lay 0-800 ms sau kich thich."""
    return X[:, :, times >= 0], times[times >= 0]


def bandpower(Xp):
    f, p = welch(Xp, fs=config.SFREQ_OUT, nperseg=64, noverlap=32, axis=-1)
    return np.stack([np.log(p[:, :, (f >= a) & (f < b)].mean(-1) + EPS) for a, b in BANDS.values()], axis=-1)


def wavelet(Xp):
    coeffs = pywt.wavedec(Xp, "db4", level=4, axis=-1)      # [A4, D4, D3, D2, D1]
    return np.stack([np.log((c ** 2).sum(-1) + EPS) for c in (coeffs[2], coeffs[1], coeffs[0])], axis=-1)


def p300(Xp, tp):
    m = (tp >= 0.25) & (tp <= 0.60)
    seg, tseg = Xp[:, :, m], tp[m]
    peak = seg.max(-1)
    lat = tseg[seg.argmax(-1)]
    mean = Xp[:, :, (tp >= 0.30) & (tp <= 0.50)].mean(-1)
    return np.stack([peak, lat, mean], axis=-1)


def hjorth(Xp):
    d1, d2 = np.diff(Xp, axis=-1), np.diff(np.diff(Xp, axis=-1), axis=-1)
    var0, var1, var2 = Xp.var(-1) + EPS, d1.var(-1) + EPS, d2.var(-1) + EPS
    mob = np.sqrt(var1 / var0)
    comp = np.sqrt(var2 / var1) / mob
    return np.stack([np.log(var0), mob, comp], axis=-1)


FEATS = {"bandpower": (bandpower, list(BANDS)), "wavelet": (wavelet, ["D3", "D4", "A4"]),
         "p300": (p300, ["peak_amp", "peak_lat", "mean_300_500"]), "hjorth": (hjorth, ["activity", "mobility", "complexity"])}


def make_features(X, times, ch_names, groups=GROUPS):
    """X (n, kenh, mau) -> (feature matrix (n, F), ten dac trung, nhom cua tung dac trung)."""
    idx = roi_index(ch_names)
    Xp, tp = _post(X[:, idx, :], times)
    cols, names, grp = [], [], []
    for g in groups:
        fn, labels = FEATS[g]
        F = fn(Xp, tp) if g == "p300" else fn(Xp)            # (n, kenh_roi, so_dac_trung)
        cols.append(F.reshape(len(X), -1))
        names += [f"{g}:{ROI[i]}:{lb}" for i in range(len(ROI)) for lb in labels]
        grp += [g] * (len(ROI) * len(labels))
    return np.concatenate(cols, axis=1), names, np.array(grp)
