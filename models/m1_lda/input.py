"""Input rieng cua M1 (LDA): bien do trung binh theo cua so thoi gian x tat ca cac kenh.

Dac trung P300 kinh dien: chia 100-600 ms thanh 10 cua so 50 ms, lay trung binh bien do moi kenh moi cua so,
ghep thanh 1 vector (126 kenh x 10 cua so = 1260 chieu).
"""
import numpy as np

WINDOWS = [(0.10 + 0.05 * i, 0.15 + 0.05 * i) for i in range(10)]  # giay


def window_means(X, times, windows=WINDOWS):
    """X (n, kenh, mau) -> (n, kenh, n_cua_so)."""
    out = [X[:, :, (times >= a) & (times < b)].mean(axis=2) for a, b in windows]
    return np.stack(out, axis=2)


def make_features(X, times):
    """-> (n, kenh * n_cua_so); thu tu: kenh truoc, cua so sau (reshape lai duoc)."""
    return window_means(X, times).reshape(len(X), -1)
