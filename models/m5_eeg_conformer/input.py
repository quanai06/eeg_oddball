"""Input rieng cua M5 (EEG-Conformer): giong M4 (z-score theo kenh) + tang cuong du lieu khi train.

Transformer can nhieu du lieu hon CNN -> tang cuong: dich thoi gian nho (+-5 mau ~ 40 ms) va them nhieu Gauss nhe.
"""
import numpy as np

MAX_SHIFT = 5
NOISE_STD = 0.05


def fit_input(Xtrain):
    mu = Xtrain.mean(axis=(0, 2), keepdims=True)
    sd = Xtrain.std(axis=(0, 2), keepdims=True) + 1e-6

    def transform(X):
        return ((X - mu) / sd).astype(np.float32)
    return transform


def augment(xb, rng):
    """xb (batch, kenh, mau): dich thoi gian ngau nhien tung trial (dem 0 hai dau) + nhieu Gauss."""
    out = np.zeros_like(xb)
    for i in range(len(xb)):
        s = rng.randint(-MAX_SHIFT, MAX_SHIFT + 1)
        if s > 0:
            out[i, :, s:] = xb[i, :, :-s]
        elif s < 0:
            out[i, :, :s] = xb[i, :, -s:]
        else:
            out[i] = xb[i]
    return (out + rng.randn(*out.shape).astype(np.float32) * NOISE_STD).astype(np.float32)
