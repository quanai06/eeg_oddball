"""Input rieng cua M4 (EEGNet): tensor kenh x thoi gian, z-score theo kenh (thong ke tu tap train)."""
import numpy as np


def fit_input(Xtrain):
    """Hoc mean/std theo kenh tren tap train; tra ve ham bien doi X -> float32."""
    mu = Xtrain.mean(axis=(0, 2), keepdims=True)
    sd = Xtrain.std(axis=(0, 2), keepdims=True) + 1e-6

    def transform(X):
        return ((X - mu) / sd).astype(np.float32)
    return transform
