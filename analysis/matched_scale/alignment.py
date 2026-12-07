"""Canonical axis 1 is the electrode order in sub-01's FIF."""
import numpy as np


def align_channels(X, names, canonical):
    if len(canonical) != len(set(canonical)) or len(names) != len(set(names)):
        raise ValueError("Duplicate electrode names")
    if set(names) != set(canonical) or X.ndim != 3 or X.shape[1] != len(names):
        raise ValueError("Electrode set or tensor channel axis differs from reference")
    permutation = [names.index(name) for name in canonical]
    aligned = X if list(names) == list(canonical) else np.take(X, permutation, axis=1)
    return aligned, permutation
