"""Input rieng cua M2: epoch tho kenh x thoi gian, loc them 1-20 Hz (bang tan cua P300), chi giu 0-800 ms."""
import numpy as np
from scipy.signal import butter, sosfiltfilt

from common import config

BAND = (1.0, 20.0)


def make_input(X, times=None):
    """X (n, kenh, mau) -> (n, kenh, mau) da loc 1-20 Hz (zero-phase), bo 200 ms baseline dau."""
    sos = butter(4, BAND, btype="bandpass", fs=config.SFREQ_OUT, output="sos")
    Xf = sosfiltfilt(sos, X, axis=-1)
    n_base = int(round(-config.TMIN * config.SFREQ_OUT))
    return np.ascontiguousarray(Xf[:, :, n_base:]).astype(np.float64)
