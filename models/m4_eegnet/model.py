"""M4: EEGNet (Lawhern et al., 2018) - CNN nho gon cho EEG, ban goc da duoc thu tren P300. ~3.2 nghin tham so."""
from braindecode.models import EEGNet

from common import config


def build_model(n_chans, n_times):
    return EEGNet(n_chans=n_chans, n_outputs=2, n_times=n_times, sfreq=config.SFREQ_OUT,
                  F1=8, D=2, kernel_length=64, drop_prob=0.25)
