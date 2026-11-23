"""M5: EEG-Conformer (Song et al., 2023) = CNN (thoi gian + khong gian) + Transformer encoder (self-attention).

Tham so mac dinh cua thu vien thiet ke cho chuoi dai (~4 s, 250 Hz) nen duoc chinh lai cho cua so 1 s, 128 Hz:
loc thoi gian 16 mau (125 ms), pooling 16/4 -> ~25 token cho Transformer, 3 lop attention.
"""
from braindecode.models import EEGConformer

from common import config


def build_model(n_chans, n_times):
    return EEGConformer(n_chans=n_chans, n_outputs=2, n_times=n_times, sfreq=config.SFREQ_OUT,
                        n_filters_time=40, filter_time_length=16, pool_time_length=16, pool_time_stride=4,
                        drop_prob=0.5, num_layers=3, num_heads=10, att_drop_prob=0.3)
