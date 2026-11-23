"""Doc epochs da tien xu ly thanh mang numpy cho cac mo hinh.

X : (n_trial, n_kenh, n_mau) don vi microvolt, tan so 128 Hz, cua so -200..800 ms
y : 0 = standard, 1 = target
groups : chi so nguoi tham gia (int) cua tung trial
"""
import mne
import numpy as np
import pandas as pd

from common import config

mne.set_log_level("ERROR")
EVENT_TO_LABEL = {"standard": 0, "target": 1}
TIMES = (np.arange(config.N_SAMPLES) - config.T0_SAMPLE) / config.SFREQ_OUT   # giay



def available_subjects():
    return sorted(int(p.name[4:6]) for p in config.DATA_EPOCHS.glob("sub-*-epo.fif"))


def valid_subjects(verbose=False):
    """Nguoi da xu ly xong VA dat tieu chi hanh vi (hit rate cao, false alarm thap)."""
    qc = pd.read_csv(config.DATA_EPOCHS / "qc_summary.csv")
    qc["id"] = qc["subject"].str[4:6].astype(int)
    ok = (qc["hit_rate"] >= config.MIN_HIT_RATE) & (qc["resp_rate_standard"] <= config.MAX_FA_RATE)
    ok &= qc["n_bad_channels"] <= config.MAX_BAD_CHANNELS
    if verbose and (~ok).any():
        print("Loai:", qc.loc[~ok, ["subject", "hit_rate", "resp_rate_standard", "n_bad_channels"]].to_dict("records"))
    have = set(available_subjects())
    return sorted(i for i in qc.loc[ok, "id"].tolist() if i in have)


def load_subject(sub_id, classes=("standard", "target")):
    ep = mne.read_epochs(config.DATA_EPOCHS / f"sub-{sub_id:02d}-epo.fif", preload=True)
    ep = ep[list(classes)]
    X = ep.get_data(copy=True).astype(np.float32) * 1e6
    inv = {v: k for k, v in ep.event_id.items()}
    y = np.array([EVENT_TO_LABEL.get(inv[e], 2) for e in ep.events[:, 2]])
    assert X.shape[2] == config.N_SAMPLES and np.allclose(ep.times, TIMES, atol=1e-3), (X.shape, ep.times[[0, -1]])
    return X, y, ep.times, ep.ch_names


def load_all(subjects=None, classes=("standard", "target")):
    subjects = valid_subjects() if subjects is None else subjects
    Xs, ys, gs = [], [], []
    for s in subjects:
        X, y, times, ch_names = load_subject(s, classes)
        Xs.append(X); ys.append(y); gs.append(np.full(len(y), s))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs), times, ch_names
