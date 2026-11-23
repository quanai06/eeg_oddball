"""Tien xu ly CHUNG: du lieu tho BrainVision -> epochs sach (data/epochs/sub-XX-epo.fif).

Thu tu cac buoc (moi buoc co ly do):
 1. Doc file, doi ten kenh cho khop montage chuan, bo 2 kenh tai (khong nam tren da dau).
 2. Loc notch 50 Hz (nhieu luoi dien).
 3. Phat hien kenh hong (pyprep: do lech, nhieu tan so cao, tuong quan, mat tin hieu) va noi suy.
 4. Them lai kenh tham chieu FCz (gia tri 0) roi tham chieu trung binh (dung chuan, khong lech).
 5. Ban sao de fit ICA: loc 1-100 Hz, giam mau 250 Hz (ICA can high-pass >= 1 Hz de on dinh),
    fit ICA (Picard, extended infomax), gan nhan bang ICLabel, loai thanh phan nhay mat / co / tim / nhieu.
 6. Du lieu chinh: loc 0.1-30 Hz (giu song cham cua P300), ap dung ICA da fit.
 7. Cat epoch -200..800 ms quanh kich thich, hieu chinh baseline (-200..0 ms).
 8. Loai epoch nhieu bang nguong bien do toan cuc tu dong (autoreject.get_rejection_threshold).
 9. Giam mau 128 Hz, luu epochs (ca standard, target, distractor) + file QC.
Thong ke hanh vi (hit rate, false alarm, RT) tinh tu phan hoi phim (S 1) de loai nguoi lam sai de bai.

Chay:
    python -m common.preprocess --subjects 1 2
    python -m common.preprocess --all        # bo qua nguoi da xu ly xong
"""
import argparse
import json
import logging
import re
import warnings
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from autoreject import get_rejection_threshold
from mne.preprocessing import ICA
from mne_icalabel import label_components
from pyprep import NoisyChannels

from common import config

warnings.filterwarnings("ignore", category=RuntimeWarning)
mne.set_log_level("WARNING")

EVENT_ID = {"standard": 1, "target": 2, "distractor": 3}
QC_DIR = config.DATA_EPOCHS / "qc"
RT_WINDOW = (0.15, 1.2)  # giay: phan hoi trong cua so nay duoc tinh la tra loi kich thich


def setup_logging(tag):
    config.LOGS.mkdir(exist_ok=True)
    path = config.LOGS / f"preprocess_{tag}_{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True,
                        handlers=[logging.FileHandler(path), logging.StreamHandler()])


def load_raw(sub):
    path = config.DATA_RAW / sub / "eeg" / f"{sub}_task-{config.TASK}_eeg.vhdr"
    raw = mne.io.read_raw_brainvision(path, preload=True, verbose="ERROR")
    raw.rename_channels({"TP9 LEFT EAR": "TP9", "TP10 RIGHT EAR": "TP10", "O9": "I1", "O10": "I2"})
    raw.drop_channels(["TP9", "TP10"])  # dien cuc o tai, khong nam tren da dau
    raw.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="raise")
    return raw


def behaviour(raw):
    """Hit rate, false alarm rate, RT tu phan hoi phim (S 1)."""
    ann = raw.annotations
    desc = np.array([d.replace("Stimulus/", "") for d in ann.description])
    on = ann.onset
    resp = on[desc == "S  1"]
    out = {}
    for name, code in (("standard", "S  5"), ("target", "S  6"), ("distractor", "S  7")):
        stim = on[desc == code]
        rts = []
        for t in stim:
            r = resp[(resp >= t + RT_WINDOW[0]) & (resp <= t + RT_WINDOW[1])]
            rts.append(r[0] - t if len(r) else np.nan)
        rts = np.array(rts)
        out[f"n_{name}"] = int(len(stim))
        out[f"resp_rate_{name}"] = float(np.mean(~np.isnan(rts))) if len(stim) else np.nan
        if name == "target":
            out["rt_target_ms"] = float(np.nanmean(rts) * 1000) if np.any(~np.isnan(rts)) else np.nan
    out["hit_rate"] = out["resp_rate_target"]
    out["fa_rate"] = float(np.mean([out["resp_rate_standard"], out["resp_rate_distractor"]]))
    return out


def prepare_raw(sub, qc):
    """Buoc 1-4: doc, notch, kenh hong + noi suy, them FCz, tham chieu trung binh."""
    raw = load_raw(sub)
    qc.update(behaviour(raw))
    logging.info("%s: %d kenh, %.0f s, hit=%.2f resp_standard=%.2f", sub, len(raw.ch_names),
                 raw.times[-1], qc["hit_rate"], qc["resp_rate_standard"])
    raw.notch_filter([config.NOTCH_FREQ, 2 * config.NOTCH_FREQ], verbose="ERROR")
    nc = NoisyChannels(raw, random_state=config.SEED)
    nc.find_all_bads(ransac=False)
    bads = sorted(nc.get_bads())
    qc["n_bad_channels"] = len(bads)
    qc["bad_channels"] = " ".join(bads)
    logging.info("%s: kenh hong (%d): %s", sub, len(bads), bads)
    raw.info["bads"] = bads
    if bads:
        raw.interpolate_bads(reset_bads=True, verbose="ERROR")
    mne.add_reference_channels(raw, "FCz", copy=False)
    raw.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="raise")
    raw.set_eeg_reference("average", projection=False, verbose="ERROR")
    return raw


def fit_ica(raw):
    """Buoc 5: ICA tren ban sao 1-100 Hz, 250 Hz; gan nhan ICLabel. Tra ve (ica, labels, probs, raw_ica)."""
    raw_ica = raw.copy().filter(1.0, 100.0, verbose="ERROR").resample(250, verbose="ERROR")
    ica = ICA(n_components=config.ICA_N_COMPONENTS, method="picard", max_iter=500,
              fit_params=dict(ortho=False, extended=True), random_state=config.ICA_RANDOM_STATE)
    ica.fit(raw_ica, verbose="ERROR")
    lab = label_components(raw_ica, ica, method="iclabel")
    return ica, list(lab["labels"]), np.asarray(lab["y_pred_proba"]), raw_ica


def select_exclude(labels, probs, policy=None):
    """Chon thanh phan ICA can loai theo chinh sach {nhan: nguong xac suat}."""
    policy = config.ICA_EXCLUDE_POLICY if policy is None else policy
    return [i for i, (l, p) in enumerate(zip(labels, probs)) if l in policy and p >= policy[l]]


def make_epochs(raw, ica, exclude):
    """Buoc 6-8: loc 0.1-30 Hz, ap dung ICA, cat epoch, loai epoch nhieu. Tra ve (epochs, nguong)."""
    r = raw.copy()
    r.filter(config.L_FREQ, config.H_FREQ, verbose="ERROR")
    ica.exclude = list(exclude)
    ica.apply(r, verbose="ERROR")
    events, _ = mne.events_from_annotations(
        r, event_id={f"Stimulus/{config.EVENT_STANDARD}": 1, f"Stimulus/{config.EVENT_TARGET}": 2,
                     f"Stimulus/{config.EVENT_DISTRACTOR}": 3}, verbose="ERROR")
    epochs = mne.Epochs(r, events, EVENT_ID, tmin=config.TMIN, tmax=config.TMAX,
                        baseline=config.BASELINE, preload=True, reject=None, verbose="ERROR")
    n_before = {k: int(len(epochs[k])) for k in EVENT_ID}
    thr = get_rejection_threshold(epochs, ch_types="eeg", random_state=config.SEED, verbose=False)
    # chan tren cung: neu CV chon nguong qua cao (vd sub-03: 1597 uV) thi van giu lai epoch nhieu nang
    thr = {"eeg": min(thr["eeg"], config.REJECT_CAP_UV * 1e-6)}
    epochs.drop_bad(reject=thr, verbose="ERROR")
    return epochs, thr, n_before


def preprocess_subject(sub):
    qc = {"subject": sub}
    raw = prepare_raw(sub, qc)
    ica, labels, probs, raw_ica = fit_ica(raw)
    exclude = select_exclude(labels, probs)
    qc["n_ica_components"] = int(ica.n_components_)
    qc["n_ica_excluded"] = len(exclude)
    qc["ica_excluded_labels"] = " ".join(labels[i].replace(" ", "_") for i in exclude)
    qc["ica_label_counts"] = " ".join(f"{l.replace(' ', '_')}:{labels.count(l)}" for l in sorted(set(labels)))
    logging.info("%s: ICA %d thanh phan, loai %d: %s", sub, ica.n_components_, len(exclude),
                 [labels[i] for i in exclude])
    if exclude:
        QC_DIR.mkdir(parents=True, exist_ok=True)
        fig = ica.plot_components(picks=exclude[:20], show=False)
        fig = fig[0] if isinstance(fig, list) else fig
        fig.savefig(QC_DIR / f"{sub}_ica_excluded.png", dpi=80)
        plt.close("all")
    del raw_ica
    epochs, thr, n_before = make_epochs(raw, ica, exclude)
    qc.update({f"epochs_before_{k}": v for k, v in n_before.items()})
    qc["reject_threshold_uV"] = float(thr["eeg"] * 1e6)
    qc.update({f"epochs_after_{k}": int(len(epochs[k])) for k in EVENT_ID})
    logging.info("%s: nguong %.0f uV, con lai %s", sub, thr["eeg"] * 1e6, {k: len(epochs[k]) for k in EVENT_ID})
    epochs.resample(config.SFREQ_OUT, verbose="ERROR")
    config.DATA_EPOCHS.mkdir(parents=True, exist_ok=True)
    epochs.save(config.DATA_EPOCHS / f"{sub}-epo.fif", overwrite=True, verbose="ERROR")
    QC_DIR.mkdir(parents=True, exist_ok=True)
    (QC_DIR / f"{sub}.json").write_text(json.dumps(qc, indent=1))
    return qc


def build_qc_table():
    rows = [json.loads(p.read_text()) for p in sorted(QC_DIR.glob("sub-*.json"))]
    df = pd.DataFrame(rows)
    if len(df):
        df.to_csv(config.DATA_EPOCHS / "qc_summary.csv", index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    subjects = range(1, config.N_SUBJECTS + 1) if args.all else args.subjects
    setup_logging("all" if args.all else "_".join(map(str, subjects)))
    for s in subjects:
        sub = f"sub-{s:02d}"
        done = (config.DATA_EPOCHS / f"{sub}-epo.fif").exists()
        vhdr = config.DATA_RAW / sub / "eeg" / f"{sub}_task-{config.TASK}_eeg.eeg"
        n_ch = 127
        if done and not args.force:
            continue
        if not vhdr.exists():
            logging.info("%s: chua tai xong, bo qua", sub)
            continue
        # file .eeg phai du dung luong: so diem x 127 kenh x 4 byte
        m = re.search(r"DataPoints=(\d+)", (vhdr.with_suffix(".vhdr")).read_text())
        if not m or vhdr.stat().st_size < int(m.group(1)) * n_ch * 4:
            logging.info("%s: file .eeg chua tai du, bo qua", sub)
            continue
        try:
            preprocess_subject(sub)
        except Exception:
            logging.exception("%s: LOI tien xu ly", sub)
    df = build_qc_table()
    if len(df):
        logging.info("\n%s", df[["subject", "hit_rate", "fa_rate", "n_bad_channels", "n_ica_excluded",
                                 "epochs_after_standard", "epochs_after_target"]].to_string(index=False))


if __name__ == "__main__":
    main()
