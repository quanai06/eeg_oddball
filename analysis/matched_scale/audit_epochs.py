"""Read-only inspection of supplied FIFs. Write evidence into a new audit directory."""
import argparse
import hashlib
import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from PIL import Image

from common import config
from common.load_data import TIMES
from common.splits import cross_subject_folds, within_subject_folds


def qc_matches(row, report):
    for key, value in report.items():
        if isinstance(value, (float, int)):
            if not np.isclose(value, float(row[key]), rtol=1e-12, atol=1e-12):
                return False
        elif value != row[key]:
            return False
    return set(report) == set(row.index)


def inspect(epochs, dest):
    dest.mkdir(parents=True, exist_ok=False)
    qc = pd.read_csv(epochs / "qc_summary.csv", keep_default_na=False)
    if not qc.subject.is_unique:
        raise ValueError("Duplicate subject in QC summary")
    qc = qc.set_index("subject", drop=False)
    source = config.MODELS / "m1_lda/output/results"
    refs = {p: pd.read_csv(source / f"{p}_preds.csv.gz") for p in ("within", "cross")}
    refs = {p: df[df.seed == config.SEED] for p, df in refs.items()}
    rows, events = [], []
    montage = None
    for file in sorted(epochs.glob("sub-*-epo.fif")):
        subject = file.name.removesuffix("-epo.fif")
        sid = int(subject.split("-")[1])
        row = qc.loc[subject]
        kept = (row.hit_rate >= config.MIN_HIT_RATE and row.resp_rate_standard <= config.MAX_FA_RATE
                and row.n_bad_channels <= config.MAX_BAD_CHANNELS)
        report = json.loads((epochs / "qc" / (subject + ".json")).read_text())
        png = epochs / "qc" / (subject + "_ica_excluded.png")
        with Image.open(png) as image:
            image.verify()
        with file.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        ep = mne.read_epochs(file, preload=True, verbose="error")
        X = ep.get_data(copy=False)
        evt = ep.events
        counts = {c: int(sum(evt[:, 2] == code)) for c, code in ep.event_id.items()}
        binary = ep[["standard", "target"]]
        y = (binary.events[:, 2] == ep.event_id["target"]).astype(int)
        cross = refs["cross"].loc[refs["cross"].subject == sid]
        within = refs["within"].loc[refs["within"].subject == sid]
        if montage is None:
            montage = ep.ch_names
        p2p = np.ptp(X, axis=2)
        before = sum(row[f"epochs_before_{c}"] for c in counts)
        after = sum(row[f"epochs_after_{c}"] for c in counts)
        qc_counts = all(counts[c] == row[f"epochs_after_{c}"] for c in counts)
        drop_idx = np.array([i for i, reasons in enumerate(ep.drop_log) if not reasons])
        within_ok = all(np.array_equal(within.loc[within.fold == k, "y_true"], y[te])
                        for k, (_, te) in enumerate(within_subject_folds(y))) if kept else within.empty
        withins = len(within) == (len(y) if kept else 0)
        entry = dict(subject=subject, file=file.name, sha256=sha, cohort=bool(kept),
                     trials=len(ep), binary=len(y), **counts, channels=len(ep.ch_names), samples=len(ep.times),
                     sfreq=ep.info["sfreq"], first_s=ep.times[0], last_s=ep.times[-1],
                     axis_ok=np.allclose(ep.times, TIMES), highpass=ep.info["highpass"], lowpass=ep.info["lowpass"],
                     baseline_start=ep.baseline[0], baseline_end=ep.baseline[1],
                     custom_reference=int(ep.info["custom_ref_applied"]), bads_remaining=len(ep.info["bads"]),
                     order_ok=ep.ch_names == montage and len(set(montage)) == len(montage),
                     eeg_only=set(ep.get_channel_types()) == {"eeg"},
                     all_finite=np.isfinite(X).all(), flat_trials=int((p2p.max(axis=1) == 0).sum()),
                     flat_channel_trials=int((p2p == 0).sum()), max_abs_uV=np.abs(X).max()*1e6,
                     max_ptp_uV=p2p.max()*1e6, reference_mean_abs_max_uV=np.abs(X.mean(axis=1)).max()*1e6,
                     qc_json_ok=qc_matches(row, report), qc_after_ok=qc_counts,
                     reject_uV=ep.reject["eeg"]*1e6, threshold_ok=np.isclose(ep.reject["eeg"]*1e6,row.reject_threshold_uV),
                     rejected=int(before-after), drop_log_ok=len(ep.drop_log)==before and np.array_equal(drop_idx, ep.selection),
                     event_order_ok=bool((np.diff(evt[:, 0])>0).all() and (np.diff(ep.selection)>0).all()),
                     codes_ok=ep.event_id == dict(standard=1, target=2, distractor=3),
                     ica_components=row.n_ica_components, ica_excluded=row.n_ica_excluded, bad_channels_qc=row.n_bad_channels,
                     proc_history=len(ep.info["proc_history"]), has_metadata=ep.metadata is not None,
                     cross_labels_ok=np.array_equal(cross.y_true, y) if kept else cross.empty,
                     within_labels_ok=within_ok and withins)
        rows.append(entry)
        if kept:
            events.append(pd.DataFrame(dict(subject=sid, subject_trial=np.arange(len(y)),
                               event_sample=binary.events[:,0], event_code=binary.events[:,2],
                               selection=binary.selection, label=y)))
        print(subject, X.shape, "QC kept" if kept else "QC excluded", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(dest / "subjects.csv", index=False)
    ev = pd.concat(events, ignore_index=True)
    ev.index.name = "global_index"
    ev.to_csv(dest / "current_events.csv.gz")
    file_ids = set(table.subject)
    sets_ok = file_ids == set(qc.index) == {p.stem for p in (epochs/"qc").glob("*.json")}
    test_ok = all(np.array_equal(ev.subject.iloc[te].to_numpy(), refs["cross"].loc[refs["cross"].fold==k, "subject"])
                  for k, (_,te) in enumerate(cross_subject_folds(ev.subject.to_numpy())))
    print("QC/FIF/JSON subjects agree:", sets_ok, "cross test order agrees:", test_ok)
    print("LDA columns:", list(refs["cross"]), list(refs["within"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("epochs", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    inspect(args.epochs, args.dest)
