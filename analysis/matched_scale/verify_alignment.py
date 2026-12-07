"""Verify the supplied cohort against the first FIF audit and the two saved smoke manifests."""
import argparse
import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from analysis.matched_scale.alignment import align_channels
from analysis.matched_scale.run import ROOT, arguments, digest, manifest
from analysis.matched_scale.sampling import audit, folds, reference_trials, sample
from common import config, load_data
from models.m3_random_forest.input import ROI, roi_index


def verify(epochs, dest):
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise FileExistsError(dest)
    initial = ROOT / "output/smoke/epochs-audit-01"
    prior = ROOT / "output/smoke/smoke-n200-s42/manifests"
    files = pd.read_csv(initial / "subjects.csv")
    original = pd.read_csv(initial / "current_events.csv.gz")
    reference = reference_trials()
    config.DATA_EPOCHS = epochs
    eligible = load_data.valid_subjects()
    assert eligible == sorted(reference.subject.unique()) and len(eligible) == 41
    assert sorted(files.file) == sorted(p.name for p in epochs.glob("*-epo.fif"))
    canonical = mne.read_epochs(epochs / "sub-01-epo.fif", preload=False, verbose=False).ch_names
    assert len(canonical) == len(set(canonical)) == 126
    assert [canonical[i] for i in roi_index(canonical)] == list(ROI)
    events, subjects = [], []
    for r in files.itertuples():
        s = int(r.subject[4:])
        path = epochs / r.file
        assert digest(path) == r.sha256, path
        ep = mne.read_epochs(path, preload=False, verbose=False)
        names = ep.ch_names
        assert len(names) == len(set(names)) == 126 and set(names) == set(canonical)
        if s not in eligible:
            continue
        binary = ep[["standard", "target"]]
        X, y, _, names = load_data.load_subject(s)
        aligned, perm = align_channels(X, names, canonical)
        assert aligned.shape == (len(y), 126, 128)
        assert [names[i] for i in perm] == canonical
        for j, name in enumerate(canonical):
            assert np.array_equal(aligned[:, j], X[:, names.index(name)]), (s, name)
        assert np.array_equal(y, binary.events[:, 2] == binary.event_id["target"])
        events.append(pd.DataFrame(dict(subject=s, subject_trial=np.arange(len(y)), event_sample=binary.events[:, 0],
                      event_code=binary.events[:, 2], selection=binary.selection, label=y)))
        subjects.append(dict(subject=s, trials=len(y), moved=sum(i != j for i,j in enumerate(perm))))
    actual = pd.concat(events, ignore_index=True).rename_axis("global_index").reset_index()
    pd.testing.assert_frame_equal(actual.astype("int64"), original, check_exact=True)
    g, y = actual.subject.to_numpy(), actual.label.to_numpy()
    assert np.array_equal(g, reference.subject) and np.array_equal(y, reference.y_true)
    assert np.bincount(y).tolist() == [18858, 3132]
    a = arguments(["--smoke"])
    partitions = list(folds(y, g))
    table = audit(partitions, y, g, a.budget)
    assert table.protocol.value_counts().to_dict() == {"within": 205, "cross": 5} and table.feasible.all()
    archive_within = pd.read_csv(config.MODELS / "m1_lda/output/results/within_preds.csv.gz",
                                 usecols=["subject", "fold", "seed", "y_true"])
    by_fold = archive_within[archive_within.seed == config.SEED].groupby(["subject", "fold"]).y_true
    for f in partitions:
        tr, va = sample(f, y, g, a.budget, a.sampling_seed)
        idx = np.r_[tr, va, f.test]
        assert len(np.unique(idx)) == len(idx) and np.isin(np.r_[tr, va], f.pool).all()
        assert np.bincount(y[tr]).tolist() == [172, 28] and np.bincount(y[va]).tolist() == [30, 5]
        if f.protocol == "cross":
            assert np.array_equal(f.test, np.flatnonzero(reference.fold == f.k))
            train, valid, test = (set(g[ids]) for ids in (tr, va, f.test))
            assert len(valid) == 1 and train.isdisjoint(valid | test) and valid.isdisjoint(test)
        else:
            assert len(set(g[idx])) == 1 and np.array_equal(y[f.test], by_fold.get_group((f.subject, f.k)))
        if f.key in ("within-s01-f0", "cross-s00-f0"):
            old = pd.read_csv(prior / (f.key + ".csv"))
            rebuilt = manifest(reference, f, tr, va, a).reset_index(drop=True)
            pd.testing.assert_frame_equal(old, rebuilt, check_dtype=False, check_exact=True)
            aligned_events = actual.iloc[old["index"]].reset_index(drop=True)
            ids = [f"sub-{s:02d}/{i}" for s, i in zip(aligned_events.subject, aligned_events.subject_trial)]
            assert ids == list(old.trial_id)
            old.join(aligned_events[["event_sample", "event_code", "selection"]]).to_csv(dest / (f.key+".csv"), index=False)
    table.to_csv(dest / "audit_actual.csv", index=False)
    pd.DataFrame(subjects).to_csv(dest / "subjects_aligned.csv", index=False)
    print(json.dumps(dict(hash_matches=len(files), subjects=len(subjects), trials=len(y), folds=len(table),
                          smoke_manifests=2, roi_channels=len(ROI))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("epochs", type=Path)
    p.add_argument("dest", type=Path)
    verify(**vars(p.parse_args()))
