"""Run a single-seed matched experiment. A mode must be chosen explicitly."""
import argparse
import hashlib
import importlib
import json
import logging
import re
import sys
from time import perf_counter
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from filelock import FileLock
from sklearn.metrics import confusion_matrix

from analysis.matched_scale.sampling import audit, folds, reference_trials, sample
from analysis.matched_scale.alignment import align_channels
from common import config


ROOT = Path(__file__).resolve().parent
MODELS = dict(M1="m1_lda", M2="m2_xdawn_riemann", M3="m3_random_forest",
              M4="m4_eegnet", M5="m5_eeg_conformer")
METRICS = ["auc", "bal_acc", "f1_target", "sensitivity", "specificity"]


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    for name in ("smoke", "full"):
        mode.add_argument("--" + name, dest="mode", action="store_const", const=name)
    p.add_argument("--budget", type=int, default=200)
    p.add_argument("--sampling-seed", "--seed", type=int, default=42)
    p.add_argument("--model-seed", type=int, default=42)
    p.add_argument("--models", nargs="+", type=str.upper, choices=MODELS, default=list(MODELS))
    p.add_argument("--protocols", nargs="+", choices=["within", "cross"], default=["within", "cross"])
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--epochs-dir", type=Path, default=config.DATA_EPOCHS)
    p.add_argument("--run-id", help="New directory name, also required for --resume")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args(argv)
    if a.resume and not a.run_id:
        p.error("--resume requires --run-id")
    if a.run_id and not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", a.run_id):
        p.error("Use letters, digits, hyphens and underscores for --run-id")
    if not all(0 <= seed < 2**32 for seed in (a.sampling_seed, a.model_seed)):
        p.error("Seeds must be unsigned 32-bit integers")
    if a.mode == "smoke" and (a.sampling_seed, a.model_seed) != (42, 42):
        p.error("Smoke uses sampling seed 42 and model seed 42")
    a.models = sorted(set(a.models))
    a.protocols = list(dict.fromkeys(a.protocols))
    return a


def immutable(path, data):
    """Publish a file atomically or verify that the existing file is identical."""
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Resume mismatch: {path}")
    else:
        tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        tmp.write_bytes(data)
        tmp.replace(path)


def record(path, obj):
    immutable(path, (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(trials, f, tr, va, a):
    idx = np.concatenate((tr, va, f.test))
    df = trials.iloc[idx][["trial_id", "subject", "y_true"]].copy()
    df.insert(0, "index", idx)
    df["role"] = np.repeat(["train", "validation", "test"], [len(tr), len(va), len(f.test)])
    df["protocol"], df["fold"], df["fold_id"] = f.protocol, f.k, f.key
    df["sampling_seed"], df["model_seed"] = a.sampling_seed, a.model_seed
    return df


def plan(run, trials, a):
    y, g = trials.y_true.to_numpy(), trials.subject.to_numpy()
    all_folds = list(folds(y, g))
    for f in all_folds:
        if f.protocol == "cross" and not np.array_equal(f.test, np.flatnonzero(trials.fold == f.k)):
            raise ValueError("Cross test partition differs from benchmark")
    table = audit(all_folds, y, g, a.budget)
    immutable(run / "audit.csv", table.to_csv(index=False).encode())
    if not table.feasible.all():
        raise ValueError(f"Budget {a.budget} infeasible; see audit.csv. Choose a lower global budget.")
    selected = []
    for protocol in a.protocols:
        matches = [f for f in all_folds if f.protocol == protocol]
        selected.extend(matches[:1] if a.mode == "smoke" else matches)
    (run / "manifests").mkdir(exist_ok=True)
    jobs = []
    planned = []
    for f in selected:
        tr, va = sample(f, y, g, a.budget, a.sampling_seed)
        frame = manifest(trials, f, tr, va, a)
        immutable(run / "manifests" / (f.key + ".csv"), frame.to_csv(index=False).encode())
        jobs.append((f, tr, va))
        for model in a.models:
            planned.append(dict(model=model, fold_id=f.key, train=len(tr), train_subjects=len(set(g[tr])),
                                train_target=int(y[tr].sum()), validation=len(va), test=len(f.test),
                                sampling_seed=a.sampling_seed, model_seed=a.model_seed))
    immutable(run / "fit_plan.csv", pd.DataFrame(planned).to_csv(index=False).encode())
    return jobs


def load_signals(run, trials, a):
    expected = sorted(trials.subject.unique())
    epoch_dir = a.epochs_dir.resolve()
    paths = [epoch_dir / "qc_summary.csv", *(epoch_dir / f"sub-{s:02d}-epo.fif" for s in expected)]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{epoch_dir}: missing {len(missing)} files, starting with {missing[:3]}")
    from common import load_data

    config.DATA_EPOCHS = epoch_dir  # Process-local path used by baseline loaders, including M3.
    if load_data.valid_subjects() != expected:
        raise ValueError("QC-eligible cohort differs from the archived benchmark")
    record(run / "data_hashes.json", {p.name: digest(p) for p in paths})
    X = None
    permutations = {}
    for s, rows in trials.groupby("subject", sort=True):
        Xi, yi, _, channels = load_data.load_subject(s)
        if not np.array_equal(yi, rows.y_true):
            raise ValueError(f"Trial order/class sequence differs from benchmark for sub-{s:02d}")
        if X is None:
            if s != 1 or Xi.shape[1:] != (126, config.N_SAMPLES):
                raise ValueError("Expected sub-01 with 126 electrodes as reference")
            X = np.empty((len(trials), *Xi.shape[1:]), dtype=Xi.dtype)
            montage = channels
        aligned, perm = align_channels(Xi, channels, montage)
        if channels != montage:
            permutations[f"sub-{s:02d}"] = perm
        X[rows.index] = aligned
    record(run / "channel_alignment.json", dict(reference="sub-01", canonical=montage,
           source_index_for_canonical_index=permutations))
    return X


def fit_one(run, model, X, trials, f, tr, va, a):
    from common.evaluate import THRESHOLD, compute_metrics

    y, g, te = trials.y_true.to_numpy(), trials.subject.to_numpy(), f.test
    module = importlib.import_module(f"models.{MODELS[model]}.train")
    options = {}
    if model in ("M4", "M5"):
        options.update(validation=(X[va], y[va]), device=a.device)
    start = perf_counter()
    if model == "M2":
        # Filtering and fitted transforms operate per trial. Bound the float64 test intermediates.
        estimator = module.build_model(a.model_seed).fit(module.make_input(X[tr]), y[tr])
        score = np.concatenate([estimator.predict_proba(module.make_input(X[te[i:i + 128]]))[:, 1]
                                for i in range(0, len(te), 128)])
    else:
        score = np.asarray(module.fit_predict(X[tr], y[tr], g[tr], X[te],
                                              a.model_seed, f.protocol, **options))
    elapsed = perf_counter() - start
    if score.shape != (len(te),) or not np.isfinite(score).all() or np.any((score < 0) | (score > 1)):
        raise ValueError("Invalid prediction vector")
    info = dict(model=model, protocol=f.protocol, fold=f.k, fold_id=f.key,
                sampling_seed=a.sampling_seed, model_seed=a.model_seed, n_train=len(tr),
                n_train_target=int(y[tr].sum()), n_train_subjects=len(set(g[tr])),
                n_validation=len(va), n_validation_subjects=len(set(g[va])),
                runtime_s=elapsed, device=options.get("device", "cpu"))
    rows = []
    for s in np.unique(g[te]):
        mask = g[te] == s
        tn, fp, fn, tp = confusion_matrix(y[te][mask], score[mask] >= THRESHOLD, labels=[0, 1]).ravel()
        rows.append(dict(**info, subject=s, n_test=int(mask.sum()), n_target=int(y[te][mask].sum()),
                         n_standard=int(mask.sum()-y[te][mask].sum()), tn=tn, fp=fp, fn=fn, tp=tp,
                         **compute_metrics(y[te][mask], score[mask])))
    dest = run / "fits" / f"{f.key}-{model}"
    tmp = dest.with_name(".partial-" + uuid4().hex)
    tmp.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(tmp / "metrics.csv", index=False)
    preds = trials.iloc[te][["trial_id", "subject", "y_true"]].copy()
    preds.assign(index=te, score=score, **info).to_csv(tmp / "predictions.csv.gz", index=False)
    tmp.rename(dest)


def execute(run, a):
    settings = {k: v for k, v in vars(a).items() if k not in ("resume", "run_id", "epochs_dir")}
    record(run / "config.json", dict(settings, channel_order="sub-01"))
    trials = reference_trials()
    jobs = plan(run, trials, a)
    expected = [(f, tr, va, m) for f, tr, va in jobs for m in a.models]
    logging.info("Audited all folds. Planned %d fits. Run directory %s", len(expected), run)
    X = load_signals(run, trials, a)
    packages = ["numpy", "scipy", "scikit-learn", "pandas", "mne"]
    if "M2" in a.models:
        packages.append("pyriemann")
    if "M3" in a.models:
        packages.append("PyWavelets")
    if {"M4", "M5"}.intersection(a.models):
        import torch
        if a.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        packages.extend(["torch", "braindecode"])
    sources = [ROOT / "run.py", ROOT / "sampling.py", ROOT / "alignment.py"]
    sources.extend(config.ROOT / "common" / (name + ".py") for name in
                   ["config", "splits", "load_data", "evaluate", "dl_train"])
    for m in a.models:
        sources.extend(config.MODELS / MODELS[m] / (name + ".py") for name in ["train", "model", "input"])
    record(run / "environment.json", dict(python=sys.version, versions={p: version(p) for p in packages},
           code={p.relative_to(config.ROOT).as_posix(): digest(p) for p in sources}))
    failures = 0
    for f, tr, va, model in expected:
        if (run / "fits" / f"{f.key}-{model}").is_dir():
            continue
        logging.info("START %s %s train=%d validation=%d test=%d", f.key, model, len(tr), len(va), len(f.test))
        try:
            fit_one(run, model, X, trials, f, tr, va, a)
            logging.info("SUCCESS %s %s", f.key, model)
        except Exception:
            failures += 1
            logging.exception("FAILED %s %s", f.key, model)
    if failures:
        raise RuntimeError(f"{failures} fits failed; resume to retry unfinished fits")
    metrics = pd.concat([pd.read_csv(run / "fits" / f"{f.key}-{m}" / "metrics.csv")
                         for f, _, _, m in expected], ignore_index=True)
    output_metrics = [*METRICS, "acc", "precision"]
    participants = metrics.groupby(["model", "protocol", "subject"])[output_metrics].mean().reset_index()
    summary = participants.groupby(["model", "protocol"])[output_metrics].mean().reset_index()
    for name, df in [("metrics", metrics), ("participants", participants), ("summary", summary)]:
        immutable(run / f"{name}.csv", df.to_csv(index=False).encode())
    record(run / "complete.json", {"fits": len(expected), "mode": a.mode})
    logging.info("Complete: %d fits", len(expected))


def main():
    a = arguments()
    run = ROOT / "output" / a.mode / (a.run_id or f"{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}")
    if a.resume:
        if not run.is_dir():
            raise FileNotFoundError(run)
    else:
        run.mkdir(parents=True, exist_ok=False)
    with FileLock(str(run / ".lock"), timeout=0):
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True,
                            handlers=[logging.FileHandler(run / "run.log", encoding="utf-8"), logging.StreamHandler()])
        try:
            execute(run, a)
        except Exception:
            logging.exception("Run stopped")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
