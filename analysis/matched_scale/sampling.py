"""Plan from benchmark trial metadata only. Array indices follow common.load_data.load_all."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from common import config
from common.splits import cross_subject_folds, within_subject_folds


def reference_trials():
    # Cross predictions contain every subject once, in original within-person epoch order.
    path = config.MODELS / "m1_lda/output/results/cross_preds.csv.gz"
    df = pd.read_csv(path, usecols=["subject", "fold", "seed", "y_true"])
    df = df.loc[df.seed == config.SEED].sort_values("subject", kind="stable").reset_index(drop=True)
    if df.empty or not df.y_true.isin([0, 1]).all():
        raise ValueError("Missing binary trial metadata for benchmark seed")
    df["trial_id"] = [f"sub-{s:02d}/{i}" for s, i in zip(df.subject, df.groupby("subject").cumcount())]
    return df


@dataclass
class Fold:
    protocol: str
    subject: int  # zero denotes a cross-subject fold
    k: int
    pool: np.ndarray
    test: np.ndarray

    @property
    def key(self):
        return f"{self.protocol}-s{self.subject:02d}-f{self.k}"


def folds(y, groups):
    for subject in np.unique(groups):
        idx = np.flatnonzero(groups == subject)
        for k, (tr, te) in enumerate(within_subject_folds(y[idx])):
            yield Fold("within", int(subject), k, idx[tr], idx[te])
    for k, (tr, te) in enumerate(cross_subject_folds(groups)):
        yield Fold("cross", 0, k, tr, te)


def quotas(budget):
    targets = round(budget * 0.142)
    if not 0 < targets < budget:
        raise ValueError("Budget must allow both classes at the requested ratio")
    return np.array([budget - targets, targets])


VAL = np.array([30, 5])


def capacity(fold, y, groups, needed):
    pool = fold.pool
    total = np.bincount(y[pool], minlength=2)
    people = np.unique(groups[pool])
    if fold.protocol == "within":
        eligible = people if np.all(total >= needed + VAL) else []
    else:
        eligible = []
        for s in people:
            counts = np.bincount(y[pool[groups[pool] == s]], minlength=2)
            if np.all(counts >= VAL) and np.all(total - counts >= needed):
                eligible.append(s)
    return total, eligible


def audit(all_folds, y, groups, budget):
    needed = quotas(budget)
    rows = []
    for f in all_folds:
        total, eligible = capacity(f, y, groups, needed)
        rows.append(dict(protocol=f.protocol, within_subject=f.subject or None, fold=f.k,
                         pool=len(f.pool), standard=total[0], target=total[1],
                         subjects=len(np.unique(groups[f.pool])), test=len(f.test),
                         eligible_validation_subjects=len(eligible), feasible=bool(len(eligible))))
    return pd.DataFrame(rows)


def draw(pool, y, groups, counts, rng):
    """Per class, draw without replacement, favoring people least represented so far."""
    subjects = rng.permutation(np.unique(groups[pool]))
    used = dict.fromkeys(subjects, 0)
    selected = []
    for label in (1, 0):
        by_person = {s: list(rng.permutation(pool[(groups[pool] == s) & (y[pool] == label)]))
                     for s in subjects}
        for _ in range(counts[label]):
            person = min((s for s in subjects if by_person[s]), key=used.get)
            selected.append(by_person[person].pop())
            used[person] += 1
    return np.sort(selected)


def sample(fold, y, groups, budget, sampling_seed):
    needed = quotas(budget)
    _, eligible = capacity(fold, y, groups, needed)
    if not len(eligible):
        raise ValueError(f"{fold.key} cannot supply the fixed quotas")
    rng = np.random.default_rng([sampling_seed, fold.subject, fold.k])
    pool = fold.pool
    if fold.protocol == "cross":
        held = groups[pool] == rng.choice(eligible)
        validation = draw(pool[held], y, groups, VAL, rng)
        train_pool = pool[~held]
    else:
        validation = draw(pool, y, groups, VAL, rng)
        train_pool = np.setdiff1d(pool, validation)
    return draw(train_pool, y, groups, needed, rng), validation
