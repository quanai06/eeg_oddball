import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.matched_scale.run import arguments, immutable, manifest, plan
from analysis.matched_scale.sampling import VAL, audit, folds, reference_trials, sample
from common import config
from analysis.matched_scale.alignment import align_channels


class MatchedSampling(unittest.TestCase):
    def test_channel_alignment(self):
        X = np.arange(24).reshape(2, 3, 4)
        names = ["Cz", "Pz", "Fz"]
        ordered, perm = align_channels(X, names, ["Fz", "Cz", "Pz"])
        self.assertEqual(perm, [2, 0, 1])
        np.testing.assert_array_equal(ordered[:, [1, 2, 0]], X)
        self.assertIs(align_channels(X, names, names)[0], X)
        for invalid in (["Cz", "Pz", "Pz"], ["Cz", "Pz", "F3"]):
            with self.assertRaises(ValueError):
                align_channels(X, invalid, names)

    @classmethod
    def setUpClass(cls):
        cls.trials = reference_trials()
        cls.y = cls.trials.y_true.to_numpy()
        cls.g = cls.trials.subject.to_numpy()
        cls.folds = list(folds(cls.y, cls.g))
        cls.smoke = [next(f for f in cls.folds if f.protocol == p) for p in ("within", "cross")]

    def test_audit_and_benchmark_partitions(self):
        table = audit(self.folds, self.y, self.g, 200)
        self.assertEqual(table.protocol.value_counts().to_dict(), {"within": 205, "cross": 5})
        self.assertTrue(table.feasible.all())
        ref = pd.read_csv(config.MODELS / "m1_lda/output/results/within_preds.csv.gz",
                          usecols=["subject", "fold", "seed", "y_true"])
        labels = ref[ref.seed == config.SEED].groupby(["subject", "fold"]).y_true
        for f in self.folds:
            if f.protocol == "within":
                np.testing.assert_array_equal(self.y[f.test], labels.get_group((f.subject, f.k)))
            else:
                np.testing.assert_array_equal(f.test, np.flatnonzero(self.trials.fold == f.k))

    def test_actual_indices_counts_subjects_and_balance(self):
        for f in self.folds:
            tr, va = sample(f, self.y, self.g, 200, 42)
            idx = np.r_[tr, va, f.test]
            self.assertEqual(len(set(idx)), len(idx))
            self.assertTrue(set(np.r_[tr, va]).issubset(f.pool))
            np.testing.assert_array_equal(np.bincount(self.y[tr]), [172, 28])
            np.testing.assert_array_equal(np.bincount(self.y[va]), VAL)
            train_people, val_people, test_people = (set(self.g[x]) for x in (tr, va, f.test))
            self.assertEqual(len(val_people), 1)
            if f.protocol == "cross":
                self.assertTrue(train_people.isdisjoint(val_people | test_people))
                self.assertTrue(val_people.isdisjoint(test_people))
                counts = np.unique(self.g[tr], return_counts=True)[1]
                self.assertEqual(len(counts), len(set(self.g[f.pool])) - 1)
                self.assertLessEqual(np.ptp(counts), 1)
            else:
                self.assertEqual(train_people, {f.subject})
                self.assertEqual(train_people, val_people)

    def test_reproducible_and_independent_of_test_and_model(self):
        a = arguments(["--smoke"])
        for f in self.smoke:
            tr, va = sample(f, self.y, self.g, 200, 42)
            y = self.y.copy()
            y[f.test] = 1 - y[f.test]
            again = sample(f, y, self.g, 200, 42)
            for original, replay in zip((tr, va), again):
                np.testing.assert_array_equal(original, replay)
            frame = manifest(self.trials, f, tr, va, a)
            for role, idx in [("train", tr), ("validation", va), ("test", f.test)]:
                np.testing.assert_array_equal(frame.loc[frame.role == role, "index"], idx)
            self.assertTrue(frame.trial_id.is_unique)
            changed = arguments(["--full", "--model-seed", "43"])
            other = manifest(self.trials, f, *sample(f, self.y, self.g, 200, changed.sampling_seed), changed)
            pd.testing.assert_frame_equal(frame.drop(columns="model_seed"), other.drop(columns="model_seed"))

    def test_modes_and_resume_protection(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for args in ([], ["--smoke", "--full"], ["--smoke", "--resume"], ["--smoke", "--seed", "43"]):
                with self.assertRaises(SystemExit):
                    arguments(args)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.json"
            immutable(path, b"first")
            immutable(path, b"first")
            with self.assertRaises(ValueError):
                immutable(path, b"different")
            self.assertEqual(path.read_bytes(), b"first")

    def test_smoke_plan_shares_two_manifests_across_ten_fits(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            jobs = plan(path, self.trials, arguments(["--smoke"]))
            self.assertEqual([f.key for f, _, _ in jobs], ["within-s01-f0", "cross-s00-f0"])
            planned = pd.read_csv(path / "fit_plan.csv")
            self.assertEqual(len(planned), 10)
            self.assertEqual(len(list((path / "manifests").glob("*.csv"))), 2)
            for f, tr, va in jobs:
                part = planned.loc[planned.fold_id == f.key]
                self.assertEqual(set(part.model), {"M1", "M2", "M3", "M4", "M5"})
                frame = pd.read_csv(path / "manifests" / (f.key + ".csv"))
                for role, idx in [("train", tr), ("validation", va), ("test", f.test)]:
                    np.testing.assert_array_equal(frame.loc[frame.role == role, "index"], idx)


if __name__ == "__main__":
    unittest.main()
