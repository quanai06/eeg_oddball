"""M3: Random Forest (Breiman) tren dac trung thu cong. Khong can chuan hoa, co feature importance san.

Xac suat cua RF khong duoc can bang lop (du da dung class_weight) -> nguong 0.5 lam sensitivity rat thap.
De cong bang voi cac mo hinh khac, nguong duoc chon tren du doan OUT-OF-BAG cua tap TRAIN (toi uu balanced accuracy),
roi dich logit de nguong do tuong ung 0.5. AUC khong doi (phep bien doi don dieu), tap test khong bi dung.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score


class CalibratedRF:
    def __init__(self, seed=0):
        self.rf = RandomForestClassifier(n_estimators=500, max_features="sqrt", min_samples_leaf=3,
                                         class_weight="balanced_subsample", oob_score=True, n_jobs=2, random_state=seed)

    def fit(self, X, y):
        self.rf.fit(X, y)
        oob = np.nan_to_num(self.rf.oob_decision_function_[:, 1], nan=0.5)
        grid = np.linspace(0.05, 0.95, 91)
        self.thr_ = grid[int(np.argmax([balanced_accuracy_score(y, oob >= g) for g in grid]))]
        return self

    def predict_proba(self, X):
        p = np.clip(self.rf.predict_proba(X)[:, 1], 1e-4, 1 - 1e-4)
        z = np.log(p / (1 - p)) - np.log(self.thr_ / (1 - self.thr_))
        s = 1 / (1 + np.exp(-z))
        return np.column_stack([1 - s, s])


def build_model(seed=0):
    return CalibratedRF(seed)
