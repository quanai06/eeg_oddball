"""M2: xDAWN + hiep phuong sai Riemann + Logistic Regression (Barachant & Congedo; thang nhieu cuoc thi BCI P300).

Them buoc PCA khong gian (giu 99% phuong sai, ~30 thanh phan) truoc xDAWN: du lieu sau noi suy kenh hong,
tham chieu trung binh va loai thanh phan ICA bi THIEU HANG (hang ~91 tren 126 kenh) -> bo loc xDAWN mat on dinh
(AUC 0.54 khi khong co PCA, 0.76 khi co PCA tren thu nghiem sub-01). Day la buoc chuan khi dung xDAWN tren du lieu mat do cao.
"""
import numpy as np
from pyriemann.estimation import XdawnCovariances
from pyriemann.tangentspace import TangentSpace
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


class SpatialPCA(BaseEstimator, TransformerMixin):
    """PCA + lam trang tren truc KENH; hoc tren tap train (fit), ap dung cho tung trial (transform)."""

    def __init__(self, var_kept=0.99):
        self.var_kept = var_kept

    def fit(self, X, y=None):
        Z = X.transpose(1, 0, 2).reshape(X.shape[1], -1)
        w, V = np.linalg.eigh(np.cov(Z))
        w, V = w[::-1], V[:, ::-1]
        k = int(np.searchsorted(np.cumsum(w) / w.sum(), self.var_kept) + 1)
        self.W_ = V[:, :k].T / np.sqrt(w[:k])[:, None]
        return self

    def transform(self, X):
        return np.einsum("kc,nct->nkt", self.W_, X)


class WhitenedXdawnCovariances(BaseEstimator, TransformerMixin):
    """SpatialPCA (lam trang) -> XdawnCovariances voi hiep phuong sai nen = ma tran don vi.

    Sau khi lam trang, hiep phuong sai du lieu train bang dung ma tran don vi, nen khong can uoc luong lai.
    (Uoc luong lai bang OAS gay loi 'not positive definite' o mot so fold do nhieu so hoc; xem README.)
    """

    def __init__(self, var_kept=0.99, nfilter=4):
        self.var_kept = var_kept
        self.nfilter = nfilter

    def fit(self, X, y):
        self.pca_ = SpatialPCA(self.var_kept).fit(X)
        k = self.pca_.W_.shape[0]
        self.xd_ = XdawnCovariances(nfilter=self.nfilter, estimator="oas", baseline_cov=np.eye(k))
        self.xd_.fit(self.pca_.transform(X), y)
        return self

    def transform(self, X):
        return self.xd_.transform(self.pca_.transform(X))


def build_model(seed=0):
    return make_pipeline(
        WhitenedXdawnCovariances(var_kept=0.99, nfilter=4),   # PCA 99% phuong sai + xDAWN (4 bo loc moi lop)
        TangentSpace(metric="riemann"),
        LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=seed),
    )
