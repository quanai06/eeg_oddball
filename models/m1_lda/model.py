"""M1: LDA co shrinkage (Ledoit-Wolf) - baseline kinh dien cho P300 (Blankertz et al., 2011)."""
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build_model():
    # priors bang nhau -> diem so da can bang lop (nguong 0.5 hop ly voi du lieu mat can bang 85/15)
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5])
    return make_pipeline(StandardScaler(), lda)   # scaler chi fit tren tap train (nam trong pipeline)
