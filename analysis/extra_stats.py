"""Thong ke bo sung cho bai bao: (1) Friedman omnibus + hang trung binh (Demsar 2006), (2) within vs cross cho tung mo hinh
(Wilcoxon ghep cap theo nguoi), (3) do hieu qua cua hoc sau theo tung nguoi (so nguoi thang), (4) tuong quan AUC giua cac mo hinh.
Chay: python -m analysis.extra_stats"""
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

from common import config

RES = config.ANALYSIS_OUT / "results"
MODELS = ["M1_LDA", "M2_XdawnRiemann", "M3_RandomForest", "M4_EEGNet", "M5_EEGConformer"]


def main():
    out = {}
    wide = {}
    for s in ("within", "cross"):
        d = pd.read_csv(RES / f"per_subject_{s}.csv").pivot(index="subject", columns="model", values="auc")[MODELS]
        wide[s] = d
        chi, p = friedmanchisquare(*[d[m].values for m in MODELS])
        ranks = np.array([rankdata(-r) for r in d.values])      # hang 1 = AUC cao nhat
        kendall_w = chi / (len(d) * (len(MODELS) - 1))
        out[s] = {"friedman_chi2": chi, "df": len(MODELS) - 1, "p": p, "n": len(d), "kendall_W": kendall_w}
        pd.DataFrame({"model": MODELS, "avg_rank": ranks.mean(0), "n_first": (ranks == 1).sum(0)}).to_csv(
            RES / f"friedman_ranks_{s}.csv", index=False)
    pd.DataFrame(out).T.to_csv(RES / "friedman_omnibus.csv")
    rows = []
    for m in MODELS:
        d = (wide["cross"][m] - wide["within"][m]).dropna()
        stat, p = wilcoxon(d)
        rows.append({"model": m, "within_mean": wide["within"][m].mean(), "cross_mean": wide["cross"][m].mean(),
                     "mean_diff_cross_minus_within": d.mean(), "p": p, "n_cross_better": int((d > 0).sum()), "n": len(d)})
    pd.DataFrame(rows).to_csv(RES / "within_vs_cross.csv", index=False)
    print(pd.DataFrame(out).T.round(5).to_string()); print(pd.DataFrame(rows).round(4).to_string(index=False))
    for s in ("within", "cross"):
        print(s, pd.read_csv(RES / f"friedman_ranks_{s}.csv").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
