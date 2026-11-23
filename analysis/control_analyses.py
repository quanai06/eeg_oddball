"""Phan tich doi chung: nguoi tham gia chi bam phim voi TARGET (RT ~570 ms) -> bo phan loai co the dung dien the van dong
chu khong chi P300. Ba kiem tra (cross-subject, LDA co shrinkage, AUC theo nguoi):
  1. Giai ma theo thoi gian: AUC tai tung mau thoi gian -> hai lop tach duoc tu thoi diem nao (so voi RT).
  2. Gioi han cua so: chi dung 100-400 ms (truoc phan lon cac lan bam phim) so voi 100-600 ms va 400-600 ms.
  3. Standard vs DISTRACTOR (cung khong bam phim): neu van tach tot thi tin hieu khong chi la van dong.
Chay: python -m analysis.control_analyses
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import config
from common.load_data import TIMES, load_all
from common.plot_utils import BLUE, GRAY, INK, MUTED, ORANGE, style
from common.splits import cross_subject_folds
from models.m1_lda.input import window_means

OUT = config.ANALYSIS_OUT
LDA = lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5]))


def cv_auc(F, y, g):
    """AUC theo nguoi, cross-subject (cung cac fold nhu cac mo hinh chinh)."""
    folds = cross_subject_folds(g)
    s = np.zeros(len(y))
    for tr, te in folds:
        s[te] = LDA().fit(F[tr], y[tr]).predict_proba(F[te])[:, 1]
    return {int(k): roc_auc_score(y[g == k], s[g == k]) for k in sorted(set(g))}


def main():
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    X, y, g, times, ch = load_all(classes=("standard", "target", "distractor"))
    qc = pd.read_csv(config.DATA_EPOCHS / "qc_summary.csv")
    rt = qc[qc["subject"].str[4:6].astype(int).isin(set(g))]["rt_target_ms"]
    print("RT target (ms): mean %.0f, sd %.0f" % (rt.mean(), rt.std()))

    m_tgt = np.isin(y, (0, 1))
    Xt, yt, gt = X[m_tgt], y[m_tgt], g[m_tgt]

    # 1) giai ma theo thoi gian (trung binh 3 mau lien tiep de giam nhieu), cross-subject
    curve = []
    for i in range(1, len(TIMES) - 1):
        F = Xt[:, :, i - 1:i + 2].mean(2)
        curve.append(pd.Series(cv_auc(F, yt, gt)))
    tc = pd.concat(curve, axis=1).T
    tc.index = TIMES[1:-1]
    tc.to_csv(OUT / "results" / "control_time_decoding_per_subject.csv")
    mean, se = tc.mean(1), tc.std(1, ddof=1) / np.sqrt(tc.shape[1])

    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=160)
    ax.axvspan(rt.mean() - rt.std(), rt.mean() + rt.std(), color=ORANGE, alpha=0.12, linewidth=0)
    ax.axvline(rt.mean(), color=ORANGE, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(rt.mean() + 8, 0.52, "thời gian phản ứng\ntrung bình (±SD)", fontsize=8, color=MUTED, va="bottom")
    ax.fill_between(tc.index * 1000, mean - se, mean + se, color=BLUE, alpha=0.2, linewidth=0)
    ax.plot(tc.index * 1000, mean, color=BLUE, linewidth=2)
    ax.axhline(0.5, color=GRAY, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.axvline(0, color=GRAY, linewidth=0.8)
    ax.set_xlabel("Thời gian sau kích thích (ms)", fontsize=9, color=MUTED)
    ax.set_ylabel("AUC (xuyên người, LDA từng mẫu thời gian)", fontsize=8.5, color=MUTED)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "control_time_decoding.png")
    plt.close(fig)
    onset = tc.index[np.argmax((mean - 1.96 * se) > 0.5)] * 1000
    peak_t = tc.index[mean.values.argmax()] * 1000
    print("giai ma theo thoi gian: khoi dau (CI duoi > 0.5) %.0f ms, dinh %.3f tai %.0f ms" % (onset, mean.max(), peak_t))

    # 2) gioi han cua so thoi gian
    rows = []
    for name, (a, b) in {"100-600 ms (M1 day du)": (0.10, 0.60), "100-400 ms (truoc phan lon lan bam phim)": (0.10, 0.40),
                         "400-600 ms (chi doan sau)": (0.40, 0.60)}.items():
        n = int(round((b - a) / 0.05))
        wins = [(a + 0.05 * i, a + 0.05 * (i + 1)) for i in range(n)]
        F = window_means(Xt, TIMES, wins).reshape(len(Xt), -1)
        per = pd.Series(cv_auc(F, yt, gt))
        rows.append({"analysis": f"standard vs target, {name}", "auc_mean": per.mean(), "auc_sd": per.std(ddof=1), "n_subjects": len(per)})
    # 3) standard vs distractor (khong bam phim), cua so day du
    m_dis = np.isin(y, (0, 2))
    Xd, yd, gd = X[m_dis], (y[m_dis] == 2).astype(int), g[m_dis]
    wins = [(0.10 + 0.05 * i, 0.15 + 0.05 * i) for i in range(10)]
    per = pd.Series(cv_auc(window_means(Xd, TIMES, wins).reshape(len(Xd), -1), yd, gd))
    rows.append({"analysis": "standard vs distractor (khong bam phim), 100-600 ms", "auc_mean": per.mean(), "auc_sd": per.std(ddof=1), "n_subjects": len(per)})
    # 3b) target vs distractor: khac nhau o viec bam phim va y nghia nhiem vu
    m_td = np.isin(y, (1, 2))
    Xe, ye, ge = X[m_td], (y[m_td] == 1).astype(int), g[m_td]
    per = pd.Series(cv_auc(window_means(Xe, TIMES, wins).reshape(len(Xe), -1), ye, ge))
    rows.append({"analysis": "target vs distractor, 100-600 ms", "auc_mean": per.mean(), "auc_sd": per.std(ddof=1), "n_subjects": len(per)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results" / "control_summary.csv", index=False)
    print(df.round(3).to_string(index=False))
    pd.Series({"rt_mean_ms": rt.mean(), "rt_sd_ms": rt.std(), "onset_ms": onset, "peak_auc": mean.max(), "peak_ms": peak_t}).to_csv(
        OUT / "results" / "control_time_stats.csv", header=["value"])


if __name__ == "__main__":
    main()
