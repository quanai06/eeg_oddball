"""Gop ket qua 5 mo hinh -> bang tong hop, kiem dinh thong ke (RQ1, RQ2), bieu do so sanh.

Don vi thong ke = NGUOI THAM GIA (diem cua moi nguoi = trung binh qua fold va seed), vi cac fold/seed cua
cung mot nguoi khong doc lap. Kiem dinh: Wilcoxon signed-rank ghep cap theo nguoi tren AUC, hieu chinh Holm.

Chay:  python -m analysis.compare_models
Dau ra: analysis/output/results/*.csv, analysis/output/figures/*.png
"""
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

from common import config

MODELS = ["M1_LDA", "M2_XdawnRiemann", "M3_RandomForest", "M4_EEGNet", "M5_EEGConformer"]
FAMILY = {"M1_LDA": "ML", "M2_XdawnRiemann": "ML", "M3_RandomForest": "ML", "M4_EEGNet": "DL", "M5_EEGConformer": "DL"}
SHORT = {"M1_LDA": "M1 LDA", "M2_XdawnRiemann": "M2 xDAWN+Riemann", "M3_RandomForest": "M3 Random Forest",
         "M4_EEGNet": "M4 EEGNet", "M5_EEGConformer": "M5 EEG-Conformer"}
COLORS = {"M1_LDA": "#2a78d6", "M2_XdawnRiemann": "#eb6834", "M3_RandomForest": "#1baf7a",
          "M4_EEGNet": "#eda100", "M5_EEGConformer": "#e87ba4"}   # palette tham chieu da kiem chung, thu tu co dinh
METRICS = ["auc", "bal_acc", "f1_target", "sensitivity", "specificity"]
OUT = config.ANALYSIS_OUT
rng = np.random.RandomState(config.SEED)


def load_metrics(setting):
    frames = []
    for m in MODELS:
        p = config.MODELS / {"M1_LDA": "m1_lda", "M2_XdawnRiemann": "m2_xdawn_riemann", "M3_RandomForest": "m3_random_forest",
                             "M4_EEGNet": "m4_eegnet", "M5_EEGConformer": "m5_eeg_conformer"}[m] / "output" / "results" / f"{setting}_metrics.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    return pd.concat(frames) if frames else pd.DataFrame()


def per_subject(df):
    """Moi nguoi mot diem: trung binh qua fold va seed."""
    return df.groupby(["model", "subject"])[METRICS].mean().reset_index()


def boot_ci(x, n=10000, alpha=0.05):
    x = np.asarray(x)
    means = x[rng.randint(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])


def summarize(ps):
    rows = []
    for m, g in ps.groupby("model"):
        r = {"model": m, "family": FAMILY[m], "n_subjects": len(g)}
        for k in METRICS:
            r[f"{k}_mean"], r[f"{k}_sd"] = g[k].mean(), g[k].std(ddof=1)
        lo, hi = boot_ci(g["auc"])
        r["auc_ci_lo"], r["auc_ci_hi"] = lo, hi
        rows.append(r)
    return pd.DataFrame(rows).sort_values("auc_mean", ascending=False)


def paired_tests(ps, metric="auc"):
    """Wilcoxon signed-rank ghep cap theo nguoi + Holm + effect size (matched-pairs rank-biserial)."""
    wide = ps.pivot(index="subject", columns="model", values=metric)
    rows = []
    for a, b in itertools.combinations([m for m in MODELS if m in wide.columns], 2):
        d = (wide[a] - wide[b]).dropna()
        if len(d) < 6 or np.allclose(d, 0):
            continue
        stat, p = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        # rank-biserial: (W+ - W-) / (W+ + W-)
        ranks = pd.Series(np.abs(d.values)).rank().values
        wpos, wneg = ranks[d.values > 0].sum(), ranks[d.values < 0].sum()
        rb = (wpos - wneg) / (wpos + wneg)
        lo, hi = boot_ci(d.values)
        rows.append({"model_a": a, "model_b": b, "n": len(d), "mean_diff_auc": d.mean(), "ci_lo": lo, "ci_hi": hi,
                     "wilcoxon_W": stat, "p_raw": p, "effect_rank_biserial": rb})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = multipletests(out["p_raw"], method="holm")[1]
        out["significant_holm_0.05"] = out["p_holm"] < 0.05
    return out


def family_test(ps, metric="auc"):
    """RQ2: moi nguoi co 1 diem ML (trung binh 3 mo hinh) va 1 diem DL (trung binh 2 mo hinh); Wilcoxon ghep cap.
    Them: DL tot nhat vs ML tot nhat (theo trung binh AUC), de khong bi che lap boi mo hinh yeu."""
    wide = ps.pivot(index="subject", columns="model", values=metric)
    ml = wide[[m for m in MODELS if FAMILY[m] == "ML" and m in wide]].mean(axis=1)
    dl = wide[[m for m in MODELS if FAMILY[m] == "DL" and m in wide]].mean(axis=1)
    rows = []
    best_ml = wide[[m for m in MODELS if FAMILY[m] == "ML" and m in wide]].mean().idxmax()
    best_dl = wide[[m for m in MODELS if FAMILY[m] == "DL" and m in wide]].mean().idxmax()
    for name, a, b in [("DL (TB 2 mo hinh) vs ML (TB 3 mo hinh)", dl, ml),
                       (f"DL tot nhat ({best_dl}) vs ML tot nhat ({best_ml})", wide[best_dl], wide[best_ml])]:
        d = (a - b).dropna()
        stat, p = wilcoxon(d)
        lo, hi = boot_ci(d.values)
        rows.append({"comparison": name, "n": len(d), "mean_diff_auc": d.mean(), "ci_lo": lo, "ci_hi": hi,
                     "wins_DL": int((d > 0).sum()), "p": p})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ bieu do
def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b5b4ac")
    ax.tick_params(colors="#52514e", labelsize=9)
    ax.yaxis.grid(True, color="#e6e5df", linewidth=0.6)
    ax.set_axisbelow(True)


def plot_auc(ps, setting, path):
    order = [m for m in MODELS if m in set(ps["model"])]
    fig, ax = plt.subplots(figsize=(7.2, 3.9), dpi=160)
    rs = np.random.RandomState(1)
    for i, m in enumerate(order):
        v = ps.loc[ps.model == m, "auc"].values
        ax.boxplot(v, positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor="none", edgecolor=COLORS[m], linewidth=1.2),
                   whiskerprops=dict(color=COLORS[m], linewidth=1.2), capprops=dict(color=COLORS[m], linewidth=1.2),
                   medianprops=dict(color=COLORS[m], linewidth=2.2))
        ax.scatter(i + rs.uniform(-0.17, 0.17, len(v)), v, s=14, color=COLORS[m], alpha=0.65,
                   edgecolor="white", linewidth=0.5, zorder=3)
        ax.text(i, 1.012, f"{v.mean():.3f}", ha="center", va="bottom", fontsize=9, color="#0b0b0b",
                transform=ax.get_xaxis_transform())
    ax.axhline(0.5, color="#8a897f", linestyle=(0, (4, 3)), linewidth=0.9)
    ax.text(len(order) - 0.45, 0.505, "may mắn (0.5)", fontsize=8, color="#52514e", ha="right", va="bottom")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([SHORT[m].replace(" ", "\n", 1) for m in order], fontsize=9, color="#0b0b0b")
    ax.set_ylabel("ROC-AUC (mỗi chấm = 1 người)", fontsize=9, color="#52514e")
    ax.set_title(f"AUC theo mô hình, {'trong từng người' if setting == 'within' else 'xuyên người'}"
                 f" (trên: trung bình)", fontsize=10, color="#0b0b0b", loc="left", pad=22)
    style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_metrics_grid(summ, setting, path):
    order = [m for m in MODELS if m in set(summ["model"])]
    names = {"auc": "ROC-AUC", "bal_acc": "Balanced acc.", "f1_target": "F1 (target)", "sensitivity": "Sensitivity",
             "specificity": "Specificity"}
    fig, axes = plt.subplots(1, 5, figsize=(11, 2.9), dpi=160, sharey=False)
    for ax, k in zip(axes, METRICS):
        for i, m in enumerate(order):
            r = summ.loc[summ.model == m].iloc[0]
            ax.bar(i, r[f"{k}_mean"], width=0.62, color=COLORS[m])
            ax.errorbar(i, r[f"{k}_mean"], yerr=r[f"{k}_sd"], color="#3a3935", linewidth=0.9, capsize=2)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([f"M{MODELS.index(m) + 1}" for m in order], fontsize=9)
        ax.set_title(names[k], fontsize=9.5, color="#0b0b0b", loc="left")
        ax.set_ylim(0, 1.05)
        style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


MISUNDERSTOOD = (2, 14, 17)   # bai bao goc: 3 nguoi bam phim voi hau het kich thich hiem (hieu nham nhiem vu)


def robustness(ps, setting):
    """Do vung: loai 3 nguoi hieu nham nhiem vu, tinh lai AUC trung binh va so sanh DL vs ML."""
    sub = ps[~ps["subject"].isin(MISUNDERSTOOD)]
    summ = summarize(sub)
    summ.insert(0, "setting", setting)
    fam = family_test(sub) if {"M4_EEGNet", "M1_LDA"} <= set(sub.model) else pd.DataFrame()
    return summ, fam


def main():
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    report = {}
    for setting in ("within", "cross"):
        df = load_metrics(setting)
        if df.empty:
            continue
        ps = per_subject(df)
        ps.to_csv(OUT / "results" / f"per_subject_{setting}.csv", index=False)
        summ = summarize(ps)
        summ.to_csv(OUT / "results" / f"summary_{setting}.csv", index=False)
        tests = paired_tests(ps)
        tests.to_csv(OUT / "results" / f"pairwise_wilcoxon_{setting}.csv", index=False)
        fam = family_test(ps) if {"M4_EEGNet", "M1_LDA"} <= set(ps.model) else pd.DataFrame()
        fam.to_csv(OUT / "results" / f"family_test_{setting}.csv", index=False)
        rsumm, rfam = robustness(ps, setting)
        rsumm.to_csv(OUT / "results" / f"robustness_excl_misunderstood_{setting}.csv", index=False)
        rfam.to_csv(OUT / "results" / f"robustness_family_{setting}.csv", index=False)
        plot_auc(ps, setting, OUT / "figures" / f"auc_{setting}.png")
        plot_metrics_grid(summ, setting, OUT / "figures" / f"metrics_{setting}.png")
        report[setting] = {"best_model": summ.iloc[0]["model"], "best_auc": float(summ.iloc[0]["auc_mean"])}
        print(f"\n===== {setting} =====")
        print(summ[["model", "n_subjects", "auc_mean", "auc_sd", "auc_ci_lo", "auc_ci_hi", "bal_acc_mean",
                    "f1_target_mean", "sensitivity_mean", "specificity_mean"]].round(3).to_string(index=False))
        print(tests.round(4).to_string(index=False))
        print(fam.round(4).to_string(index=False))
    (OUT / "results" / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
