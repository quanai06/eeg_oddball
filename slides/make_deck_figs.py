"""Hinh rieng cho slide (chu to, cung bang mau voi bai bao). Chay tu thu muc eeg_oddball:
    .venv/bin/python slides/make_deck_figs.py"""
import sys
from pathlib import Path

sys.path.insert(0, ".")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import config
from paper import figstyle as S

OUT = Path("slides/deck/assets/figures"); OUT.mkdir(parents=True, exist_ok=True)
RES = config.ANALYSIS_OUT / "results"
NAVY = "#002147"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "axes.edgecolor": "#8a8a8a",
                     "axes.labelcolor": "#444444", "xtick.color": "#444444", "ytick.color": "#444444", "pdf.fonttype": 42,
                     "legend.frameon": False})
NAMES = {"M1_LDA": "LDA", "M2_XdawnRiemann": "xDAWN + Riemann", "M3_RandomForest": "Random Forest", "M4_EEGNet": "EEGNet", "M5_EEGConformer": "EEG-Conformer"}
rng = np.random.RandomState(0)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight"); fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=220); plt.close(fig)


# 1) ERP o Pz va Fz
d = np.load("paper/cache/erp.npz"); std, tgt, ch = d["std"], d["tgt"], list(d["ch"])
T = (np.arange(128) - 26) / 128 * 1000
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7), sharex=True)
for ax, c in zip(axes, ("Fz", "Pz")):
    i = ch.index(c)
    for arr, col, lab in ((std, S.C_STD, "Frequent (standard)"), (tgt, S.C_TGT, "Rare (target)")):
        m, se = arr[:, i].mean(0), arr[:, i].std(0, ddof=1) / np.sqrt(len(arr))
        ax.fill_between(T, m - se, m + se, color=col, alpha=0.2, linewidth=0); ax.plot(T, m, color=col, lw=2.2, label=lab)
    ax.axvspan(300, 600, color="#000", alpha=0.06, linewidth=0); ax.axhline(0, color="#999", lw=0.7); ax.axvline(0, color="#999", lw=0.7)
    ax.set_title(c, loc="left", fontweight="bold", color=NAVY); ax.set_xlabel("Time after stimulus (ms)")
axes[0].set_ylabel("Amplitude (µV)"); axes[1].legend(loc="upper right", fontsize=9)
save(fig, "erp_fz_pz")

# 2) AUC cua 5 mo hinh, 2 giao thuc
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.1), sharey=True)
for ax, s, title in zip(axes, ("within", "cross"), ("Within-subject", "Cross-subject (unseen people)")):
    d = pd.read_csv(RES / f"summary_{s}.csv").set_index("model").loc[S.MODELS]
    y = np.arange(len(S.MODELS))[::-1]
    for yi, (m, r) in zip(y, d.iterrows()):
        ax.plot([r.auc_ci_lo, r.auc_ci_hi], [yi, yi], color=S.COL[m], lw=3.2, solid_capstyle="round")
        ax.scatter([r.auc_mean], [yi], s=75, color=S.COL[m], zorder=3, edgecolor="white", linewidth=1)
        ax.text(r.auc_ci_hi + 0.004, yi, f"{r.auc_mean:.3f}", va="center", fontsize=10.5, fontweight="bold" if m == d.auc_mean.idxmax() else "normal")
    ax.set_yticks(y); ax.set_yticklabels([NAMES[m] for m in S.MODELS]); ax.set_xlim(0.86, 1.0)
    ax.set_title(title, loc="left", fontweight="bold", color=NAVY); ax.set_xlabel("ROC-AUC (mean, 95% CI)")
    ax.grid(axis="x", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
save(fig, "auc_models")

# 3) Hieu DL - truyen thong theo nguoi
fig, ax = plt.subplots(figsize=(3.6, 3.0))
for k, s in enumerate(("within", "cross")):
    w = pd.read_csv(RES / f"per_subject_{s}.csv").pivot(index="subject", columns="model", values="auc")
    dd = w[["M4_EEGNet", "M5_EEGConformer"]].mean(axis=1) - w[["M1_LDA", "M2_XdawnRiemann", "M3_RandomForest"]].mean(axis=1)
    col = "#c4447a" if s == "cross" else "#eda100"
    ax.scatter(k + rng.uniform(-0.2, 0.2, len(dd)), dd, s=22, color=col, alpha=0.75, edgecolor="white", linewidth=0.4, zorder=3)
    ax.plot([k - 0.28, k + 0.28], [dd.mean()] * 2, color="#222", lw=2.6, zorder=4)
    ax.text(k, 0.146, f"{int((dd > 0).sum())}/{len(dd)} people\nDL better", ha="center", va="top", fontsize=9.5, color="#444")
ax.axhline(0, color="#888", lw=0.9); ax.set_xticks([0, 1]); ax.set_xticklabels(["Within-\nsubject", "Cross-\nsubject"]); ax.set_xlim(-0.6, 1.6); ax.set_ylim(-0.05, 0.15)
ax.set_ylabel("AUC: deep − classical"); ax.grid(axis="y", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
save(fig, "deep_vs_classical")

# 4) Che kenh
fig, ax = plt.subplots(figsize=(4.0, 3.0))
labs = ["Parieto-\noccipital", "Frontal", "Random"]
for mi, m in enumerate(("M4_EEGNet", "M5_EEGConformer")):
    dr = "m4_eegnet" if m == "M4_EEGNet" else "m5_eeg_conformer"
    o = pd.read_csv(config.MODELS / dr / "output" / "results" / "explain_channel_occlusion.csv")
    drop = np.stack([o.base - o.parietal, o.base - o.frontal, o.base - o.random_mean], 1)
    x = np.arange(3) + (-0.18 if mi == 0 else 0.18)
    ax.bar(x, drop.mean(0), width=0.32, color=S.COL[m], alpha=0.9, label=NAMES[m], zorder=2)
    ax.scatter(np.repeat(x[None], 5, 0).ravel(), drop.ravel(), s=13, color="#222", alpha=0.55, zorder=3)
ax.set_xticks(range(3)); ax.set_xticklabels(labs); ax.set_ylabel("AUC drop when 15\nchannels are silenced"); ax.legend(fontsize=9.5, loc="upper right")
ax.grid(axis="y", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
save(fig, "occlusion_groups")

# 5) Che theo thoi gian
fig, ax = plt.subplots(figsize=(4.2, 3.0))
diff = np.abs((tgt - std).mean(0)).sum(0); diff = (diff - diff.min()) / (diff.max() - diff.min())
ax.fill_between(T, 0, diff * 0.04, color=S.C_TGT, alpha=0.13, linewidth=0, label="ERP |target − standard| (scaled)")
for m in ("M4_EEGNet", "M5_EEGConformer"):
    dr = "m4_eegnet" if m == "M4_EEGNet" else "m5_eeg_conformer"
    t = pd.read_csv(config.MODELS / dr / "output" / "results" / "explain_time_occlusion.csv")
    ax.plot(t.window_center_s * 1000, t.auc_drop_mean, color=S.COL[m], lw=2.4, marker="o", ms=4, label=NAMES[m])
ax.axvspan(300, 600, color="#000", alpha=0.05, linewidth=0); ax.axhline(0, color="#888", lw=0.7)
ax.set_xlabel("Centre of the silenced 100-ms window (ms)"); ax.set_ylabel("AUC drop"); ax.set_xlim(-200, 800); ax.legend(fontsize=8.5, loc="upper left")
ax.grid(axis="y", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
save(fig, "occlusion_time")
print("ok", sorted(p.name for p in OUT.glob("*.pdf")))
