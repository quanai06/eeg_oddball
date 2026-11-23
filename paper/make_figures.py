"""Ve toan bo hinh cua bai bao (vector PDF + PNG) tu ket qua da luu.

Chay: python -m paper.make_figures [ten_hinh ...]    (khong tham so = ve tat ca)
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from scipy import stats
from sklearn.metrics import roc_curve

from common import config
from common.load_data import TIMES, load_all
from paper import figstyle as S

RES = config.ANALYSIS_OUT / "results"
CACHE = Path("paper/cache")
T = TIMES * 1000
rng = np.random.RandomState(config.SEED)
mne.set_log_level("ERROR")


# ------------------------------------------------------------------ du lieu
def erp_cache():
    p = CACHE / "erp.npz"
    if not p.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        X, y, g, times, ch = load_all()
        subs = sorted(set(g))
        std = np.stack([X[(g == s) & (y == 0)].mean(0) for s in subs])
        tgt = np.stack([X[(g == s) & (y == 1)].mean(0) for s in subs])
        np.savez(p, std=std, tgt=tgt, subs=np.array(subs), ch=np.array(ch))
    d = np.load(p)
    return d["std"], d["tgt"], list(d["ch"]), d["subs"]


def per_subject(setting):
    return pd.read_csv(RES / f"per_subject_{setting}.csv")


def boot_ci(x, n=10000):
    x = np.asarray(x)
    m = x[rng.randint(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def make_info(ch):
    info = mne.create_info(list(ch), config.SFREQ_OUT, "eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="ignore")
    return info


def topo(ax, v, info, vlim, cmap="RdBu_r"):
    return mne.viz.plot_topomap(v, info, axes=ax, show=False, vlim=vlim, cmap=cmap, contours=0, sensors=False)[0]


# ------------------------------------------------------------------ Fig. ERP
def fig_erp():
    std, tgt, ch, subs = erp_cache()
    info = make_info(ch)
    fig = plt.figure(figsize=(S.W2, 2.95))
    gs = GridSpec(2, 5, figure=fig, height_ratios=[1.35, 1], hspace=0.55, wspace=0.55, left=0.07, right=0.93, top=0.93, bottom=0.02)
    # a-c: ERP o Fz, Cz, Pz
    axes = [fig.add_subplot(gs[0, 0:2 - 0][:] if False else gs[0, i]) for i in range(3)]
    for ax, c, letter in zip(axes, ("Fz", "Cz", "Pz"), "abc"):
        i = ch.index(c)
        for arr, col, name in ((std, S.C_STD, "Standard"), (tgt, S.C_TGT, "Target")):
            m, se = arr[:, i].mean(0), arr[:, i].std(0, ddof=1) / np.sqrt(len(arr))
            ax.fill_between(T, m - se, m + se, color=col, alpha=0.2, linewidth=0)
            ax.plot(T, m, color=col, label=name)
        ax.axvspan(300, 600, color="#000000", alpha=0.05, linewidth=0)
        ax.axhline(0, color=S.SPINE, linewidth=0.5)
        ax.axvline(0, color=S.SPINE, linewidth=0.5)
        ax.set_title(c, loc="left", fontsize=7.5)
        ax.set_xlabel("Time after stimulus (ms)")
        S.panel(ax, letter, dx=-0.2)
        S.grid(ax)
    axes[0].set_ylabel("Amplitude (µV)")
    axes[2].legend(loc="upper right", handlelength=1.2)
    # d: hieu ung P300 o Pz theo tung nguoi
    ax = fig.add_subplot(gs[0, 3:5])
    m = (T >= 300) & (T <= 600)
    d = (tgt - std)[:, :, m].mean(2)
    for c, col, off in (("Fz", "#2a78d6", 0), ("Cz", "#1baf7a", 1), ("Pz", S.C_TGT, 2)):
        v = d[:, ch.index(c)]
        ax.scatter(off + rng.uniform(-0.18, 0.18, len(v)), v, s=7, color=col, alpha=0.7, edgecolor="white", linewidth=0.3, zorder=3)
        lo, hi = boot_ci(v)
        ax.plot([off, off], [lo, hi], color=S.INK, linewidth=1.4, zorder=4)
        ax.plot([off - 0.22, off + 0.22], [v.mean()] * 2, color=S.INK, linewidth=1.4, zorder=4)
        ax.text(off, ax.get_ylim()[1] if False else 13.2, f"{(v > 0).sum()}/{len(v)} > 0", ha="center", fontsize=6.3, color=S.MUTED)
    ax.axhline(0, color=S.SPINE, linewidth=0.6)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["Fz", "Cz", "Pz"])
    ax.set_ylim(-8, 15)
    ax.set_ylabel("Target − standard, 300–600 ms (µV)")
    ax.set_title("Per-subject P300 effect", loc="left", fontsize=7.5)
    S.panel(ax, "d", dx=-0.2)
    S.grid(ax)
    # e: dia hinh
    diff = (tgt - std).mean(0)
    wins = [(100, 200), (200, 300), (300, 450), (450, 600), (600, 790)]
    vmax = 6.5
    for k, (a, b) in enumerate(wins):
        ax = fig.add_subplot(gs[1, k])
        v = diff[:, (T >= a) & (T < b)].mean(1)
        im = topo(ax, v, info, (-vmax, vmax))
        ax.set_title(f"{a}–{b} ms", fontsize=7, pad=2)
        if k == 0:
            S.panel(ax, "e", dx=-0.15, dy=0.95)
    cax = fig.add_axes([0.945, 0.06, 0.012, 0.3])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Target − standard (µV)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    S.save(fig, "fig_erp")


# ------------------------------------------------------------------ Fig. ket qua chinh
def mean_roc(model, setting, grid=np.linspace(0, 1, 101)):
    p = config.MODELS / {"M1_LDA": "m1_lda", "M2_XdawnRiemann": "m2_xdawn_riemann", "M3_RandomForest": "m3_random_forest",
                         "M4_EEGNet": "m4_eegnet", "M5_EEGConformer": "m5_eeg_conformer"}[model] / "output" / "results" / f"{setting}_preds.csv.gz"
    d = pd.read_csv(p)
    d = d[d.seed == d.seed.min()]
    tprs = []
    for s, g in d.groupby("subject"):
        f, t, _ = roc_curve(g.y_true, g.score)
        tprs.append(np.interp(grid, f, t))
    return grid, np.mean(tprs, 0)


def box_points(ax, ps, setting, models=S.MODELS, ylim=(0.5, 1.02)):
    rs = np.random.RandomState(1)
    for i, m in enumerate(models):
        v = ps.loc[ps.model == m, "auc"].values
        c = S.COL[m]
        ax.boxplot(v, positions=[i], widths=0.52, showfliers=False, patch_artist=True, manage_ticks=False,
                   boxprops=dict(facecolor="none", edgecolor=c, linewidth=0.9), whiskerprops=dict(color=c, linewidth=0.9),
                   capprops=dict(color=c, linewidth=0.9), medianprops=dict(color=c, linewidth=1.8))
        ax.scatter(i + rs.uniform(-0.17, 0.17, len(v)), v, s=6, color=c, alpha=0.65, edgecolor="white", linewidth=0.25, zorder=3)
        ax.scatter([i], [v.mean()], marker="D", s=14, color="white", edgecolor=c, linewidth=1.0, zorder=5)
        ax.text(i, 1.035, f"{v.mean():.3f}", ha="center", va="center", fontsize=6.5, color=S.INK)
    ax.axhline(0.5, color=S.SPINE, linestyle=(0, (3, 3)), linewidth=0.6)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([f"{S.SHORT[m]}\n{S.LABEL[m]}".replace("xDAWN-Riemann", "xDAWN-\nRiemann").replace("EEG-Conformer", "EEG-\nConformer").replace("Random Forest", "Random\nForest") for m in models], fontsize=6.2)
    ax.set_ylim(*ylim)
    ax.set_yticks(np.arange(0.5, 1.01, 0.1))
    ax.set_ylabel("ROC-AUC")
    S.grid(ax)


def fig_main():
    fig = plt.figure(figsize=(S.W2, 3.85))
    gs = GridSpec(2, 2, figure=fig, hspace=0.78, wspace=0.28, left=0.07, right=0.985, top=0.94, bottom=0.1)
    ps = {s: per_subject(s) for s in ("within", "cross")}
    for k, s in enumerate(("within", "cross")):
        ax = fig.add_subplot(gs[0, k])
        box_points(ax, ps[s], s, ylim=(0.5, 1.06))
        ax.set_title(S.SETTING[s] + f" (N = {ps[s].subject.nunique()})", loc="left", fontsize=7.5)
        S.panel(ax, "ab"[k], dx=-0.13)
    # c: ROC trung binh (cross)
    ax = fig.add_subplot(gs[1, 0])
    for m in S.MODELS:
        f, t = mean_roc(m, "cross")
        auc = ps["cross"].loc[ps["cross"].model == m, "auc"].mean()
        ax.plot(f, t, color=S.COL[m], label=f"{S.SHORT[m]} {S.LABEL[m]} ({auc:.3f})", linewidth=1.3)
    ax.plot([0, 1], [0, 1], color=S.SPINE, linestyle=(0, (3, 3)), linewidth=0.6)
    ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
    ax.set_title("Mean ROC curve, cross-subject", loc="left", fontsize=7.5)
    ax.legend(loc="lower right", fontsize=6, handlelength=1.3, title="mean AUC", title_fontsize=6)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    S.panel(ax, "c", dx=-0.13); S.grid(ax, "both")
    # d: so sanh ghep cap DL tot nhat vs ML tot nhat theo nguoi
    ax = fig.add_subplot(gs[1, 1])
    pairs = {"within": ("M4_EEGNet", "M1_LDA", "#eda100"), "cross": ("M5_EEGConformer", "M1_LDA", "#c4447a")}
    for s, mk in (("within", "o"), ("cross", "s")):
        dl, ml, col = pairs[s]
        w = ps[s].pivot(index="subject", columns="model", values="auc")
        wins = int((w[dl] > w[ml]).sum())
        ax.scatter(w[ml], w[dl], s=9, marker=mk, color=col, alpha=0.75, edgecolor="white", linewidth=0.3,
                   label=f"{S.SETTING[s]}: {S.LABEL[dl]} vs {S.LABEL[ml]} ({wins}/{len(w)} above)")
    ax.plot([0.55, 1], [0.55, 1], color=S.SPINE, linewidth=0.7)
    ax.set_xlim(0.6, 1.005); ax.set_ylim(0.6, 1.005)
    ax.set_xlabel("AUC of best classical model (LDA)"); ax.set_ylabel("AUC of best deep model")
    ax.set_title("Paired per-subject comparison", loc="left", fontsize=7.5)
    ax.legend(loc="lower right", fontsize=5.8, handletextpad=0.2)
    S.panel(ax, "d", dx=-0.13); S.grid(ax, "both")
    S.save(fig, "fig_main")


# ------------------------------------------------------------------ Fig. thong ke
def fig_stats():
    fig = plt.figure(figsize=(S.W2, 2.25))
    gs = GridSpec(1, 5, figure=fig, wspace=0.35, left=0.065, right=0.99, top=0.86, bottom=0.17, width_ratios=[1, 1, 0.05, 0.55, 1.15])
    cmap = plt.get_cmap("RdBu_r")
    n = len(S.MODELS)
    for k, s in enumerate(("within", "cross")):
        ax = fig.add_subplot(gs[0, k])
        t = pd.read_csv(RES / f"pairwise_wilcoxon_{s}.csv")
        M = np.full((n, n), np.nan); SIG = np.zeros((n, n), bool)
        for r in t.itertuples():
            i, j = S.MODELS.index(r.model_a), S.MODELS.index(r.model_b)
            M[i, j], M[j, i] = r.mean_diff_auc, -r.mean_diff_auc
            SIG[i, j] = SIG[j, i] = r.p_holm < 0.05
        sub = M[1:, :-1].copy()                       # hang M2..M5, cot M1..M4
        sub[np.triu_indices(n - 1, 1)] = np.nan
        im = ax.imshow(np.ma.masked_invalid(sub), cmap=cmap, vmin=-0.08, vmax=0.08)
        for i in range(n - 1):
            for j in range(i + 1):
                v = M[i + 1, j]
                ax.text(j, i, f"{v:+.3f}" + ("*" if SIG[i + 1, j] else ""), ha="center", va="center", fontsize=6,
                        color="white" if abs(v) > 0.05 else S.INK)
        ax.set_xticks(range(n - 1)); ax.set_yticks(range(n - 1))
        ax.set_xticklabels([S.SHORT[m] for m in S.MODELS[:-1]]); ax.set_yticklabels([S.SHORT[m] for m in S.MODELS[1:]])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(f"{S.SETTING[s]}", loc="left", fontsize=7.2)
        S.panel(ax, "ab"[k], dx=-0.2)
    cax = fig.add_subplot(gs[0, 2])
    cb = fig.colorbar(im, cax=cax); cb.ax.tick_params(labelsize=5.8); cb.outline.set_visible(False)
    cb.set_label("\u0394AUC (row \u2212 column)", fontsize=6.3)
    ax = fig.add_subplot(gs[0, 4])
    rs = np.random.RandomState(2)
    for k, s in enumerate(("within", "cross")):
        w = per_subject(s).pivot(index="subject", columns="model", values="auc")
        d = w[["M4_EEGNet", "M5_EEGConformer"]].mean(axis=1) - w[["M1_LDA", "M2_XdawnRiemann", "M3_RandomForest"]].mean(axis=1)
        col = "#c4447a" if s == "cross" else "#eda100"
        ax.scatter(k + rs.uniform(-0.2, 0.2, len(d)), d, s=7, color=col, alpha=0.7, edgecolor="white", linewidth=0.3, zorder=3)
        lo, hi = boot_ci(d.values)
        ax.plot([k, k], [lo, hi], color=S.INK, linewidth=1.5, zorder=4)
        ax.plot([k - 0.25, k + 0.25], [d.mean()] * 2, color=S.INK, linewidth=1.5, zorder=4)
        ax.text(k, 0.142, f"{int((d > 0).sum())}/{len(d)} > 0", ha="center", fontsize=6.3, color=S.MUTED)
    ax.axhline(0, color=S.SPINE, linewidth=0.7)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Within-subject", "Cross-subject"]); ax.set_xlim(-0.6, 1.6); ax.set_ylim(-0.05, 0.155)
    ax.set_ylabel("Mean AUC: deep \u2212 classical (per subject)")
    ax.set_title("Deep vs classical models", loc="left", fontsize=7.2)
    S.panel(ax, "c", dx=-0.2); S.grid(ax)
    S.save(fig, "fig_stats")


# ------------------------------------------------------------------ Fig. thuoc do phu
def fig_metrics():
    mets = [("bal_acc", "Balanced accuracy"), ("f1_target", "F1 (target)"), ("sensitivity", "Sensitivity"), ("specificity", "Specificity")]
    fig, axes = plt.subplots(1, 4, figsize=(S.W2, 1.95), gridspec_kw=dict(wspace=0.4, left=0.065, right=0.99, top=0.78, bottom=0.2))
    for ax, (k, title), letter in zip(axes, mets, "abcd"):
        for si, (s, mk, fill) in enumerate((("within", "o", True), ("cross", "s", False))):
            ps = per_subject(s)
            for i, m in enumerate(S.MODELS):
                v = ps.loc[ps.model == m, k].values
                lo, hi = boot_ci(v)
                x = i + (-0.17 if si == 0 else 0.17)
                ax.plot([x, x], [lo, hi], color=S.COL[m], linewidth=1.3)
                ax.scatter([x], [v.mean()], marker=mk, s=17, facecolor=S.COL[m] if fill else "white", edgecolor=S.COL[m], linewidth=1.1, zorder=4)
        ax.set_xticks(range(5)); ax.set_xticklabels([S.SHORT[m] for m in S.MODELS])
        ax.set_title(title, loc="left", fontsize=7.2)
        S.panel(ax, letter, dx=-0.3); S.grid(ax)
    axes[0].set_ylabel("Mean (95% CI)")
    h = [plt.Line2D([], [], marker="o", color=S.MUTED, linestyle="", markersize=4, label="Within-subject"),
         plt.Line2D([], [], marker="s", markerfacecolor="white", color=S.MUTED, linestyle="", markersize=4, label="Cross-subject")]
    fig.legend(handles=h, loc="upper right", ncol=2, fontsize=6.5, bbox_to_anchor=(0.99, 1.0))
    S.save(fig, "fig_metrics")


# ------------------------------------------------------------------ Fig. doi chung
def fig_control():
    tc = pd.read_csv(RES / "control_time_decoding_per_subject.csv", index_col=0)
    ts = pd.read_csv(RES / "control_time_stats.csv", index_col=0)["value"]
    cs = pd.read_csv(RES / "control_summary.csv")
    fig = plt.figure(figsize=(S.W2, 2.25))
    gs = GridSpec(1, 2, figure=fig, wspace=0.42 if S.LANG == 'en' else 0.95, left=0.07, right=0.985, top=0.88, bottom=0.2, width_ratios=[1, 1.05])
    ax = fig.add_subplot(gs[0, 0])
    mean, se = tc.mean(1), tc.std(1, ddof=1) / np.sqrt(tc.shape[1])
    x = tc.index.values * 1000
    rt, rt_sd = ts["rt_mean_ms"], ts["rt_sd_ms"]
    ax.axvspan(rt - rt_sd, rt + rt_sd, color=S.C_TGT, alpha=0.1, linewidth=0)
    ax.axvline(rt, color=S.C_TGT, linewidth=0.9, linestyle=(0, (3, 2)))
    ax.text(rt + 10, 0.455, "mean RT\n(±SD between subjects)", fontsize=6, color=S.C_TGT, va="bottom")
    ax.fill_between(x, mean - se, mean + se, color=S.COL["M1_LDA"], alpha=0.25, linewidth=0)
    ax.plot(x, mean, color=S.COL["M1_LDA"])
    ax.axhline(0.5, color=S.SPINE, linestyle=(0, (3, 3)), linewidth=0.6)
    ax.axvline(0, color=S.SPINE, linewidth=0.5)
    ax.set_ylim(0.44, 0.9); ax.set_xlim(x[0], x[-1])
    ax.set_xlabel("Time after stimulus (ms)"); ax.set_ylabel("Cross-subject AUC (LDA, single time sample)")
    ax.set_title("Time-resolved decoding, standard vs target", loc="left", fontsize=7.2)
    S.panel(ax, "a", dx=-0.15); S.grid(ax)
    ax = fig.add_subplot(gs[0, 1])
    names = ["Standard vs target\n100–600 ms (full)", "Standard vs target\n100–400 ms only", "Standard vs target\n400–600 ms only",
             "Standard vs distractor\n(no key press)", "Target vs distractor"]
    cols = [S.COL["M1_LDA"], "#7fb3ec", "#7fb3ec", "#9a9a94", "#9a9a94"]
    n = cs["n_subjects"].iloc[0]
    for i, r in enumerate(cs.itertuples()):
        h = stats.t.ppf(0.975, n - 1) * r.auc_sd / np.sqrt(n)
        ax.plot([r.auc_mean - h, r.auc_mean + h], [i, i], color=cols[i], linewidth=1.8)
        ax.scatter([r.auc_mean], [i], s=22, color=cols[i], zorder=4)
        ax.text(r.auc_mean + h + 0.006, i, f"{r.auc_mean:.3f}", va="center", fontsize=6.3)
    ax.axvline(0.5, color=S.SPINE, linestyle=(0, (3, 3)), linewidth=0.6)
    ax.set_yticks(range(5)); ax.set_yticklabels(names, fontsize=6.2); ax.invert_yaxis()
    ax.set_xlim(0.48, 1.0); ax.set_xlabel("Cross-subject AUC (LDA, mean ± 95% CI over subjects)")
    ax.set_title("Controls for the key-press confound", loc="left", fontsize=7.2)
    S.panel(ax, "b", dx=-0.62); S.grid(ax, "x")
    S.save(fig, "fig_control")



# ------------------------------------------------------------------ Hinh giai thich mo hinh truyen thong
def pattern_cache():
    p = CACHE / "patterns.npz"
    if not p.exists():
        from models.m1_lda.input import WINDOWS, make_features, window_means
        from models.m1_lda.model import build_model as b1
        from models.m2_xdawn_riemann.input import make_input
        from models.m2_xdawn_riemann.model import build_model as b2
        X, y, g, times, ch = load_all()
        std, tgt, _, _ = erp_cache()
        diff = (tgt - std).mean(0)                                          # (kenh, mau)
        # M1: pattern Haufe
        F = make_features(X, TIMES)
        pipe = b1().fit(F, y)
        scaler, lda = pipe.steps[0][1], pipe.steps[1][1]
        w = lda.coef_.ravel() / scaler.scale_
        cov = np.cov(F, rowvar=False)
        P = ((cov @ w) / (w @ cov @ w)).reshape(len(ch), len(WINDOWS))
        D = window_means(diff[None], TIMES)[0]
        corr = np.array([stats.pearsonr(P[:, j], D[:, j])[0] for j in range(P.shape[1])])
        mid = np.array([(a + b) / 2 * 1000 for a, b in WINDOWS])
        # M2: pattern cua bo loc xDAWN (lop target)
        Xi = make_input(X)
        pipe2 = b2().fit(Xi, y)
        wx = pipe2.steps[0][1]
        V = wx.pca_.W_.T @ wx.xd_.Xd_.filters_.T
        n = Xi.shape[1]; S_ = np.zeros((n, n)); Ssum = np.zeros(n); cnt = 0
        for i in range(0, len(Xi), 2000):
            Zc = Xi[i:i + 2000].transpose(1, 0, 2).reshape(n, -1)
            S_ += Zc @ Zc.T; Ssum += Zc.sum(1); cnt += Zc.shape[1]
        C2 = S_ / cnt - np.outer(Ssum / cnt, Ssum / cnt)
        A = (C2 @ V) / np.einsum("cf,cd,df->f", V, C2, V)
        m = (T >= 300) & (T <= 600)
        Dm = diff[:, m].mean(1)
        tgt_idx = [4, 5, 6, 7]
        A = A[:, tgt_idx]
        rs = np.array([stats.pearsonr(A[:, k], Dm)[0] for k in range(4)])
        A = A * np.sign(rs)[None]
        np.savez(p, P=P, D=D, corr=corr, mid=mid, A=A, rs=np.abs(rs), Dm=Dm, ch=np.array(ch))
    return np.load(p)


def fig_interp_lin():
    d = pattern_cache()
    ch = list(d["ch"]); info = make_info(ch)
    fig = plt.figure(figsize=(S.W2, 3.15))
    gs = GridSpec(3, 7, figure=fig, hspace=0.45, wspace=0.3, left=0.055, right=0.985, top=0.93, bottom=0.07)
    sel = [2, 4, 6, 8]                       # cua so 200-250, 300-350, 400-450, 500-550 ms
    mid = d["mid"]
    for k, j in enumerate(sel):
        for r, (mat, lab) in enumerate(((d["P"], "LDA pattern"), (d["D"], "ERP difference"))):
            ax = fig.add_subplot(gs[r, k])
            v = mat[:, j]
            topo(ax, v, info, (-abs(v).max(), abs(v).max()))
            if r == 0:
                ax.set_title(f"{int(mid[j] - 25)}–{int(mid[j] + 25)} ms", fontsize=7, pad=2)
            if k == 0:
                ax.text(-0.12, 0.5, lab, transform=ax.transAxes, rotation=90, va="center", ha="right", fontsize=6.5, color=S.MUTED)
        if k == 0:
            S.panel(ax, "a", dx=-0.35, dy=2.35)
    ax = fig.add_subplot(gs[0:2, 5:7])
    ax.plot(mid, d["corr"], color=S.COL["M1_LDA"], marker="o", markersize=3.2)
    ax.axhline(0, color=S.SPINE, linewidth=0.5)
    ax.set_ylim(0.85, 1.005); ax.set_xlabel("Window centre (ms)"); ax.set_ylabel("Spatial correlation (Pearson r)")
    ax.set_title("LDA pattern vs ERP difference", loc="left", fontsize=7)
    S.panel(ax, "b", dx=-0.22); S.grid(ax)
    # c: xDAWN
    for k in range(4):
        ax = fig.add_subplot(gs[2, k])
        topo(ax, d["A"][:, k], info, (-abs(d["A"][:, k]).max(), abs(d["A"][:, k]).max()))
        ax.set_title(f"xDAWN target #{k + 1}\n|r| = {d['rs'][k]:.2f}", fontsize=6.6, pad=2)
        if k == 0:
            S.panel(ax, "c", dx=-0.35, dy=0.95)
    ax = fig.add_subplot(gs[2, 4])
    topo(ax, d["Dm"], info, (-abs(d["Dm"]).max(), abs(d["Dm"]).max()))
    ax.set_title("ERP difference\n300–600 ms", fontsize=6.6, pad=2)
    S.save(fig, "fig_interp_lin")


def fig_interp_rf():
    r = config.MODELS / "m3_random_forest" / "output" / "results"
    g = pd.read_csv(r / "explain_perm_group.csv"); c = pd.read_csv(r / "explain_perm_channel.csv")
    a = pd.read_csv(r / "explain_ablation.csv").set_index("config")
    shap = pd.read_csv(r / "explain_shap_top30.csv", index_col=0)["mean_abs_shap"]
    col = S.COL["M3_RandomForest"]
    fig = plt.figure(figsize=(S.W2, 2.2))
    gs = GridSpec(1, 4, figure=fig, wspace=0.95 if S.LANG == 'en' else 1.1, left=0.075, right=0.99, top=0.85, bottom=0.2, width_ratios=[0.85, 0.8, 1.2, 1.25])
    ax = fig.add_subplot(gs[0, 0])
    names = {"p300": "P300", "hjorth": "Hjorth", "bandpower": "Band power", "wavelet": "Wavelet"}
    order = g.mean().sort_values(ascending=False).index
    ax.barh(range(4), [g[k].mean() for k in order], xerr=[g[k].std() for k in order], color=col, height=0.6, error_kw=dict(ecolor=S.INK, lw=0.7, capsize=1.5))
    ax.set_yticks(range(4)); ax.set_yticklabels([names[k] for k in order]); ax.invert_yaxis()
    ax.set_xlabel("AUC drop"); ax.set_title("Feature group", loc="left", fontsize=7.2); S.panel(ax, "a", dx=-0.75); S.grid(ax, "x")
    ax = fig.add_subplot(gs[0, 1])
    top = c.mean().sort_values(ascending=False).head(8)
    ax.barh(range(len(top)), top.values, color=col, height=0.6)
    ax.set_yticks(range(len(top))); ax.set_yticklabels(top.index); ax.invert_yaxis()
    ax.set_xlabel("AUC drop"); ax.set_title("Channel (top 8)", loc="left", fontsize=7.2); S.panel(ax, "b", dx=-0.5); S.grid(ax, "x")
    ax = fig.add_subplot(gs[0, 2])
    items = [("All features", "all"), ("\u2212 P300", "without_p300"), ("\u2212 Hjorth", "without_hjorth"), ("\u2212 Band power", "without_bandpower"),
             ("\u2212 Wavelet", "without_wavelet"), ("P300 only", "only_p300"), ("Hjorth only", "only_hjorth"), ("Band power only", "only_bandpower"), ("Wavelet only", "only_wavelet")]
    vals = [a.loc[k, "auc_mean"] for _, k in items]
    cols = [col if k == "all" else ("#9ddbc4" if k.startswith("without") else "#6bc4a2") for _, k in items]
    ax.barh(range(len(items)), vals, color=cols, height=0.62)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([n for n, _ in items], fontsize=6.2); ax.invert_yaxis()
    ax.set_xlim(0.7, 0.96); ax.set_xticks([0.7, 0.8, 0.9]); ax.set_xlabel("Cross-subject AUC")
    for i, v in enumerate(vals):
        ax.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=5.8)
    ax.set_title("Ablation", loc="left", fontsize=7.2); S.panel(ax, "c", dx=-0.62); S.grid(ax, "x")
    ax = fig.add_subplot(gs[0, 3])
    t10 = shap.head(10)
    def nice(k):
        grp, chn, f = k.split(":")
        fn = {"mean_300_500": "mean 300\u2013500 ms", "peak_lat": "peak latency", "peak_amp": "peak amplitude", "mobility": "Hjorth mobility",
              "complexity": "Hjorth complexity", "activity": "Hjorth activity"}[f]
        return f"{chn}: {fn}"
    ax.barh(range(10), t10.values, color=col, height=0.6)
    ax.set_yticks(range(10)); ax.set_yticklabels([nice(k) for k in t10.index], fontsize=6); ax.invert_yaxis()
    ax.set_xlabel("Mean |SHAP| (fold 1)"); ax.set_title("Top-10 features (SHAP)", loc="left", fontsize=7.2); S.panel(ax, "d", dx=-0.95); S.grid(ax, "x")
    S.save(fig, "fig_interp_rf")


# ------------------------------------------------------------------ Hinh giai thich hoc sau
DLDIR = {"M4_EEGNet": "m4_eegnet", "M5_EEGConformer": "m5_eeg_conformer"}


def dl_expl(m):
    r = config.MODELS / DLDIR[m] / "output" / "results"
    z = np.load(r / "explain_maps.npz")
    return dict(z=z, to=pd.read_csv(r / "explain_time_occlusion.csv"), co=pd.read_csv(r / "explain_channel_occlusion.csv"),
                st=pd.read_csv(r / "explain_map_stats.csv", index_col=0))


def nrm(v):
    v = np.asarray(v, float)
    return (v - v.min()) / (v.max() - v.min() + 1e-12)


def fig_interp_dl():
    E = {m: dl_expl(m) for m in DLDIR}
    fig = plt.figure(figsize=(S.W2, 3.5))
    gs = GridSpec(2, 6, figure=fig, hspace=0.62, wspace=1.2, left=0.065, right=0.985, top=0.93, bottom=0.1)
    ax = fig.add_subplot(gs[0, 0:3])
    ax.axvspan(300, 600, color="#000000", alpha=0.05, linewidth=0)
    d = E["M4_EEGNet"]["z"]["diff_grand"]
    ax2 = ax.twinx()
    ax2.fill_between(T, 0, nrm(np.abs(d).sum(0)), color=S.C_TGT, alpha=0.1, linewidth=0)
    ax2.set_yticks([]); ax2.spines["right"].set_visible(False); ax2.set_ylim(0, 4)
    ax2.text(790, 0.42, "ERP |target − standard| (a.u.)", ha="right", fontsize=5.8, color=S.C_TGT)
    for m in DLDIR:
        t = E[m]["to"]
        ax.errorbar(t.window_center_s * 1000, t.auc_drop_mean, yerr=t.auc_drop_sd, color=S.COL[m], marker="o", markersize=2.8, capsize=1.5, elinewidth=0.7, label=f"{S.SHORT[m]} {S.LABEL[m]}")
    ax.axhline(0, color=S.SPINE, linewidth=0.5)
    ax.set_xlabel("Centre of occluded 100-ms window (ms)"); ax.set_ylabel("AUC drop"); ax.set_xlim(-200, 800)
    ax.legend(loc="upper left", fontsize=6)
    ax.set_title("Temporal occlusion", loc="left", fontsize=7.2); S.panel(ax, "a", dx=-0.2); S.grid(ax)
    ax = fig.add_subplot(gs[0, 3:6])
    ax.axvspan(300, 600, color="#000000", alpha=0.05, linewidth=0)
    ax.plot(T, nrm(np.abs(d).sum(0)), color=S.C_TGT, linewidth=1.6, label="ERP |target − standard|")
    for m in DLDIR:
        z = E[m]["z"]
        ax.plot(T, nrm(z["attr_abs_mean"].sum(0)), color=S.COL[m], label=f"{S.SHORT[m]} IG (trained)")
        ax.plot(T, nrm(z["attr_rand_abs_mean"].sum(0)), color=S.COL[m], linestyle=(0, (2, 2)), alpha=0.75, linewidth=0.9, label=f"{S.SHORT[m]} IG (random weights)")
    ax.set_xlabel("Time after stimulus (ms)"); ax.set_ylabel("Normalised magnitude"); ax.set_ylim(0, 1.5)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(loc="upper left", fontsize=5.8, ncol=2, handlelength=1.6, columnspacing=1.0)
    ax.set_title("Integrated Gradients (temporal profile)", loc="left", fontsize=7.2); S.panel(ax, "b", dx=-0.2); S.grid(ax)
    # c: che nhom kenh theo fold
    ax = fig.add_subplot(gs[1, 0:3])
    grp = ["Parietal-occipital", "Frontal", "Random\n(same size)"]
    for mi, m in enumerate(DLDIR):
        co = E[m]["co"]; drop = np.stack([co.base - co.parietal, co.base - co.frontal, co.base - co.random_mean], 1)
        x0 = np.arange(3) + (-0.19 if mi == 0 else 0.19)
        for row in drop:
            ax.plot(x0, row, color=S.COL[m], alpha=0.35, linewidth=0.7, zorder=2)
        ax.scatter(np.repeat(x0[None], 5, 0).ravel(), drop.ravel(), s=9, color=S.COL[m], alpha=0.75, edgecolor="white", linewidth=0.3, zorder=3)
        ax.scatter(x0, drop.mean(0), marker="_", s=260, color=S.COL[m], linewidth=2.2, zorder=4, label=f"{S.SHORT[m]} {S.LABEL[m]}")
    ax.set_xticks(range(3)); ax.set_xticklabels(grp); ax.set_ylabel("AUC drop when 15 channels zeroed")
    ax.legend(loc="upper right", fontsize=6)
    ax.set_title("Channel occlusion (5 folds, lines link a fold)", loc="left", fontsize=7.2); S.panel(ax, "c", dx=-0.2); S.grid(ax)
    # d: tuong quan voi ERP: trained vs random
    ax = fig.add_subplot(gs[1, 3:6])
    items = [("time_corr_spearman", "Temporal profile\n(\u03c1 with ERP)"), ("space_corr_spearman", "Scalp topography, 300\u2013600 ms\n(\u03c1 with ERP)")]
    xs = np.arange(len(items)); wbar = 0.17
    for mi, m in enumerate(DLDIR):
        st = E[m]["st"]
        for ti, (colname, hatch, alpha) in enumerate((("model_trained", None, 1.0), ("model_random", "////", 0.5))):
            vals = [st.loc[k, colname] for k, _ in items]
            x = xs + (mi - 0.5) * 2 * wbar + (ti - 0.5) * wbar * 0.95 * 0
            xpos = xs + (mi * 2 + ti - 1.5) * wbar
            ax.bar(xpos, vals, width=wbar * 0.92, color=S.COL[m], alpha=alpha, hatch=hatch, edgecolor="white", linewidth=0.3)
    ax.set_xticks(xs); ax.set_xticklabels([n for _, n in items], fontsize=6.2)
    ax.set_ylim(0, 1.25); ax.set_ylabel("Spearman \u03c1")
    hs = [plt.Rectangle((0, 0), 1, 1, color=S.COL[m]) for m in DLDIR] + [plt.Rectangle((0, 0), 1, 1, facecolor="#999999"), plt.Rectangle((0, 0), 1, 1, facecolor="#cccccc", hatch="////", edgecolor="white")]
    ax.legend(hs, [S.SHORT[m] for m in DLDIR] + ["trained", "random weights"], loc="upper left", fontsize=5.8, ncol=4, columnspacing=0.8, handlelength=1.2)
    ax.set_title("Agreement of IG maps with ERP", loc="left", fontsize=7.2); S.panel(ax, "d", dx=-0.2); S.grid(ax)
    S.save(fig, "fig_interp_dl")


def fig_ig_topo():
    E = {m: dl_expl(m) for m in DLDIR}
    ch = list(E["M4_EEGNet"]["z"]["ch_names"]); info = make_info(ch)
    m = (T >= 300) & (T <= 600)
    d = np.abs(E["M4_EEGNet"]["z"]["diff_grand"])[:, m].mean(1)
    maps = [("ERP |target − standard|", d)]
    for mm in DLDIR:
        z = E[mm]["z"]
        maps += [(f"{S.SHORT[mm]} IG (trained)", z["attr_abs_mean"][:, m].mean(1)), (f"{S.SHORT[mm]} IG (random weights)", z["attr_rand_abs_mean"][:, m].mean(1))]
    fig, axes = plt.subplots(1, 5, figsize=(S.W2, 1.45), gridspec_kw=dict(wspace=0.05, left=0.01, right=0.99, top=0.8, bottom=0.0))
    for ax, (t, v), mm in zip(axes, maps, [None, "M4_EEGNet", "M4_EEGNet", "M5_EEGConformer", "M5_EEGConformer"]):
        topo(ax, v, info, (0, v.max()), cmap="Reds")
        ax.set_title(t, fontsize=6.6, pad=2, color=S.INK)
    S.save(fig, "fig_ig_topo")


# ------------------------------------------------------------------ Hinh bo sung: AUC tung nguoi
def fig_subject_heatmap():
    fig, axes = plt.subplots(1, 2, figsize=(S.W2, 6.2), gridspec_kw=dict(wspace=0.18, left=0.07, right=0.93, top=0.95, bottom=0.05))
    order = None
    for ax, s, letter in zip(axes, ("within", "cross"), "ab"):
        w = per_subject(s).pivot(index="subject", columns="model", values="auc")[S.MODELS]
        if order is None:
            order = w.mean(1).sort_values().index
        im = ax.imshow(w.loc[order].values, cmap="Blues", vmin=0.55, vmax=1.0, aspect="auto")
        ax.set_xticks(range(5)); ax.set_xticklabels([S.SHORT[m] for m in S.MODELS])
        ax.set_yticks(range(len(order))); ax.set_yticklabels([f"sub-{i:02d}" for i in order] if s == "within" else [], fontsize=5.5)
        for i, r in enumerate(w.loc[order].values):
            for j, v in enumerate(r):
                ax.text(j, i, f"{v:.2f}".lstrip("0"), ha="center", va="center", fontsize=4.8, color="white" if v > 0.9 else S.INK)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(S.SETTING[s], loc="left", fontsize=7.5); S.panel(ax, letter, dx=-0.08 if s == "cross" else -0.25)
    cax = fig.add_axes([0.945, 0.3, 0.012, 0.4])
    cb = fig.colorbar(im, cax=cax); cb.set_label("ROC-AUC", fontsize=6.5); cb.ax.tick_params(labelsize=6); cb.outline.set_visible(False)
    S.save(fig, "fig_subject_heatmap")



# ------------------------------------------------------------------ So do tong quan
def fig_overview():
    from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
    fig = plt.figure(figsize=(S.W2, 3.3))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 58); ax.axis("off")

    def box(x, y, w, h, title, body, fc="#f4f4f1", ec="#b8b8b0", tcol=S.INK, lw=0.7):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.8", fc=fc, ec=ec, lw=lw))
        ax.text(x + w / 2, y + h - 1.5, title, ha="center", va="top", fontsize=6.6, fontweight="bold", color=tcol)
        ax.text(x + w / 2, y + h - 4.6, body, ha="center", va="top", fontsize=5.5, color=S.MUTED, linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, lw=0.8, color=S.MUTED))

    ax.text(0.5, 57, "Preprocessing (identical for all models; applied independently per subject)", fontsize=7.2, fontweight="bold", va="top")
    steps = [("1  Raw EEG", "127 channels\n1 kHz, FCz ref.\n42 subjects"),
             ("2  Clean", "notch 50/100 Hz\nbad channels\ninterpolated"),
             ("3  Re-reference", "re-add FCz\naverage\nreference"),
             ("4  ICA", "ICA removal of\neye, muscle, heart\nand line-noise\ncomponents"),
             ("5  Filter, epoch", "0.1–30 Hz\n−200…800 ms\nbaseline; reject\n≤ 300 µV"),
             ("6  Epochs", "126 ch × 128\nsamples (128 Hz)\n21,990 trials\nin 41 subjects")]
    w, gap, x0, y0, h = 14.0, 2.6, 0.5, 41.0, 12.6
    for i, (t, b) in enumerate(steps):
        x = x0 + i * (w + gap)
        box(x, y0, w, h, t, b, fc="#eef3fa" if i == len(steps) - 1 else "#f4f4f1", ec="#2a78d6" if i == len(steps) - 1 else "#b8b8b0")
        if i < len(steps) - 1:
            arrow(x + w + 0.2, y0 + h / 2, x + w + gap - 0.2, y0 + h / 2)

    # ---- danh gia
    ax.text(0.5, 36.5, "Evaluation protocols (same folds for every model)", fontsize=7.2, fontweight="bold", va="top")
    # within
    ax.text(0.8, 32.2, "Within-subject", fontsize=6.4, fontweight="bold", color=S.INK)
    ax.text(0.8, 30.0, "5-fold stratified CV inside each subject", fontsize=5.6, color=S.MUTED)
    for r in range(3):
        for k in range(5):
            test = (k == (r * 2) % 5)
            ax.add_patch(Rectangle((1 + k * 6.2, 24.2 - r * 3.2), 5.6, 2.5, fc="#c4447a" if test else "#d9dde3", ec="white", lw=0.5))
        ax.text(1 + 5 * 6.2 + 0.6, 25.4 - r * 3.2, f"subject {r + 1}" if r < 2 else "… 41", fontsize=5.2, color=S.MUTED, va="center")
    # cross
    ax.text(41, 32.2, "Cross-subject", fontsize=6.4, fontweight="bold", color=S.INK)
    ax.text(41, 30.0, "5 subject-wise folds; test subjects never seen", fontsize=5.6, color=S.MUTED)
    cols = ["#d9dde3"] * 5
    for fold in range(5):
        for r in range(3):
            for c in range(2):
                test = (fold == 3)
                ax.add_patch(Rectangle((41 + fold * 7.3 + c * 3.0, 24.2 - r * 3.2), 2.7, 2.5, fc="#c4447a" if test else "#d9dde3", ec="white", lw=0.5))
        ax.text(41 + fold * 7.3 + 2.8, 15.4, f"fold {fold + 1}", fontsize=5, color=S.MUTED, ha="center")
    ax.add_patch(Rectangle((41, 12.6), 1.5, 1.5, fc="#c4447a", ec="none")); ax.text(43, 13.35, "test", fontsize=5.4, color=S.MUTED, va="center")
    ax.add_patch(Rectangle((47, 12.6), 1.5, 1.5, fc="#d9dde3", ec="none")); ax.text(49, 13.35, "train (deep models also hold out a validation part of train)", fontsize=5.4, color=S.MUTED, va="center")
    # ---- mo hinh
    ax.text(78.3, 36.5, "Five models", fontsize=7.2, fontweight="bold", va="top")
    models = [("M1", "LDA (shrinkage)", "window-mean amplitudes, 1260 features"),
              ("M2", "xDAWN + Riemann", "PCA → xDAWN covariances → tangent space"),
              ("M3", "Random Forest", "273 hand-crafted features, 21 channels"),
              ("M4", "EEGNet", "depthwise CNN, 3.2 k parameters"),
              ("M5", "EEG-Conformer", "CNN + Transformer, 0.5 M parameters")]
    keys = S.MODELS
    for i, ((sid, nm, desc), k) in enumerate(zip(models, keys)):
        y = 31.2 - i * 4.55
        ax.add_patch(Rectangle((78.3, y), 1.3, 3.7, fc=S.COL[k], ec="none"))
        ax.text(80.4, y + 2.45, f"{sid}  {nm}", fontsize=6.2, fontweight="bold", va="center")
        ax.text(80.4, y + 0.85, desc, fontsize=5.1, color=S.MUTED, va="center")
    ax.text(79, 8.3, "Classical: M1–M3     Deep: M4–M5", fontsize=5.6, color=S.MUTED)
    # ---- phan tich
    ax.add_patch(FancyBboxPatch((0.5, 0.8), 99, 6.2, boxstyle="round,pad=0,rounding_size=0.8", fc="#f4f4f1", ec="#b8b8b0", lw=0.7))
    ax.text(1.8, 5.5, "Metrics:", fontsize=6.2, fontweight="bold", va="center")
    ax.text(9.5, 5.5, "ROC-AUC (primary) · balanced accuracy · F1 (target) · sensitivity · specificity", fontsize=6.0, va="center", color=S.MUTED)
    ax.text(1.8, 2.7, "Statistics:", fontsize=6.2, fontweight="bold", va="center")
    ax.text(9.5, 2.7, "unit = subject; Wilcoxon signed-rank + Holm, Friedman, bootstrap CI  |  Interpretation: Haufe patterns, SHAP, Integrated Gradients, occlusion", fontsize=5.7, va="center", color=S.MUTED)
    S.save(fig, "fig_overview")


BUILD = {"erp": fig_erp, "main": fig_main, "stats": fig_stats, "metrics": fig_metrics, "control": fig_control,
         "interp_lin": fig_interp_lin, "interp_rf": fig_interp_rf, "interp_dl": fig_interp_dl, "ig_topo": fig_ig_topo,
         "subject_heatmap": fig_subject_heatmap, "overview": fig_overview}

if __name__ == "__main__":
    S.setup()
    Path(S.FIGDIR).mkdir(parents=True, exist_ok=True)
    todo = sys.argv[1:] or list(BUILD)
    for k in todo:
        print("ve", k, flush=True)
        BUILD[k]()
