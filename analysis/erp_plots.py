"""Phan tich ERP (dung chung): ERP trung binh toan nhom o Fz/Pz, song hieu target - standard, topomap.

Day la "dap an mau" de doi chieu voi phan giai thich cua cac mo hinh (RQ3).
Chay: python -m analysis.erp_plots
Dau ra: analysis/output/figures/erp_*.png, analysis/output/results/erp_*.csv|npz
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

from common import config
from common.load_data import TIMES, load_subject, valid_subjects

OUT = config.ANALYSIS_OUT
C_STD, C_TGT, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e6e5df"
P300_WIN = (0.30, 0.60)


def subject_erps(subjects):
    """Tra ve erp[sub] = (standard (kenh, mau), target (kenh, mau)) don vi microvolt."""
    erps, ch_names = {}, None
    for s in subjects:
        X, y, _, ch_names = load_subject(s)
        erps[s] = (X[y == 0].mean(0), X[y == 1].mean(0))
    return erps, ch_names


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b5b4ac")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_grand(erps, ch_names, path):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), dpi=160, sharex=True)
    for ax, ch in zip(axes, ("Fz", "Pz")):
        i = ch_names.index(ch)
        for k, (name, col) in enumerate((("standard", C_STD), ("target", C_TGT))):
            arr = np.stack([e[k][i] for e in erps.values()])
            m, se = arr.mean(0), arr.std(0, ddof=1) / np.sqrt(len(arr))
            ax.fill_between(TIMES * 1000, m - se, m + se, color=col, alpha=0.18, linewidth=0)
            ax.plot(TIMES * 1000, m, color=col, linewidth=2, label=name)
        ax.axvline(0, color="#8a897f", linewidth=0.8)
        ax.axhline(0, color="#8a897f", linewidth=0.8)
        ax.axvspan(P300_WIN[0] * 1000, P300_WIN[1] * 1000, color="#8a897f", alpha=0.08, linewidth=0)
        ax.set_title(f"{ch}", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Thời gian (ms)", fontsize=9, color=MUTED)
        style(ax)
    axes[0].set_ylabel("Biên độ (µV)", fontsize=9, color=MUTED)
    axes[1].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle(f"ERP trung bình {len(erps)} người (dải mờ: sai số chuẩn giữa các người; nền xám: 300–600 ms)",
                 fontsize=9.5, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_topomap(diff_grand, ch_names, path):
    info = mne.create_info(ch_names, config.SFREQ_OUT, "eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="ignore")
    fig, axes = plt.subplots(1, 5, figsize=(11, 2.6), dpi=160)
    wins = [(0.1, 0.2), (0.2, 0.3), (0.3, 0.45), (0.45, 0.6), (0.6, 0.8)]
    vmax = np.abs(diff_grand).max() * 0.8
    for ax, (a, b) in zip(axes, wins):
        d = diff_grand[:, (TIMES >= a) & (TIMES < b)].mean(1)
        im, _ = mne.viz.plot_topomap(d, info, axes=ax, show=False, vlim=(-vmax, vmax), cmap="RdBu_r", contours=0)
        ax.set_title(f"{int(a * 1000)}–{int(b * 1000)} ms", fontsize=9, color=INK)
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label("target − standard (µV)", fontsize=8.5, color=MUTED)
    cb.ax.tick_params(labelsize=8)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    subjects = valid_subjects(verbose=True)
    erps, ch_names = subject_erps(subjects)
    plot_grand(erps, ch_names, OUT / "figures" / "erp_fz_pz.png")
    diff_sub = np.stack([e[1] - e[0] for e in erps.values()])        # (nguoi, kenh, mau)
    diff_grand = diff_sub.mean(0)
    plot_topomap(diff_grand, ch_names, OUT / "figures" / "erp_topomap_diff.png")
    np.savez(OUT / "results" / "erp_diff_grand.npz", diff=diff_grand, times=TIMES, ch_names=np.array(ch_names))

    # Bang chung P300 o muc nguoi: bien do TB 300-600 ms cua song hieu, kiem dinh t mot mau so voi 0
    m = (TIMES >= P300_WIN[0]) & (TIMES <= P300_WIN[1])
    rows = []
    for ch in ("Fz", "Cz", "CPz", "Pz", "POz"):
        v = diff_sub[:, ch_names.index(ch)][:, m].mean(1)
        t, p = ttest_1samp(v, 0)
        rows.append({"channel": ch, "n": len(v), "mean_diff_uV": v.mean(), "sd_uV": v.std(ddof=1),
                     "cohen_dz": v.mean() / v.std(ddof=1), "t": t, "p": p, "n_positive": int((v > 0).sum())})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results" / "erp_p300_stats.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
