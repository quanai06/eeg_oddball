"""Quy trinh giai thich (RQ3) cho mo hinh hoc sau, chay tren cac fold CROSS-SUBJECT (nguoi test chua tung thay).

Moi fold: huan luyen mo hinh -> tinh IG tren trial target cua nguoi test -> IG tren mo hinh ngau nhien (kiem tra hop le)
-> thi nghiem che theo thoi gian va theo nhom kenh. Gop tat ca fold roi so sanh voi song hieu ERP.
Dau ra (trong output/ cua mo hinh): figures/explain_*.png, results/explain_*.csv|npz
"""
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

from common import config
from common.dl_train import get_device, train_dl
from common.explain_utils import (integrated_gradients, map_stats, occlusion_channels, occlusion_time,
                                  predict_scores, randomize_weights)
from common.load_data import load_all
from common.splits import cross_subject_folds

INK, MUTED, GRID, BLUE, ORANGE, GRAY = "#0b0b0b", "#52514e", "#e6e5df", "#2a78d6", "#eb6834", "#8a897f"
MAX_IG_TRIALS = 100   # so trial target toi da moi fold de tinh IG (tiet kiem thoi gian)


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b5b4ac")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _norm(v):
    v = np.asarray(v, float)
    return (v - v.min()) / (v.max() - v.min() + 1e-12)


def run_explanation(model_name, build_model, fit_input, out_dir, train_kwargs, augment=None, device=None,
                    seed=config.SEED, folds=None):
    out_dir = Path(out_dir)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "results").mkdir(parents=True, exist_ok=True)
    X, y, groups, times, ch_names = load_all()
    diff_grand = np.mean([X[(groups == s) & (y == 1)].mean(0) - X[(groups == s) & (y == 0)].mean(0)
                          for s in sorted(set(groups))], axis=0)                       # (kenh, mau) microvolt
    all_folds = cross_subject_folds(groups)
    dev = str(get_device(device))   # IG va thi nghiem che chay tren cung thiet bi voi huan luyen
    folds = range(len(all_folds)) if folds is None else folds

    attr_all, attr_rand_all, occ_t_all, occ_c_rows, aucs = [], [], [], [], []
    for k in folds:
        tr, te = all_folds[k]
        score, model, transform = train_dl(build_model, fit_input, X[tr], y[tr], groups[tr], X[te], seed, "cross",
                                           augment=augment, device=device, return_model=True, **train_kwargs)
        Xz, yte = transform(X[te]), y[te]
        from sklearn.metrics import roc_auc_score
        aucs.append(roc_auc_score(yte, score))
        tgt = Xz[yte == 1]
        tgt = tgt[np.random.RandomState(seed).permutation(len(tgt))[:MAX_IG_TRIALS]]
        attr = integrated_gradients(model, tgt, n_steps=16, device=dev)
        attr_rand = integrated_gradients(randomize_weights(model, seed), tgt, n_steps=16, device=dev)
        centers, occ_auc, base = occlusion_time(model, Xz, yte, times, device=dev)
        occ_c = occlusion_channels(model, Xz, yte, ch_names, device=dev)
        attr_all.append(attr); attr_rand_all.append(attr_rand)
        occ_t_all.append(base - occ_auc); occ_c_rows.append(occ_c)
        logging.info("%s fold %d: AUC=%.3f | IG trials=%d | occlusion parietal %.3f frontal %.3f random %.3f (base %.3f)",
                     model_name, k, aucs[-1], len(tgt), occ_c["parietal"], occ_c["frontal"], occ_c["random_mean"],
                     occ_c["base"])

    attr = np.concatenate(attr_all)
    attr_rand = np.concatenate(attr_rand_all)
    stats_trained = map_stats(attr, diff_grand, times, ch_names)
    stats_random = map_stats(attr_rand, diff_grand, times, ch_names)
    drop = np.mean(occ_t_all, axis=0)                      # giam AUC khi che tung cua so
    drop_sd = np.std(occ_t_all, axis=0)
    occ_c = pd.DataFrame(occ_c_rows)
    pd.DataFrame({"model_trained": stats_trained, "model_random": stats_random}).to_csv(
        out_dir / "results" / "explain_map_stats.csv")
    occ_c.to_csv(out_dir / "results" / "explain_channel_occlusion.csv", index=False)
    pd.DataFrame({"window_center_s": centers, "auc_drop_mean": drop, "auc_drop_sd": drop_sd}).to_csv(
        out_dir / "results" / "explain_time_occlusion.csv", index=False)
    np.savez(out_dir / "results" / "explain_maps.npz", attr_abs_mean=np.abs(attr).mean(0),
             attr_rand_abs_mean=np.abs(attr_rand).mean(0), diff_grand=diff_grand, times=times,
             ch_names=np.array(ch_names), fold_auc=np.array(aucs))

    _plot_time(model_name, times, attr, attr_rand, diff_grand, centers, drop, drop_sd, out_dir / "figures" / "explain_time.png")
    _plot_topo(model_name, times, ch_names, attr, attr_rand, diff_grand, out_dir / "figures" / "explain_topomaps.png")
    _plot_channel_occ(model_name, occ_c, out_dir / "figures" / "explain_channel_occlusion.png")
    logging.info("%s | map stats (trained): %s", model_name, {k: round(v, 3) for k, v in stats_trained.items()})
    logging.info("%s | map stats (random weights): %s", model_name, {k: round(v, 3) for k, v in stats_random.items()})
    return stats_trained, stats_random


def _plot_time(name, times, attr, attr_rand, diff_grand, centers, drop, drop_sd, path):
    t = times * 1000
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), dpi=160)
    ax = axes[0]
    ax.axvspan(300, 600, color=GRAY, alpha=0.10, linewidth=0)
    ax.plot(t, _norm(np.abs(diff_grand).sum(0)), color=BLUE, linewidth=2, label="ERP |target − standard|")
    ax.plot(t, _norm(np.abs(attr).mean(0).sum(0)), color=ORANGE, linewidth=2, label=f"{name}: Integrated Gradients")
    ax.plot(t, _norm(np.abs(attr_rand).mean(0).sum(0)), color=GRAY, linewidth=1.4, linestyle=(0, (4, 3)),
            label="mô hình ngẫu nhiên (đối chứng)")
    ax.set_xlabel("Thời gian (ms)", fontsize=9, color=MUTED)
    ax.set_ylabel("Chuẩn hóa 0–1", fontsize=9, color=MUTED)
    ax.set_title("Mô hình dựa vào thời điểm nào?", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax)
    ax = axes[1]
    ax.axvspan(300, 600, color=GRAY, alpha=0.10, linewidth=0)
    ax.errorbar(centers * 1000, drop, yerr=drop_sd, color=ORANGE, linewidth=2, capsize=2, marker="o", markersize=4)
    ax.axhline(0, color=GRAY, linewidth=0.8)
    ax.set_xlabel("Tâm cửa sổ bị che 100 ms (ms)", fontsize=9, color=MUTED)
    ax.set_ylabel("AUC giảm khi che cửa sổ", fontsize=9, color=MUTED)
    ax.set_title("Che dữ liệu: bỏ cửa sổ nào thì mất AUC?", fontsize=10, color=INK, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_topo(name, times, ch_names, attr, attr_rand, diff_grand, path):
    info = mne.create_info(ch_names, config.SFREQ_OUT, "eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="ignore")
    m = (times >= 0.30) & (times <= 0.60)
    maps = [("ERP |target − standard|", np.abs(diff_grand)[:, m].mean(1)),
            (f"{name}: IG", np.abs(attr).mean(0)[:, m].mean(1)),
            ("mô hình ngẫu nhiên: IG", np.abs(attr_rand).mean(0)[:, m].mean(1))]
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 2.9), dpi=160)
    for ax, (title, v) in zip(axes, maps):
        mne.viz.plot_topomap(v, info, axes=ax, show=False, cmap="Reds", contours=0, vlim=(0, v.max()))
        ax.set_title(title, fontsize=9, color=INK)
    fig.suptitle("Phân bố theo vùng đầu, cửa sổ 300–600 ms (mỗi ô chuẩn hóa riêng)", fontsize=9, color=MUTED, y=0.02)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _plot_channel_occ(name, occ_c, path):
    fig, ax = plt.subplots(figsize=(5.2, 3.3), dpi=160)
    base = occ_c["base"].mean()
    vals = [(base - occ_c["parietal"]).mean(), (base - occ_c["frontal"]).mean(), (base - occ_c["random_mean"]).mean()]
    sds = [(base - occ_c["parietal"]).std(), (base - occ_c["frontal"]).std(), occ_c["random_sd"].mean()]
    labs = ["Che vùng đỉnh/chẩm", "Che vùng trán", "Che kênh ngẫu nhiên\n(cùng số lượng)"]
    ax.bar(range(3), vals, width=0.55, color=[ORANGE, BLUE, GRAY])
    ax.errorbar(range(3), vals, yerr=sds, color="#3a3935", linewidth=0.9, capsize=3, linestyle="none")
    ax.set_xticks(range(3))
    ax.set_xticklabels(labs, fontsize=8.5, color=INK)
    ax.set_ylabel("AUC giảm", fontsize=9, color=MUTED)
    ax.set_title(f"{name}: che nhóm kênh", fontsize=10, color=INK, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
