"""Giai thich M1 (LDA): pattern Haufe cho tung cua so thoi gian, so voi song hieu ERP.

Trong so cua bo phan loai tuyen tinh KHONG doc truc tiep duoc (chi ra cach loai nhieu). Phep bien doi Haufe
(Haufe et al., 2014): pattern a = Cov(x) w / var(w^T x) cho biet tin hieu nao dong gop vao diem so -> doc duoc nhu ban do nao.
Chay: python -m models.m1_lda.explain
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

from common import config
from common.evaluate import setup_logging
from common.load_data import TIMES, load_all
from common.plot_utils import INK, MUTED, ORANGE, BLUE, make_info, style, topo
from models.m1_lda.input import WINDOWS, make_features, window_means
from models.m1_lda.model import build_model
from pathlib import Path
import logging

OUT = Path(__file__).parent / "output"

if __name__ == "__main__":
    setup_logging(OUT, "explain_M1_LDA")
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    X, y, groups, times, ch = load_all()
    F = make_features(X, TIMES)
    pipe = build_model().fit(F, y)
    scaler, lda = pipe.steps[0][1], pipe.steps[1][1]
    w = lda.coef_.ravel() / scaler.scale_                      # trong so trong khong gian dac trung goc
    cov = np.cov(F, rowvar=False)
    pattern = (cov @ w) / (w @ cov @ w)
    P = pattern.reshape(len(ch), len(WINDOWS))                 # (kenh, cua so)
    diff = np.mean([X[(groups == s) & (y == 1)].mean(0) - X[(groups == s) & (y == 0)].mean(0)
                    for s in sorted(set(groups))], axis=0)
    D = window_means(diff[None], TIMES)[0]                     # (kenh, cua so): song hieu ERP theo cua so
    rows = []
    for j, (a, b) in enumerate(WINDOWS):
        r = pearsonr(P[:, j], D[:, j])[0]
        rows.append({"window_ms": f"{int(a * 1000)}-{int(b * 1000)}", "corr_pattern_vs_erp_diff": r,
                     "pattern_norm": float(np.linalg.norm(P[:, j])), "erp_diff_norm": float(np.linalg.norm(D[:, j]))})
    st = pd.DataFrame(rows)
    st.to_csv(OUT / "results" / "explain_haufe_stats.csv", index=False)
    logging.info("\n%s", st.round(3).to_string(index=False))

    info = make_info(ch)
    fig, axes = plt.subplots(2, 5, figsize=(11, 4.6), dpi=160)
    sel = [1, 3, 5, 7, 9]                                       # 5 cua so dai dien
    for k, j in enumerate(sel):
        topo(axes[0, k], P[:, j], info)
        axes[0, k].set_title(f"{int(WINDOWS[j][0] * 1000)}–{int(WINDOWS[j][1] * 1000)} ms", fontsize=9, color=INK)
        topo(axes[1, k], D[:, j], info)
    axes[0, 0].set_ylabel("Pattern Haufe\ncủa LDA", fontsize=9, color=MUTED)
    axes[1, 0].set_ylabel("ERP\ntarget − standard", fontsize=9, color=MUTED)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "explain_haufe_topomaps.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.4, 3.2), dpi=160)
    mid = [(a + b) / 2 * 1000 for a, b in WINDOWS]
    ax.plot(mid, st["corr_pattern_vs_erp_diff"], color=ORANGE, marker="o", linewidth=2)
    ax.axhline(0, color="#8a897f", linewidth=0.8)
    ax.set_xlabel("Tâm cửa sổ (ms)", fontsize=9, color=MUTED)
    ax.set_ylabel("Tương quan địa hình\n(pattern vs ERP)", fontsize=9, color=MUTED)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "explain_haufe_corr.png")
