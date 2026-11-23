"""Giai thich M2: pattern khong gian cua cac bo loc xDAWN (lop target) so voi dia hinh song hieu ERP.
Chay: python -m models.m2_xdawn_riemann.explain"""
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from common import config
from common.evaluate import setup_logging
from common.load_data import TIMES, load_all
from common.plot_utils import INK, MUTED, make_info, topo
from models.m2_xdawn_riemann.input import make_input
from models.m2_xdawn_riemann.model import build_model

OUT = Path(__file__).parent / "output"

if __name__ == "__main__":
    setup_logging(OUT, "explain_M2_XdawnRiemann")
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    X, y, groups, times, ch = load_all()
    Xi = make_input(X)
    pipe = build_model().fit(Xi, y)
    wx = pipe.steps[0][1]
    pca, xdc = wx.pca_, wx.xd_
    filt = xdc.Xd_.filters_                                      # (n_lop * nfilter, k) trong khong gian PCA
    nf = 4
    classes = list(np.unique(y))
    V = pca.W_.T @ filt.T                                        # (kenh, so bo loc): bo loc trong khong gian kenh
    Z = Xi.transpose(1, 0, 2).reshape(Xi.shape[1], -1)
    cov = np.cov(Z)
    A = (cov @ V) / np.einsum("cf,cd,df->f", V, cov, V)          # pattern Haufe cua tung bo loc (kenh, bo loc)
    tgt = classes.index(1) * nf
    diff = np.mean([X[(groups == s) & (y == 1)].mean(0) - X[(groups == s) & (y == 0)].mean(0)
                    for s in sorted(set(groups))], axis=0)
    t300 = (TIMES >= 0.3) & (TIMES <= 0.6)
    D = diff[:, t300].mean(1)
    rows = [{"component": f"target_{i + 1}", "abs_corr_with_erp_topography_300_600":
             abs(pearsonr(A[:, tgt + i], D)[0])} for i in range(nf)]
    st = pd.DataFrame(rows)
    st.to_csv(OUT / "results" / "explain_xdawn_stats.csv", index=False)
    logging.info("\n%s", st.round(3).to_string(index=False))
    info = make_info(ch)
    fig, axes = plt.subplots(1, nf + 1, figsize=(11, 2.6), dpi=160)
    for i in range(nf):
        topo(axes[i], A[:, tgt + i], info)
        axes[i].set_title(f"xDAWN target #{i + 1}", fontsize=9, color=INK)
    topo(axes[nf], D, info)
    axes[nf].set_title("ERP target−standard\n300–600 ms", fontsize=9, color=INK)
    fig.savefig(OUT / "figures" / "explain_xdawn_patterns.png", bbox_inches="tight")
