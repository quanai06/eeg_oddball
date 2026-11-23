"""Giai thich M3 (Random Forest): (1) permutation importance theo NHOM dac trung va theo KENH (tren fold cross-subject),
(2) SHAP cho top dac trung, (3) ablation: bo / chi giu tung nhom dac trung (cross-subject, AUC theo nguoi).
Chay: python -m models.m3_random_forest.explain [--skip-ablation] [--skip-shap]"""
import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import config
from common.evaluate import setup_logging
from common.load_data import TIMES, load_all
from common.plot_utils import BLUE, INK, MUTED, ORANGE, style
from common.splits import cross_subject_folds
from models.m3_random_forest.input import GROUPS, ROI, make_features
from models.m3_random_forest.model import build_model

OUT = Path(__file__).parent / "output"


def auc_per_subject(y, s, g):
    return {int(k): roc_auc_score(y[g == k], s[g == k]) for k in sorted(set(g)) if len(set(y[g == k])) == 2}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument("--skip-shap", action="store_true")
    a = ap.parse_args()
    setup_logging(OUT, "explain_M3_RandomForest")
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    X, y, groups, times, ch = load_all()
    F, names, grp = make_features(X, TIMES, ch)
    chan = np.array([n.split(":")[1] for n in names])
    folds = cross_subject_folds(groups)
    rs = np.random.RandomState(config.SEED)

    # (1) permutation importance theo nhom (giam AUC khi xao tron CA nhom, tren tap test cua fold)
    def drop_auc(model, Fte, yte, cols, n_rep=5):
        base = roc_auc_score(yte, model.predict_proba(Fte)[:, 1])
        ds = []
        for _ in range(n_rep):
            Fp = Fte.copy()
            perm = rs.permutation(len(Fp))
            Fp[:, cols] = Fp[perm][:, cols]
            ds.append(base - roc_auc_score(yte, model.predict_proba(Fp)[:, 1]))
        return float(np.mean(ds))

    imp_group, imp_chan, shap_vals, shap_X = [], [], [], []
    for k, (tr, te) in enumerate(folds):
        model = build_model(config.SEED).fit(F[tr], y[tr])
        imp_group.append({g: drop_auc(model, F[te], y[te], np.where(grp == g)[0]) for g in GROUPS})
        imp_chan.append({c: drop_auc(model, F[te], y[te], np.where(chan == c)[0]) for c in ROI})
        logging.info("fold %d: nhom %s", k, {g: round(v, 3) for g, v in imp_group[-1].items()})
        if not a.skip_shap and k == 0:
            import shap
            idx = rs.choice(te, min(400, len(te)), replace=False)
            ex = shap.TreeExplainer(model.rf)
            sv = ex.shap_values(F[idx], check_additivity=False)
            sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if sv.ndim == 3 else sv)
            shap_vals.append(np.abs(sv).mean(0))
    ig, ic = pd.DataFrame(imp_group), pd.DataFrame(imp_chan)
    ig.to_csv(OUT / "results" / "explain_perm_group.csv", index=False)
    ic.to_csv(OUT / "results" / "explain_perm_channel.csv", index=False)
    if shap_vals:
        top = pd.Series(shap_vals[0], index=names).sort_values(ascending=False)
        top.head(30).to_csv(OUT / "results" / "explain_shap_top30.csv", header=["mean_abs_shap"])

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), dpi=160)
    m, sd = ig.mean(), ig.std()
    axes[0].bar(range(len(GROUPS)), m.values, yerr=sd.values, width=0.55, color=ORANGE,
                error_kw=dict(ecolor="#3a3935", capsize=3, linewidth=0.9))
    axes[0].set_xticks(range(len(GROUPS)))
    axes[0].set_xticklabels(GROUPS, fontsize=9)
    axes[0].set_ylabel("AUC giảm khi xáo trộn nhóm", fontsize=9, color=MUTED)
    axes[0].set_title("Nhóm đặc trưng nào quan trọng?", fontsize=10, color=INK, loc="left")
    order = ic.mean().sort_values(ascending=False)
    axes[1].bar(range(len(order)), order.values, width=0.65, color=BLUE)
    axes[1].set_xticks(range(len(order)))
    axes[1].set_xticklabels(order.index, rotation=70, fontsize=8)
    axes[1].set_title("Kênh nào quan trọng?", fontsize=10, color=INK, loc="left")
    for ax in axes:
        style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "explain_permutation.png")
    plt.close(fig)

    # (3) ablation theo nhom: bo tung nhom / chi giu tung nhom (cross-subject, AUC trung binh theo nguoi)
    if not a.skip_ablation:
        configs = {"all": GROUPS}
        configs.update({f"without_{g}": tuple(x for x in GROUPS if x != g) for g in GROUPS})
        configs.update({f"only_{g}": (g,) for g in GROUPS})
        rows = []
        for name, gs in configs.items():
            Fg = make_features(X, TIMES, ch, groups=gs)[0]
            score = np.zeros(len(y))
            for tr, te in folds:
                score[te] = build_model(config.SEED).fit(Fg[tr], y[tr]).predict_proba(Fg[te])[:, 1]
            per = auc_per_subject(y, score, groups)
            rows.append({"config": name, "n_features": Fg.shape[1], "auc_mean": np.mean(list(per.values())),
                         "auc_sd": np.std(list(per.values()), ddof=1)})
            logging.info("ablation %s: AUC %.3f", name, rows[-1]["auc_mean"])
        pd.DataFrame(rows).to_csv(OUT / "results" / "explain_ablation.csv", index=False)
