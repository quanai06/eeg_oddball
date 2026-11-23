"""Sinh bang LaTeX (IEEEtran) cho bai bao tu file ket qua, 2 ngon ngu.
Chay: python -m paper.build_tables            (tieng Anh -> paper/generated)
      PAPER_LANG=vi python -m paper.build_tables   (tieng Viet -> paper/generated_vi)"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from common import config
from common.load_data import valid_subjects
from paper import figstyle as S

LANG = S.LANG
GEN = Path("paper/generated" if LANG == "en" else "paper/generated_vi")
RES = config.ANALYSIS_OUT / "results"
N = {m: f"{S.SHORT[m]}~{S.LABEL[m]}" for m in S.MODELS}
DIR = {"M4_EEGNet": "m4_eegnet", "M5_EEGConformer": "m5_eeg_conformer"}

# Tieu de cot / nhan hang (chi dung khi LANG == "vi"); thay trong 1 luot, cum dai truoc
_HDR = [
    ("Participants analysed / recorded", "Số người phân tích / ghi hình"), ("Hit rate (target)", "Hit rate (mục tiêu)"),
    ("Response rate to standards", "Tỉ lệ bấm phím với kích thích thường gặp"), ("Reaction time to targets (ms)", "Thời gian phản ứng với mục tiêu (ms)"),
    ("Interpolated channels per subject", "Số kênh nội suy mỗi người"), ("ICA components removed per subject", "Số thành phần ICA bị loại mỗi người"),
    ("ICA components per subject", "Số thành phần ICA mỗi người"), ("Epoch rejection threshold, median (\\textmu V)", "Ngưỡng loại epoch, trung vị (\\textmu V)"),
    ("Standard epochs kept per subject", "Số epoch thường gặp giữ lại mỗi người"), ("Target epochs kept per subject", "Số epoch mục tiêu giữ lại mỗi người"),
    ("Total trials / target fraction", "Tổng số lần thử / tỉ lệ mục tiêu"), ("(range ", "(khoảng "), ("Quantity", "Đại lượng"), ("Value", "Giá trị"),
    ("Within-subject", "Trong từng người"), ("Cross-subject", "Xuyên người"), ("Balanced acc.", "Chính xác cân bằng"), ("F1 (target)", "F1 (mục tiêu)"),
    ("Sensitivity", "Độ nhạy"), ("Specificity", "Độ đặc hiệu"), ("95\\% CI", "KTC 95\\%"), ("Model", "Mô hình"), ("Pair", "Cặp"),
    ("Setting", "Kịch bản"), ("Contrast", "So sánh"), ("DL wins", "DL thắng"),
    ("Mean of DL vs mean of classical", "TB các mô hình DL so với TB các mô hình truyền thống"),
    ("Best DL (M4) vs best classical (M1)", "DL tốt nhất (M4) so với truyền thống tốt nhất (M1)"),
    ("Best DL (M5) vs best classical (M1)", "DL tốt nhất (M5) so với truyền thống tốt nhất (M1)"),
    ("Cross$>$W", "Xuyên$>$T"), ("Rank W", "Hạng T"), ("Rank C", "Hạng X"), ("Within", "Trong"), ("Cross", "Xuyên"),
    ("Analysis", "Phân tích"),
    ("Standard vs target, 100--600\\,ms (full)", "Thường gặp so với mục tiêu, 100--600\\,ms (đầy đủ)"),
    ("Standard vs target, 100--400\\,ms only", "Thường gặp so với mục tiêu, chỉ 100--400\\,ms"),
    ("Standard vs target, 400--600\\,ms only", "Thường gặp so với mục tiêu, chỉ 400--600\\,ms"),
    ("Standard vs distractor (no key press)", "Thường gặp so với gây nhiễu (không bấm phím)"), ("Target vs distractor", "Mục tiêu so với gây nhiễu"),
    ("Parietal-occip.", "Đỉnh--chẩm"), ("Share", "Khối lượng"), ("(trained)", "(đã huấn luyện)"), ("(random weights)", "(trọng số ngẫu nhiên)"),
    ("Base AUC", "AUC gốc"), ("Frontal", "Trán"), ("Random", "Ngẫu nhiên"), ("$z$ range", "Khoảng $z$"),
    ("Sub.", "Người"), ("Policy", "Chính sách"), ("Removed", "Đã loại"), ("Trials", "Lần thử"),
    ("A: all artefact classes, $p\\geq0.8$ (used)", "A: mọi lớp nhiễu, $p\\geq0{,}8$ (đang dùng)"),
    ("B: eye, heart, line, channel noise only", "B: chỉ mắt, tim, nhiễu lưới điện, nhiễu kênh"), ("C: eye and heart only", "C: chỉ mắt và tim"),
    ("D: eye, heart; muscle if $p\\geq0.95$", "D: mắt, tim; cơ nếu $p\\geq0{,}95$"), ("E: no ICA removal", "E: không loại ICA"),
]
_HR = re.compile("|".join(re.escape(k) for k, _ in sorted(_HDR, key=lambda kv: -len(kv[0]))))
_HM = dict(_HDR)

CAP = {
    "en": {
        "data": "Dataset after preprocessing (mean\\,$\\pm$\\,SD across the 41 analysed subjects).",
        "main": "Single-trial classification performance (mean\\,$\\pm$\\,SD across subjects; 95\\% bootstrap CI of the mean AUC). In each setting, the highest mean of every column is in bold; bold does not imply a significant difference (see Table~\\ref{tab:pair}). DL models: M4--M5; classical: M1--M3.",
        "pair": "Pairwise comparisons of AUC across the 41 subjects (A\\,--\\,B): mean difference [95\\% bootstrap CI], matched-pairs rank-biserial effect size $r_{rb}$, and Holm-adjusted Wilcoxon signed-rank $p$ (${}^{*}$\\,$p_\\mathrm{Holm}<0.05$). Friedman omnibus test: {note}",
        "family": "Deep (DL) versus classical models: per-subject AUC difference (DL\\,$-$\\,classical), number of subjects in which DL is better, and Wilcoxon $p$ (uncorrected; two planned contrasts per setting).",
        "wc": "Generalisation gap. Mean AUC within and across subjects, difference $\\Delta$ (cross $-$ within), paired Wilcoxon $p$, number of subjects (of 41) with higher cross-subject AUC, and average Friedman rank (1 = best) within (W) and across (C) subjects. xDAWN-R: xDAWN-Riemann; RF: Random Forest.",
        "control": "Control analyses with cross-subject shrinkage-LDA (mean AUC and 95\\% $t$-interval across 41 subjects).",
        "ig": "Integrated Gradients (IG) of the two deep models versus the ERP difference wave (pooled over the five cross-subject folds). Share: fraction of absolute attribution in 300--600\\,ms (0.30 if uniform). $\\rho$: Spearman correlation with the ERP over time and over the scalp. Parietal-occipital: attribution share in the 15 parietal--occipital channels (0.12 if uniform). Randomised-weight rows apply IG to the same network with re-initialised weights.",
        "occ": "Channel-occlusion test on held-out subjects (mean over five folds): AUC before occlusion and AUC drop when 15 parietal--occipital channels, 15 frontal channels, or 15 random channels (mean of 20 draws) are set to the channel mean. Last column: range over folds of the $z$-score of the parietal drop relative to the random-channel distribution.",
        "ica": "Sensitivity of two subjects to the ICA component-removal policy: components removed, trials kept, Welch $t$ of target vs standard at Pz (300--600\\,ms), and 5-fold within-subject LDA AUC.",
    },
    "vi": {
        "data": "Dữ liệu sau tiền xử lý (trung bình\\,$\\pm$\\,độ lệch chuẩn giữa 41 người được phân tích).",
        "main": "Hiệu năng phân loại đơn lần thử (trung bình\\,$\\pm$\\,độ lệch chuẩn giữa các người; khoảng tin cậy bootstrap 95\\% của AUC trung bình). Ở mỗi kịch bản, giá trị trung bình cao nhất của từng cột được in đậm; in đậm không có nghĩa là khác biệt có ý nghĩa (xem Bảng~\\ref{tab:pair}). Mô hình học sâu (DL): M4--M5; truyền thống: M1--M3.",
        "pair": "So sánh cặp AUC giữa 41 người (A\\,--\\,B): chênh lệch trung bình [KTC bootstrap 95\\%], kích thước hiệu ứng tương quan thứ hạng ghép cặp $r_{rb}$, và $p$ của kiểm định Wilcoxon hiệu chỉnh Holm (${}^{*}$\\,$p_\\mathrm{Holm}<0{,}05$). Kiểm định Friedman: {note}",
        "family": "Học sâu (DL) so với mô hình truyền thống: chênh lệch AUC theo từng người (DL\\,$-$\\,truyền thống), số người mà DL tốt hơn, và $p$ Wilcoxon (chưa hiệu chỉnh; hai so sánh được lên kế hoạch trước cho mỗi kịch bản).",
        "wc": "Khoảng cách tổng quát hóa. AUC trung bình trong từng người và xuyên người, chênh lệch $\\Delta$ (xuyên $-$ trong), $p$ Wilcoxon ghép cặp, số người (trên 41) có AUC xuyên người cao hơn, và hạng Friedman trung bình (1 = tốt nhất) trong từng người (T) và xuyên người (X). xDAWN-R: xDAWN--Riemann; RF: Random Forest.",
        "control": "Phân tích đối chứng với LDA co rút xuyên người (AUC trung bình và khoảng tin cậy $t$ 95\\% giữa 41 người).",
        "ig": "Integrated Gradients (IG) của hai mô hình học sâu so với sóng hiệu ERP (gộp năm fold xuyên người). Khối lượng: tỉ lệ độ lớn đóng góp tuyệt đối rơi vào 300--600\\,ms (0{,}30 nếu trải đều). $\\rho$: tương quan Spearman với ERP theo thời gian và theo da đầu. Đỉnh--chẩm: tỉ lệ đóng góp ở 15 kênh đỉnh--chẩm (0{,}12 nếu trải đều). Các dòng ``trọng số ngẫu nhiên'' áp dụng IG lên cùng kiến trúc với trọng số khởi tạo lại.",
        "occ": "Thí nghiệm che kênh trên người kiểm tra (trung bình năm fold): AUC trước khi che và mức AUC giảm khi đặt về giá trị trung bình của kênh 15 kênh đỉnh--chẩm, 15 kênh trán, hoặc 15 kênh ngẫu nhiên (trung bình 20 lần chọn). Cột cuối: khoảng giá trị giữa các fold của điểm $z$ của mức giảm đỉnh--chẩm so với phân phối kênh ngẫu nhiên.",
        "ica": "Độ nhạy của hai người với chính sách loại thành phần ICA: số thành phần bị loại, số lần thử giữ lại, $t$ Welch giữa mục tiêu và thường gặp tại Pz (300--600\\,ms), và AUC LDA trong từng người (CV 5 fold).",
    },
}


def cap(key, **kw):
    return CAP[LANG][key].replace("{note}", kw.get("note", ""))


def loc(text):
    """Viet hoa tieu de/nhan hang, dau phan cach so (chi khi LANG == 'vi')."""
    if LANG == "en":
        return text
    keep = re.findall(r"\\setlength\{\\tabcolsep\}\{[^}]*\}", text)
    for i, k in enumerate(keep):
        text = text.replace(k, f"@@{i}@@")
    text = re.sub(r"(\d)\{,\}(\d{3})", r"\1\\,\2", text)               # 21{,}990 -> 21\,990
    text = _HR.sub(lambda m: _HM[m.group(0)], text)
    text = re.sub(r"(?<=\d)\.(?=\d)", ",", text)                         # dau thap phan
    for i, k in enumerate(keep):
        text = text.replace(f"@@{i}@@", k)
    return text


def f(x, d=3):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def pm(m, s, d=3):
    return f"{f(m, d)}\\,$\\pm$\\,{f(s, d)}"


def pv(p):
    return "$<$0.001" if p < 1e-3 else f(p, 3)


def w(name, text):
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / name).write_text(loc(text))


def t_data():
    qc = pd.read_csv(config.DATA_EPOCHS / "qc_summary.csv"); qc["id"] = qc["subject"].str[4:6].astype(int)
    ok = set(valid_subjects()); inc = qc[qc.id.isin(ok)]
    ntot = (inc.epochs_after_standard + inc.epochs_after_target).sum()
    rows = [("Participants analysed / recorded", f"{len(inc)} / {len(qc)}"),
            ("Hit rate (target)", pm(inc.hit_rate.mean(), inc.hit_rate.std(), 2)),
            ("Response rate to standards", pm(inc.resp_rate_standard.mean(), inc.resp_rate_standard.std(), 3)),
            ("Reaction time to targets (ms)", pm(inc.rt_target_ms.mean(), inc.rt_target_ms.std(), 0)),
            ("Interpolated channels per subject", f"{f(inc.n_bad_channels.mean(), 1)} (range {int(inc.n_bad_channels.min())}--{int(inc.n_bad_channels.max())})"),
            ("ICA components per subject", f"{f(inc.n_ica_components.mean(), 0)}"),
            ("ICA components removed per subject", f"{f(inc.n_ica_excluded.mean(), 1)} (range {int(inc.n_ica_excluded.min())}--{int(inc.n_ica_excluded.max())})"),
            ("Epoch rejection threshold, median (\\textmu V)", f"{f(inc.reject_threshold_uV.median(), 0)}"),
            ("Standard epochs kept per subject", pm(inc.epochs_after_standard.mean(), inc.epochs_after_standard.std(), 0)),
            ("Target epochs kept per subject", pm(inc.epochs_after_target.mean(), inc.epochs_after_target.std(), 0)),
            ("Total trials / target fraction", f"{ntot:,} / {100 * inc.epochs_after_target.sum() / ntot:.1f}\\%".replace(",", "{,}"))]
    body = "\n".join(f"{a} & {b} \\\\" for a, b in rows)
    w("t_data.tex", f"\\begin{{table}}[t]\\centering\\caption{{{cap('data')}}}\\label{{tab:data}}\n"
      "\\footnotesize\\begin{tabular}{lr}\\toprule Quantity & Value \\\\ \\midrule\n" + body + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def t_main():
    cols = [("auc_mean", "auc_sd"), None, ("bal_acc_mean", "bal_acc_sd"), ("f1_target_mean", "f1_target_sd"),
            ("sensitivity_mean", "sensitivity_sd"), ("specificity_mean", "specificity_sd")]
    lines = []
    for s in ("within", "cross"):
        d = pd.read_csv(RES / f"summary_{s}.csv").set_index("model").loc[S.MODELS]
        lines.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{S.SETTING[s]} (N\\,=\\,{int(d.n_subjects.iloc[0])})}}}} \\\\")
        best = {c[0]: d[c[0]].idxmax() for c in cols if c}              # mo hinh co TRUNG BINH cao nhat o tung cot
        for m, r in d.iterrows():
            cells = []
            for c in cols:
                if c is None:
                    cells.append(f"[{f(r.auc_ci_lo)}, {f(r.auc_ci_hi)}]")
                    continue
                txt = pm(r[c[0]], r[c[1]])
                cells.append(f"\\textbf{{{txt}}}" if best[c[0]] == m else txt)
            lines.append(f"{N[m]} & " + " & ".join(cells) + " \\\\")
        if s == "within":
            lines.append("\\midrule")
    w("t_main.tex", f"\\begin{{table*}}[t]\\centering\\caption{{{cap('main')}}}\\label{{tab:main}}\n"
      "\\footnotesize\\begin{tabular}{lcccccc}\\toprule Model & ROC-AUC & 95\\% CI & Balanced acc. & F1 (target) & Sensitivity & Specificity \\\\ \\midrule\n"
      + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table*}\n")


def t_pair():
    out = {s: pd.read_csv(RES / f"pairwise_wilcoxon_{s}.csv").set_index(["model_a", "model_b"]) for s in ("within", "cross")}
    lines = []
    for (a, b) in out["within"].index:
        cells = []
        for s in ("within", "cross"):
            r = out[s].loc[(a, b)]
            star = "$^{*}$" if r.p_holm < 0.05 else ""
            cells.append(f"{r.mean_diff_auc:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] & {r.effect_rank_biserial:+.2f} & {pv(r.p_holm)}{star}")
        lines.append(f"{S.SHORT[a]}\\,--\\,{S.SHORT[b]} & " + " & ".join(cells) + " \\\\")
    fr = pd.read_csv(RES / "friedman_omnibus.csv", index_col=0)
    lab = {"within": ("Within-subject", "Trong từng người"), "cross": ("Cross-subject", "Xuyên người")}
    note = " ".join(f"{lab[s][0 if LANG == 'en' else 1]}: $\\chi^2_4$\\,=\\,{fr.loc[s, 'friedman_chi2']:.1f}, $p<10^{{-{int(np.floor(-np.log10(fr.loc[s, 'p'])))}}}$, Kendall's $W$\\,=\\,{fr.loc[s, 'kendall_W']:.2f};" for s in ("within", "cross"))
    w("t_pair.tex", f"\\begin{{table*}}[t]\\centering\\caption{{{cap('pair', note=note)}}}\\label{{tab:pair}}\n"
      "\\footnotesize\\begin{tabular}{lcccccc}\\toprule & \\multicolumn{3}{c}{Within-subject} & \\multicolumn{3}{c}{Cross-subject} \\\\ \\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
      "Pair & $\\Delta$AUC [95\\% CI] & $r_{rb}$ & $p_\\mathrm{Holm}$ & $\\Delta$AUC [95\\% CI] & $r_{rb}$ & $p_\\mathrm{Holm}$ \\\\ \\midrule\n"
      + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table*}\n")


def t_family():
    lines = []
    for s in ("within", "cross"):
        d = pd.read_csv(RES / f"family_test_{s}.csv")
        for k, r in d.iterrows():
            name = "Mean of DL vs mean of classical" if k == 0 else ("Best DL (M4) vs best classical (M1)" if s == "within" else "Best DL (M5) vs best classical (M1)")
            lines.append(f"{S.SETTING[s]} & {name} & {r.mean_diff_auc:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] & {int(r.wins_DL)}/{int(r.n)} & {pv(r.p)} \\\\")
        if s == "within":
            lines.append("\\midrule")
    w("t_family.tex", f"\\begin{{table*}}[t]\\centering\\caption{{{cap('family')}}}\\label{{tab:family}}\n"
      "\\footnotesize\\setlength{\\tabcolsep}{3pt}\\begin{tabular}{llccc}\\toprule Setting & Contrast & $\\Delta$AUC [95\\% CI] & DL wins & $p$ \\\\ \\midrule\n"
      + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table*}\n")


def t_wc():
    d = pd.read_csv(RES / "within_vs_cross.csv").set_index("model").loc[S.MODELS]
    fr = {s: pd.read_csv(RES / f"friedman_ranks_{s}.csv").set_index("model") for s in ("within", "cross")}
    short = {"M1_LDA": "M1 LDA", "M2_XdawnRiemann": "M2 xDAWN-R", "M3_RandomForest": "M3 RF", "M4_EEGNet": "M4 EEGNet", "M5_EEGConformer": "M5 EEG-Conf."}
    lines = [f"{short[m]} & {r.within_mean:.3f} & {r.cross_mean:.3f} & {r.mean_diff_cross_minus_within:+.3f} & {pv(r.p)} & {int(r.n_cross_better)} & {fr['within'].loc[m, 'avg_rank']:.2f} & {fr['cross'].loc[m, 'avg_rank']:.2f} \\\\" for m, r in d.iterrows()]
    w("t_wc.tex", f"\\begin{{table}}[t]\\centering\\caption{{{cap('wc')}}}\\label{{tab:wc}}\n"
      "\\scriptsize\\setlength{\\tabcolsep}{2.2pt}\\begin{tabular}{lccccccc}\\toprule Model & Within & Cross & $\\Delta$ & $p$ & Cross$>$W & Rank W & Rank C \\\\ \\midrule\n"
      + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def t_control():
    c = pd.read_csv(RES / "control_summary.csv"); n = int(c.n_subjects.iloc[0])
    names = ["Standard vs target, 100--600\\,ms (full)", "Standard vs target, 100--400\\,ms only", "Standard vs target, 400--600\\,ms only",
             "Standard vs distractor (no key press)", "Target vs distractor"]
    lines = []
    for nm, r in zip(names, c.itertuples()):
        h = stats.t.ppf(0.975, n - 1) * r.auc_sd / np.sqrt(n)
        lines.append(f"{nm} & {r.auc_mean:.3f} & [{r.auc_mean - h:.3f}, {r.auc_mean + h:.3f}] \\\\")
    w("t_control.tex", f"\\begin{{table}}[t]\\centering\\caption{{{cap('control')}}}\\label{{tab:control}}\n"
      "\\footnotesize\\begin{tabular}{lcc}\\toprule Analysis & AUC & 95\\% CI \\\\ \\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def t_dl():
    lines, occ = [], []
    for m in ("M4_EEGNet", "M5_EEGConformer"):
        r = config.MODELS / DIR[m] / "output" / "results"
        st = pd.read_csv(r / "explain_map_stats.csv", index_col=0)
        o = pd.read_csv(r / "explain_channel_occlusion.csv")
        for tag, col in (("trained", "model_trained"), ("random weights", "model_random")):
            lines.append(f"{N[m]} ({tag}) & {st.loc['mass_300_600', col]:.2f} & {st.loc['time_corr_spearman', col]:.2f} & {st.loc['space_corr_spearman', col]:.2f} & {st.loc['parietal_share_300_600', col]:.3f} \\\\")
        b = o.base
        z = ((b - o.parietal) - (b - o.random_mean)) / o.random_sd
        occ.append(f"{N[m]} & {b.mean():.3f} & {(b - o.parietal).mean():.3f} $\\pm$ {(b - o.parietal).std():.3f} & {(b - o.frontal).mean():.3f} & {(b - o.random_mean).mean():.3f} & {z.min():.1f}--{z.max():.1f} \\\\")
    w("t_dl_ig.tex", f"\\begin{{table}}[t]\\centering\\caption{{{cap('ig')}}}\\label{{tab:ig}}\n"
      "\\scriptsize\\setlength{\\tabcolsep}{2.5pt}\\begin{tabular}{lcccc}\\toprule Model & Share & $\\rho_\\mathrm{time}$ & $\\rho_\\mathrm{space}$ & Parietal-occip. \\\\ \\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    w("t_dl_occ.tex", f"\\begin{{table}}[t]\\centering\\caption{{{cap('occ')}}}\\label{{tab:occ}}\n"
      "\\scriptsize\\setlength{\\tabcolsep}{2.5pt}\\begin{tabular}{lccccc}\\toprule Model & Base AUC & Parietal-occip. & Frontal & Random & $z$ range \\\\ \\midrule\n" + "\n".join(occ) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def t_ica():
    d = pd.read_csv(RES / "ica_policy_sensitivity.csv")
    nm = {"A_all>=0.8": "A: all artefact classes, $p\\geq0.8$ (used)", "B_no_muscle": "B: eye, heart, line, channel noise only", "C_eye+heart": "C: eye and heart only",
          "D_eye+heart+muscle>=.95": "D: eye, heart; muscle if $p\\geq0.95$", "E_none": "E: no ICA removal"}
    lines = []
    for sub in ("sub-01", "sub-02"):
        for r in d[d["sub"] == sub].itertuples():
            lines.append(f"{sub[-2:]} & {nm[r.policy]} & {r.n_excl} & {r.n_std + r.n_tgt} & {r.Pz_t:.2f} & {r.LDA_AUC:.3f} \\\\")
        if sub == "sub-01":
            lines.append("\\midrule")
    w("t_ica.tex", f"\\begin{{table}}[t]\\centering\\caption{{{cap('ica')}}}\\label{{tab:ica}}\n"
      "\\scriptsize\\setlength{\\tabcolsep}{2.2pt}\\begin{tabular}{clcccc}\\toprule Sub. & Policy & Removed & Trials & $t$ (Pz) & AUC \\\\ \\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


if __name__ == "__main__":
    for fn in (t_data, t_main, t_pair, t_family, t_wc, t_control, t_dl, t_ica):
        fn()
    print(LANG, sorted(p.name for p in GEN.glob("*.tex")))
