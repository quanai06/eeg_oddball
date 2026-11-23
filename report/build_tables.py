"""Sinh cac bang LaTeX (report/generated/*.tex) tu ket qua phan tich -> bao cao luon khop so lieu that.

Chay: python -m report.build_tables
"""
from pathlib import Path

import numpy as np
import pandas as pd

from common import config
from common.load_data import valid_subjects

GEN = Path(__file__).parent / "generated"
RES = config.ANALYSIS_OUT / "results"
NAMES = {"M1_LDA": "M1 LDA", "M2_XdawnRiemann": "M2 xDAWN+Riemann", "M3_RandomForest": "M3 Random Forest",
         "M4_EEGNet": "M4 EEGNet", "M5_EEGConformer": "M5 EEG-Conformer"}
MODEL_DIR = {"M1_LDA": "m1_lda", "M2_XdawnRiemann": "m2_xdawn_riemann", "M3_RandomForest": "m3_random_forest",
             "M4_EEGNet": "m4_eegnet", "M5_EEGConformer": "m5_eeg_conformer"}


def f(x, d=3):
    return "--" if pd.isna(x) else f"{x:.{d}f}".replace(".", ",")


def pm(m, s, d=3):
    return f"{f(m, d)} $\\pm$ {f(s, d)}"


def pval(p):
    if pd.isna(p):
        return "--"
    return "$<10^{-3}$" if p < 1e-3 else f(p, 3)


def read_safe(p):
    """Doc CSV; tra ve DataFrame rong neu file khong ton tai hoac rong (chua du du lieu de kiem dinh)."""
    p = Path(p)
    return pd.read_csv(p) if p.exists() and p.stat().st_size > 5 else pd.DataFrame()


def write(name, text):
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / name).write_text(text)


def data_table():
    qc = pd.read_csv(config.DATA_EPOCHS / "qc_summary.csv")
    qc["id"] = qc["subject"].str[4:6].astype(int)
    ok = set(valid_subjects())
    inc = qc[qc["id"].isin(ok)]
    exc = qc[~qc["id"].isin(ok)]
    ntot = inc["epochs_after_standard"] + inc["epochs_after_target"]
    rows = [
        ("Số người đã tiền xử lý", f"{len(qc)}"),
        ("Số người đạt tiêu chí hành vi (dùng trong phân tích)", f"{len(inc)}"),
        ("Hit rate trung bình (người dùng)", pm(inc["hit_rate"].mean(), inc["hit_rate"].std(), 2)),
        ("Tỉ lệ bấm phím với kích thích thường gặp", pm(inc["resp_rate_standard"].mean(), inc["resp_rate_standard"].std(), 3)),
        ("Thời gian phản ứng với target (ms)", pm(inc["rt_target_ms"].mean(), inc["rt_target_ms"].std(), 0)),
        ("Số kênh hỏng được nội suy mỗi người", f"{f(inc['n_bad_channels'].mean(), 1)} (khoảng {int(inc['n_bad_channels'].min())}--{int(inc['n_bad_channels'].max())})"),
        ("Số thành phần ICA mỗi người", f(inc["n_ica_components"].mean(), 0)),
        ("Số thành phần ICA bị loại mỗi người", f"{f(inc['n_ica_excluded'].mean(), 1)} (khoảng {int(inc['n_ica_excluded'].min())}--{int(inc['n_ica_excluded'].max())})"),
        ("Ngưỡng loại epoch (µV), trung vị", f"{f(inc['reject_threshold_uV'].median(), 0)}"),
        ("Số epoch standard giữ lại mỗi người", pm(inc["epochs_after_standard"].mean(), inc["epochs_after_standard"].std(), 0)),
        ("Số epoch target giữ lại mỗi người", pm(inc["epochs_after_target"].mean(), inc["epochs_after_target"].std(), 0)),
        ("Tỉ lệ target sau khi loại epoch", f"{f(100 * inc['epochs_after_target'].sum() / ntot.sum(), 1)}\\%"),
        ("Tổng số lần thử dùng cho phân loại", f"{int(ntot.sum())}"),
    ]
    body = "\n".join(f"{a} & {b} \\\\" for a, b in rows)
    txt = ("\\begin{table}[ht]\\centering\\small\n\\caption{Tóm tắt dữ liệu sau tiền xử lý (trung bình $\\pm$ độ lệch chuẩn giữa các người).}\n"
           "\\label{tab:data}\n\\begin{tabular}{lr}\\toprule\nThống kê & Giá trị \\\\ \\midrule\n" + body + "\n\\bottomrule\\end{tabular}\n\\end{table}\n")
    if len(exc):
        items = "; ".join(f"sub-{int(r.id):02d} (hit rate {f(r.hit_rate, 2)}, bấm khi standard {f(r.resp_rate_standard, 2)}, {int(r.n_bad_channels)} kênh hỏng)"
                          for r in exc.itertuples())
        txt += f"\n\\noindent Người bị loại (tiêu chí hành vi hoặc chất lượng dữ liệu): {items}.\n"
    else:
        txt += "\n\\noindent Không có người nào bị loại theo tiêu chí hành vi.\n"
    write("data_table.tex", txt)


def summary_tables():
    for setting, label in (("within", "trong từng người"), ("cross", "xuyên người")):
        d = read_safe(RES / f"summary_{setting}.csv")
        if not len(d):
            continue
        lines = []
        for r in d.itertuples():
            lines.append(f"{NAMES[r.model]} & {pm(r.auc_mean, r.auc_sd)} & [{f(r.auc_ci_lo)}; {f(r.auc_ci_hi)}] & "
                         f"{pm(r.bal_acc_mean, r.bal_acc_sd)} & {pm(r.f1_target_mean, r.f1_target_sd)} & "
                         f"{pm(r.sensitivity_mean, r.sensitivity_sd)} & {pm(r.specificity_mean, r.specificity_sd)} \\\\")
        txt = (f"\\begin{{table}}[ht]\\centering\\scriptsize\n\\caption{{Kết quả phân loại {label} ($N={int(d['n_subjects'].iloc[0])}$ người; "
               "trung bình $\\pm$ độ lệch chuẩn giữa các người; khoảng tin cậy 95\\% bootstrap của AUC trung bình). "
               "Sắp theo AUC giảm dần.}\n"
               f"\\label{{tab:{setting}}}\n\\begin{{tabular}}{{lcccccc}}\\toprule\n"
               "Mô hình & ROC-AUC & CI 95\\% & Bal. acc. & F1 (target) & Sensitivity & Specificity \\\\ \\midrule\n"
               + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\n\\end{table}\n")
        write(f"summary_{setting}.tex", txt)

        t = read_safe(RES / f"pairwise_wilcoxon_{setting}.csv")
        if len(t):
            lines = []
            for r in t.itertuples():
                star = "$^{*}$" if r.p_holm < 0.05 else ""
                lines.append(f"{NAMES[r.model_a]} $-$ {NAMES[r.model_b]} & {f(r.mean_diff_auc)} & [{f(r.ci_lo)}; {f(r.ci_hi)}] & "
                             f"{f(r.effect_rank_biserial, 2)} & {pval(r.p_raw)} & {pval(r.p_holm)}{star} \\\\")
            txt = (f"\\begin{{table}}[ht]\\centering\\scriptsize\n\\caption{{So sánh cặp các mô hình {label}: chênh lệch AUC trung bình theo người, "
                   "khoảng tin cậy bootstrap, kích thước hiệu ứng rank-biserial, và $p$ của kiểm định Wilcoxon ghép cặp (thô và hiệu chỉnh Holm). "
                   "Dấu $^{*}$: có ý nghĩa sau hiệu chỉnh ($p_{\\text{Holm}}<0{,}05$).}\n"
                   f"\\label{{tab:pair_{setting}}}\n\\begin{{tabular}}{{lccccc}}\\toprule\n"
                   "Cặp (A $-$ B) & $\\Delta$AUC & CI 95\\% & $r_{rb}$ & $p$ thô & $p$ Holm \\\\ \\midrule\n"
                   + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\n\\end{table}\n")
            write(f"pairwise_{setting}.tex", txt)

        t = read_safe(RES / f"family_test_{setting}.csv")
        if len(t):
            lines = []
            for r in t.itertuples():
                comp = r.comparison.replace("_", "\\_")
                lines.append(f"{comp} & {f(r.mean_diff_auc)} & [{f(r.ci_lo)}; {f(r.ci_hi)}] & {int(r.wins_DL)}/{int(r.n)} & {pval(r.p)} \\\\")
            txt = (f"\\begin{{table}}[ht]\\centering\\scriptsize\n\\caption{{RQ2, học sâu so với học máy truyền thống {label}: Wilcoxon ghép cặp theo người trên AUC.}}\n"
                   f"\\label{{tab:family_{setting}}}\n\\begin{{tabular}}{{p{{6.2cm}}cccc}}\\toprule\n"
                   "So sánh (DL $-$ ML) & $\\Delta$AUC & CI 95\\% & Số người DL thắng & $p$ \\\\ \\midrule\n"
                   + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\n\\end{table}\n")
            write(f"family_{setting}.tex", txt)


def explain_tables():
    # RQ3 hoc sau: thong ke ban do + thi nghiem che
    rows_map, rows_occ = [], []
    for m in ("M4_EEGNet", "M5_EEGConformer"):
        d = MODEL_DIR[m]
        p = config.MODELS / d / "output" / "results" / "explain_map_stats.csv"
        q = config.MODELS / d / "output" / "results" / "explain_channel_occlusion.csv"
        if p.exists():
            s = pd.read_csv(p, index_col=0)
            for tag, col in (("đã huấn luyện", "model_trained"), ("ngẫu nhiên (đối chứng)", "model_random")):
                rows_map.append(f"{NAMES[m]} ({tag}) & {f(s.loc['mass_300_600', col], 2)} & {f(s.loc['time_corr_spearman', col], 2)} & "
                                f"{f(s.loc['space_corr_spearman', col], 2)} & {f(s.loc['parietal_share_300_600', col], 2)} \\\\")
        if q.exists():
            o = pd.read_csv(q)
            base = o["base"].mean()
            rows_occ.append(f"{NAMES[m]} & {f(base)} & {f(base - o['parietal'].mean())} & {f(base - o['frontal'].mean())} & {f(base - o['random_mean'].mean())} \\\\")
    if rows_map:
        write("explain_dl_maps.tex",
              "\\begin{table}[ht]\\centering\\scriptsize\n\\caption{RQ3, bản đồ đóng góp Integrated Gradients của hai mô hình học sâu so với sóng hiệu ERP "
              "(gộp các fold xuyên người). Khối lượng: tỉ lệ đóng góp rơi vào 300--600 ms (nếu đóng góp trải đều theo thời gian thì tỉ lệ này là 0,30). "
              "Tương quan Spearman giữa đường cong thời gian và địa hình đóng góp với ERP. Vùng đỉnh/chẩm: tỉ lệ đóng góp ở nhóm 15 kênh đỉnh/chẩm (ngẫu nhiên: 0,12). "
              "Dòng ``ngẫu nhiên'' là cùng phương pháp trên mô hình khởi tạo lại trọng số, dùng để kiểm tra bản đồ có phản ánh điều mô hình học được hay chỉ phản ánh dữ liệu.}\n"
              "\\label{tab:explain_maps}\n\\begin{tabular}{lcccc}\\toprule\n"
              "Mô hình & Khối lượng 300--600 ms & $\\rho$ thời gian & $\\rho$ không gian & Vùng đỉnh/chẩm \\\\ \\midrule\n"
              + "\n".join(rows_map) + "\n\\bottomrule\\end{tabular}\n\\end{table}\n")
    if rows_occ:
        write("explain_dl_occlusion.tex",
              "\\begin{table}[ht]\\centering\\scriptsize\n\\caption{RQ3, thí nghiệm che kênh: mức \\emph{giảm AUC} trên tập kiểm tra khi đặt về 0 "
              "nhóm kênh đỉnh/chẩm, nhóm kênh trán, hoặc cùng số kênh chọn ngẫu nhiên (trung bình của 20 lần chọn).}\n"
              "\\label{tab:occlusion}\n\\begin{tabular}{lcccc}\\toprule\n"
              "Mô hình & AUC gốc & Che đỉnh/chẩm & Che trán & Che ngẫu nhiên \\\\ \\midrule\n"
              + "\n".join(rows_occ) + "\n\\bottomrule\\end{tabular}\n\\end{table}\n")

    p = config.MODELS / "m3_random_forest" / "output" / "results" / "explain_ablation.csv"
    if p.exists():
        a = pd.read_csv(p)
        lines = [f"{r.config.replace('_', ' ')} & {int(r.n_features)} & {pm(r.auc_mean, r.auc_sd)} \\\\" for r in a.itertuples()]
        write("explain_rf_ablation.tex",
              "\\begin{table}[ht]\\centering\\scriptsize\n\\caption{M3 Random Forest, ablation theo nhóm đặc trưng (xuyên người; AUC trung bình $\\pm$ độ lệch chuẩn giữa các người).}\n"
              "\\label{tab:ablation}\n\\begin{tabular}{lcc}\\toprule\nCấu hình & Số đặc trưng & AUC \\\\ \\midrule\n"
              + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\n\\end{table}\n")


def main():
    data_table()
    summary_tables()
    explain_tables()
    print("Da ghi", sorted(p.name for p in GEN.glob("*.tex")))


if __name__ == "__main__":
    main()
