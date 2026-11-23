"""Phong cach hinh cho bai bao (hinh vector PDF, co chu 7 pt, cot don 3.5 in / cot doi 7.16 in)."""
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LANG = os.environ.get("PAPER_LANG", "en")            # "en" hoac "vi"
FIGDIR = "paper/figures" if LANG == "en" else "paper/figures_vi"
W1, W2 = 3.5, 7.16                      # inch: 1 cot, 2 cot (IEEE)
INK, MUTED, GRID, SPINE = "#1a1a1a", "#555555", "#e4e4e0", "#9a9a94"
# Mau theo ten mo hinh (palette tham chieu da kiem chung, 5 slot dau, thu tu co dinh)
MODELS = ["M1_LDA", "M2_XdawnRiemann", "M3_RandomForest", "M4_EEGNet", "M5_EEGConformer"]
LABEL = {"M1_LDA": "LDA", "M2_XdawnRiemann": "xDAWN-Riemann", "M3_RandomForest": "Random Forest",
         "M4_EEGNet": "EEGNet", "M5_EEGConformer": "EEG-Conformer"}
SHORT = {"M1_LDA": "M1", "M2_XdawnRiemann": "M2", "M3_RandomForest": "M3", "M4_EEGNet": "M4", "M5_EEGConformer": "M5"}
COL = {"M1_LDA": "#2a78d6", "M2_XdawnRiemann": "#eb6834", "M3_RandomForest": "#1baf7a",
       "M4_EEGNet": "#eda100", "M5_EEGConformer": "#c4447a"}
FAMILY = {"M1_LDA": "ML", "M2_XdawnRiemann": "ML", "M3_RandomForest": "ML", "M4_EEGNet": "DL", "M5_EEGConformer": "DL"}
C_STD, C_TGT = "#6b7280", "#b2182b"     # standard (xam) / target (do)
SETTING = {"within": "Within-subject", "cross": "Cross-subject"}


def setup():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.edgecolor": SPINE, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "lines.linewidth": 1.2,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 300, "figure.dpi": 150, "axes.grid": False, "legend.frameon": False,
    })


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def panel(ax, letter, dx=-0.16, dy=1.06):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left", color=INK)


def save(fig, name, out=None):
    out = out or FIGDIR
    os.makedirs(out, exist_ok=True)
    fig.savefig(f"{out}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{out}/{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ Viet hoa (dich chuoi tai thoi diem ve)
_VI = [
    # tong quan
    ("Preprocessing (identical for all models; applied independently per subject)", "Tiền xử lý (giống nhau cho mọi mô hình; áp dụng riêng cho từng người)"),
    ("1  Raw EEG", "1  EEG thô"), ("127 channels\n1 kHz, FCz ref.\n42 subjects", "127 kênh\n1 kHz, tham chiếu FCz\n42 người"),
    ("2  Clean", "2  Làm sạch"), ("notch 50/100 Hz\nbad channels\ninterpolated", "lọc notch 50/100 Hz\nkênh hỏng\nđược nội suy"),
    ("3  Re-reference", "3  Tham chiếu lại"), ("re-add FCz\naverage\nreference", "thêm lại FCz\ntham chiếu\ntrung bình"),
    ("ICA removal of\neye, muscle, heart\nand line-noise\ncomponents", "ICA loại thành phần\nmắt, cơ, tim\nvà nhiễu lưới điện"),
    ("5  Filter, epoch", "5  Lọc, cắt epoch"), ("0,1–30 Hz\n−200…800 ms\nbaseline; reject\n≤ 300 µV", "0,1–30 Hz\n−200…800 ms\nbaseline; loại epoch\n> 300 µV"),
    ("6  Epochs", "6  Epoch"), ("126 ch × 128\nsamples (128 Hz)\n21,990 trials\nin 41 subjects", "126 kênh × 128\nmẫu (128 Hz)\n21.990 lần thử\ncủa 41 người"),
    ("Evaluation protocols (same folds for every model)", "Giao thức đánh giá (cùng fold cho mọi mô hình)"),
    ("5-fold stratified CV inside each subject", "CV 5 fold phân tầng trong từng người"), ("subject 1", "người 1"), ("subject 2", "người 2"),
    ("5 subject-wise folds; test subjects never seen", "5 fold theo người; người kiểm tra chưa từng thấy"),
    ("train (deep models also hold out a validation part of train)", "huấn luyện (mô hình sâu tách thêm phần validation)"), ("test", "kiểm tra"),
    ("Five models", "Năm mô hình"), ("LDA (shrinkage)", "LDA (co rút)"), ("window-mean amplitudes, 1260 features", "biên độ trung bình theo cửa sổ, 1260 đặc trưng"),
    ("PCA → xDAWN covariances → tangent space", "PCA → hiệp phương sai xDAWN → không gian tiếp tuyến"),
    ("273 hand-crafted features, 21 channels", "273 đặc trưng thủ công, 21 kênh"), ("depthwise CNN, 3,2 k parameters", "CNN tích chập sâu, 3,2 nghìn tham số"),
    ("CNN + Transformer, 0,5 M parameters", "CNN + Transformer, 0,5 triệu tham số"), ("Classical: M1–M3     Deep: M4–M5", "Truyền thống: M1–M3     Học sâu: M4–M5"),
    ("Metrics:", "Thước đo:"), ("ROC-AUC (primary) · balanced accuracy · F1 (target) · sensitivity · specificity", "ROC-AUC (chính) · độ chính xác cân bằng · F1 (mục tiêu) · độ nhạy · độ đặc hiệu"),
    ("Statistics:", "Thống kê:"),
    ("unit = subject; Wilcoxon signed-rank + Holm, Friedman, bootstrap CI  |  Interpretation: Haufe patterns, SHAP, Integrated Gradients, occlusion",
     "đơn vị = người; Wilcoxon + Holm, Friedman, KTC bootstrap  |  Giải thích: pattern Haufe, SHAP, Integrated Gradients, thí nghiệm che"),
    # ERP
    ("Time after stimulus (ms)", "Thời gian sau kích thích (ms)"), ("Amplitude (µV)", "Biên độ (µV)"), ("Per-subject P300 effect", "Hiệu ứng P300 theo từng người"),
    ("Target − standard, 300–600 ms (µV)", "Mục tiêu − thường gặp, 300–600 ms (µV)"), ("Target − standard (µV)", "Mục tiêu − thường gặp (µV)"),
    # ket qua chinh
    ("Within-subject", "Trong từng người"), ("Cross-subject", "Xuyên người"), ("False-positive rate", "Tỉ lệ dương tính giả"), ("True-positive rate", "Tỉ lệ dương tính thật"),
    ("Mean ROC curve, cross-subject", "Đường ROC trung bình, xuyên người"), ("mean AUC", "AUC trung bình"),
    ("Paired per-subject comparison", "So sánh ghép cặp theo từng người"), ("AUC of best classical model (LDA)", "AUC của mô hình truyền thống tốt nhất (LDA)"),
    ("AUC of best deep model", "AUC của mô hình học sâu tốt nhất"), (" vs ", " so với "), ("above)", "phía trên)"),
    # thong ke
    ("ΔAUC (row − column)", "ΔAUC (hàng − cột)"), ("Deep vs classical models", "Học sâu so với truyền thống"),
    ("Mean AUC: deep − classical (per subject)", "AUC trung bình: học sâu − truyền thống (theo người)"),
    # thuoc do phu
    ("Balanced accuracy", "Độ chính xác cân bằng"), ("F1 (target)", "F1 (mục tiêu)"), ("Sensitivity", "Độ nhạy"), ("Specificity", "Độ đặc hiệu"), ("Mean (95% CI)", "Trung bình (KTC 95%)"),
    # doi chung
    ("mean RT\n(±SD between subjects)", "RT trung bình\n(±SD giữa các người)"), ("Cross-subject AUC (LDA, single time sample)", "AUC xuyên người (LDA, từng mẫu thời gian)"),
    ("Time-resolved decoding, standard vs target", "Giải mã theo thời gian: thường gặp so với mục tiêu"),
    (" vs ", " so với "),
    ("Standard vs target\n100–600 ms (full)", "Thường gặp so với mục tiêu\n100–600 ms (đầy đủ)"), ("Standard vs target\n100–400 ms only", "Thường gặp so với mục tiêu\nchỉ 100–400 ms"),
    ("Standard vs target\n400–600 ms only", "Thường gặp so với mục tiêu\nchỉ 400–600 ms"), ("Standard vs distractor\n(no key press)", "Thường gặp so với gây nhiễu\n(không bấm phím)"),
    ("Target vs distractor", "Mục tiêu so với gây nhiễu"), ("Cross-subject AUC (LDA, mean ± 95% CI over subjects)", "AUC xuyên người (LDA, trung bình ± KTC 95% giữa các người)"),
    ("Controls for the key-press confound", "Đối chứng cho nhiễu do bấm phím"),
    # tuyen tinh
    ("LDA pattern vs ERP difference", "Pattern LDA so với hiệu ERP"), ("LDA pattern", "Pattern LDA"), ("ERP difference", "Hiệu ERP"), ("Window centre (ms)", "Tâm cửa sổ (ms)"),
    ("Spatial correlation (Pearson r)", "Tương quan không gian (Pearson r)"), ("xDAWN target", "xDAWN mục tiêu"),
    # RF
    ("Feature group", "Nhóm đặc trưng"), ("AUC drop", "AUC giảm"), ("Channel (top 8)", "Kênh (8 hàng đầu)"), ("Ablation", "Cắt bỏ (ablation)"), ("All features", "Tất cả đặc trưng"),
    ("P300 only", "Chỉ P300"), ("Hjorth only", "Chỉ Hjorth"), ("Band power only", "Chỉ công suất băng"), ("Wavelet only", "Chỉ wavelet"), ("− Band power", "− Công suất băng"),
    ("Band power", "Công suất băng"), ("Cross-subject AUC", "AUC xuyên người"), ("Top-10 features (SHAP)", "10 đặc trưng hàng đầu (SHAP)"), ("Mean |SHAP| (fold 1)", "|SHAP| trung bình (fold 1)"),
    ("mean 300–500 ms", "TB 300–500 ms"), ("peak latency", "độ trễ đỉnh"), ("peak amplitude", "biên độ đỉnh"),
    # hoc sau
    ("Temporal occlusion", "Che theo thời gian"), ("Centre of occluded 100-ms window (ms)", "Tâm cửa sổ 100 ms bị che (ms)"),
    ("ERP |target − standard| (a.u.)", "|ERP mục tiêu − thường gặp| (đvt tùy ý)"), ("ERP |target − standard|", "|ERP mục tiêu − thường gặp|"),
    ("Integrated Gradients (temporal profile)", "Integrated Gradients (theo thời gian)"), ("Normalised magnitude", "Độ lớn chuẩn hóa"),
    ("(trained)", "(đã huấn luyện)"), ("(random weights)", "(trọng số ngẫu nhiên)"), ("Parietal-occipital", "Đỉnh–chẩm"), ("Frontal", "Trán"),
    ("Random\n(same size)", "Ngẫu nhiên\n(cùng số kênh)"), ("AUC drop when 15 channels zeroed", "AUC giảm khi đặt 15 kênh về 0"),
    ("Channel occlusion (5 folds, lines link a fold)", "Che kênh (5 fold; đường nối cùng một fold)"), ("Agreement of IG maps with ERP", "Mức khớp của bản đồ IG với ERP"),
    ("Temporal profile\n(ρ with ERP)", "Theo thời gian\n(ρ với ERP)"), ("Scalp topography, 300–600 ms\n(ρ with ERP)", "Địa hình da đầu, 300–600 ms\n(ρ với ERP)"),
    ("random weights", "trọng số ngẫu nhiên"), ("trained", "đã huấn luyện"),
    # chung
    ("Standard", "Thường gặp"), ("Target", "Mục tiêu"), ("mean RT", "RT trung bình"),
]
_VI_SORTED = sorted(_VI, key=lambda kv: -len(kv[0]))
_VI_RE = re.compile("|".join(re.escape(k) for k, _ in _VI_SORTED))
_VI_MAP = dict(_VI)


def tr(text):
    """Dich 1 chuoi hinh sang tieng Viet (dau thap phan la dau phay; thay cum tu trong 1 luot de khong dich chong)."""
    if LANG != "vi" or not isinstance(text, str):
        return text
    # cac cum co 'vs' duoc dich theo ' so với ' truoc khi khop cum dai
    text = re.sub(r"(?<=\d)\.(?=\d)", ",", text)
    return _VI_RE.sub(lambda m: _VI_MAP[m.group(0)], text)


def _patch_text():
    import matplotlib.text as mt
    orig = mt.Text.set_text

    def set_text(self, s):
        return orig(self, tr(s) if isinstance(s, str) else s)
    mt.Text.set_text = set_text


_patch_text()
