"""Cau hinh dung chung cho toan bo project (duong dan, tham so tien xu ly, seed)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"          # du lieu BIDS tai tu OpenNeuro
DATA_EPOCHS = ROOT / "data" / "epochs"    # sub-XX-epo.fif sau tien xu ly
LOGS = ROOT / "logs"
MODELS = ROOT / "models"
ANALYSIS_OUT = ROOT / "analysis" / "output"

OPENNEURO_ID = "ds004621"                 # Nencki-Symfonia (cung bo voi GigaDB 100990)
TASK = "oddball"
N_SUBJECTS = 42

# Ma su kien trong file BrainVision (theo bai bao goc)
EVENT_STANDARD = "S  5"
EVENT_TARGET = "S  6"
EVENT_DISTRACTOR = "S  7"   # khong dung cho bai toan standard vs target
LABELS = {"standard": 0, "target": 1}

# Tham so tien xu ly
L_FREQ, H_FREQ = 0.1, 30.0   # loc thong dai (Hz)
NOTCH_FREQ = 50.0            # luoi dien chau Au (du lieu thu o Ba Lan)
TMIN, TMAX = -0.2, 0.8       # cua so epoch (giay)
BASELINE = (-0.2, 0.0)
REJECT_CAP_UV = 300          # gioi han cung bien do dinh-dinh (uV) cua epoch
SFREQ_OUT = 128              # tan so lay mau sau khi giam mau
ICA_N_COMPONENTS = 0.999     # giu 99.9% phuong sai (sau PCA)
ICA_RANDOM_STATE = 97
# Chinh sach loai thanh phan ICA: {nhan ICLabel: nguong xac suat toi thieu}
ICA_EXCLUDE_POLICY = {"eye blink": 0.8, "heart beat": 0.8, "line noise": 0.8, "channel noise": 0.8, "muscle artifact": 0.8}

SEED = 42
SEEDS = [42, 43, 44, 45, 46]  # cac seed cho mo hinh hoc sau

# Tieu chi loai nguoi tham gia theo hanh vi. Bai toan la standard vs target, nen loai nguoi
# (a) khong bam khi gap target (hit rate < 0.5) hoac (b) bam phim khi gap kich thich THUONG GAP (standard) > 50%.
# Phan hoi voi distractor khong anh huong bai toan nay nen khong dung de loai.
MIN_HIT_RATE = 0.5
MAX_FA_RATE = 0.5            # ap dung cho ty le bam phim tren STANDARD

# Danh gia
N_FOLDS = 5                  # so fold cho ca within-subject va cross-subject
VAL_FRACTION = 0.15          # ty le validation (tach tu tap train) cho mo hinh hoc sau

# Truc thoi gian cua epochs luu (sau giam mau 128 Hz): 128 mau, mau dau tai -26/128 s = -0.203 s
N_SAMPLES = 128
T0_SAMPLE = 26

# Tieu chi chat luong du lieu: loai nguoi co hon 20% kenh hong (>25/125) vi noi suy gan mot nua so kenh khong dang tin
MAX_BAD_CHANNELS = 25
