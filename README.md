# Mini project EEG: phan loai don lan thu (single-trial) standard vs target trong tac vu Oddball

Du lieu: Nencki-Symfonia EEG/ERP (OpenNeuro ds004621 = GigaDB 100990), 42 nguoi, 127 kenh, 1000 Hz, tac vu oddball.
Bai toan: phan loai kich thich thuong gap (standard, nhan 0) va muc tieu (target, nhan 1) tu EEG cua TUNG trial.

## Cau truc

```
common/            code DUNG CHUNG (khong chua mo hinh)
  config.py          duong dan, tham so tien xu ly, seed, tieu chi loai nguoi
  download_data.py   tai tac vu oddball tu OpenNeuro
  preprocess.py      raw -> epochs sach (data/epochs/sub-XX-epo.fif) + bang QC
  load_data.py       doc epochs thanh X (trial, kenh, mau) [uV], y, groups
  splits.py          cach chia du lieu (within-subject / cross-subject), CO DINH seed
  evaluate.py        metric + vong lap danh gia dung chung cho ca 5 mo hinh
  dl_train.py        vong lap huan luyen PyTorch dung chung cho M4, M5
  explain_utils.py, explain_dl.py   cong cu giai thich cho hoc sau (RQ3)
models/            MOI MO HINH MOT THU MUC RIENG
  m1_lda/ m2_xdawn_riemann/ m3_random_forest/ m4_eegnet/ m5_eeg_conformer/
    input.py          xu ly input RIENG cua mo hinh
    model.py          dinh nghia mo hinh
    train.py          chay huan luyen + danh gia
    explain.py        phan giai thich rieng (RQ3)
    output/{results,figures,checkpoints,logs}/   ket qua rieng cua mo hinh
analysis/          tong hop sau cung (ERP, so sanh 5 mo hinh, kiem dinh thong ke)
report/            bao cao LaTeX tieng Viet
logs/              log tai du lieu, tien xu ly, pipeline
```

## Chay (tu thu muc eeg_oddball, dung .venv)

```
.venv/bin/python -m common.download_data --sequential --subjects $(seq 1 42)   # tai du lieu (nen)
.venv/bin/python -m common.preprocess --all                                      # tien xu ly (~4 phut/nguoi)
./run_pipeline.sh            # ERP -> 5 mo hinh -> giai thich -> so sanh
```

Moi script ghi log vao `logs/` hoac `models/<mo hinh>/output/logs/`.

## Quy uoc quan trong

* **Hai kich ban danh gia**: *within-subject* (StratifiedKFold 5 trong tung nguoi) va *cross-subject* (chia 5 fold theo NGUOI:
  nguoi o tap test khong xuat hien khi train). Fold co dinh seed -> moi mo hinh dung y het fold.
* **Khong ro ri du lieu**: moi phep chuan hoa / PCA / chon nguong chi fit tren tap train; validation (hoc sau) tach tu tap train.
* **Metric**: ROC-AUC (chinh), balanced accuracy, F1 cua lop target, sensitivity/specificity (ghi them precision, MCC, accuracy).
  Don vi thong ke la NGUOI (diem moi nguoi = trung binh qua fold/seed); so sanh mo hinh bang Wilcoxon ghep cap + Holm.

## Ket qua chinh (41 nguoi, 21.990 lan thu; loai sub-08 vi 57/125 kenh hong)

| Mo hinh | AUC within | AUC cross |
|---|---|---|
| M1 LDA | 0.956 | 0.915 |
| M2 xDAWN+Riemann | 0.935 | 0.881 |
| M3 Random Forest | 0.935 | 0.899 |
| M4 EEGNet (1 seed) | 0.960 | 0.947 |
| M5 EEG-Conformer (3 seed) | 0.935 | 0.956 |

* RQ1: AUC ~0.96, balanced accuracy ~0.90 (ca khi test tren nguoi moi).
* RQ2: hoc sau hon ro o cross-subject (+0.04..0.05 AUC, thang 40-41/41 nguoi); within-subject chi ngang (EEGNet ~ LDA).
* RQ3: ca hai mang dua vao vung dinh/chaum 300-600 ms (the nghiem che: 5/5 fold); IG theo khong gian cua EEGNet khong dang tin.
* Doi chung: phan loai khong chi la dien the van dong (100-400 ms van dat 0.85; standard vs distractor 0.87).

## Bao cao

`report/main.pdf` (tieng Viet, LaTeX). Dung lai: `.venv/bin/python -m report.build_tables && cd report && tectonic main.tex`.
Bang/hinh sinh tu ket qua trong `analysis/output/` va `models/*/output/`; hinh duoc copy vao `report/figures/`.
Nhom can dien ten thanh vien va ty le dong gop (tong 100%) o `report/contributions_template.tex`.

## Luu y
* EEGNet chay CPU (nhanh hon MPS ~2x), Conformer chay MPS (nhanh hon CPU ~40x).
* Ket qua tung lan chay duoc ghi o cuoi moi kich ban (khong co checkpoint giua chung): khong tat may giua luc dang chay.

## Bai bao (IEEEtran, 2 ban) - paper/

* `paper/EEG_oddball_paper_EN.pdf` (tieng Anh, theo yeu cau de bai) va `paper/EEG_oddball_paper_VI.pdf` (tieng Viet).
* Cau truc: Introduction, Related Work, Method (bai toan + M1-M5 co cau dan va cong thuc + phuong phap giai thich),
  Experiments (du lieu, tien xu ly, giao thuc, thuoc do, ket qua benchmark), Analysis (tra loi RQ1-RQ3, doi chung, do vung),
  Discussion, Conclusion.
* Dung lai tat ca (thong ke, hinh, bang, 2 PDF): `./paper/build.sh`.
  Hinh: `paper/make_figures.py` (style `paper/figstyle.py`; `PAPER_LANG=vi` -> hinh tieng Viet o `paper/figures_vi/`);
  bang: `paper/build_tables.py` (sinh tu `analysis/output/results/*.csv`); tai lieu tham khao: `paper/refs.bib`.
* So lieu viet thang trong van ban (khong nam trong bang/hinh) da duoc doi chieu thu cong voi file ket qua.
* Ban tieng Viet cu (khong con dung): `report/main.pdf`.
