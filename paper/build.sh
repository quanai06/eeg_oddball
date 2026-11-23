#!/bin/bash
# Dung lai 2 ban bai bao (Anh + Viet) tu ket qua da luu: thong ke -> hinh -> bang -> PDF.
# Chay tu thu muc eeg_oddball:  ./paper/build.sh
set -e
cd "$(dirname "$0")/.."
.venv/bin/python -m analysis.extra_stats
for L in en vi; do
  PAPER_LANG=$L .venv/bin/python -m paper.make_figures
  PAPER_LANG=$L .venv/bin/python -m paper.build_tables
done
(cd paper && tectonic main.tex && tectonic main_vi.tex)
cp paper/main.pdf    paper/EEG_oddball_paper_EN.pdf
cp paper/main_vi.pdf paper/EEG_oddball_paper_VI.pdf
echo "Xong: paper/EEG_oddball_paper_EN.pdf  paper/EEG_oddball_paper_VI.pdf"
