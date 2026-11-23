#!/bin/bash
# Tien xu ly tu dong: moi 5 phut quet cac nguoi da tai xong va chua xu ly, cho den khi du 42 nguoi.
cd "$(dirname "$0")"
while [ "$(ls data/epochs/sub-*-epo.fif 2>/dev/null | wc -l)" -lt 42 ]; do
  .venv/bin/python -m common.preprocess --all >> logs/preprocess_loop.out 2>&1
  sleep 300
done
