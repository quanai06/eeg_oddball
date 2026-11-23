#!/bin/bash
# Chay toan bo phan tich SAU KHI da tien xu ly xong (data/epochs/ co du nguoi). Chay tuan tu de may khong qua nong.
# Dung:  ./run_pipeline.sh            (chay het)      ./run_pipeline.sh ml     (chi ML)     ./run_pipeline.sh dl   (chi hoc sau)
cd "$(dirname "$0")"
PY=.venv/bin/python
stage=${1:-all}
log() { echo "[$(date '+%F %T')] $*" | tee -a logs/pipeline.out; }

if [[ $stage == all || $stage == erp ]]; then log "ERP"; $PY -m analysis.erp_plots >> logs/pipeline.out 2>&1; fi
if [[ $stage == all || $stage == ml ]]; then
  for m in m1_lda m2_xdawn_riemann m3_random_forest; do log "ML $m"; $PY -m models.$m.train >> logs/pipeline.out 2>&1; done
fi
if [[ $stage == all || $stage == dl ]]; then
  # Do tren may M2: EEGNet chay CPU nhanh hon MPS ~2x (tich chap thoi gian tren 126 kenh) -> CPU, 1 seed.
  #                 EEG-Conformer chay MPS nhanh hon CPU ~40x -> MPS, 3 seed.
  log "DL m5 within (MPS)"; $PY -m models.m5_eeg_conformer.train --settings within --seeds 42 43 44 --device mps >> logs/pipeline.out 2>&1
  log "DL m5 cross (MPS)"; $PY -m models.m5_eeg_conformer.train --settings cross --seeds 42 43 44 --device mps >> logs/pipeline.out 2>&1
  log "DL m4 cross (CPU)"; $PY -m models.m4_eegnet.train --settings cross --seeds 42 --device cpu >> logs/pipeline.out 2>&1
  log "DL m4 within (CPU)"; $PY -m models.m4_eegnet.train --settings within --seeds 42 --device cpu >> logs/pipeline.out 2>&1
fi
if [[ $stage == all || $stage == explain ]]; then
  for m in m1_lda m2_xdawn_riemann m3_random_forest; do log "explain $m"; $PY -m models.$m.explain >> logs/pipeline.out 2>&1; done
  log "explain m4"; $PY -m models.m4_eegnet.explain --device cpu >> logs/pipeline.out 2>&1
  log "explain m5"; $PY -m models.m5_eeg_conformer.explain --device mps >> logs/pipeline.out 2>&1
fi
if [[ $stage == all || $stage == compare ]]; then log "compare"; $PY -m analysis.compare_models >> logs/pipeline.out 2>&1; fi
log "XONG stage=$stage"
