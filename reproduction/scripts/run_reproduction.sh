#!/usr/bin/env bash
# Few-shot protocol of INP-Former: the authors' unmodified INP_Former_Few_Shot.py (via run_inpformer.py) in test mode with their released weights.
# usage: GPU=0 PY=python MVTEC=/path/MVTec-AD VISA=data/VisA_pytorch/1cls DATASETS="MVTec-AD VisA" SHOTS="1 2 4" bash reproduction/scripts/run_reproduction.sh
# SMOKE=1: MVTec AD, 4-shot only.
set -u
GPU=${GPU:-0}; PY=${PY:-python}; MVTEC=${MVTEC:-../mvtec_anomaly_detection}; VISA=${VISA:-data/VisA_pytorch/1cls}
OUT=${OUT:-reproduction/results}; DATASETS=${DATASETS:-"MVTec-AD VisA"}; SHOTS=${SHOTS:-"1 2 4"}
[ "${SMOKE:-0}" = 1 ] && { DATASETS=MVTec-AD; SHOTS=4; }
mkdir -p "$OUT/logs"
for k in $SHOTS; do for ds in $DATASETS; do
  [ "$ds" = VisA ] && p=$VISA || p=$MVTEC
  log="$OUT/logs/fewshot${k}_$ds.txt"
  if grep -q "Mean:" "$log" 2>/dev/null; then echo "skip $ds $k"; continue; fi
  echo "python reproduction/run_inpformer.py --dataset $ds --data_path <$ds> --shot $k --phase test" >> "$OUT/commands.txt"
  CUDA_VISIBLE_DEVICES=$GPU "$PY" reproduction/run_inpformer.py --dataset "$ds" --data_path "$p" --shot "$k" --phase test > "$log" 2>&1 || echo "FAILED $ds $k"
done; done
echo ALL_DONE
