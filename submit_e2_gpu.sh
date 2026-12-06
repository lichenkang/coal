#!/bin/bash
#BSUB -J coal_e2
#BSUB -n 4
#BSUB -gpu "num=1"
#BSUB -o logs/e2_%J.out
#BSUB -e logs/e2_%J.err

set -e
cd /root/coal

mkdir -p logs

models=(
  rule_based
#   random_forest
#   svm
#   xgboost
  dtw_1nn
  minirocket
  multirocket_hydra
  fcn
  resnet1d
  inceptiontime
  patchtst
  timesnet
  vit
#   CoalCurve-ST
)

for model in "${models[@]}"; do
    echo "[$(date)] Starting model: ${model}"

    python -u experiment/e2/run_e2.py \
        --models "$model" \
        --epochs 150 \
        --append-output

    echo "[$(date)] Finished model: ${model}"
done

echo "[$(date)] All E2 experiments completed."
