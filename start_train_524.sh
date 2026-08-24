#!/usr/bin/env bash
# Retrain Dataset524 fold 0 with the colour-jitter trainer (the ep130 recipe).
set -euo pipefail
cd /home/ubuntu/jeremy/nnunet
source env.sh
mkdir -p logs
[[ -f "$OPTUNA_AUG_JSON" ]] || { echo "FATAL: $OPTUNA_AUG_JSON missing -- trainer would silently use different aug defaults"; exit 1; }
exec .venv/bin/nnUNetv2_train 524 2d "${1:-0}" \
  -tr nnUNetTrainer_150ep_optuna_best_cldice_snapshots_colorjit \
  -p nnUNetResEncUNetPlans
