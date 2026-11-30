#!/usr/bin/env bash
# Runs every configuration for seeds 42, 1 and 7. Usage: bash run_experiments.sh [seeds...]
set -e
SEEDS=${@:-"42 1 7"}

for SEED in $SEEDS; do
  for DATASET in ton_iot edge_iiot; do
    SCRIPT=models/hybrid_ids_${DATASET}.py
    # proposed model (SecureDeBERTa + CNN + attention-gated fusion), with the input-perturbation test
    python $SCRIPT --seed $SEED --robustness
    # encoders and fusion mechanisms
    for ENCODER in securedeberta debertav3; do
      for FUSION in attention concat average; do
        if [ "$ENCODER" = securedeberta ] && [ "$FUSION" = attention ]; then continue; fi
        python $SCRIPT --seed $SEED --encoder $ENCODER --fusion $FUSION
      done
    done
    python $SCRIPT --seed $SEED --encoder securebert
    # without the text pathway; class-weighted loss instead of SMOTE-NC
    python $SCRIPT --seed $SEED --no-text
    python $SCRIPT --seed $SEED --imbalance classweight
    # gradient boosting on the same input fields
    python baselines/gradient_boosting.py --dataset $DATASET --seed $SEED
  done
  python models/hybrid_ids_ton_iot.py --seed $SEED --split chronological
  python models/hybrid_ids_edge_iiot.py --seed $SEED --no-host-fields
done

python analysis/statistics.py summary --results-dir results
