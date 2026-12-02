#!/usr/bin/env bash
# Runs every hybrid-model configuration for seeds 42, 1 and 7, the proposed model first.
#
# Usage:   bash run_experiments.sh [seeds...]
# Folders: DATA_DIR, RESULTS_DIR, CACHE_DIR and LOG_DIR may be set in the environment
#          (defaults: data, results, cache, logs). PYTHON selects the interpreter (default: python3).
#
# Completed runs (those with a metrics.json) are skipped, so the script can simply be started again after an
# interruption. Each run appends its output to $LOG_DIR/<dataset>_<run>.log; a run that fails is listed in
# $LOG_DIR/failed.txt and the remaining runs continue.

SEEDS=${@:-"42 1 7"}
DATA_DIR=${DATA_DIR:-data}
RESULTS_DIR=${RESULTS_DIR:-results}
CACHE_DIR=${CACHE_DIR:-cache}
LOG_DIR=${LOG_DIR:-logs}
PYTHON=${PYTHON:-python3}
mkdir -p "$LOG_DIR"
echo "=== [$(date '+%F %T')] queue started (seeds: $SEEDS)" >> "$LOG_DIR/failed.txt"
N_DONE=0 N_FAILED=0 N_SKIPPED=0
COMMON=(--data-dir "$DATA_DIR" --results-dir "$RESULTS_DIR" --cache-dir "$CACHE_DIR" --skip-existing)

run() {   # run <dataset> <name> <options...>
  local dataset=$1 name=$2
  shift 2
  local log="$LOG_DIR/${dataset}_${name}.log"
  local before=0
  [ -f "$log" ] && before=$(wc -l < "$log")
  echo "[$(date '+%F %T')] start   $dataset $name"
  if "$PYTHON" "models/hybrid_ids_${dataset}.py" "${COMMON[@]}" "$@" >> "$log" 2>&1; then
    if tail -n +"$((before + 1))" "$log" | grep -q "Already completed; skipping."; then
      echo "[$(date '+%F %T')] skipped $dataset $name (already completed)"
      N_SKIPPED=$((N_SKIPPED + 1))
    else
      echo "[$(date '+%F %T')] done    $dataset $name"
      N_DONE=$((N_DONE + 1))
    fi
  else
    echo "[$(date '+%F %T')] FAILED  $dataset $name (see $log)" | tee -a "$LOG_DIR/failed.txt"
    N_FAILED=$((N_FAILED + 1))
  fi
}

# 1. proposed model (SecureDeBERTa + CNN + attention-gated fusion), with the input-perturbation test
for SEED in $SEEDS; do
  for DS in ton_iot edge_iiot; do
    run $DS "securedeberta_attention_seed$SEED" --seed $SEED --robustness
  done
done

# 2. text encoders and fusion mechanisms
for SEED in $SEEDS; do
  for DS in ton_iot edge_iiot; do
    for ENCODER in securedeberta debertav3; do
      for FUSION in attention concat average; do
        if [ "$ENCODER" = securedeberta ] && [ "$FUSION" = attention ]; then continue; fi
        run $DS "${ENCODER}_${FUSION}_seed$SEED" --seed $SEED --encoder $ENCODER --fusion $FUSION
      done
    done
    run $DS "securebert_attention_seed$SEED" --seed $SEED --encoder securebert
  done
done

# 3. without the text pathway; class-weighted loss instead of SMOTE-NC
for SEED in $SEEDS; do
  for DS in ton_iot edge_iiot; do
    run $DS "notext_seed$SEED" --seed $SEED --no-text
    run $DS "classweight_seed$SEED" --seed $SEED --imbalance classweight
  done
done

# 4. Edge-IIoTset without the host fields; TON-IoT chronological split (if prepared)
for SEED in $SEEDS; do
  run edge_iiot "nohosts_seed$SEED" --seed $SEED --no-host-fields
  if [ -f "$DATA_DIR/ton_iot_train_chronological.csv" ]; then
    run ton_iot "chronological_seed$SEED" --seed $SEED --split chronological
  else
    echo "[$(date '+%F %T')] skipped ton_iot chronological_seed$SEED (no chronological split in $DATA_DIR)"
    N_SKIPPED=$((N_SKIPPED + 1))
  fi
done

echo "[$(date '+%F %T')] queue finished: $N_DONE completed, $N_FAILED failed, $N_SKIPPED skipped" | tee -a "$LOG_DIR/failed.txt"
"$PYTHON" analysis/statistics.py summary --results-dir "$RESULTS_DIR"
