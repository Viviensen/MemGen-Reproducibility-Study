#!/bin/bash
# Submit the reproduction to SLURM:
#   1. one prep job per dataset (download, preprocess, semantic IDs, category ratios)
#   2. SASRec and TIGER training over datasets x seeds x learning rates, started only
#      after all prep jobs succeeded.
# Finished runs are skipped, so rerunning this script resubmits only what is missing.
# Don't rerun it while runs it would resubmit are still queued or running.
#
# Usage: bash experiments/reproduction/submit.sh [--dry-run] [--prep-only] [--datasets=Beauty,Sports] [--seeds=2024]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
parse_args "--dry-run --prep-only --datasets --seeds" "$@"
mapfile -t datasets < <(selected_datasets $(ds_names))
mapfile -t seeds < <(selected_seeds "${SEEDS[@]}")
echo "Reproduction (results -> $REPRO_DIR)"

# 1. Prep, once per dataset, so that parallel training jobs never race to write the cache.
tasks_init "$REPRO_DIR"
for name in "${datasets[@]}"; do
    entry=$(ds_entry "$name")
    [ -f "$REPRO_DIR/prep/$name.json" ] || tasks_add memgen_prep "$PREP_TIME" "$entry"
done
tasks_submit "$EXPERIMENTS_DIR/reproduction/run_prep.sh"
prep_id="${SUBMITTED_IDS[0]:-}"
if $PREP_ONLY; then
    echo "Prep only. Check $REPRO_DIR/prep/*.json, then rerun without --prep-only."
    exit 0
fi

# 2. Training, one array job per (model, time limit).
tasks_init "$REPRO_DIR"
for model in "${MODELS[@]}"; do
    for name in "${datasets[@]}"; do
        entry=$(ds_entry "$name")   # fails on an unknown dataset
        IFS='|' read -r _ dataset extra <<< "$entry"
        for seed in "${seeds[@]}"; do
            for lr in ${LRS[$model]}; do
                add_train_task "memgen_$model" "$(run_time "$model" "$name")" \
                    "$REPRO_DIR/runs/$model/$name/seed${seed}_lr${lr}.csv" \
                    "${model}_${name}_seed${seed}_lr${lr}" "$REPRO_DIR/logs" "" \
                    "--model=$model --dataset=$dataset $extra --rand_seed=$seed --lr=$lr $EXTRA_ARGS"
            done
        done
    done
done
tasks_submit "$EXPERIMENTS_DIR/common/run_train.sh" "$prep_id"
echo "When the jobs finish: bash reproduce.sh aggregate reproduction"
