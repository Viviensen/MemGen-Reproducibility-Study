#!/bin/bash
# Submit the scaling experiment.
#   --phase=1  seed 2024, every size x dataset x lr in PHASE1_LRS (learning-rate selection)
#   --phase=2  seeds 2025-2026 at the lr selected on seed-2024 validation NDCG@10
# Runs of the default sizes (SASRec XS, TIGER M) are copied from the reproduction when they
# exist, instead of being retrained. Finished runs are skipped, so rerunning resubmits only
# what is missing.
#
# Usage: bash experiments/scaling/submit.sh --phase=1|2 [--dry-run] [--datasets=Beauty] [--seeds=2025]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
parse_args "--dry-run --phase --datasets --seeds" "$@"
[ -n "$PHASE" ] || { echo "Usage: $0 --phase=1|2 [--dry-run] [--datasets=...] [--seeds=...]" >&2; exit 1; }
mapfile -t datasets < <(selected_datasets "${SCALE_DATASETS[@]}")
echo "Scaling, phase $PHASE (results -> $SCALE_DIR)"

# Phase 2: lr per (model, size, dataset) selected on seed-2024 validation NDCG@10.
declare -A chosen_lr=()
if [ "$PHASE" == "2" ]; then
    while IFS='|' read -r m z d lr; do chosen_lr["$m|$z|$d"]="$lr"; done < <(
        cd "$ROOT_DIR" && python -m experiments.scaling.aggregate --print_lrs --results_dir="$SCALE_DIR")
fi

reuse_t1() {  # reuse_t1 <model> <size> <name> <seed> <lr>: copy a reproduction run of the default size
    local out t1
    out=$(scale_out "$@")
    t1="$T1_RESULTS_DIR/runs/$1/$3/seed$4_lr$5.csv"
    is_finished "$out" && return 0
    [ "$2" == "${DEFAULT_SIZE[$1]}" ] && is_finished "$t1" || return 1
    $DRY_RUN || { mkdir -p "$(dirname "$out")"; cp "$t1" "$out"; }
    echo "  reuse the reproduction run: $1 $2 $3 seed $4 lr $5"
}

tasks_init "$SCALE_DIR"
for model in "${SCALE_MODELS[@]}"; do
    for size in "${SCALE_SIZES[@]}"; do
        for name in "${datasets[@]}"; do
            entry=$(ds_entry "$name")   # fails on an unknown dataset
            IFS='|' read -r _ dataset extra <<< "$entry"
            if [ "$PHASE" == "1" ]; then
                mapfile -t seeds < <(selected_seeds "${PHASE1_SEEDS[@]}")
                lrs=("${PHASE1_LRS[@]}")
            else
                lr="${chosen_lr[$model|$size|$name]:-}"
                if [ -z "$lr" ]; then
                    echo "  skip $model $size $name: no finished phase-1 runs to select the lr from"
                    continue
                fi
                mapfile -t seeds < <(selected_seeds "${PHASE2_SEEDS[@]}")
                lrs=("$lr")
            fi
            for seed in "${seeds[@]}"; do
                for lr in "${lrs[@]}"; do
                    reuse_t1 "$model" "$size" "$name" "$seed" "$lr" && continue
                    add_train_task "scale_$model" "$(scale_time "$model" "$size" "$name")" \
                        "$(scale_out "$model" "$size" "$name" "$seed" "$lr")" \
                        "${model}-${size}_${name}_seed${seed}_lr${lr}" "$SCALE_DIR/logs" "" \
                        "--model=$model --dataset=$dataset $extra --rand_seed=$seed --lr=$lr ${SIZE_ARGS[$model|$size]} $EXTRA_ARGS"
                done
            done
        done
    done
done
tasks_submit "$EXPERIMENTS_DIR/common/run_train.sh"
echo "When the jobs finish: bash reproduce.sh aggregate scaling"
