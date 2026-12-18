#!/bin/bash
# Submit the runs of one TIGER variant (atomic, decoder-only or OPQ): every dataset x
# seed x learning rate of the variant's config.sh, as SLURM array jobs grouped by time
# limit. Finished runs are skipped, so rerunning resubmits only what is missing.
#
# Usage: bash experiments/<variant>/submit.sh [--dry-run] [--datasets=Beauty,Sports] [--seeds=2024]
#   (each variant's submit.sh calls this script with its own config.sh)
#
# A variant config.sh defines
#   VARIANT            name used in result paths, run ids and tables (a key of VARIANT_MODEL_ARGS)
#   VARIANT_DIR        results directory
#   VARIANT_DATASETS, VARIANT_SEEDS, VARIANT_LRS   the grid
#   VARIANT_TIME, VARIANT_RUN_TIME[dataset]        time limits
set -euo pipefail
config="$1"
shift
source "$config"
parse_args "--dry-run --datasets --seeds" "$@"
mapfile -t datasets < <(selected_datasets "${VARIANT_DATASETS[@]}")
mapfile -t seeds < <(selected_seeds "${VARIANT_SEEDS[@]}")
echo "$VARIANT (results -> $VARIANT_DIR)"

tasks_init "$VARIANT_DIR"
for name in "${datasets[@]}"; do
    entry=$(ds_entry "$name")   # fails on an unknown dataset
    IFS='|' read -r _ dataset extra <<< "$entry"
    t="${VARIANT_RUN_TIME[$name]:-$VARIANT_TIME}"
    for seed in "${seeds[@]}"; do
        for lr in "${VARIANT_LRS[@]}"; do
            run_id="${VARIANT}_${name}_seed${seed}_lr${lr}"
            id_file=$(variant_id_file "$VARIANT" "$run_id")
            add_train_task "$VARIANT" "$t" "$VARIANT_DIR/runs/$VARIANT/$name/seed${seed}_lr${lr}.csv" \
                "$run_id" "$VARIANT_DIR/logs" "$id_file" \
                "${VARIANT_MODEL_ARGS[$VARIANT]} ${id_file:+--sem_ids_path=$id_file} --dataset=$dataset $extra --rand_seed=$seed --lr=$lr $EXTRA_ARGS"
        done
    done
done
tasks_submit "$EXPERIMENTS_DIR/common/run_train.sh"
echo "When the jobs finish: bash reproduce.sh aggregate $(basename "$(dirname "$config")")"
