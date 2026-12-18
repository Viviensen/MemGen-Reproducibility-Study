#!/bin/bash
# Submit the tuning runs of the TIGER variants and base TIGER (protocol in tuning.py).
#   --phase=1  seed 2024: lr {0.001, 0.003} x weight decay {0.0, 0.05} per tuned dataset
#   --phase=2  the remaining seeds at the setting chosen on seed-2024 validation NDCG@10
# The default setting (lr 0.003, wd 0.05) is read from the existing results, never retrained.
# Finished runs are skipped, so rerunning resubmits only what is missing.
#
# Usage: bash experiments/tuning/submit.sh --phase=1|2 [--dry-run] [--variants=TIGER-atomic,TIGER-opq]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common/config.sh"
parse_args "--dry-run --phase --variants" "$@"
[ -n "$PHASE" ] || { echo "Usage: $0 --phase=1|2 [--dry-run] [--variants=...]" >&2; exit 1; }
TUNE_DIR="$(results_dir tuning)"
echo "Tuning, phase $PHASE (results -> $TUNE_DIR)"

plan=$(cd "$ROOT_DIR" && python -m experiments.tuning.tuning plan --phase="$PHASE")
tasks_init "$TUNE_DIR"
while IFS='|' read -r t variant name seed lr wd; do
    [ -z "$t" ] && continue
    if [ "${#ONLY_VARIANTS[@]}" -gt 0 ] && [[ " ${ONLY_VARIANTS[*]} " != *" $variant "* ]]; then
        continue
    fi
    entry=$(ds_entry "$name")   # fails on an unknown dataset
    IFS='|' read -r _ dataset extra <<< "$entry"
    run_id="${variant}_${name}_seed${seed}_lr${lr}_wd${wd}"
    id_file=$(variant_id_file "$variant" "$run_id")
    job="tune_${variant#TIGER-}"
    add_train_task "$job" "$t" "$TUNE_DIR/runs/$variant/$name/seed${seed}_lr${lr}_wd${wd}.csv" \
        "$run_id" "$TUNE_DIR/logs" "$id_file" \
        "${VARIANT_MODEL_ARGS[$variant]} ${id_file:+--sem_ids_path=$id_file} --dataset=$dataset $extra --rand_seed=$seed --lr=$lr --weight_decay=$wd $EXTRA_ARGS"
done <<< "$plan"
tasks_submit "$EXPERIMENTS_DIR/common/run_train.sh"
echo "When the jobs finish: bash reproduce.sh aggregate tuning"
