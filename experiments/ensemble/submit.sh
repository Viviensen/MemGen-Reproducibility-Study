#!/bin/bash
# Submit the ensemble experiment (claim C5; Table 4 of the original paper): one SLURM task
# per dataset x seed, reusing the reproduction's checkpoints (no training). Finished tasks
# are skipped, so rerunning resubmits only what is missing.
#
# Usage: bash experiments/ensemble/submit.sh [--dry-run] [--datasets=Beauty,Sports] [--seeds=2024]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common/config.sh"
parse_args "--dry-run --datasets --seeds" "$@"
ENS_DIR="$(results_dir ensemble)"
mapfile -t datasets < <(selected_datasets $(ds_names))
mapfile -t seeds < <(selected_seeds "${SEEDS[@]}")
echo "Ensemble (results -> $ENS_DIR)"

# Time limits per dataset: inference on val + test with both models, then a CPU grid search.
ENS_TIME="01:00:00"
declare -A ENS_RUN_TIME=( ["Office"]="04:00:00" ["Steam"]="02:00:00" ["Music"]="02:00:00" ["Science"]="02:00:00" )

need_t1_runs
usable=" $(t1_usable_pairs) "   # collapsed reproduction runs have no ensemble
tasks_init "$ENS_DIR"
for name in "${datasets[@]}"; do
    entry=$(ds_entry "$name")
    for seed in "${seeds[@]}"; do
        [ -f "$ENS_DIR/runs/$name/seed${seed}.json" ] && continue
        if [[ "$usable" != *" $name|$seed "* ]]; then
            echo "  skip $name seed $seed: no usable reproduction run of both models"
            continue
        fi
        tasks_add memgen_ens "${ENS_RUN_TIME[$name]:-$ENS_TIME}" "$entry|$seed"
    done
done
tasks_submit "$EXPERIMENTS_DIR/ensemble/run.sh"
echo "When the jobs finish: bash reproduce.sh aggregate ensemble"
