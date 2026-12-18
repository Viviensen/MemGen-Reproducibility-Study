#!/bin/bash
# Submit the token-level analysis (claims C3 and C4; Figures 5 and 6 of the original paper,
# Figures 2 and 3 of ours): one SLURM task per dataset x seed, inference only with the
# reproduction's checkpoints (no training). Finished tasks are skipped, so rerunning
# resubmits only what is missing.
#
# Usage: bash experiments/token_analysis/submit.sh [--dry-run] [--datasets=Beauty] [--seeds=2024]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common/config.sh"
parse_args "--dry-run --datasets --seeds" "$@"
TOKEN_DIR="$(results_dir token_analysis)"
# The datasets of the original figures (Fig. 5: Beauty, Office; Fig. 6: Sports, Beauty, Office).
mapfile -t datasets < <(selected_datasets Sports Beauty Office)
mapfile -t seeds < <(selected_seeds "${SEEDS[@]}")
echo "Token-level analysis (results -> $TOKEN_DIR)"

# Time limits per dataset: test inference with both models + transition counting on CPU.
TOKEN_TIME="01:00:00"
declare -A TOKEN_RUN_TIME=( ["Office"]="03:00:00" ["Sports"]="02:00:00" )

need_t1_runs
usable=" $(t1_usable_pairs) "   # collapsed reproduction runs are left out
tasks_init "$TOKEN_DIR"
for name in "${datasets[@]}"; do
    entry=$(ds_entry "$name")
    for seed in "${seeds[@]}"; do
        [ -f "$TOKEN_DIR/runs/$name/seed${seed}_summary.json" ] && continue
        if [[ "$usable" != *" $name|$seed "* ]]; then
            echo "  skip $name seed $seed: no usable reproduction run of both models"
            continue
        fi
        tasks_add memgen_tokens "${TOKEN_RUN_TIME[$name]:-$TOKEN_TIME}" "$entry|$seed"
    done
done
tasks_submit "$EXPERIMENTS_DIR/token_analysis/run.sh"
echo "When the jobs finish: bash reproduce.sh aggregate token_analysis"
