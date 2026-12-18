#!/bin/bash
# Token-level analysis for one (dataset, seed): per-user test inference with the
# reproduction's SASRec and TIGER checkpoints (MemGen-GR/mem_gen_evaluation.py
# --save_inference, no training), then the Section 4.3 analysis (analyze.py).
# The body of the SLURM array job; can also be run by hand:
#   bash experiments/token_analysis/run.sh <task file> <line no, 1-based>
#
# Task line (written by submit.sh): <name>|<--dataset of the baseline>|<extra arguments>|<seed>
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common/config.sh"
TOKEN_DIR="$(results_dir token_analysis)"

line=$(task_line "$@")
IFS='|' read -r name dataset extra seed <<< "$line"
echo "[$(date)] task: $line"
out_dir="$TOKEN_DIR/runs/$name"
done_file="$out_dir/seed${seed}_summary.json"
[ -f "$done_file" ] && { echo "Already finished: $done_file"; exit 0; }

activate_env
need_t1_runs
cd "$BASELINE_DIR"

# Per-user inference results are large (10 rows per user), so they go to scratch.
pred_dir="$WORK_DIR/token_analysis/$name"
unused_ckpt="$WORK_DIR/token_analysis/unused_ckpt/"   # created by the trainer; nothing is saved (epochs=0)
mkdir -p "$pred_dir" "$out_dir"
for model in SASRec TIGER; do
    pred="$pred_dir/${model}_seed${seed}_test.csv"
    [ -f "$pred" ] && { echo "Have $pred"; continue; }
    # Same checkpoints as the reproduction: TIGER at its fixed lr, SASRec at the lr selected on validation.
    lr=$(t1_lr "$model" "$name" "$seed")
    [ -n "$lr" ] || { echo "No usable reproduction run for $model $name seed $seed in $(t1_runs_csv)"; exit 1; }
    ckpt=$(t1_ckpt "$model" "$name" "$seed" "$lr")
    [ -n "$ckpt" ] || { echo "No $model checkpoint for $name seed $seed lr $lr in $CKPT_DIR"; exit 1; }
    echo "$model (lr $lr): $ckpt"
    # shellcheck disable=SC2086  # extra is a list of --key=value words
    python mem_gen_evaluation.py \
        --model="$model" --dataset="$dataset" $extra --eval=test \
        --checkpoint_path="$ckpt" --save_inference \
        --inference_file="$pred.partial" \
        --cache_dir="$CACHE_DIR" --log_dir="$TOKEN_DIR/logs/" --rand_seed="$seed" \
        --ckpt_dir="$unused_ckpt"
    mv "$pred.partial" "$pred"
done

category=""
case "$extra" in --category=*) category="${extra#--category=}" ;; esac
python "$EXPERIMENTS_DIR/token_analysis/analyze.py" \
    --dataset "$dataset" --category "$category" --cache_dir "$CACHE_DIR" --ckpt_dir "$unused_ckpt" \
    --sasrec_csv "$pred_dir/SASRec_seed${seed}_test.csv" \
    --tiger_csv "$pred_dir/TIGER_seed${seed}_test.csv" \
    --out_prefix "$out_dir/seed${seed}"
echo "[$(date)] done: $done_file"
