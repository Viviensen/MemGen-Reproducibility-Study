#!/bin/bash
# Ensemble experiment for one (dataset, seed): inference with the reproduction's SASRec and
# TIGER checkpoints on val and test, then the original grid search for the fixed-weight and
# adaptive ensembles (MemGen-GR/adaptive_ensemble/grid_search.py). The body of the SLURM
# array job; can also be run by hand:
#   bash experiments/ensemble/run.sh <task file> <line no, 1-based>
#
# Task line (written by submit.sh): <name>|<--dataset of the baseline>|<extra arguments>|<seed>
# Needs the reproduction's checkpoints in $CKPT_DIR and its table1_runs.csv (aggregate step),
# which gives the SASRec learning rate selected on validation for this seed.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common/config.sh"
ENS_DIR="$(results_dir ensemble)"

line=$(task_line "$@")
IFS='|' read -r name dataset extra seed <<< "$line"
echo "[$(date)] task: $line"
out="$ENS_DIR/runs/$name/seed${seed}.json"
[ -f "$out" ] && { echo "Already finished: $out"; exit 0; }

activate_env
need_t1_runs
cd "$BASELINE_DIR"

# Same checkpoints as the reproduction: TIGER at its fixed lr, SASRec at the lr selected on validation.
sas_lr=$(t1_lr SASRec "$name" "$seed"); tig_lr=$(t1_lr TIGER "$name" "$seed")
[ -n "$sas_lr" ] && [ -n "$tig_lr" ] || { echo "No usable reproduction run for $name seed $seed in $(t1_runs_csv)"; exit 1; }
sas_ckpt=$(t1_ckpt SASRec "$name" "$seed" "$sas_lr"); tig_ckpt=$(t1_ckpt TIGER "$name" "$seed" "$tig_lr")
[ -n "$sas_ckpt" ] || { echo "No SASRec checkpoint for $name seed $seed lr $sas_lr in $CKPT_DIR"; exit 1; }
[ -n "$tig_ckpt" ] || { echo "No TIGER checkpoint for $name seed $seed lr $tig_lr in $CKPT_DIR"; exit 1; }
echo "SASRec (lr $sas_lr): $sas_ckpt"
echo "TIGER  (lr $tig_lr): $tig_ckpt"

# Prediction CSVs are large (50 candidates per user), so they go to scratch.
pred_dir="$WORK_DIR/ensemble/$name/seed${seed}"
mkdir -p "$pred_dir" "$(dirname "$out")"
category=""
case "$extra" in --category=*) category="${extra#--category=}" ;; esac
cat_arg=(); [ -n "$category" ] && cat_arg=(--category "$category")

N_PRED=50   # candidates per model, as in scripts/eval/eval_adaptive_ensemble.sh
for split in val test; do
    python -m adaptive_ensemble.tiger_inference \
        --dataset "$dataset" "${cat_arg[@]}" --split "$split" \
        --model_ckpt "$tig_ckpt" --cache_dir "$CACHE_DIR" --output_dir "$pred_dir" \
        --d_model 128 --d_ff 1024 --num_layers 4 --num_decoder_layers 4 --num_heads 6 --d_kv 64 \
        --n_predictions "$N_PRED"
    python -m adaptive_ensemble.sasrec_inference \
        --dataset "$dataset" "${cat_arg[@]}" --eval "$split" \
        --checkpoint_path "$sas_ckpt" --output_dir "$pred_dir" --n_predictions "$N_PRED" \
        --cache_dir="$CACHE_DIR" --ckpt_dir="$CKPT_DIR" --log_dir="$ENS_DIR/logs/" \
        --eval_fine_grained=False
done

# Hyperparameter grids from the paper (Sec. 5.3): q in {1,5,9,13}, tau in {0,...,0.5},
# alpha_static in {0,...,1}. The repo script's default q grid goes up to 25; we use the paper's.
python -m adaptive_ensemble.grid_search \
    --dataset_name "$dataset" --category "$category" \
    --base_dir "$pred_dir" --top_k 10 --n_predictions "$N_PRED" \
    --k_range 1 13 4 --tau_range 0 0.5 0.1 --alpha_range 0 1 0.1 \
    --out_json "$out.partial"
mv "$out.partial" "$out"
echo "[$(date)] done: $out"
