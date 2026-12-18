#!/bin/bash
# Run one training task: one line of a task file written by a submit script, i.e. one
# call of the baseline's main.py. This is the body of every training array job, and can
# also be run by hand (e.g. to debug a failed task):
#   bash experiments/common/run_train.sh <task file> <line no, 1-based>
#
# Task line:  <result csv>|<run id>|<log dir>|<file to delete first, or empty>|<main.py arguments>
#
# The trainer appends its val/test metrics to <result csv>.partial, which is renamed to
# <result csv> once it holds the final test row. A result csv therefore always belongs to
# a finished run, and an interrupted run is restarted from scratch.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

line=$(task_line "$@")
IFS='|' read -r out run_id log_dir fresh main_args <<< "$line"
echo "[$(date)] task: $line"
if is_finished "$out"; then
    echo "Already finished: $out"
    exit 0
fi

activate_env
cd "$BASELINE_DIR"
tmp="$out.partial"
mkdir -p "$(dirname "$out")" "$log_dir" "$CACHE_DIR" "$CKPT_DIR"
rm -f "$tmp"
if [ -n "$fresh" ]; then
    mkdir -p "$(dirname "$fresh")"
    rm -f "$fresh"
fi

# main_args is a list of --key=value words, so it is split on purpose.
# shellcheck disable=SC2086
python main.py $main_args \
    --cache_dir="$CACHE_DIR" \
    --ckpt_dir="$CKPT_DIR" \
    --log_dir="$log_dir/" \
    --run_id="$run_id" \
    --eval_results_file="$tmp"

is_finished "$tmp" || { echo "Run finished without a test row in $tmp" >&2; exit 1; }
mv "$tmp" "$out"
echo "[$(date)] done: $out"
