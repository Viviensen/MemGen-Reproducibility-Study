#!/bin/bash
# Prepare one dataset (prepare_data.py): one line of a prep task file written by
# submit.sh. The body of the prep array job; can also be run by hand, e.g. on a login
# node if compute nodes have no internet access:
#   bash experiments/reproduction/run_prep.sh <task file> <line no, 1-based>
#
# Task line: <name>|<--dataset of the baseline>|<extra arguments>  (a DATASETS entry)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

line=$(task_line "$@")
IFS='|' read -r name dataset extra <<< "$line"
echo "[$(date)] task: $line"
out="$REPRO_DIR/prep/$name.json"
if [ -f "$out" ]; then
    echo "Already prepared: $out"
    exit 0
fi

activate_env
cd "$BASELINE_DIR"
mkdir -p "$CACHE_DIR" "$(dirname "$out")"
# shellcheck disable=SC2086  # extra is a list of --key=value words
python "$EXPERIMENTS_DIR/reproduction/prepare_data.py" \
    --name="$name" --out="$out" --dataset="$dataset" $extra --cache_dir="$CACHE_DIR"
echo "[$(date)] done: $out"
