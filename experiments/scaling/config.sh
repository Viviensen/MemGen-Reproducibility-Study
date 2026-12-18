#!/bin/bash
# Model-size scaling (RQ2): SASRec and TIGER at four sizes each. Paths, environment and
# SLURM settings are in ../common/config.sh; only the grid below is new.
source "$(dirname "${BASH_SOURCE[0]}")/../common/config.sh"

SCALE_DIR="$(results_dir scaling)"
# Runs of the default sizes are copied from the reproduction instead of retrained.
T1_RESULTS_DIR="$(results_dir reproduction)"

# ---- Grid ---------------------------------------------------------------------
SCALE_MODELS=(SASRec TIGER)
SCALE_SIZES=(XS S M L)
SCALE_DATASETS=(Beauty Sports Yelp Steam)
PHASE1_SEEDS=(2024)                        # learning-rate selection
PHASE1_LRS=(0.001 0.003)
PHASE2_SEEDS=(2025 2026)                   # trained at the lr selected in phase 1

# Architecture per size, as config overrides for main.py. Non-embedding parameters
# (as measured by aggregate.py from the training logs; Table 2 of our paper):
#   SASRec  XS 0.10M (repo default)  S 0.80M  M 4.75M            L 14.22M
#   TIGER   XS 0.23M                 S 0.92M  M 4.46M (default)  L 14.69M
# Semantic IDs are the same for every size: only model capacity changes.
declare -A SIZE_ARGS=(
    ["SASRec|XS"]=""
    ["SASRec|S"]="--n_layer=4 --n_embd=128 --n_head=4 --n_inner=512"
    ["SASRec|M"]="--n_layer=6 --n_embd=256 --n_head=8 --n_inner=1024"
    ["SASRec|L"]="--n_layer=8 --n_embd=384 --n_head=12 --n_inner=1536"
    ["TIGER|XS"]="--num_layers=2 --num_decoder_layers=2 --d_model=64 --num_heads=4 --d_kv=16 --d_ff=256"
    ["TIGER|S"]="--num_layers=2 --num_decoder_layers=2 --d_model=128 --num_heads=4 --d_kv=32 --d_ff=512"
    ["TIGER|M"]=""
    ["TIGER|L"]="--num_layers=4 --num_decoder_layers=4 --d_model=256 --num_heads=8 --d_kv=64 --d_ff=2048"
)
# Sizes identical to the reproduction runs (reused, not retrained).
declare -A DEFAULT_SIZE=( ["SASRec"]="XS" ["TIGER"]="M" )

# ---- Time limits ----------------------------------------------------------------
# "model|size|dataset" -> HH:MM:SS, falling back to "model|size" and then SCALE_TIME.
# Based on the reproduction limits (SASRec 1h, TIGER Beauty 3h / Sports 5h / Yelp 6h);
# adjust after phase 1 with the measured times (sacct) to get scheduled sooner.
SCALE_TIME="04:00:00"
declare -A SCALE_RUN_TIME=(
    ["SASRec|XS"]="01:00:00" ["SASRec|S"]="01:00:00" ["SASRec|M"]="02:00:00" ["SASRec|L"]="03:00:00"
    ["TIGER|XS|Beauty"]="03:00:00" ["TIGER|S|Beauty"]="03:00:00" ["TIGER|M|Beauty"]="03:00:00" ["TIGER|L|Beauty"]="08:00:00"
    ["TIGER|XS|Sports"]="05:00:00" ["TIGER|S|Sports"]="05:00:00" ["TIGER|M|Sports"]="05:00:00" ["TIGER|L|Sports"]="12:00:00"
    ["TIGER|XS|Yelp"]="06:00:00"   ["TIGER|S|Yelp"]="06:00:00"   ["TIGER|M|Yelp"]="06:00:00"   ["TIGER|L|Yelp"]="15:00:00"
    # Steam (added later): ~1.7-1.9x Yelp for atomic and decoder-only TIGER
    ["SASRec|XS|Steam"]="02:00:00" ["SASRec|S|Steam"]="02:00:00" ["SASRec|M|Steam"]="03:30:00" ["SASRec|L|Steam"]="05:00:00"
    ["TIGER|XS|Steam"]="10:00:00"  ["TIGER|S|Steam"]="10:00:00"  ["TIGER|M|Steam"]="10:00:00"  ["TIGER|L|Steam"]="24:00:00"
)
scale_time() {  # scale_time <model> <size> <dataset>
    local v="${SCALE_RUN_TIME[$1|$2|$3]:-${SCALE_RUN_TIME[$1|$2]:-$SCALE_TIME}}"
    echo "$v"
}
scale_out() {  # scale_out <model> <size> <name> <seed> <lr> -> result csv path
    echo "$SCALE_DIR/runs/$1/$2/$3/seed$4_lr$5.csv"
}
