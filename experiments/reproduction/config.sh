#!/bin/bash
# Settings of the reproduction (SASRec and TIGER on every dataset and seed; Table 1 of
# the original paper). Paths, environment and SLURM settings are in ../common/config.sh.
source "$(dirname "${BASH_SOURCE[0]}")/../common/config.sh"

REPRO_DIR="$(results_dir reproduction)"

MODELS=(SASRec TIGER)
# Learning rates per model (space-separated). With more than one, aggregate.py picks the
# best per seed on validation NDCG@10. The original paper tunes both models over
# {1e-3, 3e-3}; our reported results tune SASRec over that grid and keep TIGER at the
# baseline default 3e-3 (see "Deviations" in README.md).
declare -A LRS=( [SASRec]="0.001 0.003" [TIGER]="0.003" )

# ---- Time limits ----------------------------------------------------------------------
PREP_TIME="06:00:00"
SASREC_TIME="12:00:00"      # default per run, used when RUN_TIME has no entry
TIGER_TIME="48:00:00"
# Per-run limits, "model|dataset" -> HH:MM:SS: the limits we used on Snellius A100s (the
# measured H100 run time x 2.5). Shorter limits get scheduled sooner (backfill). On a
# slower GPU, raise them (or empty this array to use SASREC_TIME / TIGER_TIME).
declare -A RUN_TIME=(
    ["SASRec|Sports"]="01:00:00" ["SASRec|Beauty"]="01:00:00" ["SASRec|Science"]="01:00:00"
    ["SASRec|Music"]="01:00:00"  ["SASRec|Office"]="05:00:00" ["SASRec|Steam"]="02:00:00"
    ["SASRec|Yelp"]="01:00:00"
    ["TIGER|Sports"]="05:00:00"  ["TIGER|Beauty"]="03:00:00"  ["TIGER|Science"]="08:00:00"
    ["TIGER|Music"]="10:00:00"   ["TIGER|Office"]="40:00:00"  ["TIGER|Steam"]="12:00:00"
    ["TIGER|Yelp"]="06:00:00"
)
run_time() {  # run_time <model> <dataset name>
    local default_var="${1^^}_TIME"
    echo "${RUN_TIME[$1|$2]:-${!default_var}}"
}
