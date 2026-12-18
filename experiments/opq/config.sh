#!/bin/bash
# OPQ TIGER (RQ5): TIGER with semantic IDs from optimized product quantization instead of
# residual quantization (MemGen-GR/genrec/models/TIGEROPQ). Same sentence embeddings, ID
# length (3 x 256 codes + dedup token), model, learning rate and epochs as the
# reproduction's TIGER runs.
source "$(dirname "${BASH_SOURCE[0]}")/../common/config.sh"

VARIANT=TIGER-opq
VARIANT_DIR="$(results_dir opq)"
VARIANT_DATASETS=(Beauty Sports Yelp Steam)    # the scaling datasets
VARIANT_SEEDS=(2024 2025 2026)
VARIANT_LRS=(0.003)

# Same cost as TIGER (same model and ID length); the first run per dataset also builds
# the OPQ IDs (a few minutes).
VARIANT_TIME="06:00:00"
declare -A VARIANT_RUN_TIME=( ["Beauty"]="03:00:00" ["Sports"]="05:00:00" ["Yelp"]="06:00:00" ["Steam"]="10:00:00" )
