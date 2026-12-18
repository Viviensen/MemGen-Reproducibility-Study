#!/bin/bash
# Decoder-only TIGER (RQ3): TIGER with its T5 encoder-decoder replaced by a causal GPT-2
# decoder (MemGen-GR/genrec/models/TIGERDec). Same semantic IDs (the cached TIGER ID files
# are reused), learning rate, history length, beam size, epochs and seeds as the
# reproduction's TIGER runs.
source "$(dirname "${BASH_SOURCE[0]}")/../common/config.sh"

VARIANT=TIGER-dec
VARIANT_DIR="$(results_dir decoder)"
# Office is left out: from the seed-2024 times, one decoder-only run would take ~40 h,
# i.e. >200 GPU hours for 5 seeds.
VARIANT_DATASETS=(Sports Beauty Science Music Steam Yelp)
VARIANT_SEEDS=(2024 2025 2026 2027 2028)
VARIANT_LRS=(0.003)

# Time limits, ~1.3x the measured seed-2024 times (Beauty 1:40, Sports 2:51, Science 5:39,
# Music 7:37, Steam 7:53, Yelp 4:35). Training costs about as much as TIGER, but beam
# search runs the 82-token history through the decoder once per beam.
VARIANT_TIME="06:00:00"
declare -A VARIANT_RUN_TIME=(
    ["Beauty"]="02:30:00" ["Sports"]="04:00:00" ["Science"]="07:30:00" ["Music"]="10:00:00"
    ["Steam"]="10:30:00"  ["Yelp"]="06:30:00"
)
