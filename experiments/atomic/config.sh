#!/bin/bash
# Atomic TIGER (RQ4): TIGER with one token per item (the item ID, as SASRec uses) instead
# of a semantic ID. Everything else is the reproduction's TIGER configuration
# (architecture, epochs, seeds), so the only change is the item identifier.
# The atomic IDs are built into the baseline's TIGER tokenizer (use_atomic_ids:
# rq_n_codebooks=1, rq_codebook_size=-1, see VARIANT_MODEL_ARGS in ../common/config.sh).
# These runs at the default setting are the starting point of ../tuning; the paper reports
# atomic TIGER at its tuned setting (tuning/results/final/TIGER-atomic).
source "$(dirname "${BASH_SOURCE[0]}")/../common/config.sh"

VARIANT=TIGER-atomic
VARIANT_DIR="$(results_dir atomic)"
VARIANT_DATASETS=(Sports Beauty Science Music Office Steam Yelp)   # as the reproduction
VARIANT_SEEDS=(2024 2025 2026 2027 2028)
VARIANT_LRS=(0.003)                                                # TIGER's default

# Time limits, ~1.4x the measured seed-2024 times (Beauty 0:34, Sports 0:41, Science 0:53,
# Music 0:57, Steam 2:22, Yelp 1:16, Office 6:13). Atomic TIGER is cheaper per epoch than
# semantic-ID TIGER: its input is 22 tokens instead of 82, decoding 2 steps instead of 5.
VARIANT_TIME="04:00:00"
declare -A VARIANT_RUN_TIME=(
    ["Beauty"]="01:00:00" ["Sports"]="01:15:00" ["Science"]="01:30:00" ["Music"]="01:30:00"
    ["Office"]="09:00:00" ["Steam"]="03:30:00"  ["Yelp"]="02:00:00"
)
