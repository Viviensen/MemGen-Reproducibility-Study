#!/bin/bash
# Settings shared by every experiment: datasets, seeds, paths, environment and SLURM.
# Sourced by all submit and run scripts. Edit this file to match your cluster; the
# per-experiment config.sh files only hold what is specific to one experiment.

# ---- Datasets -----------------------------------------------------------------------
# name|--dataset of the baseline|extra arguments. To add a dataset that the baseline
# supports (MemGen-GR/genrec/datasets/), add a line here and pass --datasets=<name> to
# a submit script.
DATASETS=(
    "Sports|AmazonReviews2014|--category=Sports_and_Outdoors"
    "Beauty|AmazonReviews2014|--category=Beauty"
    "Science|AmazonReviews2023|--category=Industrial_and_Scientific"
    "Music|AmazonReviews2023|--category=Musical_Instruments"
    "Office|AmazonReviews2023|--category=Office_Products"
    "Steam|Steam|"
    "Yelp|Yelp|"
)
SEEDS=(2024 2025 2026 2027 2028)      # 2024 is the baseline default (genrec/default.yaml)

# ---- Training ---------------------------------------------------------------------
# Passed to every training run. The paper trains for at most 150 epochs (the baseline
# default is 300 epochs; early stopping with patience 20 either way).
EXTRA_ARGS="${EXTRA_ARGS:---epochs=150}"

# The TIGER variants, as arguments of the baseline's main.py. Used by the atomic,
# decoder, opq and tuning experiments.
declare -A VARIANT_MODEL_ARGS=(
    [TIGER]="--model=TIGER"
    [TIGER-atomic]="--model=TIGER --rq_n_codebooks=1 --rq_codebook_size=-1"   # one token per item
    [TIGER-dec]="--model=TIGERDec"                                            # decoder-only
    [TIGER-opq]="--model=TIGEROPQ"                                            # OPQ semantic IDs
)

# ---- Paths --------------------------------------------------------------------------
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BASELINE_DIR="$ROOT_DIR/MemGen-GR"            # the original code (training, evaluation)
EXPERIMENTS_DIR="$ROOT_DIR/experiments"
# Small result files (one csv per run, aggregated tables) go to experiments/<name>/results.
# Set RESULTS_ROOT to write them somewhere else (<RESULTS_ROOT>/<name>/results).
RESULTS_ROOT="${RESULTS_ROOT:-$EXPERIMENTS_DIR}"
WORK_DIR="${WORK_DIR:-/scratch-shared/$USER/memgen}"   # large: raw data, caches, checkpoints
CACHE_DIR="$WORK_DIR/cache/"
CKPT_DIR="$WORK_DIR/ckpt/"

# ---- Environment ----------------------------------------------------------------------
# Called at the start of every SLURM job. Adjust modules / env name as needed.
# Set SKIP_ACTIVATE=1 if the environment is already active (e.g. on an interactive node).
activate_env() {
    [ -n "${SKIP_ACTIVATE:-}" ] && return
    set +u   # conda's shell functions reference unset variables
    module load 2025 Anaconda3/2025.06-1
    source "$(conda info --base)/etc/profile.d/conda.sh"
    # An env inherited from the submitting shell makes `conda activate` a no-op,
    # leaving the module's base python (just prepended to PATH) first. Reset first.
    while [ "${CONDA_SHLVL:-0}" -gt 0 ]; do conda deactivate; done
    conda activate GenRec
    set -u
    case "$(command -v python)" in
        */envs/GenRec/bin/python) ;;
        *) echo "activate_env: wrong python: $(command -v python)" >&2; return 1 ;;
    esac
}
export PYTHONNOUSERSITE=1                    # ignore ~/.local packages that could shadow the env's
export WANDB_MODE="${WANDB_MODE:-offline}"   # the trainer always logs a wandb artifact; offline needs no login
export HF_HOME="${HF_HOME:-$WORK_DIR/hf}"
export KAGGLEHUB_CACHE="${KAGGLEHUB_CACHE:-$WORK_DIR/kaggle}"

# ---- SLURM ----------------------------------------------------------------------------
SLURM_PARTITION="gpu_a100"
SLURM_ACCOUNT=""            # set if your allocation requires --account
SLURM_CPUS=18
MAX_CONCURRENT=20           # max simultaneously running tasks per array job
# `reproduce.sh all` runs a short CPU job between stages (aggregation, then the next
# submission). Any CPU partition works; it needs a few minutes.
DRIVER_PARTITION="${DRIVER_PARTITION:-rome}"
DRIVER_TIME="00:30:00"
# Time limits of each experiment are in its own config.sh or submit.sh. SLURM schedules
# short jobs sooner (backfill), so they are set to the measured run time plus a margin.

source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
