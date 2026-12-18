#!/bin/bash
# Functions shared by the submit and run scripts. Sourced by config.sh, so every
# script that sources config.sh has them.
#
# A submit script builds task files (one line per run) and submits one SLURM array job
# per time limit; each array task runs one line with a runner script:
#
#   parse_args "--dry-run --datasets --seeds" "$@"
#   tasks_init "$(results_dir reproduction)"
#   add_train_task <job name> <time> <result csv> <run id> <log dir> <file to delete or ""> <main.py args>
#   tasks_submit "$EXPERIMENTS_DIR/common/run_train.sh"
#
# Training runs all go through common/run_train.sh (one call of the baseline's main.py).
# A run counts as finished once its result csv has a test row, so rerunning a submit
# script only resubmits what is missing.

# ---- Datasets and results -----------------------------------------------------------
ds_field() { echo "$1" | cut -d'|' -f"$2"; }   # ds_field "$entry" 1 -> name

ds_entry() {  # ds_entry <name> -> its DATASETS line
    local e
    for e in "${DATASETS[@]}"; do [ "$(ds_field "$e" 1)" == "$1" ] && { echo "$e"; return; }; done
    echo "Unknown dataset: $1 (add it to DATASETS in experiments/common/config.sh)" >&2
    return 1
}

ds_names() {  # all dataset names, in DATASETS order
    local e; for e in "${DATASETS[@]}"; do ds_field "$e" 1; done
}

results_dir() { echo "$RESULTS_ROOT/$1/results"; }   # results_dir <experiment>

is_finished() { [ -f "$1" ] && grep -q ',test,' "$1"; }   # trainer csv with its final test row

# ---- Command-line options of the submit scripts ---------------------------------------
# parse_args "<allowed options>" "$@" sets DRY_RUN, PREP_ONLY, PHASE and the selections
# ONLY_DATASETS, ONLY_SEEDS, ONLY_VARIANTS (empty = everything in the experiment's grid).
parse_args() {
    local allowed=" $1 " arg
    shift
    DRY_RUN=false; PREP_ONLY=false; PHASE=""; ONLY_DATASETS=(); ONLY_SEEDS=(); ONLY_VARIANTS=()
    for arg in "$@"; do
        if [[ "$allowed" != *" ${arg%%=*} "* ]]; then
            echo "Unknown argument: $arg (options:$allowed)" >&2; exit 1
        fi
        case "$arg" in
            --dry-run) DRY_RUN=true ;;
            --prep-only) PREP_ONLY=true ;;
            --phase=1|--phase=2) PHASE="${arg#--phase=}" ;;
            --datasets=*) IFS=',' read -ra ONLY_DATASETS <<< "${arg#*=}" ;;
            --seeds=*) IFS=',' read -ra ONLY_SEEDS <<< "${arg#*=}" ;;
            --variants=*) IFS=',' read -ra ONLY_VARIANTS <<< "${arg#*=}" ;;
            *) echo "Invalid value: $arg" >&2; exit 1 ;;
        esac
    done
}

# selected_datasets <defaults...> / selected_seeds <defaults...>: the --datasets / --seeds
# selection if one was given, else the defaults; one per line, for mapfile -t.
selected_datasets() {
    if [ "${#ONLY_DATASETS[@]}" -gt 0 ]; then printf '%s\n' "${ONLY_DATASETS[@]}"; else printf '%s\n' "$@"; fi
}
selected_seeds() {
    if [ "${#ONLY_SEEDS[@]}" -gt 0 ]; then printf '%s\n' "${ONLY_SEEDS[@]}"; else printf '%s\n' "$@"; fi
}

# ---- Task files and SLURM array jobs ---------------------------------------------------
tasks_init() {  # tasks_init <results dir>: start a new set of task files
    TASK_RESULTS="$1"
    TASK_STAMP=$(date +%Y%m%d_%H%M%S)
    TASK_LOG_DIR="$TASK_RESULTS/slurm"
    if $DRY_RUN; then
        TASK_DIR=$(mktemp -d)   # a dry run leaves no files behind
    else
        # Queued jobs read their task file only when they start, so every submission
        # gets new files; rewriting a shared file would make queued jobs run other tasks.
        TASK_DIR="$TASK_RESULTS/tasks"
        mkdir -p "$TASK_DIR" "$TASK_LOG_DIR"
    fi
    unset TASK_FILES
    declare -gA TASK_FILES=()
    TASK_COUNT=0
}

tasks_add() {  # tasks_add <job name> <time limit> <task line>
    local key="$1|$2"
    if [ -z "${TASK_FILES[$key]+x}" ]; then
        TASK_FILES[$key]="$TASK_DIR/${1}_${2//:/}_$TASK_STAMP.txt"
        : > "${TASK_FILES[$key]}"
    fi
    echo "$3" >> "${TASK_FILES[$key]}"
    TASK_COUNT=$((TASK_COUNT + 1))
}

add_train_task() {  # add_train_task <job> <time> <result csv> <run id> <log dir> <file to delete or ""> <main.py args>
    is_finished "$3" && return 0
    tasks_add "$1" "$2" "$3|$4|$5|$6|$7"
}

# tasks_submit <runner> [job id to wait for]: one array job per (job name, time limit).
# Sets SUBMITTED_IDS; appends the ids to $JOB_IDS_FILE if set (used by reproduce.sh all).
tasks_submit() {
    local runner="$1" dep="${2:-}" key job t f n id
    SUBMITTED_IDS=()
    if [ "${#TASK_FILES[@]}" -eq 0 ]; then
        echo "  nothing to submit"
    fi
    for key in $(printf '%s\n' "${!TASK_FILES[@]}" | sort); do
        job="${key%%|*}"; t="${key#*|}"; f="${TASK_FILES[$key]}"; n=$(wc -l < "$f")
        local args=(--partition="$SLURM_PARTITION" --gpus=1 --cpus-per-task="$SLURM_CPUS" --parsable
                    --job-name="$job" --time="$t" --array="0-$((n - 1))%$MAX_CONCURRENT"
                    --output="$TASK_LOG_DIR/${job}_%A_%a.out")
        [ -n "$SLURM_ACCOUNT" ] && args+=(--account="$SLURM_ACCOUNT")
        [ -n "$dep" ] && args+=(--dependency="afterok:$dep")
        if $DRY_RUN; then
            echo "  [dry-run] $job, $t: $n tasks"
            sed 's/^/      /' "$f"
        else
            id=$(sbatch "${args[@]}" --wrap="bash $runner $f")
            echo "  $job: job $id ($n tasks, $t)"
            SUBMITTED_IDS+=("$id")
            [ -n "${JOB_IDS_FILE:-}" ] && echo "$id" >> "$JOB_IDS_FILE"
        fi
    done
    echo "  $TASK_COUNT tasks in total"
    $DRY_RUN && { rm -rf "$TASK_DIR"; echo "  (dry run: nothing submitted)"; }
    return 0
}

task_line() {  # task_line <task file> [line no, 1-based]: the line this (array) task runs
    local n="${2:-$((SLURM_ARRAY_TASK_ID + 1))}" line
    line=$(sed -n "${n}p" "$1")
    [ -n "$line" ] || { echo "No task at line $n of $1" >&2; return 1; }
    echo "$line"
}

# ---- TIGER variants ----------------------------------------------------------------------
# TIGER-atomic writes its item IDs to a file per run (identical content), so parallel runs
# never read a half-written shared file; run_train.sh deletes it before the run.
variant_id_file() {  # variant_id_file <variant> <run id> -> file, or nothing
    if [ "$1" == "TIGER-atomic" ]; then echo "$WORK_DIR/atomic/item_ids/$2.json"; fi
}

# ---- Table 1 runs (used by the ensemble and token-level analysis) -----------------------
# Both reuse the checkpoints of the reproduction runs, at the learning rate selected per seed
# (experiments/reproduction/results/table1_runs.csv, written by its aggregate step).
t1_runs_csv() { echo "$(results_dir reproduction)/table1_runs.csv"; }

t1_usable_pairs() {  # "name|seed" pairs where both models have a usable (not collapsed) run
    python - "$(t1_runs_csv)" <<'PY'
import sys, pandas as pd
r = pd.read_csv(sys.argv[1])
ok = r.groupby(['dataset', 'seed']).model.nunique() == 2
print(' '.join(f'{d}|{s}' for (d, s), v in ok.items() if v))
PY
}

t1_lr() {  # t1_lr <model> <name> <seed> -> selected learning rate, or nothing
    python - "$(t1_runs_csv)" "$@" <<'PY'
import sys, pandas as pd
r = pd.read_csv(sys.argv[1])
r = r[(r.model == sys.argv[2]) & (r.dataset == sys.argv[3]) & (r.seed == int(sys.argv[4]))]
print(r.lr.iloc[0] if len(r) else '')
PY
}

t1_ckpt() {  # t1_ckpt <model> <name> <seed> <lr> -> newest checkpoint of that run
    ls -t "$CKPT_DIR/${1}_${2}_seed${3}_lr${4}"-*.pth 2>/dev/null | head -1
}

need_t1_runs() {
    [ -f "$(t1_runs_csv)" ] || { echo "Missing $(t1_runs_csv): run bash reproduce.sh aggregate reproduction first" >&2; exit 1; }
}
