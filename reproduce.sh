#!/bin/bash
# Single entry point of the reproduction study. Run from anywhere; paths are resolved
# from this file. Settings (paths, SLURM, environment): experiments/common/config.sh.
#
# Usage:
#   bash reproduce.sh all [--dry-run]       run everything end to end on SLURM (see below)
#   bash reproduce.sh <experiment> [opts]   submit one experiment's jobs; every experiment
#                                           accepts --dry-run (see experiments/<name>/README.md)
#   bash reproduce.sh aggregate [exp ...]   rebuild result tables and figures from finished runs
#                                           (CPU only; all experiments if none is given)
#   bash reproduce.sh paper                 rebuild paper/tables and paper/figures from the results
#   bash reproduce.sh status [exp ...]      list missing and collapsed runs per experiment
#   bash reproduce.sh test                  run the test suite (pytest, CPU only)
#
# Experiments                                               paper (ours)    original paper
#   reproduction  SASRec + TIGER, 7 datasets x 5 seeds      Tables 1, 3     Tables 1, 2
#   ensemble      fixed-weight and adaptive ensembles       Table 4         Table 4
#   token_analysis token-level memorization / dilution      Figures 2, 3    Figures 5, 6
#   scaling       SASRec and TIGER at four sizes            Tables 2, 5     -
#   decoder       decoder-only TIGER                        Table 6         -
#   atomic        TIGER with atomic item IDs                Table 6         -
#   opq           TIGER with OPQ semantic IDs               Table 6         -
#   tuning        lr x weight decay of the TIGER variants   Table 6, appx.  -
#
# `all` runs five stages. Each stage submits its jobs and then a short CPU job that starts
# the next stage once they have ended, so nothing has to keep running on the login node:
#   1  reproduction (data preparation, then training)
#   2  aggregate reproduction; ensemble, token_analysis, scaling --phase=1, decoder, atomic, opq
#   3  scaling --phase=2, tuning --phase=1
#   4  tuning --phase=2
#   5  aggregate everything, rebuild the paper assets, report missing runs
# Finished runs are skipped, so rerunning `all` (or one experiment) only does what is missing.
# `all --from=<stage>` starts at a later stage.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
source experiments/common/config.sh

EXPERIMENTS=(reproduction ensemble token_analysis scaling decoder atomic opq tuning)
N_STAGES=5

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$ROOT/reproduce.sh"; exit "${1:-0}"; }

is_experiment() { [[ " ${EXPERIMENTS[*]} " == *" $1 "* ]]; }

submit() {  # submit <experiment> [options]
    bash "experiments/$1/submit.sh" "${@:2}"
}

aggregate() {  # aggregate [experiment ...]
    local e targets=("$@")
    [ "${#targets[@]}" -gt 0 ] || targets=("${EXPERIMENTS[@]}")
    for e in "${targets[@]}"; do
        is_experiment "$e" || { echo "Unknown experiment: $e" >&2; usage 1; }
        echo "== aggregate $e"
        if [ "$e" == "tuning" ]; then
            python -m experiments.tuning.tuning report
        else
            python -m "experiments.$e.aggregate"
        fi
    done
}

# ---- reproduce.sh all ---------------------------------------------------------------
DRY=false
step() {  # step <description> <command ...>: run a stage step (only print it in a dry run)
    echo "-- $1"
    if $DRY; then
        case "$2" in
            submit) "${@:2}" --dry-run || echo "   (cannot be planned yet: needs results of an earlier stage)" ;;
            *) echo "   [dry-run] would run: ${*:2}" ;;
        esac
    else
        "${@:2}"
    fi
}

stage() {
    case "$1" in
        1) step "reproduction" submit reproduction ;;
        2) step "aggregate the reproduction" aggregate reproduction
           step "ensemble" submit ensemble
           step "token-level analysis" submit token_analysis
           step "scaling, phase 1" submit scaling --phase=1
           step "decoder-only TIGER" submit decoder
           step "atomic TIGER" submit atomic
           step "OPQ TIGER" submit opq ;;
        3) step "scaling, phase 2" submit scaling --phase=2
           step "tuning, phase 1" submit tuning --phase=1 ;;
        4) step "tuning, phase 2" submit tuning --phase=2 ;;
        5) step "aggregate everything" aggregate
           step "paper assets" python paper/make_paper_assets.py
           step "status" python -m experiments.status ;;
    esac
}

run_all() {  # run_all <first stage>
    local s="$1" ids id
    while [ "$s" -le "$N_STAGES" ]; do
        echo "==== Stage $s of $N_STAGES"
        JOB_IDS_FILE=$(mktemp)
        export JOB_IDS_FILE
        stage "$s"
        ids=$(paste -sd: "$JOB_IDS_FILE")
        rm -f "$JOB_IDS_FILE"
        unset JOB_IDS_FILE
        s=$((s + 1))
        if [ -n "$ids" ] && [ "$s" -le "$N_STAGES" ]; then
            # afterany: failed runs don't block the chain; later stages skip what they lack,
            # stage 5 lists what is missing, and rerunning resubmits it.
            mkdir -p experiments/driver_logs
            id=$(sbatch --parsable --partition="$DRIVER_PARTITION" --time="$DRIVER_TIME" --cpus-per-task=1 \
                ${SLURM_ACCOUNT:+--account="$SLURM_ACCOUNT"} --job-name=memgen_stage$s \
                --dependency="afterany:$ids" --output="$ROOT/experiments/driver_logs/stage${s}_%j.out" \
                --wrap="source $ROOT/experiments/common/config.sh && activate_env && bash $ROOT/reproduce.sh all --from=$s")
            echo "==== Stage $s starts when jobs $ids have ended (job $id; log in experiments/driver_logs/)"
            return
        fi
    done
    $DRY && echo "==== Dry run: nothing was submitted or written"
    return 0
}

# ---- Command line ---------------------------------------------------------------------
cmd="${1:-}"
[ -n "$cmd" ] || usage 1
shift
case "$cmd" in
    -h|--help|help) usage ;;
    all)
        from=1
        for arg in "$@"; do
            case "$arg" in
                --dry-run) DRY=true ;;
                --from=[1-5]) from="${arg#--from=}" ;;
                *) echo "Unknown argument: $arg" >&2; usage 1 ;;
            esac
        done
        run_all "$from" ;;
    aggregate) aggregate "$@" ;;
    paper) python paper/make_paper_assets.py "$@" ;;
    status) python -m experiments.status "$@" ;;
    test) python -m pytest tests "$@" ;;
    *)
        is_experiment "$cmd" || { echo "Unknown command: $cmd" >&2; usage 1; }
        submit "$cmd" "$@" ;;
esac
