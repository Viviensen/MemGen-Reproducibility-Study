# Experiment pipelines

Every experiment follows the same pattern, so they are run, resumed and extended the same way.

```
experiments/<name>/
  README.md       what it tests, settings, outputs, notes
  config.sh       settings of this experiment (grid, time limits); sources common/config.sh
  submit.sh       builds one task line per run and submits SLURM array jobs (--dry-run to preview)
  run.sh          runs one task line (only experiments that do more than one training run)
  aggregate.py    results/runs -> tables, figures, csv summaries (CPU, seconds)
  results/        runs/ (one file per run), logs/, slurm/, tasks/, and the aggregated outputs
```

Shared code lives in [common/](common):

| File | Contents |
|---|---|
| `config.sh` | datasets, seeds, paths (`WORK_DIR`, `RESULTS_ROOT`), environment, SLURM settings, the TIGER variants |
| `lib.sh` | option parsing, task files and array jobs (`tasks_init` / `add_train_task` / `tasks_submit`), dataset lookup, access to the reproduction's runs and checkpoints |
| `run_train.sh` | the one script that trains: runs the original `main.py` for one task line; a result csv is renamed into place only once it has its test row |
| `submit_variant.sh` | submission for the TIGER variants (atomic, decoder, opq), configured by their `config.sh` |
| `results.py` | reading run csvs, per-seed lr selection, the collapse rule, parameter counts, number format |
| `variant_report.py` | the tables and figure that compare a TIGER variant with SASRec and TIGER |

Python modules are run from the repository root as `python -m experiments.<name>.<module>`;
`reproduce.sh` does this for you.

## Conventions

- **Results.** Training runs write `results/runs/<model>/<dataset>/seed<S>_lr<LR>.csv`, the
  original trainer's per-epoch validation metrics plus a final test row (the best-validation
  checkpoint with the fine-grained memorization / generalization breakdown). A csv without its
  test row is never left behind (`run_train.sh` writes to `.partial` first).
- **Resuming.** Submit scripts skip runs whose csv exists, so rerunning a submit script (or
  `reproduce.sh all`) resubmits only failed or missing runs. Don't rerun while the runs it would
  resubmit are still queued or running.
- **Task files.** Each submission writes new task files to `results/tasks/` (queued jobs read
  them when they start), one array job per time limit; SLURM output goes to `results/slurm/`.
  A failed task can be rerun by hand: `bash experiments/common/run_train.sh <task file> <line>`.
- **Time limits** are the measured run time plus a margin; short limits are scheduled sooner.
- **Scratch.** Raw data, caches, checkpoints and large prediction files go to `WORK_DIR`.
- **Other result locations.** `RESULTS_ROOT=/some/dir` makes every script read and write
  `/some/dir/<name>/results` instead (the tests use this).

## Adding an experiment

1. Create `experiments/<name>/` with an `__init__.py`, a `config.sh` that sources
   `../common/config.sh`, and a `submit.sh` that loops over its grid and calls
   `add_train_task` (training runs) or `tasks_add` with its own `run.sh` (anything else).
   `experiments/scaling/submit.sh` is a compact example.
2. Write `aggregate.py`, reusing `common/results.py` for loading and selection.
3. Add the name to `EXPERIMENTS` in `reproduce.sh` (and to a stage of `reproduce.sh all`),
   and its expected runs to `status.py`.
4. Add a test to `tests/test_pipeline.py` for the number of runs it plans.
