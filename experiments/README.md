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

## Experimental protocol

Shared by all experiments unless their README says otherwise:

- **Seeds.** Ding et al. report one run. We use 5 seeds (2024–2028) for the reproduction,
  atomic and decoder-only TIGER, and 3 (2024–2026) for scaling and OPQ, and report mean ± std.
  The extension table of our paper (Table 6) restricts every model to the OPQ datasets and seeds.
  The data split and the semantic IDs are fixed per dataset, so a seed changes initialisation,
  data order and dropout only.
- **Training.** The original code's defaults (SASRec: 2 layers, d = 64; TIGER: T5 with 4 + 4
  layers, d = 128, RQ semantic IDs of 3 x 256 codes + 1 dedup token, beam size 50), at most
  150 epochs as in the paper (the code's default is 300), early stopping with patience 20.
- **Learning rate.** The paper tunes both models over {1e-3, 3e-3}. SASRec is tuned per seed on
  validation NDCG@10; TIGER keeps the code's default 3e-3. The extensions use TIGER's setting;
  [tuning](tuning/README.md) tunes lr and weight decay for every TIGER variant and base TIGER,
  and atomic TIGER is reported at its tuned setting.
- **Collapsed runs.** A run whose best validation NDCG@10 is below half the median of its seeds
  never left the initial plateau. It is reported and excluded from means
  (one case: TIGER on Office, seed 2025).
- **Significance.** One-sided Welch's t-tests over seeds between models; paired t-tests (by seed)
  between ensemble methods ([paper/make_paper_assets.py](../paper/make_paper_assets.py)).
- Choices where the original paper is silent or differs from its code (the ensemble weighting,
  the prefix length of its Figure 6, ...) are listed in the README of the experiment concerned.

## Adding a dataset or model

- **Dataset** supported by the original code: add a line to `DATASETS` in
  [common/config.sh](common/config.sh), then pass `--datasets=<name>` to any experiment.
- **TIGER variant:** add its `main.py` arguments to `VARIANT_MODEL_ARGS` in the same file and copy
  `experiments/opq/` (a `config.sh`, a two-line `submit.sh` and an `aggregate.py` that configures
  the shared report). New model code goes into `MemGen-GR/genrec/models/<Name>/`, registered in
  `MemGen-GR/genrec/models/__init__.py`. Atomic TIGER needs no new code: the original tokenizer
  supports one token per item (`--rq_n_codebooks=1 --rq_codebook_size=-1`).

## Adding an experiment

1. Create `experiments/<name>/` with an `__init__.py`, a `config.sh` that sources
   `../common/config.sh`, and a `submit.sh` that loops over its grid and calls
   `add_train_task` (training runs) or `tasks_add` with its own `run.sh` (anything else).
   `experiments/scaling/submit.sh` is a compact example.
2. Write `aggregate.py`, reusing `common/results.py` for loading and selection.
3. Add the name to `EXPERIMENTS` in `reproduce.sh` (and to a stage of `reproduce.sh all`),
   and its expected runs to `status.py`.
4. Add a test to `tests/test_pipeline.py` for the number of runs it plans.
