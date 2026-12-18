# Tests

`bash reproduce.sh test` (or `pytest` from the repository root) runs in about a minute on a CPU.

- `test_results.py`, `test_tuning.py`, `test_variant_report.py`: loading runs, per-seed lr
  selection, the collapse rule, the tuning choices and run reuse, the shared extension report.
- `test_pipeline.py`: the SLURM pipeline with a fake `sbatch` and a fake `main.py`: number of runs
  per experiment, skipping finished runs, the exact training command, job dependencies and the
  stage chain of `reproduce.sh all`.
- `test_models.py`: decoder-only TIGER (sequence layout; it overfits a toy history and beam search
  recovers the targets), OPQ codes, registration of both models. Skipped without the training stack.
- `test_paper_assets.py`: the committed paper tables are rebuilt exactly from the committed
  results, also when `RESULTS_ROOT` points elsewhere.
