# Reproduction: SASRec vs TIGER by memorization and generalization (C1, C2)

Reruns the main experiment of Ding et al. (Table 1 in arXiv v1; Table 2 in the KDD version):
SASRec and TIGER on 7 datasets, NDCG@10 broken down into memorization, generalization by type
(substitutability, symmetry, transitivity, 2nd-order symmetry) and hop distance, and
uncategorized. Ding et al. report one run; we run 5 seeds and report mean ± std.
Our paper: Table 1 (dataset statistics) and Table 3 (comparison with the original).

## Run

```bash
bash reproduce.sh reproduction --dry-run     # 7 prep jobs, then 105 training runs
bash reproduce.sh reproduction               # options: --prep-only, --datasets=..., --seeds=...
bash reproduce.sh aggregate reproduction
```

1. **Prep** ([prepare_data.py](prepare_data.py), one job per dataset): downloads and preprocesses
   the data, builds TIGER's sentence embeddings and semantic IDs (cached in `WORK_DIR`), and writes
   the category ratios and dataset statistics to `results/prep/<dataset>.json`. Doing this once
   per dataset keeps parallel training jobs from racing to write the same cache files.
2. **Train** (the original `main.py`, through `common/run_train.sh`), after all prep jobs succeeded:
   SASRec × 7 datasets × 5 seeds × lr {1e-3, 3e-3} and TIGER × 7 × 5 at lr 3e-3. The original
   trainer evaluates the best-validation checkpoint on the test set with the fine-grained
   breakdown (the same logic as `mem_gen_evaluation.py`).
3. **Aggregate** ([aggregate.py](aggregate.py)): selects SASRec's lr per seed on validation
   NDCG@10, excludes collapsed runs, and compares with the original numbers
   ([paper_table1.csv](paper_table1.csv)).

Settings are in [config.sh](config.sh) (grid, time limits) and
[../common/config.sh](../common/config.sh) (datasets, seeds, paths). Time limits per run are
the ones we used on Snellius A100s (measured H100 time x 2.5): SASRec 1 h (Steam 2 h, Office
5 h), TIGER 3 h (Beauty) to 12 h (Steam) and 40 h for Office (1.8M interactions). On slower
GPUs raise them in `RUN_TIME`, or empty it to use the defaults of 12 h (SASRec) and 48 h (TIGER).

## Outputs (`results/`)

| File | Contents |
|---|---|
| `table1.md` | headline (memorization / generalization), TIGER vs SASRec, the full table, dataset statistics |
| `table1_compare.tex`, `table1_ours.tex`, `table1_headline.tex` | LaTeX tables (Table 3 of our paper is built from `table1_compare.tex`) |
| `table1_runs.csv` | one row per model × dataset × seed at the selected lr; used by `ensemble` and `token_analysis` |
| `table1_summary.csv` | mean, std, number of seeds and the original value per cell |
| `table1_collapsed.csv` | excluded runs (TIGER, Office, seed 2025) |
| `runs/`, `prep/`, `logs/` | per-run csvs, prep outputs, training logs (on the cluster) |

## Notes

- **Deviations** from the paper's stated setup: TIGER is not tuned over {1e-3, 3e-3} but kept at
  the code's default 3e-3 (SASRec is tuned; see `../tuning` for TIGER), and training is capped at
  150 epochs as in the paper instead of the code's 300 (early stopping with patience 20 either way).
- The split is the original deterministic leave-last-out split and the semantic IDs are built once
  per dataset, so a seed changes initialisation, data order and dropout, not data or tokenization.
- **Yelp** is downloaded with `kagglehub` and needs Kaggle credentials. Compute nodes need internet
  access for the downloads; otherwise run the prep on a login node:
  `bash experiments/reproduction/run_prep.sh <prep task file> <line>`.
- wandb runs offline (`WANDB_MODE=offline`): the original trainer always logs a wandb artifact.
