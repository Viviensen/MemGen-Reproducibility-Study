# Ensembles (C5)

Reruns the ensemble experiment of Ding et al. (their Table 4; Table 4 of our paper) over
5 seeds. For every dataset × seed it reuses the reproduction's trained SASRec and TIGER
(SASRec at the lr selected on validation for that seed), runs the original inference scripts on
validation and test (50 candidates per model), and runs the original grid search
(`MemGen-GR/adaptive_ensemble/grid_search.py`) for

- the **fixed-weight** ensemble: one weight α ∈ {0, 0.1, ..., 1} on SASRec per dataset;
- the **adaptive** ensemble: a per-instance weight σ(q (s_conf − τ)) from SASRec's confidence,
  q ∈ {1, 5, 9, 13}, τ ∈ {0, 0.1, ..., 0.5};

both tuned on validation NDCG@10 and reported on test. No training.

## Run

Needs the reproduction to be finished and aggregated (`results/table1_runs.csv` there gives the
learning rate per seed and leaves out collapsed runs).

```bash
bash reproduce.sh ensemble --dry-run         # 34 tasks: 7 datasets x 5 seeds, minus Office seed 2025
bash reproduce.sh ensemble
bash reproduce.sh aggregate ensemble
```

[run.sh](run.sh) is one task; time limits are in [submit.sh](submit.sh) (1 h; 2–4 h for the
larger datasets). Prediction files are large and go to `$WORK_DIR/ensemble/`.

## Outputs (`results/`)

| File | Contents |
|---|---|
| `runs/<dataset>/seed<S>.json` | test metrics of SASRec, TIGER and both ensembles, with the chosen α, q, τ |
| `table4_runs.csv` | the same, one row per dataset × seed (input of the significance tests) |
| `table4.md` | mean ± std per method next to the original, adaptive vs fixed-weight per seed |
| `table4_compare.tex`, `table4_ours.tex` | LaTeX tables; Table 4 of our paper is built from these by `paper/make_paper_assets.py`, which adds the paired t-tests |

## Notes

- The paper writes the SASRec weight as σ(−q (s_conf − τ)); the code uses σ(+q (s_conf − τ)),
  i.e. more weight on SASRec when SASRec is confident, which matches the paper's description.
  We follow the code.
- The code's default q grid is {1, 5, ..., 25}; we use the paper's {1, 5, 9, 13}.
- Changes to the original scripts (defaults unchanged): `--output_dir` for both inference
  scripts, `--cache_dir` for TIGER inference, `--out_json` for the grid search.
