# Token-level analysis (C3, C4)

Reruns Section 4.3 of Ding et al. (their Figures 5 and 6; Figures 2 and 3 of our paper) over
5 seeds, with the reproduction's checkpoints (inference only).

| Original figure | Ours | Datasets | Shows |
|---|---|---|---|
| 5 | Figure 2 | Beauty, Office | NDCG@10 of TIGER and SASRec on item-generalization instances, binned by how often the semantic-ID prefix transition occurs in training (prefix length n = 1, 2, 3; hops k ≤ 4) — C3 |
| 6 | Figure 3 | Sports, Beauty, Office | TIGER − SASRec NDCG@10 on memorization instances, by item transition probability φ × prefix transition probability ψ (4 × 4 quantile bins) — C4 |

## Run

Needs the reproduction to be finished and aggregated.

```bash
bash reproduce.sh token_analysis --dry-run   # 14 tasks: 3 datasets x 5 seeds, minus Office seed 2025
bash reproduce.sh token_analysis
bash reproduce.sh aggregate token_analysis   # averages over seeds and plots
```

Each task ([run.sh](run.sh)) writes per-user test predictions of both models with
`MemGen-GR/mem_gen_evaluation.py --save_inference` (to `$WORK_DIR/token_analysis/`) and runs
[analyze.py](analyze.py) on them. [aggregate.py](aggregate.py) averages the bins over seeds
and draws the figures; without per-seed files it re-plots from an existing `fig56.md`.

## Outputs (`results/`)

| File | Contents |
|---|---|
| `runs/<dataset>/seed<S>_fig5.csv`, `_fig6.csv`, `_summary.json` | binned numbers per seed; overall NDCG@10 as a check against the reproduction |
| `fig56.md` | all binned numbers, mean ± std over seeds |
| `fig5.pdf` | Figure 2 of our paper |
| `fig6_n2.pdf` (and `fig6_n1.pdf`) | Figure 3 of our paper (ψ at prefix length 2; length 1 for comparison) |

## Notes

- The original `analysis/performance_analysis.py` reads two inputs that no released script
  creates (`token_mem_<ds>_<split>_df_clean.csv` and `_meta.json`) and only prints its tables.
  `analyze.py` builds that input from the per-user inference files and reuses the original
  counting functions and binning rules.
- Not stated in the paper: the prefix length n used for ψ in its Figure 6. n = 3 is the full
  semantic ID (ψ ≈ φ), so we compute n = 1 and n = 2 and show n = 2.
- Bins depend only on training-data counts, so they are the same for every seed.
- Change to the original code: `mem_gen_evaluation.py --inference_file=<path>`, to write one file per seed.
