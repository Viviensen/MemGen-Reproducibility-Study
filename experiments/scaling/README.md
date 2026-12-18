# Scaling (RQ2)

Does the memorization–generalization trade-off persist when SASRec and TIGER have the same
size? Both models at four sizes (depth, width and feed-forward size scaled together; for TIGER
only the transformer, the semantic IDs stay the same) on Beauty, Sports, Yelp and Steam,
3 seeds. Our paper: Table 2 (sizes) and Table 5 (results).

| Size | SASRec layers / d / non-emb. params | TIGER layers (enc + dec) / d / non-emb. params |
|---|---|---|
| XS | 2 / 64 / 0.10M (original default) | 2 + 2 / 64 / 0.23M |
| S | 4 / 128 / 0.80M | 2 + 2 / 128 / 0.92M |
| M | 6 / 256 / 4.75M | 4 + 4 / 128 / 4.46M (original default) |
| L | 8 / 384 / 14.22M | 4 + 4 / 256 / 14.69M |

## Run

```bash
bash reproduce.sh scaling --phase=1 --dry-run   # seed 2024 at lr 1e-3 and 3e-3: 64 runs
bash reproduce.sh scaling --phase=1
bash reproduce.sh scaling --phase=2             # seeds 2025, 2026 at the lr chosen on seed-2024 validation
bash reproduce.sh aggregate scaling
```

Runs of the default sizes (SASRec XS, TIGER M) are copied from the reproduction instead of
retrained. The architecture per size and the time limits are in [config.sh](config.sh)
(1–5 h for SASRec, 3–24 h for TIGER).

## Outputs (`results/`)

| File | Contents |
|---|---|
| `scaling.md` | results per dataset × model × size with parameter counts and the chosen lr; TIGER − SASRec at matched sizes; flagged runs |
| `scaling_summary.csv`, `scaling_runs.csv` | mean / std per cell; one row per run (Table 5 of our paper is built from the summary by `paper/make_paper_assets.py`) |
| `scaling_{overall,memorization,generalization,gap}.pdf` | NDCG@10 against non-embedding parameters |
| `scaling_table.tex` | matched-size table |

Parameter counts are read from the training logs (`#Embedding parameters`, `#Non-embedding parameters`).
