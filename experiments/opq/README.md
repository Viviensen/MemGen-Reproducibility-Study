# OPQ TIGER (RQ5)

Do the findings hold for non-hierarchical semantic IDs? TIGER with semantic IDs from optimized
product quantization (Faiss) instead of residual quantization
([MemGen-GR/genrec/models/TIGEROPQ](../../MemGen-GR/genrec/models/TIGEROPQ)). OPQ rotates the
embedding and quantizes equal sub-vectors with separate codebooks, so code j describes part j of
the embedding rather than refining code j − 1. Same sentence embeddings, ID length (3 × 256 codes
+ dedup token), model, lr and epochs as the reproduction's TIGER. 4 datasets (Beauty, Sports,
Yelp, Steam) × 3 seeds.

## Run

```bash
bash reproduce.sh opq --dry-run         # 12 runs, 3-10 h each
bash reproduce.sh opq
bash reproduce.sh aggregate opq
```

The first run per dataset builds the OPQ IDs (a few minutes) under a file lock, so parallel runs
share one ID file (`..._opq.sem_ids` next to TIGER's RQ IDs in the cache).

## Outputs (`results/`)

`opq.md`, `opq_runs.csv`, `opq_summary.csv`, `opq_table.tex`, `opq_memgen.pdf`. The tables put
OPQ TIGER next to SASRec, atomic TIGER and RQ TIGER on the same datasets and seeds: no shared
tokens → shared tokens without hierarchy → shared hierarchical tokens. Table 6 of our paper
(`paper/tables/ext_opq_fine_nostd.tex`) is built from these runs plus the decoder-only and
tuned atomic runs by `paper/make_paper_assets.py`.
