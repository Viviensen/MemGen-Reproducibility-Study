# Atomic TIGER (RQ4)

Does TIGER's generalization advantage disappear when semantic IDs are replaced by atomic item
IDs? TIGER with one token per item (the item ID, as SASRec uses) instead of a 4-token semantic
ID; everything else is the reproduction's TIGER (architecture, epochs, seeds). The original
TIGER tokenizer supports this (`--rq_n_codebooks=1 --rq_codebook_size=-1`), so no model code
is added. 7 datasets × 5 seeds.

## Run

```bash
bash reproduce.sh atomic --dry-run      # 35 runs, 1-9 h each
bash reproduce.sh atomic                # options: --datasets=..., --seeds=...
bash reproduce.sh aggregate atomic
```

Settings and time limits: [config.sh](config.sh). Submission and tables are shared with the
other TIGER variants ([../common/submit_variant.sh](../common/submit_variant.sh),
[../common/variant_report.py](../common/variant_report.py)).

## Outputs (`results/`)

`atomic.md` (main results, paired differences per seed with TIGER and SASRec, fine-grained
categories, parameter counts, flagged runs), `atomic_runs.csv`, `atomic_summary.csv`,
`atomic_table.tex`, `atomic_memgen.pdf`.

## Notes

- These runs use TIGER's default setting (lr 3e-3, weight decay 0.05). Atomic TIGER trains
  differently, so [../tuning](../tuning) tunes it; our paper (Table 6) reports it at the tuned
  setting (`../tuning/results/final/TIGER-atomic/`).
- Each run writes its own item-ID file (`$WORK_DIR/atomic/item_ids/<run>.json`, identical
  content), so parallel runs never read a half-written shared file.
