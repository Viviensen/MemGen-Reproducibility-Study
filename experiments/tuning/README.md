# Tuning the TIGER variants

The extensions start from TIGER's default setting (lr 3e-3, weight decay 0.05). To make sure a
variant is not just badly tuned, every variant and base TIGER get the same small search:

- **phase 1:** seed 2024, lr ∈ {1e-3, 3e-3} × weight decay ∈ {0, 0.05}; the setting with the
  best validation NDCG@10 is chosen per dataset;
- **phase 2:** the remaining seeds at the chosen setting. Datasets that are not tuned
  (decoder-only Science and Music) take the setting chosen most often.

| Variant | Tuned on | Seeds |
|---|---|---|
| atomic TIGER | all 7 datasets | 5 |
| decoder-only TIGER | Beauty, Sports, Yelp, Steam (applied to 6) | 5 |
| OPQ TIGER | Beauty, Sports, Yelp, Steam | 3 |
| base TIGER | Beauty, Sports, Yelp, Steam | 5 |

Runs that already exist are reused, never retrained: the default setting comes from the
reproduction / atomic / decoder / opq runs, and base TIGER at lr 1e-3, wd 0.05, seed 2024 from
the scaling runs (TIGER M is the default TIGER).

## Run

Needs the reproduction, scaling phase 1, atomic, decoder and opq.

```bash
bash reproduce.sh tuning --phase=1 --dry-run      # options: --variants=TIGER-atomic,TIGER-opq
bash reproduce.sh tuning --phase=1
bash reproduce.sh tuning --phase=2
bash reproduce.sh aggregate tuning
```

[tuning.py](tuning.py) holds the protocol (datasets, seeds, time limits) and its two commands:
`plan` (the runs to train, read by [submit.sh](submit.sh)) and `report`.

## Outputs (`results/`)

- `tuning.md`: the seed-2024 grid per variant and dataset, the chosen settings, tuned vs default
  on test, and missing runs.
- `final/<variant>/`: the chosen run per seed laid out like the original results, with the
  variant's report recomputed on them (`atomic.md`, `atomic_runs.csv`, ...). `final/t1/` holds
  the reproduction runs with base TIGER at its tuned setting.

Outcome: for atomic TIGER the best validation setting is lr 1e-3 (weight decay 0.05) on 5 of 7
datasets (the default on Sports and Office), so our paper reports atomic TIGER from
`final/TIGER-atomic/`. Base TIGER keeps its
default everywhere; for OPQ and decoder-only TIGER the best setting is within 0.0006 validation
NDCG@10 of the default, so the paper reports their default runs.
