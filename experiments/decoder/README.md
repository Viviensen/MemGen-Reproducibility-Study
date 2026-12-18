# Decoder-only TIGER (RQ3)

How much does TIGER's encoder–decoder architecture contribute to its generalization advantage?
TIGER with the T5 encoder–decoder replaced by a causal GPT-2 decoder
([MemGen-GR/genrec/models/TIGERDec](../../MemGen-GR/genrec/models/TIGERDec)): history and
generated semantic ID share one sequence `[user, history tokens, SEP, target tokens, EOS]`, the
loss covers the target tokens only, and beam search continues after SEP. Same semantic IDs,
lr, history length, beam size and epochs as the reproduction's TIGER; 8 layers, width 192,
absolute positions (4.36M non-embedding parameters vs TIGER's 4.46M).
6 datasets × 5 seeds (Office is left out: about 40 h per run).

## Run

```bash
bash reproduce.sh decoder --dry-run     # 30 runs, 2.5-10.5 h each
bash reproduce.sh decoder
bash reproduce.sh aggregate decoder
```

Settings and time limits: [config.sh](config.sh). `tests/test_models.py` checks the sequence
layout and that the model overfits a toy history with beam search recovering the targets.

## Outputs (`results/`)

`decoder.md`, `decoder_runs.csv`, `decoder_summary.csv`, `decoder_table.tex`,
`decoder_memgen.pdf` (as for [atomic](../atomic/README.md)). Our paper reports it in Table 6
(default setting: tuning changed the validation score by at most 0.0006, see
[../tuning](../tuning/README.md)).
