# Revisiting Memorization and Generalization in Generative Recommendation: A Reproducibility Study

Code for our reproducibility study of Ding et al., *On the Memorization and Generalization of Generative Recommendation* ([ACM DOI: 10.1145/3770855.3818148](https://doi.org/10.1145/3770855.3818148);
[original code](https://github.com/Jamesding000/MemGen-GR)). We rerun their experiments over
several seeds and extend them with model scaling, decoder-only TIGER, atomic item IDs and OPQ
semantic IDs.

## Repository structure

```
reproduce.sh       single entry point: every experiment, end to end or one at a time
experiments/       our code, one folder per experiment, each with its own README
  common/          shared settings (config.sh), SLURM helpers and the training runner
  reproduction/    SASRec vs TIGER on 7 datasets x 5 seeds
  ensemble/        fixed-weight and adaptive ensembles
  token_analysis/  token-level memorization and dilution
  scaling/         SASRec and TIGER at matched model sizes
  decoder/         decoder-only TIGER
  atomic/          TIGER with atomic item IDs
  opq/             TIGER with OPQ semantic IDs
  tuning/          learning-rate and weight-decay tuning of the TIGER variants
paper/             builds the paper's tables and figures from the results (see its README)
tests/             pytest suite (see its README)
MemGen-GR/         the original code of Ding et al., with two added models and five small patches
```

All commands are run from the repository root.

## Setup

We used Snellius (SURF) with A100 GPUs. For another SLURM cluster, edit
[experiments/common/config.sh](experiments/common/config.sh) (data/checkpoint folder `WORK_DIR`,
partition, environment).

```bash
module load 2025 Anaconda3/2025.06-1      # Snellius only
conda create -n GenRec python=3.10 -y && conda activate GenRec
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

The datasets are downloaded automatically. Yelp needs Kaggle credentials (`~/.kaggle/kaggle.json`),
and the Amazon Reviews 2023 download needs an older `datasets` version, so prepare the data first:

```bash
pip install "datasets==3.6.0" "huggingface-hub<1.0"
bash reproduce.sh reproduction --prep-only      # wait for these jobs to finish
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

## Reproducing the results

**All experiments**, submitted as SLURM jobs that start each other in order:

```bash
export RESULTS_ROOT=$PWD/rerun      # new results go to rerun/; the committed results stay untouched
bash reproduce.sh all --dry-run     # list every job without submitting
bash reproduce.sh all
```

This writes each experiment's results to `rerun/<experiment>/results` and the paper's tables and
figures to `rerun/paper`. Finished runs are skipped, so running it again only resubmits what is
missing.

**One experiment**, optionally on a subset:

```bash
bash reproduce.sh atomic --datasets=Beauty --seeds=2024
bash reproduce.sh aggregate atomic                       # tables and figures from finished runs
```

**Without a GPU**, from the committed results:

```bash
bash reproduce.sh paper     # rebuild the paper's tables and figures
bash reproduce.sh status    # list missing and collapsed runs
bash reproduce.sh test      # run the tests
```

| Experiment | Our paper | README |
|---|---|---|
| `reproduction` | Tables 1, 3 | [experiments/reproduction](experiments/reproduction/README.md) |
| `ensemble` | Table 4 | [experiments/ensemble](experiments/ensemble/README.md) |
| `token_analysis` | Figures 2, 3 | [experiments/token_analysis](experiments/token_analysis/README.md) |
| `scaling` | Tables 2, 5 | [experiments/scaling](experiments/scaling/README.md) |
| `decoder`, `atomic`, `opq`, `tuning` | Table 6 | [decoder](experiments/decoder/README.md), [atomic](experiments/atomic/README.md), [opq](experiments/opq/README.md), [tuning](experiments/tuning/README.md) |

Each experiment's README describes its settings, outputs and any deviations from the original
paper. The protocol shared by all experiments (seeds, learning rates, collapsed runs, significance
tests), and how to add a dataset, model or experiment, are in
[experiments/README.md](experiments/README.md).

## Changes to the original code

`MemGen-GR/` is the original repository; our pipelines only call its entry points. All changes
keep the original defaults (`git diff 372766d -- MemGen-GR` shows them):

- **New models:** `genrec/models/TIGERDec/` (decoder-only TIGER) and `genrec/models/TIGEROPQ/`
  (TIGER with OPQ semantic IDs), registered in `genrec/models/__init__.py`.
- **New options:** `--inference_file` in `mem_gen_evaluation.py`, `--output_dir` and
  `--cache_dir` in `adaptive_ensemble/*_inference.py`, and `--out_json` in
  `adaptive_ensemble/grid_search.py`.

## Authors and license

Amanda Jansen, Mark Broerse, Surja Sarker and Vivienne Jansen (University of Amsterdam, 2026).
The original code is by Ding et al. under the Apache License 2.0
([MemGen-GR/LICENSE](MemGen-GR/LICENSE)); our additions use the same license.
