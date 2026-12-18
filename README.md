# Revisiting Memorization and Generalization in Generative Recommendation: A Reproducibility Study

Code for our reproducibility study of Ding et al., *How Well Does Generative Recommendation
Generalize?* ([arXiv 2603.19809](https://arxiv.org/abs/2603.19809), KDD 2026 as *On the
Memorization and Generalization of Generative Recommendation*;
[original code](https://github.com/Jamesding000/MemGen-GR)).

Ding et al. split test instances into *memorization* (the item transition occurs in training)
and *generalization* instances and compare SASRec (item IDs) with TIGER (generative retrieval
over semantic IDs). We rerun their experiments over several seeds with significance tests
(RQ1) and extend them in four directions (RQ2–RQ5).

| | Question | Experiment |
|---|---|---|
| C1 | SASRec memorizes better, TIGER generalizes better | `reproduction` |
| C2 | Both degrade with hop distance; TIGER degrades more slowly | `reproduction` |
| C3 | TIGER's item-level generalization largely reduces to memorizing semantic-ID prefixes | `token_analysis` |
| C4 | Shared prefixes dilute item-level memorization | `token_analysis` |
| C5 | A memorization-aware adaptive ensemble beats both models and a fixed-weight ensemble | `ensemble` |
| RQ1 | Do C1–C5 reproduce, and are they significant over seeds? | all of the above, 5 seeds |
| RQ2 | Does the trade-off persist when SASRec and TIGER are matched in size? | `scaling` |
| RQ3 | How much does TIGER's encoder–decoder architecture contribute? | `decoder` |
| RQ4 | Does TIGER's advantage disappear with atomic item IDs? | `atomic`, `tuning` |
| RQ5 | Do the findings hold for non-hierarchical (OPQ) semantic IDs? | `opq` |

## Repository layout

```
reproduce.sh            single entry point: every experiment, end to end or one at a time
experiments/            our pipelines, one folder per experiment (see experiments/README.md)
  common/               shared settings (config.sh), SLURM helpers, the training runner, result loading
  reproduction/         SASRec + TIGER on 7 datasets x 5 seeds          (C1, C2)
  ensemble/             fixed-weight and adaptive ensembles               (C5)
  token_analysis/       prefix transition counts, dilution               (C3, C4)
  scaling/              SASRec and TIGER at four sizes                    (RQ2)
  decoder/              decoder-only TIGER                                (RQ3)
  atomic/               TIGER with atomic item IDs                        (RQ4)
  opq/                  TIGER with OPQ semantic IDs                       (RQ5)
  tuning/               lr x weight-decay tuning of the TIGER variants   (RQ3-RQ5)
  status.py             lists missing and collapsed runs
  */results/            outputs: aggregated tables and figures (committed), per-run files
paper/                  make_paper_assets.py and the LaTeX tables / figures of the paper (see paper/README.md)
tests/                  pytest suite (CPU, about a minute)
MemGen-GR/              the original code of Ding et al. (training, evaluation, analysis), with
                        two added models and five small patches (see "Changes to the original code")
```

Every command below is run from the repository root.

## Setup

We ran everything on Snellius (SURF) with A100 GPUs; any SLURM cluster works after editing
[experiments/common/config.sh](experiments/common/config.sh) (`WORK_DIR` for data and
checkpoints, partition, account, `activate_env`).

```bash
module load 2025 Anaconda3/2025.06-1            # Snellius; any Python 3.10 environment works
conda create -n GenRec python=3.10 -y && conda activate GenRec
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

`requirements.txt` adds the packages the original code imports but does not list
(sentence-transformers, kagglehub, faiss-cpu) and those of our scripts (matplotlib, pytest).

**Data** is downloaded by the first stage (Amazon Reviews 2014/2023 from the original sources and
the Hugging Face Hub, Steam, Yelp via Kaggle). Yelp needs Kaggle credentials
(`~/.kaggle/kaggle.json`). The Amazon Reviews 2023 download needs `datasets<4`, which in turn
breaks training, so data preparation uses a temporary downgrade:

```bash
pip install "datasets==3.6.0" "huggingface-hub<1.0"
bash reproduce.sh reproduction --prep-only      # one job per dataset; wait for them to finish
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

## Running

**Without a GPU** (checks and tables from the committed results):

```bash
bash reproduce.sh test          # test suite: selection rules, SLURM pipeline with a fake sbatch, models
bash reproduce.sh paper         # paper/tables and paper/figures from experiments/*/results
bash reproduce.sh status        # which runs exist, which collapsed
```

**Everything, end to end, from scratch:**

```bash
export RESULTS_ROOT=$PWD/rerun      # a new results folder; the committed results stay as they are
bash reproduce.sh all --dry-run     # every job of every stage, nothing submitted
bash reproduce.sh all
```

With `RESULTS_ROOT` set, every experiment writes to `rerun/<name>/results` and the paper assets
go to `rerun/paper`, so they can be compared with the committed `experiments/*/results` and
`paper/`. Without it, `all` writes into `experiments/*/results`, where the committed per-seed
ensemble results count as finished and would not be recomputed.

`all` runs five stages: (1) reproduction; (2) its aggregation, then ensemble, token analysis,
scaling phase 1, decoder, atomic and OPQ; (3) scaling phase 2 and tuning phase 1;
(4) tuning phase 2; (5) aggregation of everything, the paper assets and a status report.
After submitting a stage it submits a short CPU job that starts the next stage once those jobs
have ended, so nothing has to run on the login node. Finished runs are skipped, so rerunning
`all` (or any experiment) only submits what is missing.

**One experiment:**

```bash
bash reproduce.sh atomic --dry-run                          # what would be submitted
bash reproduce.sh atomic --datasets=Beauty --seeds=2024     # a subset
bash reproduce.sh aggregate atomic                          # tables and figure from finished runs
```

| Experiment | Needs | Runs | Paper (ours) | Original paper | Main outputs (`experiments/<name>/results/`) |
|---|---|---|---|---|---|
| `reproduction` | – | 7 prep + 105 | Tables 1, 3 | Tables 1, 2 | `table1.md`, `table1_compare.tex`, `table1_runs.csv` |
| `ensemble` | reproduction | 34 | Table 4 | Table 4 | `table4.md`, `table4_compare.tex`, `table4_runs.csv` |
| `token_analysis` | reproduction | 14 | Figures 2, 3 | Figures 5, 6 | `fig56.md`, `fig5.pdf`, `fig6_n2.pdf` |
| `scaling --phase=1`, then `--phase=2` | reproduction | 128, default sizes reused | Tables 2, 5 | – | `scaling.md`, `scaling_summary.csv` |
| `decoder` | reproduction | 30 | Table 6 | – | `decoder.md`, `decoder_runs.csv` |
| `atomic` | reproduction | 35 | Table 6 | – | `atomic.md`, `atomic_runs.csv` |
| `opq` | reproduction | 12 | Table 6 | – | `opq.md`, `opq_runs.csv` |
| `tuning --phase=1`, then `--phase=2` | all of the above | see [tuning](experiments/tuning/README.md) | Table 6 | – | `tuning.md`, `final/<variant>/` |

Each experiment folder has a README with its settings, run times and outputs. Results files:

- `results/runs/` one csv per training run (the trainer's validation and test metrics),
  `results/logs/` the training logs, `results/slurm/` the SLURM output. These live on the
  cluster; with `runs/` present, `bash reproduce.sh aggregate` rebuilds every table without a GPU.
- `results/*.md|csv|tex|pdf` the aggregated results, committed here. `paper/make_paper_assets.py`
  builds the paper's tables and figures from these files only, and
  `tests/test_paper_assets.py` checks that the committed `paper/tables` match them exactly.

## Experimental protocol and deviations

Shared by all experiments unless their README says otherwise:

- **Seeds.** Ding et al. report one run. We use 5 seeds (2024–2028) for the reproduction,
  atomic and decoder-only TIGER, and 3 (2024–2026) for scaling and OPQ, and report mean ± std.
  The extension table of our paper (Table 6) restricts every model to the OPQ datasets and seeds.
  The data split and the semantic IDs are fixed per dataset, so a seed changes initialisation,
  data order and dropout only.
- **Training.** The original code's defaults (SASRec: 2 layers, d = 64; TIGER: T5 with 4 + 4
  layers, d = 128, RQ semantic IDs of 3 x 256 codes + 1 dedup token, beam size 50), at most
  150 epochs as in the paper (the code's default is 300), early stopping with patience 20.
- **Learning rate.** The paper tunes both models over {1e-3, 3e-3}. SASRec is tuned per seed on
  validation NDCG@10; TIGER keeps the code's default 3e-3. The extensions use TIGER's setting;
  [tuning](experiments/tuning/README.md) tunes lr and weight decay for every TIGER variant and
  base TIGER, and atomic TIGER is reported at its tuned setting.
- **Collapsed runs.** A run whose best validation NDCG@10 is below half the median of its seeds
  never left the initial plateau. It is reported and excluded from means
  (one case: TIGER on Office, seed 2025).
- **Significance.** One-sided Welch's t-tests over seeds between models; paired t-tests (by seed)
  between ensemble methods ([paper/make_paper_assets.py](paper/make_paper_assets.py)).
- Choices where the original paper is silent or differs from its code (the ensemble weighting,
  the prefix length of its Figure 6, ...) are listed in the README of the experiment concerned.

## Changes to the original code

`MemGen-GR/` is the original repository at the commit we started from. Our pipelines only call
its entry points (`main.py`, `mem_gen_evaluation.py`, `adaptive_ensemble/*`, `analysis/*`). We
added two models through its model registry and made five small changes; defaults are
unchanged, so the original commands behave as before. `git diff 372766d -- MemGen-GR` shows
every change.

| File | Change | Why |
|---|---|---|
| `genrec/models/TIGERDec/` (new) | decoder-only TIGER: a causal GPT-2 over `[user, history, SEP, target]` | RQ3 |
| `genrec/models/TIGEROPQ/` (new) | TIGER with OPQ semantic IDs (Faiss), same embeddings and ID length | RQ5 |
| `genrec/models/__init__.py` | registers the two models | the registry loads models by name |
| `mem_gen_evaluation.py` | `--inference_file=<path>` | one per-user inference file per seed |
| `adaptive_ensemble/sasrec_inference.py`, `tiger_inference.py` | `--output_dir`; `--cache_dir` for TIGER | outputs on scratch, per seed |
| `adaptive_ensemble/grid_search.py` | `--out_json` | machine-readable results for aggregation |

Atomic TIGER needs no new code: the original TIGER tokenizer supports one token per item
(`--rq_n_codebooks=1 --rq_codebook_size=-1`).

## Extending

- **Another dataset** supported by the original code: add a line to `DATASETS` in
  [experiments/common/config.sh](experiments/common/config.sh), then pass `--datasets=<name>`
  to any experiment.
- **Another TIGER variant:** add its `main.py` arguments to `VARIANT_MODEL_ARGS` in the same file
  and copy `experiments/opq/` (a `config.sh`, a two-line `submit.sh` and an `aggregate.py` that
  configures the shared report). New model code goes into `MemGen-GR/genrec/models/<Name>/`,
  registered in `genrec/models/__init__.py`.
- **Another experiment:** see [experiments/README.md](experiments/README.md).

## Tests

`bash reproduce.sh test` (or `pytest`) runs in about a minute on a CPU:

- `test_results.py`, `test_tuning.py`, `test_variant_report.py`: run loading, per-seed lr selection,
  the collapse rule, the tuning choices and run reuse, the shared extension report.
- `test_pipeline.py`: the SLURM pipeline with a fake `sbatch` and a fake `main.py`: number of
  runs per experiment, skipping finished runs, the exact training command, job dependencies and
  the stage chain of `reproduce.sh all`.
- `test_models.py`: decoder-only TIGER (sequence layout; it overfits a toy history and beam search
  recovers the targets), OPQ codes, registration of both models. Skipped without the training stack.
- `test_paper_assets.py`: the committed paper tables are rebuilt exactly from the committed results.

## Authors and license

Amanda Jansen, Mark Broerse, Surja Sarker and Vivienne Jansen (University of Amsterdam, IR2 2026).
The original code in `MemGen-GR/` is by Ding et al. under the Apache License 2.0
([MemGen-GR/LICENSE](MemGen-GR/LICENSE)); our additions are released under the same license.
