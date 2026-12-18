# Paper assets

LaTeX tables and figures of our paper, built from the aggregated results in
`experiments/*/results` (CPU only, a few seconds):

```bash
bash reproduce.sh paper          # = python paper/make_paper_assets.py [--out=<folder>]
```

`tests/test_paper_assets.py` checks that the committed `tables/` are exactly what this produces.

| In the paper | File | Built from |
|---|---|---|
| Table 1 (dataset statistics) | numbers from `experiments/reproduction/results/table1.md` | `results/prep/*.json` of the reproduction |
| Table 2 (model sizes) | numbers from `experiments/scaling/results/scaling.md` | training logs of the scaling runs |
| Table 3 (reproduction vs original) | `tables/repro_table1_compare_nostd.tex` | reproduction, with Welch's t-tests and the category ratios |
| Table 4 (ensembles) | `tables/repro_table4_compare_nostd.tex` | ensemble, with paired t-tests |
| Table 5 (scaling) | `tables/ext_scaling.tex` | scaling |
| Table 6 (TIGER variants) | `tables/ext_opq_fine_nostd.tex` | opq, decoder, tuned atomic (`tuning/results/final`), reproduction |
| Figure 2 | `figures/fig5.pdf` | token_analysis |
| Figure 3 | `figures/fig6_n2.pdf` | token_analysis |

The other files are variants of these (with standard deviations, landscape, our numbers only)
and tables that did not make it into the paper. `figures.tex` has a figure environment per
figure; `preview.tex` inputs everything and compiles on its own (`pdflatex preview.tex`).
