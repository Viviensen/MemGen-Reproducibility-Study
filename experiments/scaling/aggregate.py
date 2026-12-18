"""Aggregate the scaling extension: memorization / generalization vs. model size.

Reads   results/runs/<model>/<size>/<dataset>/seed<S>_lr<LR>.csv
        training logs (results/logs here and in experiments/reproduction) for the exact
        parameter counts
Writes  <results_dir>/scaling_runs.csv        one row per (model, size, dataset, seed) at the selected lr
        <results_dir>/scaling_summary.csv     mean / std / n over seeds
        <results_dir>/scaling.md              tables: lr choice, results, matched sizes, collapsed runs
        <results_dir>/scaling_<metric>.pdf/png  NDCG@10 vs non-embedding parameters
        <results_dir>/scaling_gap.pdf/png     TIGER - SASRec per size
        <results_dir>/scaling_table.tex       matched-size table (LaTeX)

The learning rate is selected per (model, size, dataset) on validation NDCG@10 of the
selection seed (2024) and used for all seeds. Collapsed runs (common/results.py, as in the reproduction) are excluded from mean / std.

Usage (from the repository root): python -m experiments.scaling.aggregate [--results_dir=...] [--print_lrs]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from experiments.common import results
from experiments.common.results import COLS, flag_collapsed, fmt, parse_run_name, results_dir

MODELS = ['SASRec', 'TIGER']
SIZES = ['XS', 'S', 'M', 'L']
DATASETS = ['Beauty', 'Sports', 'Yelp', 'Steam']
DEFAULT_SIZE = {'SASRec': 'XS', 'TIGER': 'M'}
SELECT_SEED = 2024
METRICS = [('ndcg@10', 'Overall'), ('memorization', 'Memorization'), ('generalization', 'Generalization')]
COLORS = {'SASRec': '#1f77b4', 'TIGER': '#d62728'}
T1_LOGS = os.path.join(results_dir('reproduction'), 'logs')   # logs of the default sizes


def load_runs(results_dir):
    """Every finished run (all learning rates) under <results_dir>/runs/<model>/<size>/<dataset>/;
    lr is kept as written in the file name."""
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, 'runs', '*', '*', '*', 'seed*_lr*.csv'))):
        model, size, dataset = path.split(os.sep)[-4:-1]
        seed, lr = parse_run_name(path)
        run = results.read_run(path)
        if run is not None:
            rows.append({'model': model, 'size': size, 'dataset': dataset, 'seed': seed, 'lr': lr, **run})
    return pd.DataFrame(rows)


def select_lrs(runs):
    """lr with the best validation NDCG@10 on the selection seed, per (model, size, dataset)."""
    r = runs[runs.seed == SELECT_SEED]
    if r.empty:
        return {}
    best = r.loc[r.groupby(['model', 'size', 'dataset'])['best_val_ndcg@10'].idxmax()]
    return {(b.model, b.size, b.dataset): b.lr for b in best.itertuples()}   # lr as in the file name


def param_counts(model, size, dataset, seed, lr, results_dir):
    """(embedding, non-embedding) parameters from the training log of this run, if found."""
    patterns = [os.path.join(results_dir, 'logs', '**', f'{model}-{size}_{dataset}_seed{seed}_lr{lr}-*.log')]
    if size == DEFAULT_SIZE[model]:
        patterns.append(os.path.join(T1_LOGS, '**', f'{model}_{dataset}_seed{seed}_lr{lr}-*.log'))
    return results.param_counts(patterns)


def fmt_params(p):
    return '–' if pd.isna(p) else (f'{p / 1e6:.2f}M' if p >= 1e5 else f'{p / 1e3:.0f}k')


def plot_metric(summary, metric, label, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ds = [d for d in DATASETS if d in summary.dataset.unique()]
    fig, axes = plt.subplots(1, len(ds), figsize=(4.2 * len(ds), 3.3), squeeze=False)
    for ax, d in zip(axes[0], ds):
        for model in MODELS:
            s = summary[(summary.dataset == d) & (summary.model == model)].copy()
            s['order'] = s['size'].map(SIZES.index)
            s = s.sort_values('order').dropna(subset=['non_emb_params'])
            if s.empty:
                continue
            ax.errorbar(s['non_emb_params'], s[f'{metric}_mean'], yerr=s[f'{metric}_std'].fillna(0),
                        marker='o', ms=4, capsize=3, color=COLORS[model], label=model)
            for _, r in s.iterrows():
                ax.annotate(r['size'], (r['non_emb_params'], r[f'{metric}_mean']), fontsize=7,
                            textcoords='offset points', xytext=(3, 4), color=COLORS[model])
        ax.set_xscale('log'); ax.set_title(d)
        ax.set_xlabel('Non-embedding parameters'); ax.set_ylabel(f'{label} NDCG@10')
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{path}.{ext}', dpi=200)
    plt.close(fig)


def plot_gap(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ds = [d for d in DATASETS if d in summary.dataset.unique()]
    fig, axes = plt.subplots(1, len(ds), figsize=(4.2 * len(ds), 3.3), squeeze=False)
    for ax, d in zip(axes[0], ds):
        s = summary[summary.dataset == d].set_index(['model', 'size'])
        for metric, label in METRICS:
            xs, ys = [], []
            for i, size in enumerate(SIZES):
                if ('SASRec', size) in s.index and ('TIGER', size) in s.index:
                    xs.append(i); ys.append(s.loc[('TIGER', size), f'{metric}_mean'] - s.loc[('SASRec', size), f'{metric}_mean'])
            ax.plot(xs, ys, marker='o', label=label)
        ax.axhline(0, color='grey', lw=0.8)
        ax.set_xticks(range(len(SIZES)), SIZES); ax.set_title(d)
        ax.set_xlabel('Size (roughly matched parameters)'); ax.set_ylabel('TIGER − SASRec NDCG@10')
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{path}.{ext}', dpi=200)
    plt.close(fig)


def latex_table(summary):
    """Rows: dataset x size. Per metric: SASRec and TIGER (mean ± std), bold = better of the two."""
    L = ['% Generated by experiments/scaling/aggregate.py. Needs \\usepackage{booktabs,multirow,graphicx}.',
         '\\providecommand{\\std}[1]{{\\tiny$\\pm$#1}}',
         '\\begin{table}[t]', '\\centering',
         '\\caption{NDCG@10 of SASRec and TIGER at roughly matched model sizes (non-embedding parameters), '
         'mean $\\pm$ std over seeds. \\textbf{Bold}: better model per size and metric.}',
         '\\label{tab:scaling}', '\\resizebox{\\linewidth}{!}{%',
         '\\begin{tabular}{llcc' + 'cc' * len(METRICS) + '}', '\\toprule',
         ' & & \\multicolumn{2}{c}{\\textbf{Params}} & '
         + ' & '.join(f'\\multicolumn{{2}}{{c}}{{\\textbf{{{lab}}}}}' for _, lab in METRICS) + ' \\\\',
         ' '.join(f'\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}' for i in range(len(METRICS) + 1)),
         '\\textbf{Dataset} & \\textbf{Size} & SASRec & TIGER & ' + ' & '.join(['SASRec & TIGER'] * len(METRICS)) + ' \\\\',
         '\\midrule']
    s = summary.set_index(['dataset', 'model', 'size'])
    ds = [d for d in DATASETS if d in summary.dataset.unique()]
    for di, d in enumerate(ds):
        sizes = [z for z in SIZES if (d, 'SASRec', z) in s.index or (d, 'TIGER', z) in s.index]
        for j, z in enumerate(sizes):
            get = lambda m, c: s.loc[(d, m, z), c] if (d, m, z) in s.index else float('nan')
            cells = [fmt_params(get('SASRec', 'non_emb_params')), fmt_params(get('TIGER', 'non_emb_params'))]
            for metric, _ in METRICS:
                vals = {m: get(m, f'{metric}_mean') for m in MODELS}
                best = max((v for v in vals.values() if not pd.isna(v)), default=None)
                for m in MODELS:
                    v, sd = vals[m], get(m, f'{metric}_std')
                    txt = fmt(v)
                    if best is not None and v == best and not pd.isna(v):
                        txt = f'\\textbf{{{txt}}}'
                    cells.append(txt + ('' if pd.isna(sd) else f'\\std{{{fmt(sd)}}}'))
            first = f'\\multirow{{{len(sizes)}}}{{*}}{{\\textbf{{{d}}}}}' if j == 0 else ''
            L.append(f'{first} & {z} & ' + ' & '.join(cells) + ' \\\\')
        L.append('\\midrule' if di < len(ds) - 1 else '\\bottomrule')
    L += ['\\end{tabular}}', '\\end{table}', '']
    return '\n'.join(L)


def md_table(df, cols):
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    lines += ['| ' + ' | '.join(str(x) for x in row) + ' |' for row in df[cols].itertuples(index=False)]
    return lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results_dir', default=results_dir('scaling'))
    p.add_argument('--print_lrs', action='store_true', help='print model|size|dataset|lr (used by submit.sh)')
    args = p.parse_args()

    runs = load_runs(args.results_dir)
    lrs = select_lrs(runs) if not runs.empty else {}
    if args.print_lrs:
        for (m, z, d), lr in sorted(lrs.items()):
            print(f'{m}|{z}|{d}|{lr}')
        return
    if runs.empty:
        print(f'No finished runs under {args.results_dir}/runs')
        return

    # Keep the selected lr for every seed.
    keep = runs.apply(lambda r: lrs.get((r.model, r['size'], r.dataset)) == r.lr, axis=1)
    sel = runs[keep].copy()
    sel['collapsed'] = flag_collapsed(sel, by=['model', 'size', 'dataset'])
    sel['near_cap'] = sel['best_epoch'] >= 140
    params = {}
    for (m, z, d), g in sel.groupby(['model', 'size', 'dataset']):
        r = g.iloc[0]
        params[(m, z, d)] = param_counts(m, z, d, r.seed, r.lr, args.results_dir)
    sel['emb_params'] = [params[(r.model, r['size'], r.dataset)][0] for _, r in sel.iterrows()]
    sel['non_emb_params'] = [params[(r.model, r['size'], r.dataset)][1] for _, r in sel.iterrows()]
    sel.to_csv(os.path.join(args.results_dir, 'scaling_runs.csv'), index=False)

    ok = sel[~sel.collapsed]
    values = ['ndcg@10', 'recall@10'] + COLS
    g = ok.groupby(['model', 'size', 'dataset'])
    summary = g[values].mean().add_suffix('_mean').join(g[values].std(ddof=1).add_suffix('_std'))
    summary['n_seeds'] = g.size()
    summary = summary.join(g[['emb_params', 'non_emb_params', 'lr']].first()).reset_index()
    summary['size_order'] = summary['size'].map(SIZES.index)
    summary = summary.sort_values(['dataset', 'model', 'size_order']).drop(columns='size_order')
    summary.to_csv(os.path.join(args.results_dir, 'scaling_summary.csv'), index=False)

    out = ['# Scaling extension: memorization / generalization vs. model size\n',
           f'Mean ± std over seeds at the lr selected on seed {SELECT_SEED} validation NDCG@10. '
           'Collapsed runs excluded.\n', '## Results (NDCG@10)\n']
    tab = summary.copy()
    tab['params (emb / non-emb)'] = [f'{fmt_params(a)} / {fmt_params(b)}' for a, b in zip(tab.emb_params, tab.non_emb_params)]
    for metric, label in METRICS:
        tab[label] = [f'{fmt(m)} ± {fmt(s)}' for m, s in zip(tab[f'{metric}_mean'], tab[f'{metric}_std'])]
    out += md_table(tab, ['dataset', 'model', 'size', 'params (emb / non-emb)', 'lr', 'n_seeds']
                    + [lab for _, lab in METRICS]) + ['']

    out.append('## TIGER − SASRec at matched sizes\n')
    rows = []
    s = summary.set_index(['dataset', 'model', 'size'])
    for d in DATASETS:
        for z in SIZES:
            if (d, 'SASRec', z) in s.index and (d, 'TIGER', z) in s.index:
                rows.append({'dataset': d, 'size': z, **{
                    lab: f"{s.loc[(d, 'TIGER', z), f'{m}_mean'] - s.loc[(d, 'SASRec', z), f'{m}_mean']:+.4f}"
                    for m, lab in METRICS}})
    if rows:
        out += md_table(pd.DataFrame(rows), ['dataset', 'size'] + [lab for _, lab in METRICS]) + ['']

    flagged = sel[sel.collapsed | sel.near_cap]
    if not flagged.empty:
        out.append('## Flagged runs\n')
        out.append('collapsed = excluded (best val NDCG@10 < half the seed median); '
                   'near_cap = best epoch >= 140 of 150, possibly not converged.\n')
        out += md_table(flagged, ['model', 'size', 'dataset', 'seed', 'lr', 'best_epoch', 'best_val_ndcg@10',
                                  'collapsed', 'near_cap']) + ['']
    missing = [(m, z, d) for m in MODELS for z in SIZES for d in DATASETS
               if not ((summary.model == m) & (summary['size'] == z) & (summary.dataset == d)).any()]
    if missing:
        out.append('Not finished yet: ' + ', '.join(f'{m} {z} {d}' for m, z, d in missing) + '\n')

    md = os.path.join(args.results_dir, 'scaling.md')
    open(md, 'w').write('\n'.join(out))
    print('\n'.join(out))
    open(os.path.join(args.results_dir, 'scaling_table.tex'), 'w').write(latex_table(summary))
    try:
        for metric, label in METRICS:
            plot_metric(summary, metric, label, os.path.join(args.results_dir, f'scaling_{label.lower()}'))
        plot_gap(summary, os.path.join(args.results_dir, 'scaling_gap'))
    except ImportError:
        print('matplotlib not available: skipped figures (copy scaling_summary.csv and plot locally)')
    print(f'Wrote {md}, scaling_table.tex, figures and CSVs to {args.results_dir}')


if __name__ == '__main__':
    main()
