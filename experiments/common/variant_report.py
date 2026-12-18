"""Report for one TIGER variant (atomic, decoder-only, OPQ) next to SASRec and TIGER from
the reproduction. Used by experiments/{atomic,decoder,opq}/aggregate.py and, on the tuned
runs, by experiments/tuning/tuning.py.

Reads   <results_dir>/runs/<variant>/<dataset>/seed<S>_lr<LR>.csv     the variant's runs
        <t1_results_dir>/runs/{SASRec,TIGER}/<dataset>/seed<S>_lr<LR>.csv
        training logs under <dir>/logs/ (parameter counts)
Writes  (in <results_dir>, file prefix = Variant.name)
        <name>_runs.csv       one row per (model, dataset, seed), collapsed runs flagged
        <name>_summary.csv    mean / std / n per (model, dataset) for every metric
        <name>.md             overall / memorization / generalization, paired differences,
                              fine-grained categories, parameter counts, flagged runs
        <name>_table.tex      main table
        <name>_memgen.{pdf,png}  memorization and generalization NDCG@10 per dataset

The reproduction runs go through the same lr selection and collapse rule as
experiments/reproduction/aggregate.py, so the SASRec and TIGER rows equal Table 1.
"""
import argparse
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from experiments.common.results import (COLS, DATASETS, HEADERS, SEEDS, flag_collapsed, fmt, load_runs,
                                        param_counts, results_dir)

MAIN = [('ndcg@10', 'N@10'), ('recall@10', 'R@10'), ('memorization', 'Mem.'), ('generalization', 'Gen.')]
NEAR_CAP_EPOCH = 140   # best epoch this close to the 150-epoch cap: may not have converged


@dataclass
class Variant:
    """What to compare and how to label it.

    variant      model name in the result paths (runs/<variant>/...), e.g. 'TIGER-atomic'
    name         output file prefix
    label, color for tables and the figure
    datasets, seeds  restrict every model to these
    extra        other variants in the same tables: {model: (label, color, results_dir)}
    models       row order (default: SASRec, TIGER, extra..., variant)
    tiger_label  label of the reproduction's TIGER
    """
    variant: str
    name: str
    label: str
    color: str
    title: str
    desc: str
    datasets: list = field(default_factory=lambda: list(DATASETS))
    seeds: list = field(default_factory=lambda: list(SEEDS))
    extra: dict = field(default_factory=dict)
    models: list = None
    tiger_label: str = 'TIGER (semantic ID)'

    def __post_init__(self):
        self.models = self.models or ['SASRec', 'TIGER', *self.extra, self.variant]
        self.labels = {'SASRec': 'SASRec', 'TIGER': self.tiger_label, self.variant: self.label,
                       **{m: lab for m, (lab, _, _) in self.extra.items()}}
        self.colors = {'SASRec': '#1f77b4', 'TIGER': '#d62728', self.variant: self.color,
                       **{m: col for m, (_, col, _) in self.extra.items()}}


def pm(m, s, d=4):
    return fmt(m, d) if pd.isna(s) else f'{fmt(m, d)} ± {fmt(s, d)}'


def load_all(v, results_dir, t1_dir):
    runs = pd.concat([load_runs(t1_dir), load_runs(results_dir),
                      *[load_runs(d) for _, _, d in v.extra.values()]], ignore_index=True)
    if runs.empty:
        return runs
    runs = runs[runs.model.isin(v.models) & runs.dataset.isin(v.datasets) & runs.seed.isin(v.seeds)].copy()
    if runs.empty:
        return runs.reset_index(drop=True)
    runs['collapsed'] = flag_collapsed(runs)
    runs['near_cap'] = runs['best_epoch'] >= NEAR_CAP_EPOCH
    return runs.sort_values(['dataset', 'model', 'seed']).reset_index(drop=True)


def run_params(v, r, results_dir, t1_dir):
    """(embedding, non-embedding) parameters of one run, from its training log."""
    if r.model == v.variant:
        d = results_dir
    elif r.model in v.extra:
        d = v.extra[r.model][2]
    else:
        d = t1_dir
    return param_counts([os.path.join(d, 'logs', '**', f'{r.model}_{r.dataset}_seed{r.seed}_lr{r.lr:g}-*.log')])


def summarize(ok):
    metrics = [m for m, _ in MAIN[:2]] + COLS
    g = ok.groupby(['model', 'dataset'])
    s = g[metrics].agg(['mean', 'std'])
    s.columns = [f'{m}_{a}' for m, a in s.columns]
    s['n'] = g.size()
    return s.reset_index()


def paired(ok, a, b, metric):
    """Mean and std over seeds of (a - b) for seeds where both models have a usable run."""
    out = {}
    for ds in DATASETS:
        x = ok[(ok.model == a) & (ok.dataset == ds)].set_index('seed')[metric]
        y = ok[(ok.model == b) & (ok.dataset == ds)].set_index('seed')[metric]
        d = (x - y).dropna()
        out[ds] = (d.mean() if len(d) else np.nan, d.std() if len(d) > 1 else np.nan,
                   int((d > 0).sum()), len(d))
    return out


def plot(v, summary, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ds = [d for d in DATASETS if d in set(summary.dataset)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), constrained_layout=True)
    w = 0.8 / len(v.models)
    for ax, (metric, title) in zip(axes, [('memorization', 'Memorization'), ('generalization', 'Generalization')]):
        for i, m in enumerate(v.models):
            r = summary[summary.model == m].set_index('dataset').reindex(ds)
            ax.bar(np.arange(len(ds)) + (i - (len(v.models) - 1) / 2) * w, r[f'{metric}_mean'], w,
                   yerr=r[f'{metric}_std'], capsize=2, color=v.colors[m], label=v.labels[m])
        ax.set_xticks(np.arange(len(ds)), ds)
        ax.set_title(title)
        ax.set_ylabel('NDCG@10')
        ax.grid(axis='y', alpha=0.3)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='outside upper center', ncol=len(v.models), fontsize=9, frameon=False)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out_dir, f'{v.name}_memgen.{ext}'), dpi=200)
    plt.close(fig)


def write_report(v, results_dir, t1_results_dir, verbose=True):
    """Build all outputs for variant v; returns the path of the markdown report (None if no runs)."""
    out = results_dir
    L = v.labels
    runs = load_all(v, out, t1_results_dir)
    if runs.empty or not (runs.model == v.variant).any():
        print(f'No finished runs under {out}/runs/{v.variant}')
        return None
    runs[['emb_params', 'nonemb_params']] = [run_params(v, r, out, t1_results_dir) for r in runs.itertuples()]
    runs.to_csv(os.path.join(out, f'{v.name}_runs.csv'), index=False)
    ok = runs[~runs.collapsed]
    summary = summarize(ok)
    summary.to_csv(os.path.join(out, f'{v.name}_summary.csv'), index=False)
    S = summary.set_index(['model', 'dataset'])
    ds_list = [d for d in DATASETS if ((ok.model == v.variant) & (ok.dataset == d)).any()]

    md = [f'# {v.title}', '',
          v.desc + ' Mean ± std over seeds (test NDCG@10 unless noted); collapsed runs excluded.', '',
          '## Main results', '',
          '| Dataset | Model | n | ' + ' | '.join(h for _, h in MAIN) + ' |',
          '|---|---|---|' + '---|' * len(MAIN)]
    tex = [r'\begin{tabular}{ll' + 'c' * len(MAIN) + '}', r'\toprule',
           'Dataset & Model & ' + ' & '.join(h for _, h in MAIN) + r' \\', r'\midrule']
    for ds in ds_list:
        for i, m in enumerate(v.models):
            if (m, ds) not in S.index:
                continue
            r = S.loc[(m, ds)]
            cells = [pm(r[f'{k}_mean'], r[f'{k}_std']) for k, _ in MAIN]
            md.append(f'| {ds if i == 0 else ""} | {L[m]} | {int(r.n)} | ' + ' | '.join(cells) + ' |')
            best = {k: max(S.loc[(mm, ds)][f'{k}_mean'] for mm in v.models if (mm, ds) in S.index) for k, _ in MAIN}
            tcells = [(r'\textbf{%s}' if r[f'{k}_mean'] == best[k] else '%s') %
                      pm(r[f'{k}_mean'], r[f'{k}_std']).replace('±', r'$\pm$') for k, _ in MAIN]
            tex.append(f'{ds if i == 0 else ""} & {L[m]} & ' + ' & '.join(tcells) + r' \\')
        tex.append(r'\midrule' if ds != ds_list[-1] else r'\bottomrule')
    tex.append(r'\end{tabular}')

    md += ['', '## Paired differences (same seed)', '',
           'Mean ± std over seeds of the difference; "wins" = seeds where the first model is higher.', '']
    for a, b in [(v.variant, 'TIGER'), (v.variant, 'SASRec')] + [(v.variant, m) for m in v.extra]:
        md += [f'### {L[a]} − {L[b]}', '', '| Dataset | ' + ' | '.join(h for _, h in MAIN) + ' |',
               '|---|' + '---|' * len(MAIN)]
        diffs = {k: paired(ok, a, b, k) for k, _ in MAIN}
        for ds in ds_list:
            cells = []
            for k, _ in MAIN:
                mu, sd, wins, n = diffs[k][ds]
                cells.append('–' if n == 0 else f'{pm(mu, sd)} ({wins}/{n})')
            md.append(f'| {ds} | ' + ' | '.join(cells) + ' |')
        md.append('')

    md += ['## Fine-grained categories (mean over seeds)', '',
           '| Dataset | Model | ' + ' | '.join(HEADERS) + ' |', '|---|---|' + '---|' * len(HEADERS)]
    for ds in ds_list:
        for i, m in enumerate(v.models):
            if (m, ds) in S.index:
                r = S.loc[(m, ds)]
                md.append(f'| {ds if i == 0 else ""} | {L[m]} | ' +
                          ' | '.join(fmt(r[f'{c}_mean']) for c in COLS) + ' |')

    pc = ok.groupby(['model', 'dataset'])[['emb_params', 'nonemb_params']].first()
    md += ['', '## Parameters (from the training logs)', '',
           '| Dataset | Model | Embedding | Non-embedding |', '|---|---|---|---|']
    for ds in ds_list:
        for m in v.models:
            if (m, ds) in pc.index:
                e, n = pc.loc[(m, ds)]
                md.append(f'| {ds} | {L[m]} | ' +
                          ' | '.join('–' if pd.isna(x) else f'{x / 1e6:.2f}M' for x in (e, n)) + ' |')

    flagged = runs[(runs.model == v.variant) & (runs.collapsed | runs.near_cap)]
    md += ['', f'## Flagged {L[v.variant]} runs', '']
    if flagged.empty:
        md.append('None.')
    for _, r in flagged.iterrows():
        why = 'collapsed (excluded)' if r.collapsed else f'best epoch {r.best_epoch} near the 150 cap'
        md.append(f'- {r.dataset} seed {r.seed}: {why}, best val NDCG@10 {fmt(r["best_val_ndcg@10"])}')
    missing = [f'{d} seed {s}' for d in v.datasets for s in v.seeds
               if not ((runs.model == v.variant) & (runs.dataset == d) & (runs.seed == s)).any()]
    if missing:
        md += ['', f'Unfinished {L[v.variant]} runs ({len(missing)}): ' + ', '.join(missing)]

    md_path = os.path.join(out, f'{v.name}.md')
    open(md_path, 'w').write('\n'.join(md) + '\n')
    open(os.path.join(out, f'{v.name}_table.tex'), 'w').write('\n'.join(tex) + '\n')
    plot(v, summary, out)
    if verbose:
        print('\n'.join(md))
        print(f'\nWrote {v.name}.md, {v.name}_table.tex, {v.name}_summary.csv, {v.name}_runs.csv, '
              f'{v.name}_memgen.pdf to {out}')
    return md_path


def main(v, experiment):
    """Command line of experiments/<experiment>/aggregate.py."""
    p = argparse.ArgumentParser(description=f'Aggregate the {v.variant} runs.')
    p.add_argument('--results_dir', default=results_dir(experiment))
    p.add_argument('--t1_results_dir', default=results_dir('reproduction'))
    args = p.parse_args()
    write_report(v, args.results_dir, args.t1_results_dir)
