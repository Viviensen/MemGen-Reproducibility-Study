"""Aggregate the multi-seed runs into Table 1 (mean ± std over seeds) and compare
against the paper.

Reads   results/runs/<model>/<dataset>/seed<S>_lr<LR>.csv  (trainer eval logs)
        results/prep/<dataset>.json                         (ratios + dataset stats)
        paper_table1.csv                                    (the original paper's Table 1)
Writes  results/table1_runs.csv       one row per (model, dataset, seed) after lr selection
        results/table1_collapsed.csv  runs excluded by the collapse rule (common/results.py)
        results/table1_summary.csv    mean / std / n per cell, plus the paper value
        results/table1.md             paper-style tables
        results/table1*.tex           LaTeX tables (copied to paper/tables by paper/make_paper_assets.py)

Usage (from the repository root): python -m experiments.reproduction.aggregate [--results_dir=...]
"""
import argparse
import glob
import json
import os

import pandas as pd

from experiments.common.results import (COLLAPSE_FRAC, COLS, DATASETS, HEADERS, flag_collapsed, fmt,
                                        load_runs, results_dir)

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ['SASRec', 'TIGER']

# Paper Table 2 (dataset statistics)
PAPER_STATS = {
    'Sports': (35599, 18358, 296337, 8.32), 'Beauty': (22364, 12102, 198502, 8.88),
    'Science': (50986, 25849, 412947, 8.10), 'Music': (57440, 24588, 511836, 8.91),
    'Office': (223309, 77552, 1800878, 8.06), 'Steam': (47762, 10972, 599620, 12.55),
    'Yelp': (30432, 20034, 316354, 10.40),
}


def load_paper():
    paper = pd.read_csv(os.path.join(HERE, 'paper_table1.csv'))
    return paper.set_index(['dataset', 'row'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', default=results_dir('reproduction'))
    parser.add_argument('--keep_collapsed', action='store_true',
                        help='include runs that never trained (see COLLAPSE_FRAC) in mean/std')
    args = parser.parse_args()

    runs = load_runs(args.results_dir)
    collapsed = pd.DataFrame()
    if not runs.empty:
        mask = flag_collapsed(runs)
        collapsed = runs[mask]
        if not collapsed.empty:
            collapsed.to_csv(os.path.join(args.results_dir, 'table1_collapsed.csv'), index=False)
            print(f'Collapsed runs (best val NDCG@10 < {COLLAPSE_FRAC} x seed median), '
                  + ('kept' if args.keep_collapsed else 'excluded from mean/std') + ':')
            print(collapsed[['model', 'dataset', 'seed', 'best_epoch', 'best_val_ndcg@10']].to_string(index=False), '\n')
            if not args.keep_collapsed:
                runs = runs[~mask].reset_index(drop=True)
    paper = load_paper()
    prep = {}
    for path in glob.glob(os.path.join(args.results_dir, 'prep', '*.json')):
        d = json.load(open(path))
        prep[d['name']] = d
    if runs.empty and not prep:
        print(f'No finished runs or prep results under {args.results_dir}')
        return

    if runs.empty:
        # Prep-only: still report the seed-independent Ratio rows and dataset stats.
        print(f'No finished runs under {args.results_dir}/runs; reporting prep results only.\n')
        runs = pd.DataFrame(columns=['dataset', 'model'] + COLS + ['ndcg@10'])
    else:
        runs.to_csv(os.path.join(args.results_dir, 'table1_runs.csv'), index=False)

    grouped = runs.groupby(['dataset', 'model'])
    mean, std, n = grouped[COLS + ['ndcg@10']].mean(), grouped[COLS + ['ndcg@10']].std(ddof=1), grouped.size()

    summary = []
    for (dataset, model), m in mean.iterrows():
        for c in COLS + ['ndcg@10']:
            p = paper.loc[(dataset, model), c] if c in COLS and (dataset, model) in paper.index else float('nan')
            summary.append({'dataset': dataset, 'model': model, 'column': c, 'mean': m[c],
                            'std': std.loc[(dataset, model), c], 'n_seeds': n[(dataset, model)], 'paper': p})
    if summary:
        pd.DataFrame(summary).to_csv(os.path.join(args.results_dir, 'table1_summary.csv'), index=False)

    out = []
    out.append('# Table 1 reproduction: NDCG@10 by memorization / generalization category\n')
    out.append('Ours = mean ± std over seeds (n = number of seeds); Paper = value reported in Table 1. '
               'Ratio = % of test instances in each category (seed-independent).\n')
    out.append('Seeds per cell: ' + ', '.join(f'{d}/{m}: {k}' for (d, m), k in n.items()) + '\n')
    if not collapsed.empty:
        out.append(('Included' if args.keep_collapsed else 'Excluded') + ' collapsed runs (never left the initial '
                   'plateau; best val NDCG@10 < half the seed median): '
                   + ', '.join(f'{r.model} {r.dataset} seed {r.seed} (best epoch {r.best_epoch})'
                               for r in collapsed.itertuples()) + '\n')

    # Headline: Mem / Gen.All, and TIGER-vs-SASRec relative difference
    out.append('## Headline: memorization vs generalization\n')
    out.append('| Dataset | Model | Mem. (ours) | Mem. (paper) | Gen. All (ours) | Gen. All (paper) | Overall N@10 (ours) |')
    out.append('|---|---|---|---|---|---|---|')
    for d in DATASETS:
        for mdl in MODELS:
            if (d, mdl) not in mean.index:
                continue
            row = [d, mdl]
            for c in ('memorization', 'generalization'):
                row += [f'{fmt(mean.loc[(d, mdl), c])} ± {fmt(std.loc[(d, mdl), c])}', fmt(paper.loc[(d, mdl), c])]
            row.append(f'{fmt(mean.loc[(d, mdl), "ndcg@10"])} ± {fmt(std.loc[(d, mdl), "ndcg@10"])}')
            out.append('| ' + ' | '.join(row) + ' |')
    out.append('')

    out.append('## TIGER relative to SASRec (the paper\'s "SASRec memorizes, TIGER generalizes" claim)\n')
    out.append('| Dataset | Mem. Δ ours | Mem. Δ paper | Gen. Δ ours | Gen. Δ paper |')
    out.append('|---|---|---|---|---|')
    for d in DATASETS:
        if (d, 'SASRec') not in mean.index or (d, 'TIGER') not in mean.index:
            continue
        row = [d]
        for c in ('memorization', 'generalization'):
            ours = mean.loc[(d, 'TIGER'), c] / mean.loc[(d, 'SASRec'), c] - 1
            theirs = paper.loc[(d, 'TIGER'), c] / paper.loc[(d, 'SASRec'), c] - 1
            row += [f'{ours:+.1%}', f'{theirs:+.1%}']
        out.append('| ' + ' | '.join(row) + ' |')
    out.append('')

    # Full table, one block per dataset
    out.append('## Full Table 1\n')
    out.append('| Dataset | Row | ' + ' | '.join(HEADERS) + ' |')
    out.append('|---|---|' + '---|' * len(HEADERS))
    for d in DATASETS:
        if d in prep:
            out.append(f'| {d} | Ratio (ours) | ' + ' | '.join(f'{100 * prep[d]["ratios"][c]:.1f}' for c in COLS) + ' |')
        out.append(f'| {d} | Ratio (paper) | ' + ' | '.join(f'{paper.loc[(d, "Ratio"), c]:.1f}' for c in COLS) + ' |')
        for mdl in MODELS:
            if (d, mdl) in mean.index:
                out.append(f'| {d} | {mdl} (ours, n={n[(d, mdl)]}) | ' + ' | '.join(
                    f'{fmt(mean.loc[(d, mdl), c])}±{fmt(std.loc[(d, mdl), c])}' for c in COLS) + ' |')
            out.append(f'| {d} | {mdl} (paper) | ' + ' | '.join(fmt(paper.loc[(d, mdl), c]) for c in COLS) + ' |')
    out.append('')

    if prep:
        out.append('## Dataset statistics (paper Table 2) as produced by the preprocessing\n')
        out.append('| Dataset | Users | Items | Interactions | Sparsity | AvgLen | Paper (U / I / Inter / AvgLen) |')
        out.append('|---|---|---|---|---|---|---|')
        for d in DATASETS:
            if d not in prep:
                continue
            s = prep[d]['stats']
            pu, pi, pn, pl = PAPER_STATS[d]
            out.append(f'| {d} | {s["users"]:,} | {s["items"]:,} | {s["interactions"]:,} | '
                       f'{100 * s["sparsity"]:.2f}% | {s["avg_len"]:.2f} | {pu:,} / {pi:,} / {pn:,} / {pl} |')
        out.append('')

    md_path = os.path.join(args.results_dir, 'table1.md')
    with open(md_path, 'w') as f:
        f.write('\n'.join(out))
    print('\n'.join(out))
    print(f'\nWrote {md_path}')

    for name, tex in latex_tables(mean, std, n, paper, prep).items():
        tex_path = os.path.join(args.results_dir, name)
        with open(tex_path, 'w') as f:
            f.write(tex)
        print(f'Wrote {tex_path}')


# ---- LaTeX ---------------------------------------------------------------------
def tex_val(m, s=float('nan'), bold=False):
    """'.2636' or '.2636\\std{.0041}', optionally bold."""
    if pd.isna(m):
        return '--'
    v = fmt(m)
    v = f'\\textbf{{{v}}}' if bold else v
    return v + (f'\\std{{{fmt(s)}}}' if not pd.isna(s) else '')


def latex_tables(mean, std, n, paper, prep):
    have = lambda d, m: (d, m) in mean.index
    L = ['% Generated by experiments/reproduction/aggregate.py. Needs \\usepackage{booktabs,multirow,graphicx}.',
         '\\providecommand{\\std}[1]{{\\tiny$\\pm$#1}}', '']

    # Headline table: Mem / Gen per model, plus TIGER-vs-SASRec relative difference.
    L += ['\\begin{table}[t]', '\\centering', '\\small',
          '\\caption{Memorization vs.\\ generalization NDCG@10: paper vs.\\ our reproduction '
          '(mean $\\pm$ std over seeds). $\\Delta$ = TIGER relative to SASRec.}',
          '\\label{tab:mem-gen-headline}',
          '\\begin{tabular}{llcccc}', '\\toprule',
          ' & & \\multicolumn{2}{c}{Memorization} & \\multicolumn{2}{c}{Generalization} \\\\',
          '\\cmidrule(lr){3-4} \\cmidrule(lr){5-6}',
          'Dataset & Model & Paper & Ours & Paper & Ours \\\\', '\\midrule']
    for i, d in enumerate(DATASETS):
        if not (have(d, 'SASRec') or have(d, 'TIGER')):
            continue
        for mdl in MODELS + ['Delta']:
            cells = []
            for c in ('memorization', 'generalization'):
                if mdl == 'Delta':
                    p = paper.loc[(d, 'TIGER'), c] / paper.loc[(d, 'SASRec'), c] - 1
                    o = (mean.loc[(d, 'TIGER'), c] / mean.loc[(d, 'SASRec'), c] - 1
                         if have(d, 'TIGER') and have(d, 'SASRec') else float('nan'))
                    pct = lambda x: f'{x:+.1%}'.replace('%', '\\%').replace('-', '$-$')
                    cells += [pct(p), '--' if pd.isna(o) else pct(o)]
                else:
                    other = 'TIGER' if mdl == 'SASRec' else 'SASRec'
                    pb = paper.loc[(d, mdl), c] > paper.loc[(d, other), c]
                    ob = have(d, mdl) and have(d, other) and mean.loc[(d, mdl), c] > mean.loc[(d, other), c]
                    cells += [tex_val(paper.loc[(d, mdl), c], bold=pb),
                              tex_val(mean.loc[(d, mdl), c], std.loc[(d, mdl), c], ob) if have(d, mdl) else '--']
            first = f'\\multirow{{3}}{{*}}{{{d}}}' if mdl == 'SASRec' else ''
            label = '$\\Delta$' if mdl == 'Delta' else mdl
            L.append(f'{first} & {label} & ' + ' & '.join(cells) + ' \\\\')
        L.append('\\midrule' if i < len(DATASETS) - 1 else '\\bottomrule')
    if L[-1] == '\\midrule':
        L[-1] = '\\bottomrule'
    L += ['\\end{tabular}', '\\end{table}', '']

    # Full Table 1 in the paper's layout: once with our numbers only, once with
    # paper and ours interleaved for direct comparison.
    head = L[:3]
    return {'table1.tex': '\n'.join(L + paper_style_table(mean, std, n, paper, prep, compare=False)
                                    + paper_style_table(mean, std, n, paper, prep, compare=True)),
            'table1_headline.tex': '\n'.join(L),
            'table1_ours.tex': '\n'.join(head + paper_style_table(mean, std, n, paper, prep, compare=False)),
            'table1_compare.tex': '\n'.join(head + paper_style_table(mean, std, n, paper, prep, compare=True))}



def paper_style_table(mean, std, n, paper, prep, compare):
    """Table 1 with the paper's header and row layout (Ratio / SASRec / TIGER per dataset).

    compare=False: our numbers only (mean, std as a small suffix), like the paper's table.
    compare=True:  each model gets two rows, the paper's value and ours below it.
    Bold marks the better model per column, as in the paper (separately for paper/ours).
    """
    have = lambda d, m: (d, m) in mean.index
    other = {'SASRec': 'TIGER', 'TIGER': 'SASRec'}
    if compare:
        caption = ('Table~1 of the paper (rows \\emph{paper}) next to our reproduction (rows \\emph{ours}, '
                   'mean $\\pm$ std over seeds). NDCG@10; \\textbf{bold} indicates the best performing model '
                   '(within paper rows and within our rows).')
        label = 'tab:table1-compare'
    else:
        caption = ('Reproduction of Table~1: performance breakdown by memorization or generalization categories '
                   '(NDCG@10, mean $\\pm$ std over seeds). \\textbf{Bold} indicates the best performing model. '
                   '``Mem.\'\' stands for ``memorization\'\', and ``UC\'\' stands for ``uncategorized\'\'.')
        label = 'tab:table1-ours'
    hdr = lambda t: f'\\textbf{{{t}}}'
    L = ['\\begin{table*}[t]', '\\centering', f'\\caption{{{caption}}}', f'\\label{{{label}}}',
         '\\resizebox{\\textwidth}{!}{%',
         '\\begin{tabular}{llc' + 'c' * 16 + 'c}', '\\toprule',
         f' & & & \\multicolumn{{16}}{{c}}{{{hdr("Generalization")}}} & \\\\',
         '\\cmidrule(lr){4-19}',
         f'\\multirow{{2}}{{*}}{{{hdr("Dataset")}}} & \\multirow{{2}}{{*}}{{{hdr("Model")}}} & '
         f'\\multirow{{2}}{{*}}{{{hdr("Mem.")}}} & \\multirow{{2}}{{*}}{{{hdr("All")}}} & '
         f'\\multicolumn{{3}}{{c}}{{{hdr("Substitutability")}}} & \\multicolumn{{4}}{{c}}{{{hdr("Symmetry")}}} & '
         f'\\multicolumn{{4}}{{c}}{{{hdr("Transitivity")}}} & \\multicolumn{{4}}{{c}}{{{hdr("2nd-Symmetry")}}} & '
         f'\\multirow{{2}}{{*}}{{{hdr("UC")}}} \\\\',
         '\\cmidrule(lr){5-7} \\cmidrule(lr){8-11} \\cmidrule(lr){12-15} \\cmidrule(lr){16-19}',
         ' & & & & ' + ' & '.join(hdr(h) for h in ['2', '3', '4'] + ['1', '2', '3', '4'] * 3) + ' & \\\\',
         '\\midrule']
    for i, d in enumerate(DATASETS):
        if not compare and not (have(d, 'SASRec') or have(d, 'TIGER')):
            continue
        rows = []   # category ratios are left out: they match the paper (see table1.md)
        for mdl in MODELS:
            if compare:
                rows.append((mdl, [tex_val(paper.loc[(d, mdl), c],
                                           bold=paper.loc[(d, mdl), c] > paper.loc[(d, other[mdl]), c])
                                   for c in COLS]))
            if have(d, mdl):
                ob = lambda c: have(d, other[mdl]) and mean.loc[(d, mdl), c] > mean.loc[(d, other[mdl]), c]
                rows.append(('\\quad ours' if compare else mdl,
                             [tex_val(mean.loc[(d, mdl), c], std.loc[(d, mdl), c], ob(c)) for c in COLS]))
            elif compare:
                rows.append(('\\quad ours', ['--'] * len(COLS)))
        dcell = f'\\multirow{{{len(rows)}}}{{*}}{{\\textbf{{{d}}}}}'
        for j, (lab, cells) in enumerate(rows):
            L.append(f'{dcell if j == 0 else ""} & {lab} & ' + ' & '.join(cells) + ' \\\\')
        L.append('\\midrule')
    L[-1] = '\\bottomrule'
    L += ['\\end{tabular}}', '\\end{table*}', '']
    return L


if __name__ == '__main__':
    main()
