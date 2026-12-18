"""Collect every LaTeX table and figure of the reproduction and the extensions in paper/.

Reads only the aggregated results in experiments/*/results (no GPU needed). From the
repository root:
    python paper/make_paper_assets.py [--out=paper]      (or: bash reproduce.sh paper)
With RESULTS_ROOT set (a rerun from scratch, see README.md) it reads
<RESULTS_ROOT>/<experiment>/results instead and writes to <RESULTS_ROOT>/paper by default.

Writes
  paper/tables/   repro_*.tex   the original paper's Table 1 and Table 4 (from experiments/reproduction
                                and experiments/ensemble)
                  ext_*.tex     extension tables (built here, one style)
                  app_atomic_tuning.tex   atomic TIGER tuning (appendix)
  paper/figures/  fig5 / fig6 (copied), scaling_* (copied), ext_*_memgen.pdf (built here)
  paper/figures.tex   a figure environment per figure, with caption and label
  paper/preview.tex   standalone document that inputs everything (compile to check)

Atomic TIGER uses the tuned runs (experiments/tuning/results/final/TIGER-atomic), also in the
OPQ table. Decoder-only and OPQ TIGER use their original runs (tuning did not change them).
"""
import argparse
import glob
import os
import re
import shutil

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
RESULTS_ROOT = os.environ.get('RESULTS_ROOT')   # as in experiments/common/config.sh
RESULTS = os.path.join(RESULTS_ROOT or os.path.join(REPO, 'experiments'), '{}', 'results')
T1 = RESULTS.format('reproduction')
ENSEMBLE = RESULTS.format('ensemble')
TOKENS = RESULTS.format('token_analysis')
ATOMIC_TUNED = os.path.join(RESULTS.format('tuning'), 'final', 'TIGER-atomic', 'atomic_runs.csv')
ATOMIC_DEFAULT = os.path.join(RESULTS.format('atomic'), 'atomic_runs.csv')
DECODER = os.path.join(RESULTS.format('decoder'), 'decoder_runs.csv')
OPQ = os.path.join(RESULTS.format('opq'), 'opq_runs.csv')
SCALING = RESULTS.format('scaling')
TUNING_MD = os.path.join(RESULTS.format('tuning'), 'tuning.md')
# Output folders; set by main() (--out).
OUT = os.path.join(RESULTS_ROOT, 'paper') if RESULTS_ROOT else os.path.join(REPO, 'paper')
TAB, FIG = os.path.join(OUT, 'tables'), os.path.join(OUT, 'figures')

ORDER = ['Sports', 'Beauty', 'Science', 'Music', 'Office', 'Steam', 'Yelp']
METRICS = [('memorization', 'Mem.'), ('generalization', 'Gen.')]   # research questions: mem vs gen only
SIZES = ['XS', 'S', 'M', 'L']
COLORS = {'SASRec': '#1f77b4', 'TIGER': '#d62728', 'TIGER-atomic': '#ff7f0e',
          'TIGER-dec': '#2ca02c', 'TIGER-opq': '#9467bd'}
STD = '\\providecommand{\\std}[1]{{\\tiny$\\pm$#1}}'

missing = []
figures = []   # (file, caption, label, width)


def num(x):
    return f'{x:.4f}'.replace('0.', '.', 1) if abs(x) < 1 else f'{x:.4f}'


SIG = '$^{*}$'
SIG_NOTE = ('$^{*}$ marks a result that is significantly better than {what} '
            '(one-sided Welch\'s $t$-test over seeds, $p<0.05$).')


def sig_better(a, b):
    """True if the runs in a are significantly better than those in b (one-sided Welch t-test, p < 0.05)."""
    from scipy.stats import ttest_ind
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2 or a.mean() <= b.mean():
        return False
    return bool(ttest_ind(a, b, equal_var=False, alternative='greater').pvalue < 0.05)


def add_caption_note(text, note):
    return re.sub(r'(\\caption\{.*)\}\s*$', lambda m: m.group(1) + ' ' + note + '}', text, count=1, flags=re.M)


def star_table1(text):
    """Adds SIG to the cells of our rows in the Table 1 comparison where our SASRec (TIGER) is significantly
    better than our TIGER (SASRec), using the per-seed Table 1 runs."""
    runs = pd.read_csv(ATOMIC_TUNED)
    runs = runs[~runs['collapsed'].astype(bool)]
    out, ds, model = [], None, None
    for line in text.split('\n'):
        m = re.search(r'\\multirow\{\d+\}\{\*\}\{\\textbf\{(\w+)\}\}', line)
        if m:
            ds = m.group(1)
        m = re.match(r'.*?& (SASRec|TIGER) &', line)
        if m:
            model = m.group(1)
        if '\\quad ours' in line and ds:
            other = 'TIGER' if model == 'SASRec' else 'SASRec'
            body = line.rstrip()
            assert body.endswith('\\\\'), line
            cells = body[:-2].rstrip().split(' & ')
            assert len(cells) == 2 + len(FINE), (len(cells), line)
            for i, c in enumerate(FINE):
                a = runs[(runs.model == model) & (runs.dataset == ds)][c]
                b = runs[(runs.model == other) & (runs.dataset == ds)][c]
                if sig_better(a, b):
                    cells[2 + i] += SIG
            line = ' & '.join(cells) + ' \\\\'
        out.append(line)
    return add_caption_note('\n'.join(out), SIG_NOTE.replace('{what}', 'the other model in our runs'))


def star_table4(text):
    """Adds SIG to our row of the best ensemble method per column (metric x dataset) when it is significantly
    better than the strongest other method of ours. All methods of a seed reuse that seed's SASRec and TIGER
    runs, so the test is paired by seed (one-sided paired t-test, p < 0.05)."""
    from scipy.stats import ttest_rel
    runs = pd.read_csv(os.path.join(ENSEMBLE, 'table4_runs.csv'))
    DS = ['Sports', 'Beauty', 'Science', 'Music', 'Office', 'Steam', 'Yelp']
    METH = {'SASRec': 'sasrec', 'TIGER': 'tiger', 'Fixed-weight': 'fixed', 'Adaptive': 'adaptive'}
    star = set()
    for metric in ['ndcg', 'recall']:
        for ds in DS:
            r = runs[runs.dataset == ds].sort_values('seed')
            means = {m: r[f'{k}_{metric}'].mean() for m, k in METH.items()}
            best, rival = sorted(means, key=means.get, reverse=True)[:2]
            a, b = r[f'{METH[best]}_{metric}'].values, r[f'{METH[rival]}_{metric}'].values
            if len(a) >= 2 and ttest_rel(a, b, alternative='greater').pvalue < 0.05:
                star.add((metric, best, ds))
    out, metric, method = [], None, None
    for line in text.split('\n'):
        if '{N@10}' in line:
            metric = 'ndcg'
        elif '{R@10}' in line:
            metric = 'recall'
        m = re.match(r'.*?& (SASRec|TIGER|Fixed-weight|Adaptive) &', line)
        if m:
            method = m.group(1)
        if '\\quad ours' in line and metric:
            body = line.rstrip()
            cells = body[:-2].rstrip().split(' & ')
            assert body.endswith('\\\\') and len(cells) == 2 + len(DS), line
            for i, ds in enumerate(DS):
                if (metric, method, ds) in star:
                    cells[2 + i] += SIG
            line = ' & '.join(cells) + ' \\\\'
        out.append(line)
    note = ('$^{*}$ marks the best of our methods when it is significantly better than the strongest other '
            'method of ours in the same column (one-sided paired $t$-test over seeds, $p<0.05$).')
    return add_caption_note('\n'.join(out), note)


def table4_layout(src_text):
    """Table 4 in the paper's own layout (Type / Method rows, R@10 and N@10 per dataset), with our
    reproduction as a row below each of the paper's rows. Means only; bold = best within the paper rows and
    within our rows (ties after rounding all bold); SIG as in star_table4 (paired t-test over seeds)."""
    from scipy.stats import ttest_rel
    DS = ['Sports', 'Beauty', 'Science', 'Music', 'Office', 'Steam', 'Yelp']
    HEAD = ['Sports (2014)', 'Beauty (2014)', 'Scientific (2023)', 'Instruments (2023)', 'Office (2023)', 'Steam', 'Yelp']
    METH = [('SASRec', 'sasrec'), ('TIGER', 'tiger'), ('Fixed-weight', 'fixed'), ('Adaptive', 'adaptive')]
    MET = [('recall', 'R@10', '{R@10}'), ('ndcg', 'N@10', '{N@10}')]
    # paper values from the generated comparison table
    paper, metric = {}, None
    for line in src_text.split('\n'):
        for k, _, tag in MET:
            if tag in line:
                metric = k
        m = re.match(r'.*?& (SASRec|TIGER|Fixed-weight|Adaptive) & (.*)\\\\', line)
        if m and metric:
            vals = [float(re.sub(r'\\textbf\{|\}|\\std\{.*', '', v).strip()) for v in m.group(2).split(' & ')]
            for ds, v in zip(DS, vals):
                paper[(m.group(1), metric, ds)] = v
    runs = pd.read_csv(os.path.join(ENSEMBLE, 'table4_runs.csv'))
    ours = {(name, k, ds): runs[runs.dataset == ds][f'{key}_{k}'].mean()
            for name, key in METH for k, _, _ in MET for ds in DS}
    star = set()
    for k, _, _ in MET:
        for ds in DS:
            r = runs[runs.dataset == ds].sort_values('seed')
            best, rival = sorted(METH, key=lambda nk: ours[(nk[0], k, ds)], reverse=True)[:2]
            if ttest_rel(r[f'{best[1]}_{k}'], r[f'{rival[1]}_{k}'], alternative='greater').pvalue < 0.05:
                star.add((best[0], k, ds))
    f = lambda v: f'{v:.4f}'
    best_p = {(k, ds): max(f(paper[(n, k, ds)]) for n, _ in METH) for k, _, _ in MET for ds in DS}
    best_o = {(k, ds): max(f(ours[(n, k, ds)]) for n, _ in METH) for k, _, _ in MET for ds in DS}

    def row(name, vals, best, label, starred):
        cells = []
        for ds in DS:
            for k, _, _ in MET:
                t = f(vals[(name, k, ds)])
                t = f'\\textbf{{{t}}}' if t == best[(k, ds)] else t
                cells.append(t + (SIG if starred and (name, k, ds) in star else ''))
        return f'{label} & ' + ' & '.join(cells) + ' \\\\'

    n = 2 * len(DS)
    L = ['% Generated by paper/make_paper_assets.py (layout of Table 4 in the paper). Needs \\usepackage{booktabs,multirow,graphicx}.',
         '\\begin{table*}[t]', '\\centering',
         '\\caption{Performance comparison of ensemble strategies: Table~4 of the paper with our reproduction '
         '(rows \\emph{ours}, mean over seeds) below each row. \\textbf{Bold}: best method per column, within the '
         'paper rows and within our rows. $^{*}$ marks the best of our methods when it is significantly better than '
         'the strongest other method of ours in the same column (one-sided paired $t$-test over seeds, $p<0.05$).}',
         '\\label{tab:table4-compare}', '\\resizebox{\\textwidth}{!}{%',
         '\\begin{tabular}{ll' + 'c' * n + '}', '\\toprule',
         ' & & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{h}}}' for h in HEAD) + ' \\\\',
         ' '.join(f'\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}' for i in range(len(DS))),
         'Type & Method & ' + ' & '.join(h for _ in DS for _, h, _ in MET) + ' \\\\', '\\midrule']
    for gi, (group, names) in enumerate([('Single-Model', ['SASRec', 'TIGER']), ('Ensemble', ['Fixed-weight', 'Adaptive'])]):
        for j, name in enumerate(names):
            first = f'\\multirow{{{2 * len(names)}}}{{*}}{{\\emph{{{group}}}}}' if j == 0 else ''
            L.append(row(name, paper, best_p, f'{first} & {name}', False))
            L.append(row(name, ours, best_o, ' & \\quad ours', True))
        L.append('\\midrule' if gi == 0 else '\\bottomrule')
    L += ['\\end{tabular}}', '\\end{table*}', '']
    return '\n'.join(L)


def add_ratios(text):
    """Adds the Ratio rows (% of test instances per category, paper and ours) at the top of each dataset
    block of the Table 1 comparison, as in the paper's Table 1. Read from experiments/reproduction/results/table1.md."""
    ratio = {}
    for line in open(os.path.join(T1, 'table1.md')):
        m = re.match(r'\|\s*(\w+)\s*\|\s*Ratio \((ours|paper)\)\s*\|(.*)\|\s*$', line)
        if m:
            ratio[(m.group(1), m.group(2))] = [v.strip() for v in m.group(3).split('|')]
    out = []
    for line in text.split('\n'):
        m = re.match(r'\\multirow\{4\}\{\*\}\{\\textbf\{(\w+)\}\}(.*)', line)
        if m and (m.group(1), 'paper') in ratio:
            ds = m.group(1)
            assert len(ratio[(ds, 'paper')]) == len(FINE), ds
            # one Ratio row (ours; it matches the paper's to 0.1 percentage point)
            out.append(f'\\multirow{{5}}{{*}}{{\\textbf{{{ds}}}}} & Ratio (\\%) & ' + ' & '.join(ratio[(ds, 'ours')]) + ' \\\\')
            out.append('\\cmidrule(lr){2-20}')
            line = m.group(2).lstrip()
            line = ' ' + line if line.startswith('&') else line
        out.append(line)
    return add_caption_note('\n'.join(out), '``Ratio\'\' gives the percentage of test instances in each category.')


def stats(runs):
    ok = runs[~runs['collapsed'].astype(bool)]
    g = ok.groupby(['model', 'dataset'])
    cols = [m for m, _ in METRICS]
    return g[cols].mean(), g[cols].std(), g.size()


# ---------------------------------------------------------------- extension tables
def ext_table(runs, models, labels, caption, label, path):
    mean, std, n = stats(runs)
    ds_list = [d for d in ORDER if d in set(runs.dataset)]
    L = ['% Generated by paper/make_paper_assets.py. Needs \\usepackage{booktabs,multirow,graphicx}.', STD,
         '\\begin{table}[t]', '\\centering', f'\\caption{{{caption}}}', f'\\label{{{label}}}',
         '\\resizebox{\\linewidth}{!}{%', '\\begin{tabular}{ll' + 'c' * len(METRICS) + '}', '\\toprule',
         '\\textbf{Dataset} & \\textbf{Model} & ' + ' & '.join(f'\\textbf{{{h}}}' for _, h in METRICS) + ' \\\\',
         '\\midrule']
    for i, ds in enumerate(ds_list):
        present = [m for m in models if (m, ds) in mean.index]
        best = {k: max(mean.loc[(m, ds), k] for m in present) for k, _ in METRICS}
        for j, m in enumerate(present):
            cells = []
            for k, _ in METRICS:
                v, s = mean.loc[(m, ds), k], std.loc[(m, ds), k]
                t = num(v)
                cells.append((f'\\textbf{{{t}}}' if v == best[k] else t) + ('' if pd.isna(s) else f'\\std{{{num(s)}}}'))
            first = f'\\multirow{{{len(present)}}}{{*}}{{{ds}}}' if j == 0 else ''
            L.append(f'{first} & {labels[m]} & ' + ' & '.join(cells) + ' \\\\')
        L.append('\\midrule' if i < len(ds_list) - 1 else '\\bottomrule')
    L += ['\\end{tabular}}', '\\end{table}', '']
    open(path, 'w').write('\n'.join(L))
    return mean, std, ds_list


FINE = ['memorization', 'generalization', 'substitutability_2', 'substitutability_3', 'substitutability_4',
        'symmetry_1', 'symmetry_2', 'symmetry_3', 'symmetry_4', 'transitivity_1', 'transitivity_2',
        'transitivity_3', 'transitivity_4', '2nd-symmetry_1', '2nd-symmetry_2', '2nd-symmetry_3',
        '2nd-symmetry_4', 'uncategorized']


def fine_table(runs, models, labels, caption, label, path):
    """Table 1 layout: Mem., Gen. All, the 16 generalization categories and UC, per dataset and model.
    Also writes <path>_nostd.tex without the stds (narrower)."""
    ok = runs[~runs['collapsed'].astype(bool)]
    g = ok.groupby(['model', 'dataset'])
    mean, std = g[FINE].mean(), g[FINE].std()
    ds_list = [d for d in ORDER if d in set(runs.dataset)]
    hdr = lambda t: f'\\textbf{{{t}}}'
    mr = lambda t: f'\\multirow{{2}}{{*}}{{{hdr(t)}}}'
    head = ['\\begin{table*}[t]', '\\centering', f'\\caption{{{caption}}}', f'\\label{{{label}}}',
            '\\resizebox{\\textwidth}{!}{%', '\\begin{tabular}{ll' + 'c' * len(FINE) + '}', '\\toprule',
            f' & & & \\multicolumn{{16}}{{c}}{{{hdr("Generalization")}}} & \\\\', '\\cmidrule(lr){4-19}',
            f'{mr("Dataset")} & {mr("Model")} & {mr("Mem.")} & {mr("All")} & '
            f'\\multicolumn{{3}}{{c}}{{{hdr("Substitutability")}}} & \\multicolumn{{4}}{{c}}{{{hdr("Symmetry")}}} & '
            f'\\multicolumn{{4}}{{c}}{{{hdr("Transitivity")}}} & \\multicolumn{{4}}{{c}}{{{hdr("2nd-Symmetry")}}} & '
            f'{mr("UC")} \\\\',
            '\\cmidrule(lr){5-7} \\cmidrule(lr){8-11} \\cmidrule(lr){12-15} \\cmidrule(lr){16-19}',
            ' & & & & ' + ' & '.join(hdr(k) for k in ['2', '3', '4'] + ['1', '2', '3', '4'] * 3) + ' & \\\\',
            '\\midrule']
    for with_std, out in [(True, path), (False, path.replace('.tex', '_nostd.tex'))]:
        L = ['% Generated by paper/make_paper_assets.py. Needs \\usepackage{booktabs,multirow,graphicx}.', STD]
        L += [h.replace('mean $\\pm$ std', 'mean') if not with_std and h.startswith('\\caption') else h for h in head]
        for i, ds in enumerate(ds_list):
            present = [m for m in models if (m, ds) in mean.index]
            best = {c: max(mean.loc[(m, ds), c] for m in present) for c in FINE}
            for j, m in enumerate(present):
                cells = []
                for c in FINE:
                    v, sd = mean.loc[(m, ds), c], std.loc[(m, ds), c]
                    t = f'\\textbf{{{num(v)}}}' if v == best[c] else num(v)
                    if not with_std and v == best[c]:   # vs the strongest other model in this column
                        rival = max((o for o in present if o != m), key=lambda o: mean.loc[(o, ds), c])
                        if sig_better(ok[(ok.model == m) & (ok.dataset == ds)][c],
                                      ok[(ok.model == rival) & (ok.dataset == ds)][c]):
                            t += SIG
                    cells.append(t + (f'\\std{{{num(sd)}}}' if with_std and not pd.isna(sd) else ''))
                first = f'\\multirow{{{len(present)}}}{{*}}{{{hdr(ds)}}}' if j == 0 else ''
                L.append(f'{first} & {labels[m]} & ' + ' & '.join(cells) + ' \\\\')
            L.append('\\midrule' if i < len(ds_list) - 1 else '\\bottomrule')
        L += ['\\end{tabular}}', '\\end{table*}', '']
        text = '\n'.join(L)
        if not with_std:
            text = add_caption_note(text, SIG_NOTE.replace('{what}', 'the strongest other model in the same column'))
        open(out, 'w').write(text)


def memgen_fig(mean, std, ds_list, models, labels, path):
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams['pdf.fonttype'] = 42   # TrueType fonts in the PDFs
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), constrained_layout=True)
    w = 0.8 / len(models)
    for ax, (k, title) in zip(axes, [('memorization', 'Memorization'), ('generalization', 'Generalization')]):
        for i, m in enumerate(models):
            mu = [mean.loc[(m, d), k] if (m, d) in mean.index else np.nan for d in ds_list]
            sd = [std.loc[(m, d), k] if (m, d) in std.index else np.nan for d in ds_list]
            ax.bar(np.arange(len(ds_list)) + (i - (len(models) - 1) / 2) * w, mu, w, yerr=sd, capsize=2,
                   color=COLORS[m], label=labels[m])
        ax.set_xticks(np.arange(len(ds_list)), ds_list)
        ax.set_title(title)
        ax.set_ylabel('NDCG@10')
        ax.grid(axis='y', alpha=0.3)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside upper center', ncol=len(models), fontsize=9, frameon=False)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{path}.{ext}', dpi=200)
    plt.close(fig)


def need(path):
    if not os.path.exists(path):
        missing.append(os.path.relpath(path, REPO))
        return False
    return True


def extensions():
    if need(ATOMIC_TUNED):
        runs = pd.read_csv(ATOMIC_TUNED)
        models = ['SASRec', 'TIGER', 'TIGER-atomic']
        labels = {'SASRec': 'SASRec', 'TIGER': 'TIGER (semantic ID)', 'TIGER-atomic': 'TIGER (atomic ID)'}
        mean, std, ds = ext_table(
            runs, models, labels,
            'Memorization (Mem.) and generalization (Gen.) NDCG@10 of TIGER with atomic item IDs (one token per '
            'item), semantic-ID TIGER and SASRec, mean $\\pm$ std over five seeds. Atomic TIGER uses the learning rate and weight decay '
            'selected on validation (Appendix, Table~\\ref{tab:atomic-tuning}). \\textbf{Bold}: best per dataset. '
            'One collapsed TIGER run on Office is excluded.',
            'tab:ext-atomic', os.path.join(TAB, 'ext_atomic.tex'))
        memgen_fig(mean, std, ds, models, labels, os.path.join(FIG, 'ext_atomic_memgen'))
        figures.append(('ext_atomic_memgen.pdf',
                        'Memorization and generalization NDCG@10 of SASRec, semantic-ID TIGER and atomic-ID TIGER '
                        '(mean $\\pm$ std over five seeds).', 'fig:ext-atomic', '\\linewidth'))

    if need(DECODER):
        runs = pd.read_csv(DECODER)
        models = ['SASRec', 'TIGER', 'TIGER-dec']
        labels = {'SASRec': 'SASRec', 'TIGER': 'TIGER (encoder-decoder)', 'TIGER-dec': 'TIGER (decoder-only)'}
        mean, std, ds = ext_table(
            runs, models, labels,
            'Memorization (Mem.) and generalization (Gen.) NDCG@10 of decoder-only TIGER (a causal decoder with the same semantic IDs and a matched number of '
            'non-embedding parameters, 4.36M vs.\\ 4.46M) compared with encoder-decoder TIGER and SASRec, '
            'mean $\\pm$ std over five seeds. Office is omitted for computational reasons. \\textbf{Bold}: best '
            'per dataset.',
            'tab:ext-decoder', os.path.join(TAB, 'ext_decoder.tex'))
        memgen_fig(mean, std, ds, models, labels, os.path.join(FIG, 'ext_decoder_memgen'))
        figures.append(('ext_decoder_memgen.pdf',
                        'Memorization and generalization NDCG@10 of SASRec, encoder-decoder TIGER and decoder-only '
                        'TIGER (mean $\\pm$ std over five seeds).', 'fig:ext-decoder', '\\linewidth'))

    if need(OPQ) and need(ATOMIC_TUNED):
        opq = pd.read_csv(OPQ)
        opq = opq[opq.model.isin(['SASRec', 'TIGER', 'TIGER-opq'])]
        at = pd.read_csv(ATOMIC_TUNED)
        at = at[(at.model == 'TIGER-atomic') & at.dataset.isin(set(opq.dataset)) & at.seed.isin(set(opq.seed))]
        parts = [opq, at]
        if need(DECODER):   # decoder-only TIGER on the same datasets and seeds
            dec = pd.read_csv(DECODER)
            parts.append(dec[(dec.model == 'TIGER-dec') & dec.dataset.isin(set(opq.dataset)) & dec.seed.isin(set(opq.seed))])
        runs = pd.concat(parts, ignore_index=True)
        models = ['SASRec', 'TIGER-atomic', 'TIGER-opq', 'TIGER', 'TIGER-dec']
        labels = {'SASRec': 'SASRec', 'TIGER-atomic': 'TIGER (atomic ID)', 'TIGER-opq': 'TIGER (OPQ ID)',
                  'TIGER': 'TIGER (RQ ID)', 'TIGER-dec': 'TIGER decoder-only (RQ ID)'}
        mean, std, ds = ext_table(
            runs, models, labels,
            'Memorization (Mem.) and generalization (Gen.) NDCG@10 of TIGER with semantic IDs from optimized product quantization (OPQ ID, no hierarchy between ID '
            'tokens) compared with residual quantization (RQ ID, the original TIGER), atomic item IDs, '
            'decoder-only TIGER with RQ IDs and SASRec, mean $\\pm$ std over three seeds. All encoder-decoder '
            'TIGER variants share the model and training setup; atomic TIGER uses its tuned setting. \\textbf{Bold}: best per dataset.',
            'tab:ext-opq', os.path.join(TAB, 'ext_opq.tex'))
        memgen_fig(mean, std, ds, models, labels, os.path.join(FIG, 'ext_opq_memgen'))
        fine_table(
            runs, models, labels,
            'Breakdown by memorization and generalization categories for SASRec, TIGER with atomic, OPQ and '
            'RQ item IDs, and decoder-only TIGER (NDCG@10, mean $\\pm$ std over three seeds), in the layout of Table~\\ref{tab:table1-compare}; atomic TIGER uses its tuned setting. '
            '\\textbf{Bold}: best model per dataset. ``Mem.\'\' stands for memorization and ``UC\'\' for '
            'uncategorized.',
            'tab:ext-opq-fine', os.path.join(TAB, 'ext_opq_fine.tex'))
        figures.append(('ext_opq_memgen.pdf',
                        'Memorization and generalization NDCG@10 of SASRec, TIGER with atomic, OPQ and RQ item '
                        'IDs, and decoder-only TIGER (mean $\\pm$ std over three seeds).', 'fig:ext-opq', '\\linewidth'))

    if need(os.path.join(SCALING, 'scaling_summary.csv')):
        summ = pd.read_csv(os.path.join(SCALING, 'scaling_summary.csv'))
        scaling_table(summ, os.path.join(TAB, 'ext_scaling.tex'))
        scaling_gap(summ, os.path.join(FIG, 'scaling_gap'))
        figures.append(('scaling_gap.pdf',
                        'TIGER $-$ SASRec memorization (top) and generalization (bottom) NDCG@10 at roughly matched '
                        'model sizes (XS--L, non-embedding parameters), mean over three seeds.',
                        'fig:scaling-gap', '\\linewidth'))
    for name, cap in [
            ('scaling_memorization', 'Memorization NDCG@10 of SASRec and TIGER against the number of '
                                     'non-embedding parameters (mean $\\pm$ std over three seeds).'),
            ('scaling_generalization', 'Generalization NDCG@10 of SASRec and TIGER against the number of '
                                       'non-embedding parameters (mean $\\pm$ std over three seeds).')]:
        src = os.path.join(SCALING, f'{name}.pdf')
        if need(src):
            shutil.copy(src, FIG)
            figures.append((f'{name}.pdf', cap, f'fig:{name.replace("_", "-")}', '\\linewidth'))


def params(x):
    return f'{x / 1e3:.0f}k' if x < 1e5 else f'{x / 1e6:.2f}M'


def scaling_table(summ, path):
    s = summ.set_index(['dataset', 'model', 'size'])
    ds_list = [d for d in ['Beauty', 'Sports', 'Yelp', 'Steam'] if d in set(summ.dataset)]
    L = ['% Generated by paper/make_paper_assets.py. Needs \\usepackage{booktabs,multirow,graphicx}.', STD,
         '\\begin{table}[t]', '\\centering',
         '\\caption{Memorization (Mem.) and generalization (Gen.) NDCG@10 of SASRec and TIGER at roughly '
         'matched model sizes (non-embedding parameters), mean $\\pm$ std over three seeds. '
         '\\textbf{Bold}: best size per dataset, model and metric.}',
         '\\label{tab:scaling}', '\\resizebox{\\linewidth}{!}{%', '\\begin{tabular}{llcccccc}', '\\toprule',
         ' & & \\multicolumn{2}{c}{\\textbf{Params}} & \\multicolumn{2}{c}{\\textbf{Mem.}} & '
         '\\multicolumn{2}{c}{\\textbf{Gen.}} \\\\',
         '\\cmidrule(lr){3-4} \\cmidrule(lr){5-6} \\cmidrule(lr){7-8}',
         '\\textbf{Dataset} & \\textbf{Size} & SASRec & TIGER & SASRec & TIGER & SASRec & TIGER \\\\', '\\midrule']
    for i, d in enumerate(ds_list):
        sizes = [z for z in SIZES if (d, 'SASRec', z) in s.index and (d, 'TIGER', z) in s.index]
        # bold: the best size for this dataset, model and metric
        best = {(m, k): max(s.loc[(d, m, z)][f'{k}_mean'] for z in sizes)
                for m in ['SASRec', 'TIGER'] for k, _ in METRICS}
        for j, z in enumerate(sizes):
            r = {m: s.loc[(d, m, z)] for m in ['SASRec', 'TIGER']}
            cells = [params(r[m]['non_emb_params']) for m in r]
            for k, _ in METRICS:
                for m in r:
                    v, sd = r[m][f'{k}_mean'], r[m][f'{k}_std']
                    cells.append((f'\\textbf{{{num(v)}}}' if v == best[(m, k)] else num(v))
                                 + ('' if pd.isna(sd) else f'\\std{{{num(sd)}}}'))
            first = f'\\multirow{{{len(sizes)}}}{{*}}{{{d}}}' if j == 0 else ''
            L.append(f'{first} & {z} & ' + ' & '.join(cells) + ' \\\\')
        L.append('\\midrule' if i < len(ds_list) - 1 else '\\bottomrule')
    L += ['\\end{tabular}}', '\\end{table}', '']
    open(path, 'w').write('\n'.join(L))


def scaling_gap(summ, path):
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams['pdf.fonttype'] = 42   # TrueType fonts in the PDFs
    import matplotlib.pyplot as plt
    s = summ.set_index(['dataset', 'model', 'size'])
    ds_list = [d for d in ['Beauty', 'Sports', 'Yelp', 'Steam'] if d in set(summ.dataset)]
    fig, axes = plt.subplots(2, len(ds_list), figsize=(3.4 * len(ds_list), 4.6), squeeze=False, sharex=True)
    for row, (k, lab, col) in enumerate([('memorization', 'Memorization', '#ff7f0e'),
                                         ('generalization', 'Generalization', '#2ca02c')]):
        for ax, d in zip(axes[row], ds_list):
            xs = [i for i, z in enumerate(SIZES) if (d, 'SASRec', z) in s.index and (d, 'TIGER', z) in s.index]
            ys = [s.loc[(d, 'TIGER', SIZES[i]), f'{k}_mean'] - s.loc[(d, 'SASRec', SIZES[i]), f'{k}_mean'] for i in xs]
            ax.plot(xs, ys, marker='o', color=col)
            ax.axhline(0, color='grey', lw=0.8)
            ax.grid(alpha=0.3)
            if row == 0:
                ax.set_title(d)
            if ax is axes[row][0]:
                ax.set_ylabel(f'{lab}\nTIGER $-$ SASRec')
            ax.set_xticks(range(len(SIZES)), SIZES)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{path}.{ext}', dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- atomic tuning (appendix)
def atomic_tuning():
    if not (need(TUNING_MD) and need(ATOMIC_TUNED) and need(ATOMIC_DEFAULT)):
        return
    text = open(TUNING_MD).read()
    sec = text.split('## TIGER-atomic', 1)[1].split('\n## ', 1)[0]
    grid = {}
    for line in sec.splitlines():
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        if len(cells) >= 5 and cells[0] in ORDER:
            vals = []
            for c in cells[1:5]:
                m = re.search(r'(\.\d+)', c)
                vals.append((float(m.group(1)) if m else np.nan, c.startswith('**')))
            grid[cells[0]] = vals
    d = pd.read_csv(ATOMIC_DEFAULT)
    d = d[d.model == 'TIGER-atomic'].set_index(['dataset', 'seed'])
    t = pd.read_csv(ATOMIC_TUNED)
    t = t[t.model == 'TIGER-atomic'].set_index(['dataset', 'seed'])
    heads = ['0.001 / 0', '0.001 / 0.05', '0.003 / 0', '0.003 / 0.05']
    L = ['% Generated by paper/make_paper_assets.py. Needs \\usepackage{booktabs,multirow,graphicx}.',
         '\\begin{table}[t]', '\\centering',
         '\\caption{Tuning of atomic TIGER. Left: validation NDCG@10 on seed 2024 for each learning rate / '
         'weight decay setting; \\textbf{bold} is the selected setting (0.003 / 0.05 is the original TIGER '
         'configuration). Right: change in test NDCG@10 and generalization NDCG@10 of the selected setting '
         'over the original configuration, mean over five seeds (number of seeds where the selected setting '
         'is better). For base TIGER, OPQ TIGER and decoder-only TIGER the same search did not improve '
         'validation NDCG@10 beyond seed variation, so their original configuration is kept.}',
         '\\label{tab:atomic-tuning}', '\\resizebox{\\linewidth}{!}{%', '\\begin{tabular}{lccccrr}', '\\toprule',
         ' & \\multicolumn{4}{c}{\\textbf{Val.\\ NDCG@10 (seed 2024), lr / wd}} & '
         '\\multicolumn{2}{c}{\\textbf{Selected $-$ original (test)}} \\\\',
         '\\cmidrule(lr){2-5} \\cmidrule(lr){6-7}',
         '\\textbf{Dataset} & ' + ' & '.join(heads) + ' & $\\Delta$ N@10 & $\\Delta$ Gen. \\\\', '\\midrule']
    for ds in [x for x in ORDER if x in grid]:
        cells = [('\\textbf{%s}' if b else '%s') % num(v) for v, b in grid[ds]]
        idx = [i for i in t.index if i[0] == ds and i in d.index]
        if grid[ds][3][1] or not idx:   # original configuration selected
            delta = ['--', '--']
        else:
            delta = []
            for k in ['ndcg@10', 'generalization']:
                diff = np.array([t.loc[i, k] - d.loc[i, k] for i in idx])
                s = f'{diff.mean():+.4f}'.replace('0.', '.', 1).replace('-', '$-$')
                delta.append(s + f' ({(diff > 0).sum()}/{len(diff)})')
        L.append(f'{ds} & ' + ' & '.join(cells) + ' & ' + ' & '.join(delta) + ' \\\\')
    L += ['\\bottomrule', '\\end{tabular}}', '\\end{table}', '']
    open(os.path.join(TAB, 'app_atomic_tuning.tex'), 'w').write('\n'.join(L))


# ---------------------------------------------------------------- reproduction (copied)
def reproduction():
    for name in ['table1_headline', 'table1_compare', 'table1_ours', 'table4_compare', 'table4_ours']:
        src = os.path.join(ENSEMBLE if name.startswith('table4') else T1, f'{name}.tex')
        if need(src):
            shutil.copy(src, os.path.join(TAB, f'repro_{name}.tex'))
            if name in ('table1_compare', 'table4_compare'):   # comparison without the stds (larger)
                t = re.sub(r'\\std\{[^}]*\}', '', open(src).read())
                t = t.replace('mean $\\pm$ std over seeds', 'mean over seeds')
                if name == 'table4_compare' and need(os.path.join(ENSEMBLE, 'table4_runs.csv')):
                    t = table4_layout(open(src).read())
                if name == 'table1_compare' and need(ATOMIC_TUNED):
                    t = add_ratios(star_table1(t))
                    w = t.replace('\\begin{table*}', '\\begin{sidewaystable*}').replace('\\end{table*}', '\\end{sidewaystable*}')
                    w = w.replace('\\resizebox{\\textwidth}', '\\resizebox{\\linewidth}')
                    w = w.replace('Needs \\usepackage{', 'Needs \\usepackage{rotating,')
                    open(os.path.join(TAB, f'repro_{name}_nostd_landscape.tex'), 'w').write(w)
                open(os.path.join(TAB, f'repro_{name}_nostd.tex'), 'w').write(t)
            if name in ('table1_compare', 'table1_ours'):   # wide tables: also a landscape-page version
                t = open(src).read()
                t = t.replace('\\begin{table*}', '\\begin{sidewaystable*}').replace('\\end{table*}', '\\end{sidewaystable*}')
                t = t.replace('\\resizebox{\\textwidth}', '\\resizebox{\\linewidth}')
                t = t.replace('Needs \\usepackage{', 'Needs \\usepackage{rotating,')
                open(os.path.join(TAB, f'repro_{name}_landscape.tex'), 'w').write(t)
    src = os.path.join(TOKENS, 'fig5.pdf')
    if need(src):
        shutil.copy(src, FIG)
        figures.insert(0, ('fig5.pdf', 'Reproduction of Figure~5: test NDCG@10 on item-generalization instances '
                                       'against prefix transition counts, mean over seeds. Transition counts are '
                                       'grouped by quantiles; marker shade gives the number of instances per bin.',
                           'fig:repro-fig5', '\\linewidth'))
    # psi at prefix length 2: its quantile edges match the paper's Figure 6 (n = 1 does not)
    f6 = sorted(glob.glob(os.path.join(TOKENS, 'fig6_n2.pdf')))
    if not f6:
        missing.append(os.path.relpath(os.path.join(TOKENS, 'fig6_n2.pdf'), REPO))
    for i, src in enumerate(f6):
        k = re.search(r'fig6_n(\d+)', src).group(1)
        shutil.copy(src, FIG)
        figures.insert(1 + i, (os.path.basename(src),
                               f'Reproduction of Figure~6: TIGER $-$ SASRec NDCG@10 on memorization instances by item transition '
                               f'probability $\\phi$ and prefix transition probability $\\psi$ (prefix length {k}), '
                               f'mean over seeds. Both axes are grouped by quantiles.', f'fig:repro-fig6-n{k}',
                               '0.8\\linewidth'))


def write_tex():
    F = ['% Generated by paper/make_paper_assets.py. Figure files are in figures/.']
    for f, cap, lab, w in figures:
        F += ['\\begin{figure}[t]', '\\centering', f'\\includegraphics[width={w}]{{figures/{f}}}',
              f'\\caption{{{cap}}}', f'\\label{{{lab}}}', '\\end{figure}', '']
    open(os.path.join(OUT, 'figures.tex'), 'w').write('\n'.join(F))
    tabs = sorted(os.listdir(TAB), key=lambda x: (not x.startswith('repro'), x.startswith('app'), x))
    P = ['% Preview of every table and figure. Compile with pdflatex in paper/.',
         '\\documentclass{article}', '\\usepackage[margin=2cm]{geometry}',
         '\\usepackage{booktabs,multirow,graphicx,amsmath}', '\\begin{document}', '']
    P += [f'\\input{{tables/{t}}}\n\\clearpage' for t in tabs if t.endswith('.tex')]
    P += ['\\input{figures.tex}', '', '\\end{document}', '']
    open(os.path.join(OUT, 'preview.tex'), 'w').write('\n'.join(P))
    return tabs


def main():
    global OUT, TAB, FIG
    p = argparse.ArgumentParser(description='Build the LaTeX tables and figures of the paper.')
    p.add_argument('--out', default=OUT, help='output folder (default: paper/, or <RESULTS_ROOT>/paper)')
    OUT = os.path.abspath(p.parse_args().out)
    TAB, FIG = os.path.join(OUT, 'tables'), os.path.join(OUT, 'figures')
    os.makedirs(TAB, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    reproduction()
    extensions()
    atomic_tuning()
    tabs = write_tex()
    print('tables :', ', '.join(tabs))
    print('figures:', ', '.join(f for f, *_ in figures))
    if missing:
        print('\nMISSING (sync these from Snellius first):\n  ' + '\n  '.join(missing))
    print(f'\nWrote {OUT}/tables, {OUT}/figures, figures.tex, preview.tex')
    return not missing


if __name__ == '__main__':
    raise SystemExit(0 if main() else 1)
