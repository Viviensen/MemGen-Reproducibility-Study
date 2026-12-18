"""Average the per-seed Figure 5 / 6 numbers (analyze.py) over seeds and plot them.

Figure names follow the original paper (its Figures 5 and 6 = Figures 2 and 3 of ours).

Reads   <results_dir>/runs/<dataset>/seed<S>_fig5.csv, _fig6.csv, _summary.json   (analyze.py)
Writes  <results_dir>/fig5.{pdf,png}           NDCG@10 vs prefix transition count (mean over seeds)
        <results_dir>/fig6_n<k>.{pdf,png}      TIGER - SASRec NDCG@10 by phi x psi, psi at prefix length k
        <results_dir>/fig5_summary.csv, fig6_summary.csv, fig56.md
Without per-seed files it re-plots from an existing fig56.md.

Usage (from the repository root): python -m experiments.token_analysis.aggregate [--results_dir=...]
"""
import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42   # TrueType instead of Type 3 fonts in the PDFs (sharper, ACM-compliant)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.common.results import results_dir  # noqa: E402

FIG5_DATASETS = ['Beauty', 'Office']
FIG6_DATASETS = ['Sports', 'Beauty', 'Office']
COLORS = {1: '#1f77b4', 2: '#ff7f0e', 3: '#2ca02c'}


def load(root, suffix):
    frames = []
    for path in sorted(glob.glob(os.path.join(root, '*', f'seed*_{suffix}'))):
        df = pd.read_csv(path) if path.endswith('.csv') else pd.DataFrame([json.load(open(path))])
        df['dataset'] = os.path.basename(os.path.dirname(path))
        df['seed'] = int(re.match(r'seed(\d+)_', os.path.basename(path)).group(1))
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def agg(df, keys, values, labels):
    """Mean/std over seeds per bin. Bins are quantiles of training-data counts over a fixed
    set of test instances, so they are the same for every seed; labels are taken from the
    first seed (and a warning is printed if they differ)."""
    g = df.groupby(keys)
    out = g[values].agg(['mean', 'std'])
    out.columns = [f'{v}_{s}' for v, s in out.columns]
    out['n_seeds'] = g.size()
    for lab in labels:
        if (g[lab].nunique() > 1).any():
            print(f'WARNING: bin labels in {lab} differ between seeds; showing the first seed')
    return out.join(g[labels].first()).reset_index()


CMAPS = {1: 'Blues', 2: 'Oranges', 3: 'Greens'}
# font sizes of everything except the panel titles
FS_TICK, FS_LABEL, FS_LEGEND = 11, 13, 10                 # Figure 5
FS6_TICK, FS6_LABEL, FS6_CELL = 13, 15, 11                  # Figure 6 (drawn for a two-column figure*)


def plot_fig5(s5, path):
    """Paper layout: x = bin index (each n-gram's own quantile bins), ticks labelled with the bins of
    the n-gram that has the most bins; TIGER solid circles, SASRec dashed triangles; marker shade =
    number of test instances in the bin, with one colorbar per n-gram."""
    from matplotlib.colors import ListedColormap, Normalize
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    ds = [d for d in FIG5_DATASETS if d in s5.dataset.unique()]
    fig, axes = plt.subplots(1, len(ds), figsize=(4.8 * len(ds), 3.3), squeeze=False)
    for ax, d in zip(axes[0], ds):
        sd = s5[s5.dataset == d]
        ks = sorted(sd.k.unique())
        norm = Normalize(0, sd['N_mean'].max())
        cmaps = {k: ListedColormap(plt.get_cmap(CMAPS.get(k, 'Greys'))(np.linspace(0.2, 1.0, 256))) for k in ks}
        for k in ks:
            r = sd[sd.k == k].sort_values('bin_order')
            x = np.arange(len(r))
            col = plt.get_cmap(CMAPS.get(k, 'Greys'))(0.7)
            for model, ls, mk, a in (('TIGER', '-', 'o', 0.95), ('SASRec', '--', '^', 0.6)):
                y = r[f'{model}_mean'].values
                ax.plot(x, y, ls, color=col, lw=1.4, alpha=a, zorder=2)
                ax.scatter(x, y, c=r['N_mean'].values, cmap=cmaps[k], norm=norm, marker=mk, s=30,
                           edgecolors=col, linewidths=0.6, alpha=a, zorder=3)
        ref = max(ks, key=lambda k: ((sd.k == k).sum(), -k))
        rr = sd[sd.k == ref].sort_values('bin_order')
        ax.set_xticks(np.arange(len(rr)), rr['bin'].values)
        ax.tick_params(labelsize=FS_TICK)
        ax.set_title(d)
        ax.set_xlabel('Prefix Transition Count', fontsize=FS_LABEL)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
        # one thin colorbar per n-gram, side by side on the right (as in the paper)
        for i, k in enumerate(ks):
            cax = inset_axes(ax, width='3%', height='100%', loc='lower left',
                             bbox_to_anchor=(1.03 + 0.035 * i, 0, 1, 1), bbox_transform=ax.transAxes, borderpad=0)
            cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmaps[k]), cax=cax)
            if i < len(ks) - 1:
                cb.set_ticks([])
            else:
                cb.formatter.set_powerlimits((0, 0))
                cb.ax.tick_params(labelsize=FS_TICK - 1)
                cb.ax.yaxis.get_offset_text().set_fontsize(FS_TICK - 1)
                cb.set_label('Count', fontsize=FS_LABEL)
    axes[0][0].set_ylabel('NDCG@10', fontsize=FS_LABEL)
    handles = [Patch(color=plt.get_cmap(CMAPS[k])(0.7), label=f'{k}-gram') for k in sorted(CMAPS)] + [
        Line2D([], [], color='grey', ls='-', marker='o', ms=4, label='TIGER'),
        Line2D([], [], color='grey', ls='--', marker='^', ms=4, label='SASRec')]
    axes[0][0].legend(handles=handles, fontsize=FS_LEGEND, loc='upper left', framealpha=0.9)
    fig.subplots_adjust(left=0.08, right=0.87, bottom=0.2, top=0.9, wspace=0.72)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{path}.{ext}', dpi=200)
    plt.close(fig)


def plot_fig6(s6, target_k, path):
    sk = s6[s6.target_k == target_k]
    ds = [d for d in FIG6_DATASETS if d in sk.dataset.unique()]
    fig, axes = plt.subplots(1, len(ds), figsize=(3.7 * len(ds), 3.9), squeeze=False, layout='constrained')
    vmax = sk['delta_mean'].abs().max()
    for ax, d in zip(axes[0], ds):
        sd = sk[sk.dataset == d]
        mean = sd.pivot(index='phi_order', columns='psi_order', values='delta_mean').sort_index(ascending=False)
        std = sd.pivot(index='phi_order', columns='psi_order', values='delta_std').reindex_like(mean)
        im = ax.imshow(mean.values, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
        for i in range(mean.shape[0]):
            for j in range(mean.shape[1]):
                v, s = mean.values[i, j], std.values[i, j]
                if not np.isnan(v):
                    short = lambda x: f'{x:+.3f}'.replace('0.', '.', 1)   # as in the paper: -.279
                    ax.text(j, i, short(v) + ('' if np.isnan(s) else f'\n±{s:.3f}'.replace('0.', '.', 1)),
                            ha='center', va='center', fontsize=FS6_CELL,
                            color='white' if abs(v) > 0.6 * vmax else 'black')
        phi_lab = sd.drop_duplicates('phi_order').set_index('phi_order')['phi_bin']
        psi_lab = sd.drop_duplicates('psi_order').set_index('psi_order')['psi_bin']
        # as in the paper: one number per tick, the bin edges, placed on the cell boundaries
        rng = lambda lab: [float(x) for x in lab.strip('[]()').split(',')]
        xb = [rng(psi_lab[j]) for j in mean.columns]          # left to right (ascending)
        yb = [rng(phi_lab[i]) for i in mean.index]            # top to bottom (descending)
        ax.set_xticks(np.arange(len(xb) + 1) - 0.5, [f'{e:.2f}' for e in [b[0] for b in xb] + [xb[-1][1]]],
                      fontsize=FS6_TICK - 1)
        ax.set_yticks(np.arange(len(yb) + 1) - 0.5, [f'{e:.2f}' for e in [yb[0][1]] + [b[0] for b in yb]],
                      fontsize=FS6_TICK - 1)
        ax.set_title(d)
    axes[0][0].set_ylabel('Item Transition Probability (φ)', fontsize=FS6_LABEL)
    fig.supxlabel(f'Prefix Transition Probability (ψ, n={target_k})', fontsize=FS6_LABEL)
    cb = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.9, pad=0.01)
    cb.set_label('Δ NDCG@10\n(TIGER − SASRec)', fontsize=FS6_LABEL)
    cb.ax.tick_params(labelsize=FS6_TICK)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{path}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)


def load_from_md(root):
    """Rebuild the Figure 5/6 summaries from fig56.md (written by an earlier run), for re-plotting
    where the per-seed CSVs are not available."""
    text = open(os.path.join(root, 'fig56.md')).read()
    lo = lambda b: float(b.strip('[]()').split(',')[0])
    rows5, order = [], {}
    names5 = ['dataset', 'k', 'N_mean', 'N_std', 'TIGER_mean', 'TIGER_std', 'SASRec_mean', 'SASRec_std',
              'delta_mean', 'delta_std', 'n_seeds', 'bin']
    for line in text.split('## Figure 5')[1].split('## Figure 6')[0].splitlines()[3:]:
        p = line.split()
        if len(p) != 12:
            continue
        r = dict(zip(names5, p))
        for c in names5[2:11]:
            r[c] = float(r[c])
        r['k'] = int(r['k'])
        key = (r['dataset'], r['k'])
        r['bin_order'] = order.get(key, 0)
        order[key] = r['bin_order'] + 1
        rows5.append(r)
    rows6 = []
    for line in text.split('## Figure 6')[1].splitlines()[3:]:
        p = line.split()
        if len(p) != 9:
            continue
        rows6.append(dict(dataset=p[0], target_k=int(p[1]), N_mean=float(p[2]), N_std=float(p[3]),
                          delta_mean=float(p[4]), delta_std=float(p[5]), n_seeds=int(p[6]), phi_bin=p[7], psi_bin=p[8]))
    s5, s6 = pd.DataFrame(rows5), pd.DataFrame(rows6)
    for col in ['phi', 'psi']:
        s6[f'{col}_order'] = s6.groupby(['dataset', 'target_k'])[f'{col}_bin'].transform(
            lambda s: s.map({b: i for i, b in enumerate(sorted(s.unique(), key=lo))}))
    return s5, s6


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results_dir', default=results_dir('token_analysis'))
    args = p.parse_args()
    root = args.results_dir
    runs = os.path.join(root, 'runs')

    f5, f6, summ = load(runs, 'fig5.csv'), load(runs, 'fig6.csv'), load(runs, 'summary.json')
    if f5.empty:
        if os.path.exists(os.path.join(root, 'fig56.md')):   # re-plot from the summary of an earlier run
            s5, s6 = load_from_md(root)
            plot_fig5(s5, os.path.join(root, 'fig5'))
            for k in sorted(s6.target_k.unique()):
                plot_fig6(s6, k, os.path.join(root, f'fig6_n{k}'))
            print(f'Re-plotted from {os.path.join(root, "fig56.md")} (no per-seed CSVs found)')
            return
        print(f'No finished runs under {runs}')
        return
    s5 = agg(f5, ['dataset', 'k', 'bin_order'], ['N', 'TIGER', 'SASRec', 'delta'], ['bin'])
    s6 = agg(f6, ['dataset', 'target_k', 'phi_order', 'psi_order'], ['N', 'delta'], ['phi_bin', 'psi_bin'])
    s5.to_csv(os.path.join(root, 'fig5_summary.csv'), index=False)
    s6.to_csv(os.path.join(root, 'fig6_summary.csv'), index=False)

    plot_fig5(s5, os.path.join(root, 'fig5'))
    for k in sorted(s6.target_k.unique()):
        plot_fig6(s6, k, os.path.join(root, f'fig6_n{k}'))

    md = ['# Figures 5 and 6 reproduction (mean ± std over seeds)\n',
          '## Sanity check: overall test NDCG@10 per seed (should match Table 1)\n',
          summ[['dataset', 'seed', 'n_users', 'n_test', 'ndcg@10_sasrec', 'ndcg@10_tiger']]
          .sort_values(['dataset', 'seed']).to_string(index=False), '',
          '## Figure 5: NDCG@10 on item-generalization instances by prefix transition count\n',
          s5.drop(columns='bin_order').to_string(index=False, float_format=lambda x: f'{x:.4f}'), '',
          '## Figure 6: Δ NDCG@10 (TIGER − SASRec) on memorization instances, by φ × ψ\n',
          s6.drop(columns=['phi_order', 'psi_order']).to_string(index=False, float_format=lambda x: f'{x:.4f}'), '']
    open(os.path.join(root, 'fig56.md'), 'w').write('\n'.join(md))
    print('\n'.join(md))
    print(f'Wrote figures and summaries to {root}')


if __name__ == '__main__':
    main()
