"""Section 4.3 analysis of the original paper (its Figures 5 and 6) for one dataset and seed.
Run by run.sh after the per-user inference.

The baseline's analysis/performance_analysis.py expects two inputs that no released script
creates (token_mem_<ds>_<split>_df_clean.csv and ..._meta.json), and it only prints its
results. This script builds that input from the per-user inference files written by
mem_gen_evaluation.py --save_inference, then reuses the baseline's own counting code
(compute_transition_stats, build_analysis_dfs) and binning rules, and saves the binned
numbers so they can be averaged over seeds and plotted (aggregate.py).

Settings the paper does not state in full:
  DEPTHS   = [1, 2, 3]  prefix lengths n in Figure 5 (its legend: 1-, 2-, 3-gram)
  K_WINDOW = 4          "we aggregate token memorization support for hop k <= 4"
  TARGET_K = prefix length n used for psi in Figure 6: not given. We compute it for
             n = 1 and n = 2 (n = 3 is the full semantic ID, where psi ~= phi).

Writes  <out_prefix>_fig5.csv     k, bin, N, TIGER, SASRec, delta   (Figure 5)
        <out_prefix>_fig6.csv     target_k, phi_bin, psi_bin, N, delta  (Figure 6)
        <out_prefix>_summary.json overall NDCG@10 of both models (sanity check vs Table 1)
"""
import argparse
import ast
import json
import os
import sys

import pandas as pd

BASELINE_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'MemGen-GR'))
sys.path.insert(0, BASELINE_DIR)   # the original code: analysis, genrec
from analysis.performance_analysis import build_analysis_dfs, compute_transition_stats  # noqa: E402
from analysis.support_coverage import is_item_generalization  # noqa: E402
from genrec.pipeline import Pipeline  # noqa: E402

DEPTHS = [1, 2, 3]
K_WINDOW = 4
TARGET_KS = [1, 2]
N_BINS_GEN, N_BINS_MEM = 5, 4   # as in performance_analysis.report_generalization / report_memorization


def load_per_user(path):
    df = pd.read_csv(path, usecols=['sample_id', 'ndcg@10', 'item_labels'])
    return df.drop_duplicates('sample_id').set_index('sample_id')


def fig5_bins(df_gen):
    """Same binning as report_generalization: count 0 on its own, positive counts in quantiles."""
    out = []
    for k in sorted(df_gen['k'].unique()):
        d = df_gen[df_gen['k'] == k].copy()
        d['bin'], d['bin_order'] = '0', -1
        pos = d['count'] > 0
        if pos.any():
            iv = pd.qcut(d.loc[pos, 'count'], q=N_BINS_GEN, duplicates='drop')
            d.loc[pos, 'bin'] = [str(int((i.left + i.right) / 2)) for i in iv]
            d.loc[pos, 'bin_order'] = iv.cat.codes.values
        agg = d.groupby(['bin_order', 'bin']).agg(N=('count', 'size'), TIGER=('tiger', 'mean'),
                                                  SASRec=('sasrec', 'mean')).reset_index()
        agg['delta'] = agg['TIGER'] - agg['SASRec']
        agg.insert(0, 'k', k)
        out.append(agg)
    return pd.concat(out, ignore_index=True)


def fig6_bins(df_mem, target_k):
    """Same binning as report_memorization: quantiles of phi (item) and psi (prefix)."""
    d = df_mem.copy()
    psi = pd.qcut(d['prefix_purity'], q=N_BINS_MEM, duplicates='drop')
    phi = pd.qcut(d['item_purity'], q=N_BINS_MEM, duplicates='drop')
    d['psi_order'], d['phi_order'] = psi.cat.codes.values, phi.cat.codes.values
    lab = lambda i: f'[{max(i.left, 0):.2f},{i.right:.2f}]'   # qcut pads the lowest edge below 0
    d['psi_bin'] = [lab(i) for i in psi]
    d['phi_bin'] = [lab(i) for i in phi]
    agg = d.groupby(['phi_order', 'phi_bin', 'psi_order', 'psi_bin']).agg(
        N=('delta', 'size'), delta=('delta', 'mean')).reset_index()
    agg.insert(0, 'target_k', target_k)
    return agg


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--category', default='')
    p.add_argument('--cache_dir', required=True)
    p.add_argument('--ckpt_dir', required=True, help='only created by the trainer; nothing is saved')
    p.add_argument('--sasrec_csv', required=True)
    p.add_argument('--tiger_csv', required=True)
    p.add_argument('--out_prefix', required=True)
    args = p.parse_args()

    sas, tig = load_per_user(args.sasrec_csv), load_per_user(args.tiger_csv)
    df = pd.DataFrame({'ndcg@10_sasrec': sas['ndcg@10'], 'ndcg@10_tiger': tig['ndcg@10']}).dropna()
    labels = sas['item_labels'].loc[df.index].map(ast.literal_eval)
    df['is_item_generalization'] = labels.map(is_item_generalization)
    df = df.reset_index().rename(columns={'index': 'sample_id'})

    config = {'logging': False, 'cache_dir': args.cache_dir, 'ckpt_dir': args.ckpt_dir}
    if args.category:
        config['category'] = args.category
    pipe = Pipeline(model_name='TIGER', dataset_name=args.dataset, config_dict=config)
    train, test = pipe.split_datasets['train']['item_seq'], pipe.split_datasets['test']['item_seq']
    if len(df) != len(test):
        print(f'WARNING: {len(df)} users with predictions from both models, {len(test)} test users')

    fig5, fig6 = None, []
    for target_k in TARGET_KS:
        stats, get_prefix = compute_transition_stats(train, pipe.tokenizer, DEPTHS, target_k, K_WINDOW)
        df_gen, df_mem = build_analysis_dfs(df, test, stats, DEPTHS, target_k, get_prefix)
        if fig5 is None:   # Figure 5 does not depend on target_k
            fig5 = fig5_bins(df_gen)
        fig6.append(fig6_bins(df_mem, target_k))

    fig5.to_csv(f'{args.out_prefix}_fig5.csv', index=False)
    pd.concat(fig6, ignore_index=True).to_csv(f'{args.out_prefix}_fig6.csv', index=False)
    summary = {'n_users': len(df), 'n_test': len(test),
               'n_generalization': int(df['is_item_generalization'].sum()),
               'ndcg@10_sasrec': df['ndcg@10_sasrec'].mean(), 'ndcg@10_tiger': df['ndcg@10_tiger'].mean(),
               'depths': DEPTHS, 'k_window': K_WINDOW, 'target_ks': TARGET_KS}
    json.dump(summary, open(f'{args.out_prefix}_summary.json', 'w'), indent=1)
    print(json.dumps(summary, indent=1))
    print(fig5.to_string(index=False))


if __name__ == '__main__':
    main()
