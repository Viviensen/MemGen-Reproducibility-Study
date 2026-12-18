"""Reading run results, shared by the aggregation scripts.

Every training run writes one csv (the baseline trainer's eval log): one row per
validation epoch and a final test row with the best-validation checkpoint, with the
columns epoch, split, ndcg@10, recall@10 and FG/<category> for the fine-grained
memorization / generalization categories. A run is finished once that test row exists.
"""
import glob
import os
import re

import pandas as pd

EXPERIMENTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_DIR = os.path.dirname(EXPERIMENTS_DIR)
BASELINE_DIR = os.path.join(ROOT_DIR, 'MemGen-GR')

DATASETS = ['Sports', 'Beauty', 'Science', 'Music', 'Office', 'Steam', 'Yelp']
SEEDS = [2024, 2025, 2026, 2027, 2028]
# Fine-grained categories of Table 1 of the original paper, in its column order.
COLS = (['memorization', 'generalization']
        + [f'substitutability_{h}' for h in (2, 3, 4)]
        + [f'{logic}_{h}' for logic in ('symmetry', 'transitivity', '2nd-symmetry') for h in (1, 2, 3, 4)]
        + ['uncategorized'])
HEADERS = (['Mem.', 'Gen. All'] + [f'Sub{h}' for h in (2, 3, 4)]
           + [f'{p}{h}' for p in ('Sym', 'Tra', '2Sym') for h in (1, 2, 3, 4)] + ['UC'])

# A run "collapsed" (never left the initial plateau) when its best validation NDCG@10 is
# below this fraction of the median over the seeds of the same model and dataset. Seen for
# TIGER, where some seeds stay on the plateau until early stopping ends them. Collapsed
# runs are reported and excluded from means and standard deviations.
COLLAPSE_FRAC = 0.5


def results_dir(experiment):
    """experiments/<experiment>/results, or <RESULTS_ROOT>/<experiment>/results (as in config.sh)."""
    return os.path.join(os.environ.get('RESULTS_ROOT', EXPERIMENTS_DIR), experiment, 'results')


def is_finished(path):
    """True if path is a run csv with its final test row."""
    return path is not None and os.path.exists(path) and ',test,' in open(path).read()


def read_run(path):
    """Final test metrics and best validation NDCG@10 of one run csv; None if unfinished."""
    df = pd.read_csv(path)
    test, val = df[df['split'] == 'test'], df[df['split'] == 'val']
    if test.empty:
        return None
    test = test.iloc[-1]
    row = {'best_val_ndcg@10': val['ndcg@10'].max() if not val.empty else float('nan'),
           'best_epoch': int(test['epoch']),
           'last_epoch': int(val['epoch'].max()) if not val.empty else -1,
           'ndcg@10': test['ndcg@10'], 'recall@10': test['recall@10']}
    row.update({c: test[f'FG/{c}'] for c in COLS})
    return row


def parse_run_name(path):
    """(seed, lr as in the file name) of .../seed<S>_lr<LR>.csv."""
    seed, lr = re.match(r'seed(\d+)_lr([^/_]+)\.csv$', os.path.basename(path)).groups()
    return int(seed), lr


def load_runs(results_dir):
    """One row per (model, dataset, seed) from <results_dir>/runs/<model>/<dataset>/seed<S>_lr<LR>.csv,
    at the learning rate with the best validation NDCG@10 for that seed (a no-op with one lr)."""
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, 'runs', '*', '*', 'seed*_lr*.csv'))):
        model, dataset = path.split(os.sep)[-3:-1]
        seed, lr = parse_run_name(path)
        run = read_run(path)
        if run is None:
            continue
        run.pop('last_epoch')
        rows.append({'model': model, 'dataset': dataset, 'seed': seed, 'lr': float(lr), **run})
    runs = pd.DataFrame(rows)
    if runs.empty:
        return runs
    best = runs.groupby(['model', 'dataset', 'seed'])['best_val_ndcg@10'].idxmax()
    return runs.loc[best].sort_values(['dataset', 'model', 'seed']).reset_index(drop=True)


def flag_collapsed(runs, by=('model', 'dataset')):
    """Boolean Series: best validation NDCG@10 below COLLAPSE_FRAC x the median of its group."""
    med = runs.groupby(list(by))['best_val_ndcg@10'].transform('median')
    return runs['best_val_ndcg@10'] < COLLAPSE_FRAC * med


def param_counts(patterns):
    """(embedding, non-embedding) parameter counts from the newest training log matching one of
    the glob patterns (tried in order); NaNs if none is found."""
    for pat in patterns:
        for path in sorted(glob.glob(pat, recursive=True), reverse=True):
            text = open(path, errors='ignore').read()
            emb = re.search(r'#Embedding parameters: (\d+)', text)
            non = re.search(r'#Non-embedding parameters: (\d+)', text)
            if emb and non:
                return int(emb.group(1)), int(non.group(1))
    return float('nan'), float('nan')


def fmt(x, digits=4):
    """'.2636' style: fixed digits without the leading zero; '–' for missing values."""
    if x is None or pd.isna(x):
        return '–'
    s = f'{x:.{digits}f}'
    return s.replace('0.', '.', 1) if abs(x) < 1 else s
