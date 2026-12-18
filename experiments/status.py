"""Check that every experiment has all its planned runs.

Prints, per experiment, the missing runs (or OK) and the collapsed runs (best validation
NDCG@10 < 0.5 x the median of the same model / dataset; excluded from the averages).
Exits with status 1 if a run is missing.

Usage (from the repository root): python -m experiments.status [experiment ...]
    (default: all; or bash reproduce.sh status)
"""
import argparse
import os
import sys

import pandas as pd

from experiments.common.results import COLLAPSE_FRAC, DATASETS, SEEDS, is_finished, results_dir

FOUR = ['Beauty', 'Sports', 'Yelp', 'Steam']


def best_val(path):
    d = pd.read_csv(path)
    return d[d.split == 'val']['ndcg@10'].max()


class Check:
    """Collects expected runs of one experiment and reports what is missing."""

    def __init__(self, name):
        self.name, self.missing, self.total, self.vals = name, [], 0, {}

    def run(self, path, label, group=None, seed=None):
        """Expect a finished run csv at path; group/seed enable the collapse check."""
        self.total += 1
        if not is_finished(path):
            self.missing.append(label)
        elif group is not None:
            self.vals[(group, seed)] = best_val(path)

    def file(self, path, label):
        self.total += 1
        if not os.path.exists(path):
            self.missing.append(label)

    def report(self):
        print(f'\n== {self.name}: {self.total - len(self.missing)}/{self.total}')
        print('   OK, nothing missing' if not self.missing else '   MISSING: ' + ', '.join(self.missing))
        s = pd.Series(self.vals, dtype=float)
        if len(s):
            med = s.groupby(level=0).median()
            col = [f'{g} seed {sd} (val {v:.4f} vs median {med[g]:.4f})'
                   for (g, sd), v in s.items() if v < COLLAPSE_FRAC * med[g]]
            print('   collapsed (excluded from means): ' + (', '.join(col) if col else 'none'))
        return not self.missing


def reproduction():
    c = Check('reproduction: 2 models x 7 datasets x 5 seeds (SASRec at 2 learning rates)')
    root = os.path.join(results_dir('reproduction'), 'runs')
    for m, lrs in [('SASRec', ['0.001', '0.003']), ('TIGER', ['0.003'])]:
        for ds in DATASETS:
            for sd in SEEDS:
                for lr in lrs:
                    c.run(f'{root}/{m}/{ds}/seed{sd}_lr{lr}.csv', f'{m}/{ds} seed {sd} lr {lr}', f'{m}/{ds} lr {lr}', sd)
    return c.report()


def per_pair(name, experiment, datasets, fn):
    """Ensemble and token analysis: one output per (dataset, seed) where both models have a usable run."""
    usable_csv = os.path.join(results_dir('reproduction'), 'table1_runs.csv')
    if not os.path.exists(usable_csv):
        print(f'\n== {name}: needs {usable_csv} (bash reproduce.sh aggregate reproduction)')
        return False
    usable = pd.read_csv(usable_csv)
    both = {(r.dataset, r.seed) for r in usable.groupby(['dataset', 'seed']).filter(
        lambda g: set(g.model) >= {'SASRec', 'TIGER'}).itertuples()}
    c = Check(f'{name}: {len(datasets)} datasets x 5 seeds, minus pairs without both models')
    for ds in datasets:
        for sd in SEEDS:
            if (ds, sd) in both:
                c.file(os.path.join(results_dir(experiment), 'runs', ds, fn.format(sd)), f'{ds} seed {sd}')
    ok = c.report()
    skipped = [f'{ds} {sd}' for ds in datasets for sd in SEEDS if (ds, sd) not in both]
    print('   skipped on purpose (a reproduction run was excluded): ' + (', '.join(skipped) or 'none'))
    return ok


def variant(name, experiment, model, datasets, seeds, lr='0.003'):
    c = Check(f'{name}: {len(datasets)} datasets x {len(seeds)} seeds')
    root = os.path.join(results_dir(experiment), 'runs', model)
    for ds in datasets:
        for sd in seeds:
            c.run(f'{root}/{ds}/seed{sd}_lr{lr}.csv', f'{ds} seed {sd}', ds, sd)
    return c.report()


def scaling():
    """Seed 2024 at both learning rates; seeds 2025/2026 at the lr with the best seed-2024 validation NDCG@10."""
    c = Check('scaling: 2 models x 4 sizes x 4 datasets (seed 2024 at 2 lrs + 2 seeds at the selected lr)')
    root = os.path.join(results_dir('scaling'), 'runs')
    for ds in FOUR:
        for m in ['SASRec', 'TIGER']:
            for z in ['XS', 'S', 'M', 'L']:
                g = f'{m}-{z}/{ds}'
                p1 = {lr: f'{root}/{m}/{z}/{ds}/seed2024_lr{lr}.csv' for lr in ['0.001', '0.003']}
                for lr, p in p1.items():
                    c.run(p, f'{g} seed 2024 lr {lr}')
                done1 = {lr: best_val(p) for lr, p in p1.items() if is_finished(p)}
                if len(done1) < 2:
                    c.total += 2
                    c.missing += [f'{g} seed {sd} (lr not selectable yet)' for sd in (2025, 2026)]
                    continue
                lr = max(done1, key=done1.get)
                c.vals[(g, 2024)] = done1[lr]
                for sd in [2025, 2026]:
                    c.run(f'{root}/{m}/{z}/{ds}/seed{sd}_lr{lr}.csv', f'{g} seed {sd} lr {lr}', g, sd)
    return c.report()


def tuning():
    from experiments.tuning.tuning import ORDER, VARIANTS, choices, run_path
    c = Check('tuning: seed-2024 grid on the tuned datasets + every seed at the chosen setting')
    for v in ORDER:
        cfg, ch = VARIANTS[v], choices(v)
        for ds in cfg['datasets']:
            if ch[ds] is None:
                c.total += 1
                c.missing.append(f'{v} {ds} (setting not chosen yet)')
                continue
            for sd in cfg['seeds']:
                c.total += 1
                if run_path(v, ds, sd, *ch[ds]) is None:
                    c.missing.append(f'{v} {ds} seed {sd}')
    return c.report()


CHECKS = {
    'reproduction': reproduction,
    'ensemble': lambda: per_pair('ensemble', 'ensemble', DATASETS, 'seed{}.json'),
    'token_analysis': lambda: per_pair('token_analysis', 'token_analysis', ['Sports', 'Beauty', 'Office'],
                                       'seed{}_summary.json'),
    'scaling': scaling,
    'decoder': lambda: variant('decoder', 'decoder', 'TIGER-dec', [d for d in DATASETS if d != 'Office'], SEEDS),
    'atomic': lambda: variant('atomic', 'atomic', 'TIGER-atomic', DATASETS, SEEDS),
    'opq': lambda: variant('opq', 'opq', 'TIGER-opq', FOUR, [2024, 2025, 2026]),
    'tuning': tuning,
}


def main():
    p = argparse.ArgumentParser(description='List missing and collapsed runs per experiment.')
    p.add_argument('experiments', nargs='*', metavar='experiment',
                   help='any of: ' + ', '.join(CHECKS) + ' (default: all)')
    args = p.parse_args()
    unknown = set(args.experiments) - set(CHECKS)
    if unknown:
        p.error(f'unknown experiment(s): {", ".join(sorted(unknown))}')
    ok = [CHECKS[name]() for name in (args.experiments or CHECKS)]
    sys.exit(0 if all(ok) else 1)


if __name__ == '__main__':
    main()
