"""The shared report of the TIGER variants (experiments/common/variant_report.py)."""
import os

import pandas as pd
from conftest import write_run

from experiments.common.results import results_dir
from experiments.common.variant_report import Variant, write_report


def test_report_compares_the_variant_with_the_reproduction(results_root):
    t1, var = results_dir('reproduction'), results_dir('atomic')
    for seed in (2024, 2025, 2026):
        write_run(os.path.join(t1, 'runs', 'SASRec', 'Beauty', f'seed{seed}_lr0.003.csv'), 0.3, test=0.10)
        write_run(os.path.join(t1, 'runs', 'TIGER', 'Beauty', f'seed{seed}_lr0.003.csv'), 0.3, test=0.20)
        write_run(os.path.join(var, 'runs', 'TIGER-atomic', 'Beauty', f'seed{seed}_lr0.003.csv'), 0.3, test=0.15)
    # a collapsed seed of the variant: reported, but not averaged
    write_run(os.path.join(var, 'runs', 'TIGER-atomic', 'Beauty', 'seed2027_lr0.003.csv'), 0.01, test=0.01)

    v = Variant(variant='TIGER-atomic', name='atomic', label='TIGER (atomic ID)', color='#ff7f0e',
                title='t', desc='d', datasets=['Beauty'], seeds=[2024, 2025, 2026, 2027])
    md = write_report(v, var, t1, verbose=False)
    summary = pd.read_csv(os.path.join(var, 'atomic_summary.csv')).set_index('model')
    assert summary.loc['TIGER-atomic', 'n'] == 3
    assert abs(summary.loc['TIGER-atomic', 'ndcg@10_mean'] - 0.15) < 1e-9
    text = open(md).read()
    assert 'Beauty seed 2027: collapsed (excluded)' in text
    assert '| Beauty | -.0500 ± .0000 (0/3)' in text     # atomic - TIGER, paired by seed
    for f in ('atomic_runs.csv', 'atomic_table.tex', 'atomic_memgen.pdf'):
        assert os.path.exists(os.path.join(var, f))
