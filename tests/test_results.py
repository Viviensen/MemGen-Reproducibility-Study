"""Run loading and the selection rules shared by every aggregation (experiments/common/results.py)."""
import math
import os

import pytest
from conftest import write_run

from experiments.common import results


def test_read_run_needs_the_test_row(tmp_path):
    assert results.read_run(write_run(tmp_path / 'a.csv', 0.2, finished=False)) is None
    r = results.read_run(write_run(tmp_path / 'b.csv', 0.2, test=0.15, best_epoch=12))
    assert r['best_val_ndcg@10'] == 0.2 and r['best_epoch'] == 12 and r['ndcg@10'] == 0.15
    assert r['memorization'] == 0.15 and r['recall@10'] == 0.3
    assert results.is_finished(str(tmp_path / 'b.csv')) and not results.is_finished(str(tmp_path / 'a.csv'))


def test_load_runs_selects_the_lr_per_seed_on_validation(tmp_path):
    runs = tmp_path / 'runs' / 'SASRec' / 'Beauty'
    write_run(runs / 'seed2024_lr0.001.csv', best_val=0.30, test=0.11)
    write_run(runs / 'seed2024_lr0.003.csv', best_val=0.20, test=0.99)   # better test, worse validation
    write_run(runs / 'seed2025_lr0.001.csv', best_val=0.10, test=0.12)
    write_run(runs / 'seed2025_lr0.003.csv', best_val=0.40, test=0.13)
    write_run(runs / 'seed2026_lr0.003.csv', best_val=0.50, finished=False)   # unfinished: ignored
    df = results.load_runs(str(tmp_path))
    assert list(df.seed) == [2024, 2025]
    assert list(df.lr) == [0.001, 0.003]
    assert list(df['ndcg@10']) == [0.11, 0.13]


def test_collapsed_runs_are_flagged_per_model_and_dataset(tmp_path):
    for seed, val in [(2024, 0.30), (2025, 0.31), (2026, 0.10), (2027, 0.29)]:
        write_run(tmp_path / 'runs' / 'TIGER' / 'Office' / f'seed{seed}_lr0.003.csv', best_val=val)
    for seed, val in [(2024, 0.05), (2025, 0.06)]:   # low, but not compared with TIGER
        write_run(tmp_path / 'runs' / 'SASRec' / 'Office' / f'seed{seed}_lr0.003.csv', best_val=val)
    df = results.load_runs(str(tmp_path))
    flagged = df[results.flag_collapsed(df)]
    assert [(r.model, r.seed) for r in flagged.itertuples()] == [('TIGER', 2026)]


def test_param_counts_reads_the_newest_matching_log(tmp_path):
    os.makedirs(tmp_path / 'logs' / 'x')
    (tmp_path / 'logs' / 'x' / 'M_a-1.log').write_text('#Embedding parameters: 10\n#Non-embedding parameters: 20\n')
    (tmp_path / 'logs' / 'x' / 'M_a-2.log').write_text('#Embedding parameters: 30\n#Non-embedding parameters: 40\n')
    assert results.param_counts([str(tmp_path / 'logs' / '**' / 'M_a-*.log')]) == (30, 40)
    emb, non = results.param_counts([str(tmp_path / 'nothing' / '*.log')])
    assert math.isnan(emb) and math.isnan(non)


@pytest.mark.parametrize('x, expected', [(0.26364, '.2636'), (-0.0123, '-.0123'), (1.5, '1.5000'),
                                         (None, '–'), (float('nan'), '–')])
def test_fmt(x, expected):
    assert results.fmt(x) == expected


def test_results_dir_follows_results_root(results_root):
    assert results.results_dir('scaling') == os.path.join(str(results_root), 'scaling', 'results')
