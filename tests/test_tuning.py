"""Tuning protocol of the TIGER variants (experiments/tuning/tuning.py): which setting is
chosen, which runs are reused instead of retrained, and which runs are planned."""
import os

from conftest import write_run

from experiments.common.results import results_dir
from experiments.tuning import tuning as T

TUNED = ['Beauty', 'Sports', 'Yelp', 'Steam']


def make_grid(variant, ds, best, seed=2024):
    """Seed-2024 grid of one dataset; `best` gets the highest validation NDCG@10."""
    src_exp, model = T.VARIANTS[variant]['src']
    for lr in T.LRS:
        for wd in T.WDS:
            val = 0.5 if (lr, wd) == best else 0.1
            if (lr, wd) == T.DEFAULT:   # the default comes from the variant's own experiment
                path = os.path.join(results_dir(src_exp), 'runs', model, ds, f'seed{seed}_lr{lr}.csv')
            else:
                path = T.own_path(variant, ds, seed, lr, wd)
            write_run(path, best_val=val)


def test_best_validation_setting_is_chosen(results_root):
    make_grid('TIGER-opq', 'Beauty', best=('0.001', '0.0'))
    ch = T.choices('TIGER-opq')
    assert ch['Beauty'] == ('0.001', '0.0')
    assert ch['Sports'] is None   # grid not finished yet


def test_untuned_datasets_get_the_most_frequent_choice(results_root):
    for ds, best in zip(TUNED, [('0.001', '0.05'), ('0.001', '0.05'), T.DEFAULT, ('0.003', '0.0')]):
        make_grid('TIGER-dec', ds, best)
    ch = T.choices('TIGER-dec')
    assert ch['Science'] == ch['Music'] == ('0.001', '0.05')


def test_ties_keep_the_default(results_root):
    for ds, best in zip(TUNED, [('0.001', '0.05'), ('0.001', '0.05'), T.DEFAULT, T.DEFAULT]):
        make_grid('TIGER-dec', ds, best)
    assert T.choices('TIGER-dec')['Music'] == T.DEFAULT


def test_existing_runs_are_reused(results_root):
    # default setting: the reproduction's TIGER run; lr 0.001 / wd 0.05: the scaling run of TIGER M
    t1 = write_run(os.path.join(results_dir('reproduction'), 'runs', 'TIGER', 'Beauty', 'seed2025_lr0.003.csv'), 0.2)
    sc = write_run(os.path.join(results_dir('scaling'), 'runs', 'TIGER', 'M', 'Beauty', 'seed2024_lr0.001.csv'), 0.2)
    assert T.run_path('TIGER', 'Beauty', 2025, *T.DEFAULT) == str(t1)
    assert T.run_path('TIGER', 'Beauty', 2024, '0.001', '0.05') == str(sc)
    assert T.run_path('TIGER', 'Beauty', 2024, '0.001', '0.0') is None


def test_plan_lists_only_runs_that_are_missing(results_root, capsys):
    T.plan(1)
    lines = capsys.readouterr().out.split()
    n_grid = sum(len(T.VARIANTS[v]['tune']) for v in T.ORDER) * len(T.LRS) * len(T.WDS)
    assert len(lines) == n_grid
    make_grid('TIGER-opq', 'Beauty', best=T.DEFAULT)
    T.plan(1)
    assert len(capsys.readouterr().out.split()) == n_grid - 4
    time, variant, ds, seed, lr, wd = lines[0].split('|')
    assert variant in T.VARIANTS and seed == '2024' and (lr in T.LRS) and (wd in T.WDS)
