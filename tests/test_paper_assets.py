"""The committed paper tables are exactly what the code produces from the committed results
(paper/make_paper_assets.py), so every number in the paper can be traced to experiments/*/results."""
import filecmp
import os
import shutil
import subprocess
import sys

from conftest import ROOT


def make_assets(out, results_root=None):
    env = {k: v for k, v in os.environ.items() if k != 'RESULTS_ROOT'}
    args = [sys.executable, 'paper/make_paper_assets.py']
    if results_root:
        env['RESULTS_ROOT'] = str(results_root)
    else:
        args.append(f'--out={out}')
    p = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr


def test_paper_tables_are_reproduced_from_the_results(tmp_path):
    make_assets(tmp_path)
    assert_same_as_committed(tmp_path)


def test_results_root_redirects_inputs_and_outputs(tmp_path):
    """A rerun from scratch (RESULTS_ROOT set) reads <root>/<experiment>/results and writes
    <root>/paper, leaving paper/ alone."""
    root = tmp_path / 'rerun'
    for exp in os.listdir(os.path.join(ROOT, 'experiments')):
        src = os.path.join(ROOT, 'experiments', exp, 'results')
        if os.path.isdir(src):
            shutil.copytree(src, root / exp / 'results', symlinks=True)
    before = os.path.getmtime(os.path.join(ROOT, 'paper', 'preview.tex'))
    make_assets(None, results_root=root)
    assert_same_as_committed(root / 'paper')
    assert os.path.getmtime(os.path.join(ROOT, 'paper', 'preview.tex')) == before


def assert_same_as_committed(tmp_path):
    committed = os.path.join(ROOT, 'paper')
    tables = sorted(os.listdir(os.path.join(committed, 'tables')))
    assert tables == sorted(os.listdir(tmp_path / 'tables'))
    _, mismatch, errors = filecmp.cmpfiles(os.path.join(committed, 'tables'), tmp_path / 'tables', tables, shallow=False)
    assert not mismatch and not errors, mismatch + errors
    for f in ['figures.tex', 'preview.tex']:
        assert filecmp.cmp(os.path.join(committed, f), tmp_path / f, shallow=False), f
    assert sorted(os.listdir(os.path.join(committed, 'figures'))) == sorted(os.listdir(tmp_path / 'figures'))
