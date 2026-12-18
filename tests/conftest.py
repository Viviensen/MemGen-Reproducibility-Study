"""Shared fixtures. Tests run on CPU in seconds; tests that need the training stack
(torch, transformers, sentence-transformers, faiss) are skipped when it is not installed."""
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)                                  # experiments package
sys.path.insert(1, os.path.join(ROOT, 'MemGen-GR'))       # baseline: genrec

from experiments.common.results import COLS  # noqa: E402


@pytest.fixture
def results_root(tmp_path, monkeypatch):
    """An empty RESULTS_ROOT: every experiment reads and writes <root>/<experiment>/results."""
    root = tmp_path / 'results_root'
    root.mkdir()
    monkeypatch.setenv('RESULTS_ROOT', str(root))
    return root


def write_run(path, best_val, test=0.1, best_epoch=10, finished=True, **test_metrics):
    """A run csv as the baseline trainer writes it: validation rows, then the test row."""
    rows = [{'epoch': e, 'split': 'val', 'ndcg@10': best_val if e == best_epoch else best_val / 2}
            for e in range(2, best_epoch + 21, 2)]
    if finished:
        metrics = {f'FG/{c}': test_metrics.get(c, test) for c in COLS}
        rows.append({'epoch': best_epoch, 'split': 'test', 'ndcg@10': test, 'recall@10': 2 * test, **metrics})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path
