"""Aggregate the OPQ TIGER runs, next to SASRec, TIGER with atomic IDs and TIGER with RQ
semantic IDs: the progression no shared tokens -> shared tokens without hierarchy ->
shared hierarchical tokens (tables and figure: common/variant_report.py). Every model is
restricted to the OPQ datasets and seeds.

Usage (from the repository root): python -m experiments.opq.aggregate [--results_dir=...] [--t1_results_dir=...]
"""
from experiments.common.results import results_dir
from experiments.common.variant_report import Variant, main

DATASETS = ['Beauty', 'Sports', 'Yelp', 'Steam']     # as opq/config.sh
SEEDS = [2024, 2025, 2026]

OPQ = Variant(
    variant='TIGER-opq', name='opq', label='TIGER (OPQ ID)', color='#9467bd',
    title='TIGER with OPQ semantic IDs',
    desc=('TIGER (OPQ ID): the Table 1 TIGER configuration with semantic IDs from optimized '
          'product quantization instead of residual quantization (same embeddings, 3 x 256 codes '
          '+ dedup token). All models restricted to the same datasets and seeds.'),
    datasets=DATASETS, seeds=SEEDS,
    extra={'TIGER-atomic': ('TIGER (atomic ID)', '#ff7f0e', results_dir('atomic'))},
    models=['SASRec', 'TIGER-atomic', 'TIGER-opq', 'TIGER'],
    tiger_label='TIGER (RQ ID)')

if __name__ == '__main__':
    main(OPQ, 'opq')
