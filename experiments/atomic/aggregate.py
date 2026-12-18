"""Aggregate the atomic TIGER runs at the default setting: TIGER with one token per item,
next to SASRec and TIGER from the reproduction (tables and figure: common/variant_report.py).
The paper reports atomic TIGER at its tuned setting: see experiments/tuning.

Usage (from the repository root): python -m experiments.atomic.aggregate [--results_dir=...] [--t1_results_dir=...]
"""
from experiments.common.variant_report import Variant, main

ATOMIC = Variant(
    variant='TIGER-atomic', name='atomic', label='TIGER (atomic ID)', color='#ff7f0e',
    title='TIGER with atomic item IDs',
    desc=('TIGER (atomic ID): the Table 1 TIGER configuration with one token per item '
          '(`rq_n_codebooks=1, rq_codebook_size=-1`) instead of a 4-token semantic ID.'))

if __name__ == '__main__':
    main(ATOMIC, 'atomic')
