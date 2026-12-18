"""Aggregate the decoder-only TIGER runs, next to SASRec and encoder-decoder TIGER from the
reproduction (tables and figure: common/variant_report.py).

Usage (from the repository root): python -m experiments.decoder.aggregate [--results_dir=...] [--t1_results_dir=...]
"""
from experiments.common.variant_report import Variant, main

DECODER = Variant(
    variant='TIGER-dec', name='decoder', label='TIGER (decoder-only)', color='#2ca02c',
    title='TIGER as a decoder-only model',
    desc=('TIGER (decoder-only): the Table 1 TIGER configuration (same semantic IDs, lr, '
          'history length and beam search) with the T5 encoder-decoder replaced by a causal '
          'GPT-2 decoder of 8 layers (4.36M vs 4.46M non-embedding parameters). '
          'Office is left out for compute reasons.'),
    datasets=['Sports', 'Beauty', 'Science', 'Music', 'Steam', 'Yelp'],
    tiger_label='TIGER (encoder-decoder)')

if __name__ == '__main__':
    main(DECODER, 'decoder')
