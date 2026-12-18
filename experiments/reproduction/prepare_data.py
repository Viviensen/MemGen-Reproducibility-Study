"""Download/process one dataset, build TIGER semantic IDs, and compute the
seed-independent parts of the tables: the Table 1 "Ratio" row and the Table 2
dataset statistics.

Run once per dataset before training, so that parallel seed jobs never race to
write the same cache files.

Run by run_prep.sh (one SLURM task per dataset). By hand, from the MemGen-GR folder:
    python ../experiments/reproduction/prepare_data.py --name=Sports --dataset=AmazonReviews2014 \
        --category=Sports_and_Outdoors --cache_dir=... --out=../experiments/reproduction/results/prep/Sports.json
"""
import argparse
import json
import os
import sys

BASELINE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'MemGen-GR')
sys.path.insert(0, os.path.abspath(BASELINE_DIR))   # the original code: genrec, mem_gen_categorizer

from accelerate import Accelerator

from genrec.utils import get_config, init_seed, get_dataset, get_tokenizer, parse_command_line_args
from mem_gen_categorizer import FineGrainedEvaluator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--out', required=True)
    args, unparsed = parser.parse_known_args()
    overrides = parse_command_line_args(unparsed)
    overrides['logging'] = False

    import logging
    logging.basicConfig(level=logging.INFO)

    config = get_config('TIGER', args.dataset, None, overrides)
    accelerator = Accelerator()
    config['accelerator'] = accelerator
    config['device'] = accelerator.device
    config['use_ddp'] = False
    init_seed(config['rand_seed'], config['reproducibility'])

    dataset = get_dataset(args.dataset)(config)
    splits = dataset.split()

    # Building the tokenizer generates and caches sentence embeddings + semantic IDs.
    get_tokenizer('TIGER')(config, dataset)

    # Table 2: dataset statistics (computed from the sequences, excluding [PAD]).
    seqs = list(dataset.all_item_seqs.values())
    n_users = len(seqs)
    n_items = len({item for seq in seqs for item in seq})
    n_inter = sum(len(seq) for seq in seqs)
    stats = {
        'users': n_users,
        'items': n_items,
        'interactions': n_inter,
        'sparsity': 1 - n_inter / (n_users * n_items),
        'avg_len': n_inter / n_users,
    }

    # Table 1 "Ratio" row: share of test instances per category.
    evaluator = FineGrainedEvaluator(splits['train']['item_seq'], max_hop=config.get('max_hop', 4))
    test_seqs = splits['test']['item_seq']
    counts = {key: 0 for key in evaluator.ordered_keys}
    for seq in test_seqs:
        for label in evaluator.get_case_labels(seq):
            counts[label] += 1
    ratios = {key: counts[key] / len(test_seqs) for key in evaluator.ordered_keys}

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump({'name': args.name, 'stats': stats, 'ratios': ratios}, f, indent=2)
    print(json.dumps({'stats': stats, 'ratios': ratios}, indent=2))


if __name__ == '__main__':
    main()
