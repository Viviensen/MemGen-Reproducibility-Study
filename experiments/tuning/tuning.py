"""Hyperparameter tuning for the TIGER variants (atomic, decoder-only, OPQ) and base TIGER.

Protocol (the same for every variant):
  phase 1  seed 2024, lr in {0.001, 0.003} x weight decay in {0.0, 0.05}, on the variant's
           tuning datasets. The setting with the best validation NDCG@10 is chosen per dataset.
  phase 2  the remaining seeds at the chosen setting. Datasets that were not tuned (decoder-only
           Science and Music) use the setting chosen most often on the tuned datasets.
The default setting (lr 0.003, wd 0.05, the Table 1 TIGER configuration) is never retrained:
those runs are read from the existing results (Table 1 / atomic / decoder / OPQ), and base
TIGER at lr 0.001 / wd 0.05 seed 2024 from the scaling runs (TIGER M = Table 1 TIGER).

Commands (from the repository root):
  python -m experiments.tuning.tuning plan --phase=1|2   task lines for submit.sh
  python -m experiments.tuning.tuning report             tuning.md (grid, choices, missing runs)
                                                         + the atomic / decoder / OPQ reports
                                                         recomputed with the tuned runs (results/final)
"""
import argparse
import collections
import glob
import os
import shutil
import sys

from experiments.common import results
from experiments.common.results import fmt, is_finished as finished, results_dir
from experiments.common.variant_report import Variant, write_report

ALL7 = ['Sports', 'Beauty', 'Science', 'Music', 'Office', 'Steam', 'Yelp']
FOUR = ['Beauty', 'Sports', 'Yelp', 'Steam']
S5, S3 = [2024, 2025, 2026, 2027, 2028], [2024, 2025, 2026]
LRS, WDS = ['0.001', '0.003'], ['0.0', '0.05']
DEFAULT = ('0.003', '0.05')
TUNE_SEED = 2024

# Time limits: the variant's measured seed-2024 time scaled to 150 epochs (lr 0.001 trains
# slower, so runs can go to the epoch cap) plus a margin.
VARIANTS = {
    'TIGER-atomic': dict(
        datasets=ALL7, tune=ALL7, seeds=S5, src=('atomic', 'TIGER-atomic'),
        time={'Beauty': '02:00:00', 'Sports': '02:30:00', 'Science': '03:30:00', 'Music': '04:00:00',
              'Yelp': '03:00:00', 'Steam': '05:00:00', 'Office': '18:00:00'}),
    'TIGER-dec': dict(
        datasets=['Sports', 'Beauty', 'Science', 'Music', 'Steam', 'Yelp'], tune=FOUR, seeds=S5,
        src=('decoder', 'TIGER-dec'),
        time={'Beauty': '05:00:00', 'Sports': '08:00:00', 'Yelp': '09:00:00', 'Steam': '14:00:00',
              'Science': '14:00:00', 'Music': '18:00:00'}),
    'TIGER-opq': dict(
        datasets=FOUR, tune=FOUR, seeds=S3, src=('opq', 'TIGER-opq'),
        time={'Beauty': '03:30:00', 'Sports': '06:00:00', 'Yelp': '07:00:00', 'Steam': '12:00:00'}),
    # Base TIGER, so the variants do not get tuning the baseline did not. Its other datasets
    # (Science, Music, Office) keep the Table 1 runs in the reports.
    'TIGER': dict(
        datasets=FOUR, tune=FOUR, seeds=S5, src=('reproduction', 'TIGER'),
        reuse={('0.001', '0.05', 2024): ('scaling', 'runs/TIGER/M/{ds}/seed2024_lr0.001.csv')},
        time={'Beauty': '03:30:00', 'Sports': '06:00:00', 'Yelp': '07:00:00', 'Steam': '12:00:00'}),
}
ORDER = ['TIGER-atomic', 'TIGER-opq', 'TIGER', 'TIGER-dec']   # cheap first


def tune_dir():
    return results_dir('tuning')


def own_path(v, ds, seed, lr, wd):
    return os.path.join(tune_dir(), 'runs', v, ds, f'seed{seed}_lr{lr}_wd{wd}.csv')


def run_path(v, ds, seed, lr, wd):
    """Finished result csv for this run (trained here or reused), else None."""
    cands = [own_path(v, ds, seed, lr, wd)]
    cfg = VARIANTS[v]
    if (lr, wd) == DEFAULT:
        exp, m = cfg['src']
        cands.append(os.path.join(results_dir(exp), 'runs', m, ds, f'seed{seed}_lr{lr}.csv'))
    if (lr, wd, seed) in cfg.get('reuse', {}):
        exp, rel = cfg['reuse'][(lr, wd, seed)]
        cands.append(os.path.join(results_dir(exp), rel.format(ds=ds)))
    return next((p for p in cands if finished(p)), None)


def read_run(p):
    r = results.read_run(p)
    return {'best_val': r['best_val_ndcg@10'], 'best_epoch': r['best_epoch'], 'ndcg': r['ndcg@10'],
            'mem': r['memorization'], 'gen': r['generalization']}


def grid(v, ds):
    """{(lr, wd): run info or None} for the seed-2024 grid."""
    out = {}
    for lr in LRS:
        for wd in WDS:
            p = run_path(v, ds, TUNE_SEED, lr, wd)
            out[(lr, wd)] = read_run(p) if p else None
    return out


def choices(v):
    """{dataset: (lr, wd) or None}. Tuned datasets: best seed-2024 validation NDCG@10 once the
    whole grid is done. Other datasets: the setting chosen most often (ties -> default)."""
    cfg = VARIANTS[v]
    ch = {}
    for ds in cfg['tune']:
        g = grid(v, ds)
        ch[ds] = None if any(r is None for r in g.values()) else max(g, key=lambda k: g[k]['best_val'])
    tuned = [ch[ds] for ds in cfg['tune']]
    for ds in cfg['datasets']:
        if ds in ch:
            continue
        if any(c is None for c in tuned):
            ch[ds] = None
        else:
            cnt = collections.Counter(tuned)
            top = max(cnt.values())
            ch[ds] = DEFAULT if cnt[DEFAULT] == top else next(c for c in tuned if cnt[c] == top)
    return ch


def plan(phase):
    """Print one line per run to train: time|variant|dataset|seed|lr|wd."""
    n = 0
    for v in ORDER:
        cfg = VARIANTS[v]
        if phase == 1:
            todo = [(ds, TUNE_SEED, lr, wd) for ds in cfg['tune'] for lr in LRS for wd in WDS]
        else:
            ch = choices(v)
            todo = []
            for ds in cfg['datasets']:
                if ch[ds] is None:
                    print(f'skip {v} {ds}: seed-2024 grid not finished', file=sys.stderr)
                    continue
                todo += [(ds, s, *ch[ds]) for s in cfg['seeds']]
        for ds, seed, lr, wd in todo:
            if run_path(v, ds, seed, lr, wd) is None:
                print(f'{cfg["time"][ds]}|{v}|{ds}|{seed}|{lr}|{wd}')
                n += 1
    print(f'phase {phase}: {n} runs to train', file=sys.stderr)


def find_log(v, ds, seed, lr, wd):
    pats = [os.path.join(tune_dir(), 'logs', '**', f'{v}_{ds}_seed{seed}_lr{lr}_wd{wd}-*.log')]
    if (lr, wd) == DEFAULT:
        exp, m = VARIANTS[v]['src']
        pats.append(os.path.join(results_dir(exp), 'logs', '**', f'{m}_{ds}_seed{seed}_lr{lr}-*.log'))
    if v == 'TIGER':
        pats.append(os.path.join(results_dir('scaling'), 'logs', '**', f'TIGER-M_{ds}_seed{seed}_lr{lr}-*.log'))
    for pat in pats:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return hits[-1]
    return None


def link_log(src, dst_dir, model, ds, seed, lr):
    """Relative symlink to the log, under the name common/variant_report.py looks for."""
    if src:
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, f'{model}_{ds}_seed{seed}_lr{float(lr):g}-tuned.log')
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(os.path.relpath(src, dst_dir), dst)


def build_final(ch_all):
    """results/final/<variant>/runs/<variant>/<ds>/seed<S>_lr<LR>.csv: the chosen run per seed,
    laid out like the original results so the original aggregation code reads it. final/t1 holds
    Table 1 SASRec plus TIGER (tuned on its tuned datasets, Table 1 elsewhere)."""
    final = os.path.join(tune_dir(), 'final')
    if os.path.exists(final):
        shutil.rmtree(final)
    missing = collections.defaultdict(list)   # variant -> missing runs

    def put(v, out_model, root, ds, seed, lr, wd):
        p = run_path(v, ds, seed, lr, wd)
        if p is None:
            missing[v].append(f'{v} {ds} seed {seed} (lr {lr}, wd {wd})')
            return
        dst = os.path.join(root, 'runs', out_model, ds, f'seed{seed}_lr{lr}.csv')
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(p, dst)
        link_log(find_log(v, ds, seed, lr, wd), os.path.join(root, 'logs'), out_model, ds, seed, lr)

    for v in ['TIGER-atomic', 'TIGER-dec', 'TIGER-opq']:
        cfg = VARIANTS[v]
        for ds in cfg['datasets']:
            if ch_all[v][ds] is None:
                missing[v] += [f'{v} {ds} seed {s} (setting not chosen yet)' for s in cfg['seeds']]
                continue
            for s in cfg['seeds']:
                put(v, v, os.path.join(final, v), ds, s, *ch_all[v][ds])

    t1src = results_dir('reproduction')
    t1dst = os.path.join(final, 't1')
    for m in ['SASRec', 'TIGER']:
        for ds in ALL7:
            if m == 'TIGER' and ds in VARIANTS['TIGER']['datasets']:
                c = ch_all['TIGER'][ds]
                if c is None:
                    missing['TIGER'] += [f'TIGER {ds} seed {s} (setting not chosen yet)' for s in S5]
                    continue
                for s in S5:
                    put('TIGER', 'TIGER', t1dst, ds, s, *c)
                continue
            # every lr, so Table 1's per-seed lr selection (t1.load_runs) gives the same rows as Table 1
            for p in glob.glob(os.path.join(t1src, 'runs', m, ds, 'seed*_lr*.csv')):
                dst = os.path.join(t1dst, 'runs', m, ds, os.path.basename(p))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy(p, dst)
                seed, lr = os.path.basename(p)[4:8], os.path.basename(p)[11:-4]
                hits = sorted(glob.glob(os.path.join(t1src, 'logs', '**', f'{m}_{ds}_seed{seed}_lr{lr}-*.log'),
                                        recursive=True))
                link_log(hits[-1] if hits else None, os.path.join(t1dst, 'logs'), m, ds, int(seed), lr)
    return final, missing


def run_report(final, variant, label, color, name, title, desc, datasets, seeds, extra=None, models=None,
               tiger_label=None):
    """The variant's report (common/variant_report.py) on the tuned runs in results/final."""
    v = Variant(variant=variant, name=name, label=label, color=color, title=title, desc=desc,
                datasets=datasets or results.DATASETS, seeds=seeds or results.SEEDS, extra=extra or {},
                models=models, tiger_label=tiger_label or 'TIGER (semantic ID)')
    return write_report(v, os.path.join(final, variant), os.path.join(final, 't1'), verbose=False)


def compare(ch_all):
    """Tuned vs default (the original runs): test metrics over the same seeds."""
    md = ['## Tuned vs default setting (test, mean over the same seeds)', '',
          'Default = lr 0.003, wd 0.05 (the original runs). Δ = tuned − default; wins = seeds where tuned is higher.', '']
    for v in ORDER:
        cfg = VARIANTS[v]
        md += [f'### {v}', '', '| Dataset | chosen | n | N@10 default → tuned (Δ, wins) | Mem. default → tuned | '
               'Gen. default → tuned (Δ, wins) |', '|---|---|---|---|---|---|']
        for ds in cfg['datasets']:
            c = ch_all[v][ds]
            if c is None:
                md.append(f'| {ds} | not chosen yet | | | | |')
                continue
            if c == DEFAULT:
                md.append(f'| {ds} | default kept | | unchanged | unchanged | unchanged |')
                continue
            pairs = []
            for sd in cfg['seeds']:
                a, b = run_path(v, ds, sd, *DEFAULT), run_path(v, ds, sd, *c)
                if a and b:
                    pairs.append((read_run(a), read_run(b)))
            if not pairs:
                md.append(f'| {ds} | lr {c[0]}, wd {c[1]} | 0 | runs not finished | | |')
                continue

            def cell(k, wins=True):
                d0 = sum(x[k] for x, _ in pairs) / len(pairs)
                d1 = sum(y[k] for _, y in pairs) / len(pairs)
                w = sum(y[k] > x[k] for x, y in pairs)
                delta = f'{d1 - d0:+.4f}'.replace('0.', '.', 1)
                return f'{fmt(d0)} → {fmt(d1)}' + (f' ({delta}, {w}/{len(pairs)})' if wins else f' ({delta})')
            md.append(f'| {ds} | lr {c[0]}, wd {c[1]} | {len(pairs)} | {cell("ndcg")} | {cell("mem", False)} | {cell("gen")} |')
        md.append('')
    return md


def report():
    ch_all = {v: choices(v) for v in ORDER}
    md = ['# Hyperparameter tuning of the TIGER variants', '',
          f'Seed {TUNE_SEED}, lr ∈ {{{", ".join(LRS)}}} × weight decay ∈ {{{", ".join(WDS)}}}; '
          'cells are best validation NDCG@10 (best epoch). **Bold** = chosen setting. '
          'The default (lr 0.003, wd 0.05) is the Table 1 TIGER configuration. '
          '† best epoch ≥ 140 of 150 (may not have converged).', '']
    for v in ORDER:
        cfg = VARIANTS[v]
        md += [f'## {v}', '', '| Dataset | ' + ' | '.join(f'lr {lr}, wd {wd}' for lr in LRS for wd in WDS)
               + ' | chosen | Δ val vs default |', '|---|' + '---|' * (len(LRS) * len(WDS) + 2)]
        for ds in cfg['tune']:
            g, c = grid(v, ds), ch_all[v][ds]
            cells = []
            for k in g:
                r = g[k]
                s = '–' if r is None else f'{fmt(r["best_val"])} ({r["best_epoch"]}{"†" if r["best_epoch"] >= 140 else ""})'
                cells.append(f'**{s}**' if k == c else s)
            delta = '–' if c is None or g[DEFAULT] is None else fmt(g[c]['best_val'] - g[DEFAULT]['best_val'])
            md.append(f'| {ds} | ' + ' | '.join(cells) + f' | {"–" if c is None else f"lr {c[0]}, wd {c[1]}"} | {delta} |')
        rest = [ds for ds in cfg['datasets'] if ds not in cfg['tune']]
        if rest:
            md += ['', 'Not tuned (most frequent choice): ' + ', '.join(
                f'{ds} → ' + ('–' if ch_all[v][ds] is None else f'lr {ch_all[v][ds][0]}, wd {ch_all[v][ds][1]}')
                for ds in rest)]
        md.append('')

    md += compare(ch_all)
    final, missing = build_final(ch_all)
    allm = [x for v in ORDER for x in missing[v]]
    md += ['## Runs still missing', '', ('None.' if not allm else f'{len(allm)}: ' + ', '.join(allm)), '']
    note = (' Every TIGER variant (and base TIGER on Beauty, Sports, Yelp, Steam) uses the lr / weight decay '
            'chosen on seed 2024 validation; see tuning.md.')
    done = lambda *vs: not any(missing[v] for v in vs)
    reports = []
    if done('TIGER-atomic', 'TIGER'):
        reports.append(run_report(
            final, 'TIGER-atomic', 'TIGER (atomic ID)', '#ff7f0e', 'atomic', 'TIGER with atomic item IDs (tuned)',
            'TIGER (atomic ID): one token per item instead of a 4-token semantic ID.' + note,
            None, None, tiger_label='TIGER (semantic ID)'))
    if done('TIGER-dec', 'TIGER'):
        reports.append(run_report(
            final, 'TIGER-dec', 'TIGER (decoder-only)', '#2ca02c', 'decoder', 'TIGER as a decoder-only model (tuned)',
            'TIGER (decoder-only): the T5 encoder-decoder replaced by a causal GPT-2 decoder of 8 layers. '
            'Office left out for compute reasons.' + note,
            VARIANTS['TIGER-dec']['datasets'], None, tiger_label='TIGER (encoder-decoder)'))
    if done('TIGER-opq', 'TIGER'):
        with_atomic = done('TIGER-atomic')   # atomic rows only once atomic is tuned too
        reports.append(run_report(
            final, 'TIGER-opq', 'TIGER (OPQ ID)', '#9467bd', 'opq', 'TIGER with OPQ semantic IDs (tuned)',
            'TIGER (OPQ ID): semantic IDs from optimized product quantization instead of residual quantization. '
            'All models restricted to the same datasets and seeds.' + note,
            FOUR, S3,
            extra={'TIGER-atomic': ('TIGER (atomic ID)', '#ff7f0e', os.path.join(final, 'TIGER-atomic'))} if with_atomic else None,
            models=['SASRec', 'TIGER-atomic', 'TIGER-opq', 'TIGER'] if with_atomic else ['SASRec', 'TIGER-opq', 'TIGER'],
            tiger_label='TIGER (RQ ID)'))
    if reports:
        md += ['## Reports with the tuned runs', ''] + [f'- {os.path.relpath(r, tune_dir())}' for r in reports]
    os.makedirs(tune_dir(), exist_ok=True)
    open(os.path.join(tune_dir(), 'tuning.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))
    print(f'\nWrote {os.path.join(tune_dir(), "tuning.md")}')


def cli():
    p = argparse.ArgumentParser(description='Tuning of the TIGER variants: plan runs or write the report.')
    p.add_argument('cmd', choices=['plan', 'report'])
    p.add_argument('--phase', type=int, choices=[1, 2])
    a = p.parse_args()
    if a.cmd == 'plan':
        if not a.phase:
            p.error('plan needs --phase=1|2')
        plan(a.phase)
    else:
        report()


if __name__ == '__main__':
    cli()
