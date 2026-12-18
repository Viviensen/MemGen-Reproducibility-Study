"""The SLURM pipeline (reproduce.sh and experiments/*/submit.sh) against a fake sbatch and a
fake training call, so it runs anywhere: which runs get submitted, what one training task
runs, and how `reproduce.sh all` chains its stages."""
import os
import subprocess
import sys

import pytest
from conftest import ROOT, write_run

FAKE_SBATCH = """#!/bin/bash
n=$(( $(cat "$MOCK_DIR/next_id" 2>/dev/null || echo 100) + 1 )); echo $n > "$MOCK_DIR/next_id"
echo "$n $*" >> "$MOCK_DIR/sbatch.log"; echo $n
"""
# main.py records its arguments and writes a finished result csv; any other call is real python
FAKE_PYTHON = """#!/bin/bash
if [ "${1:-}" == "main.py" ]; then
    echo "$PWD $*" >> "$MOCK_DIR/main.log"
    for a in "$@"; do case "$a" in --eval_results_file=*) f="${a#*=}" ;; esac; done
    [ -n "${MOCK_NO_TEST_ROW:-}" ] && { echo "epoch,split,ndcg@10" > "$f"; exit 0; }
    printf 'epoch,split,ndcg@10\\n2,val,0.1\\n2,test,0.1\\n' > "$f"
    exit 0
fi
exec %s "$@"
"""


@pytest.fixture
def sh(results_root, tmp_path):
    """Runs a command of the pipeline with the fakes on PATH; returns (exit code, output)."""
    mock = tmp_path / 'mock'
    mock.mkdir()
    for name, text in [('sbatch', FAKE_SBATCH), ('python', FAKE_PYTHON % sys.executable)]:
        (mock / name).write_text(text)
        (mock / name).chmod(0o755)
    env = {**os.environ, 'PATH': f'{mock}:{os.environ["PATH"]}', 'MOCK_DIR': str(mock),
           'SKIP_ACTIVATE': '1', 'WORK_DIR': str(tmp_path / 'work')}

    def run(cmd, **extra_env):
        p = subprocess.run(['bash', '-c', cmd], cwd=ROOT, env={**env, **extra_env},
                           capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr
    run.mock = mock
    return run


def n_tasks(output):
    return int(output.split(' tasks in total')[-2].split()[-1])


@pytest.mark.parametrize('cmd, expected', [
    ('reproduction', 105),            # 7 datasets x 5 seeds x (2 SASRec lrs + 1 TIGER lr)
    ('scaling --phase=1', 64),        # 2 models x 4 sizes x 4 datasets x 2 lrs
    ('decoder', 30), ('atomic', 35), ('opq', 12),
    ('reproduction --datasets=Beauty,Yelp --seeds=2024', 6),
    ('atomic --datasets=Beauty --seeds=2024,2025', 2),
])
def test_dry_run_plans_every_run(sh, cmd, expected, results_root):
    code, out = sh(f'bash reproduce.sh {cmd} --dry-run')
    assert code == 0, out
    assert n_tasks(out) == expected
    assert not os.listdir(results_root)          # a dry run writes nothing
    assert not os.path.exists(sh.mock / 'sbatch.log')


def test_finished_runs_are_not_resubmitted(sh, results_root):
    runs = results_root / 'opq' / 'results' / 'runs' / 'TIGER-opq' / 'Beauty'
    write_run(runs / 'seed2024_lr0.003.csv', 0.2)
    write_run(runs / 'seed2025_lr0.003.csv', 0.2, finished=False)   # unfinished: resubmitted
    code, out = sh('bash reproduce.sh opq --dry-run')
    assert n_tasks(out) == 11


def test_bad_options_are_rejected(sh):
    assert sh('bash reproduce.sh atomic --phase=1')[0] != 0          # atomic has no phases
    assert sh('bash reproduce.sh scaling --dry-run')[0] != 0         # scaling needs --phase
    assert sh('bash reproduce.sh atomic --datasets=Nope --dry-run')[0] != 0
    assert sh('bash reproduce.sh nonsense')[0] != 0


def test_training_waits_for_data_preparation(sh):
    code, out = sh('bash reproduce.sh reproduction --datasets=Beauty --seeds=2024')
    assert code == 0, out
    jobs = (sh.mock / 'sbatch.log').read_text().splitlines()
    prep_id = jobs[0].split()[0]
    assert '--job-name=memgen_prep' in jobs[0] and '--dependency' not in jobs[0]
    assert all(f'--dependency=afterok:{prep_id}' in j for j in jobs[1:]) and len(jobs) == 3


def test_a_training_task_runs_main_py_and_keeps_only_finished_results(sh, results_root):
    code, out = sh('bash reproduce.sh atomic --datasets=Beauty --seeds=2024')
    assert code == 0, out
    task_file = (sh.mock / 'sbatch.log').read_text().split('--wrap=bash ')[1].split()[1]
    id_file = sh.mock.parent / 'work' / 'atomic' / 'item_ids' / 'TIGER-atomic_Beauty_seed2024_lr0.003.json'
    id_file.parent.mkdir(parents=True)
    id_file.write_text('stale')

    code, out = sh(f'bash experiments/common/run_train.sh {task_file} 1')
    assert code == 0, out
    result = results_root / 'atomic' / 'results' / 'runs' / 'TIGER-atomic' / 'Beauty' / 'seed2024_lr0.003.csv'
    assert result.exists() and not os.path.exists(f'{result}.partial')
    assert not id_file.exists()                                   # the per-run ID file is rebuilt
    cwd, call = (sh.mock / 'main.log').read_text().split(' ', 1)
    assert cwd == os.path.join(ROOT, 'MemGen-GR')                 # runs the baseline's main.py
    for arg in ['--model=TIGER', '--rq_n_codebooks=1', '--rq_codebook_size=-1', '--dataset=AmazonReviews2014',
                '--category=Beauty', '--rand_seed=2024', '--lr=0.003', '--epochs=150',
                f'--sem_ids_path={id_file}', '--run_id=TIGER-atomic_Beauty_seed2024_lr0.003']:
        assert arg in call.split(), arg

    code, out = sh(f'bash experiments/common/run_train.sh {task_file} 1')   # second time: skipped
    assert 'Already finished' in out and len((sh.mock / 'main.log').read_text().splitlines()) == 1


def test_a_run_without_test_row_fails_and_leaves_no_result(sh, results_root):
    sh('bash reproduce.sh opq --datasets=Beauty --seeds=2024')
    task_file = (sh.mock / 'sbatch.log').read_text().split('--wrap=bash ')[1].split()[1]
    code, out = sh(f'bash experiments/common/run_train.sh {task_file} 1', MOCK_NO_TEST_ROW='1')
    assert code != 0 and 'without a test row' in out
    assert not (results_root / 'opq' / 'results' / 'runs' / 'TIGER-opq' / 'Beauty' / 'seed2024_lr0.003.csv').exists()


def test_all_submits_stage_1_and_chains_the_next_stage(sh):
    code, out = sh('bash reproduce.sh all')
    assert code == 0, out
    jobs = (sh.mock / 'sbatch.log').read_text().splitlines()
    driver = jobs[-1]
    stage1_ids = ':'.join(j.split()[0] for j in jobs[:-1])
    assert '--job-name=memgen_stage2' in driver
    assert f'--dependency=afterany:{stage1_ids}' in driver
    assert 'reproduce.sh all --from=2' in driver


def test_all_dry_run_walks_every_stage(sh, results_root):
    code, out = sh('bash reproduce.sh all --dry-run')
    assert code == 0, out
    assert all(f'==== Stage {s} of 5' in out for s in range(1, 6))
    assert 'Dry run: nothing was submitted or written' in out
    assert not os.listdir(results_root)


def test_help_lists_every_experiment(sh):
    code, out = sh('bash reproduce.sh --help')
    assert code == 0
    for e in ['reproduction', 'ensemble', 'token_analysis', 'scaling', 'decoder', 'atomic', 'opq', 'tuning']:
        assert e in out
