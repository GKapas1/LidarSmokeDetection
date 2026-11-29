"""Run the corrected comparison with a bounded number of concurrent jobs."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback

from run_corrected_comparison import prepare, compare

REPO = Path(__file__).resolve().parents[2]
LOCK = threading.Lock()

def now():
    return datetime.now(timezone.utc).isoformat()

def write_status(root, state):
    with LOCK:
        tmp = root / 'status.json.tmp'
        tmp.write_text(json.dumps(state, indent=2) + '\n', encoding='utf-8')
        for attempt in range(10):
            try:
                os.replace(tmp, root / 'status.json')
                break
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.1)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', default='corrected-parallel-20261129')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--seeds', type=int, nargs='+', default=[20260920])
    args = parser.parse_args()
    if not args.prefix.replace('-', '').replace('_', '').isalnum() or args.workers < 1:
        parser.error('Invalid prefix or worker count')
    root = REPO / 'runs' / args.prefix
    root.mkdir(parents=True, exist_ok=False)
    setup = root / 'setup'
    setup.mkdir()
    logs = root / 'logs'
    logs.mkdir()
    state = {'started_utc': now(), 'phase': 'preparing and verifying datasets', 'workers': args.workers, 'jobs': {}}
    write_status(root, state)
    try:
        snapshot = root / 'provenance'
        snapshot.mkdir()
        shutil.copytree(REPO / 'trainer', snapshot / 'trainer', ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.pytest_cache', '*.egg-info'))
        for name, command in [('git-commit.txt', ['git', 'rev-parse', 'HEAD']), ('git-status.txt', ['git', 'status', '--short']), ('git-diff.patch', ['git', 'diff', '--binary']), ('python-packages.txt', [sys.executable, '-m', 'pip', 'freeze']), ('gpu.txt', ['nvidia-smi', '-q'])]:
            result = subprocess.run(command, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            (snapshot / name).write_bytes(result.stdout)
        jobs = prepare(REPO, setup, args.seeds, 'cuda')
        state['phase'] = 'running'
        state['jobs'] = {job['name']: {'phase': 'queued'} for job in jobs}
        write_status(root, state)
        cli = [sys.executable, '-u', '-m', 'smoke_trainer.cli']
        def run(job):
            name = job['name']
            directory = root / name
            with (logs / (name + '.log')).open('w', encoding='utf-8', buffering=1) as log:
                def stage(phase, command):
                    with LOCK:
                        state['jobs'][name] = {'phase': phase, 'started_utc': now()}
                    write_status(root, state)
                    print(f'[{now()}] {phase}: {command!r}', file=log, flush=True)
                    subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
                try:
                    stage('training', [*cli, 'train', '--config', job['config'], '--run-name', name])
                    for test in ('car', 'arc6'):
                        stage('evaluating ' + test, [*cli, 'evaluate', '--bundle', str(directory / 'bundle.pt'), '--manifest', job[test + '_manifest'], '--split', job[test + '_split'], '--partition', 'test', '--output', str(directory / (test + '_test_metrics.json')), '--device', 'cuda'])
                    result = {'phase': 'completed', 'finished_utc': now()}
                except Exception:
                    traceback.print_exc(file=log)
                    result = {'phase': 'failed', 'finished_utc': now(), 'log': str(log.name)}
            with LOCK:
                state['jobs'][name] = result
            write_status(root, state)
            return result
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run, job) for job in jobs]
            for future in as_completed(futures):
                future.result()
                compare(root, jobs)
        state['phase'] = 'completed' if all(j['phase'] == 'completed' for j in state['jobs'].values()) else 'finished with failures'
        state['finished_utc'] = now()
        write_status(root, state)
    except Exception:
        state['phase'] = 'failed'
        state['error'] = traceback.format_exc()
        state['finished_utc'] = now()
        write_status(root, state)
        raise

if __name__ == '__main__':
    main()
