"""Run the prepared distance study with bounded GPU concurrency and final ARC6 evaluation."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from filelock import FileLock
import run_distance_feature_study as study

ROOT = study.ROOT
OUT = ROOT / 'runs/distance_feature_study_v2'
DATA = study.DEFAULT_DATA
RESTRICTED = DATA.parent / 'smoke_restricted_arc6_test_v2'


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    temp = path.with_suffix('.partial.json')
    temp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    os.replace(temp, path)


def execute(name, phase):
    directory = OUT / name
    bundle = directory / 'bundle.pt'
    restricted = name.startswith('restricted-')
    dataset = RESTRICTED if restricted else DATA
    manifest = dataset / 'dataset_manifest.json'
    log = OUT / 'parallel_logs' / (name + '-' + phase + '.log')
    if phase == 'train':
        if bundle.exists():
            return
        if directory.exists():
            if not (directory.joinpath('last.pt').is_file() and directory.joinpath('history.json').is_file()):
                raise RuntimeError(f'{directory} has no complete checkpoint; inspect it before resuming')
            target = ['--resume-run', str(directory)]
        else:
            target = ['--run-name', name]
        cmd = [sys.executable, '-u', '-m', 'smoke_trainer.cli', 'train', '--config',
               str(OUT / 'setup' / (name + '.toml')), *target]
    else:
        result = directory / ('outside_selection_metrics.json' if phase == 'outside' else 'arc6_test_metrics.json')
        if result.exists():
            return
        split = ((RESTRICTED / 'outside_selection_split.json' if restricted else OUT / 'outside_selection_split.json')
                 if phase == 'outside' else directory / 'split.json')
        partial = result.with_suffix('.partial.json')
        cmd = [sys.executable, '-u', '-m', 'smoke_trainer.cli', 'evaluate', '--bundle', str(bundle),
               '--manifest', str(manifest), '--split', str(split), '--partition',
               'selection' if phase == 'outside' else 'test', '--transfer-strata', '--device', 'cuda',
               '--output', str(partial)]
    with log.open('a', encoding='utf-8') as stream:
        stream.write(f'\n[{now()}] Starting {phase}\n'); stream.flush()
        completed = subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f'{name} {phase} exited {completed.returncode}; see {log}')
    if phase != 'train':
        if not partial.is_file():
            raise RuntimeError(f'{name} {phase} did not produce its report; see {log}')
        os.replace(partial, result)
    elif not bundle.is_file():
        raise RuntimeError(f'{name} did not produce a bundle; see {log}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--arc6-all', action='store_true', help='Evaluate every frozen bundle on ARC6 after all development work')
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error('workers must be between 1 and 4')
    import torch
    if not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    configs = sorted((OUT / 'setup').glob('*.toml'), key=lambda p: ('lp10r3' in p.name, p.name))
    if len(configs) != 60 or not (OUT / 'dataset_binding.json').is_file():
        raise RuntimeError('Expected all 60 prepared configurations and dataset binding')
    names = [p.stem for p in configs]
    (OUT / 'parallel_logs').mkdir(exist_ok=True)
    state = {'started_utc': now(), 'workers': args.workers, 'total': len(names), 'phase': 'starting', 'active': [], 'errors': []}
    status_path = OUT / 'parallel_status.json'
    def save():
        state['updated_utc'] = now()
        atomic_json(status_path, state)

    with FileLock(OUT / '.study.lock', timeout=0):
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for phase in (['train', 'outside', 'arc6'] if args.arc6_all else ['train', 'outside']):
                if phase == 'arc6':
                    # The complete comparison and all thresholds are fixed before opening ARC6.
                    hashes = {name: hashlib.sha256((OUT / name / 'bundle.pt').read_bytes()).hexdigest()
                              for name in names}
                    freeze = {'created_utc': now(), 'policy': 'all 60 bundles, descriptive comparison; fixed bundle thresholds',
                              'models': names, 'bundle_sha256': hashes,
                              'dataset_binding': json.loads((OUT / 'dataset_binding.json').read_text(encoding='utf-8'))}
                    freeze_path = OUT / 'arc6_evaluation_freeze.json'
                    if not freeze_path.exists():
                        atomic_json(freeze_path, freeze)
                    else:
                        old = json.loads(freeze_path.read_text(encoding='utf-8'))
                        if any(old.get(key) != freeze[key] for key in ('models', 'bundle_sha256', 'dataset_binding')):
                            raise RuntimeError('Existing ARC6 freeze differs from current models or dataset')
                state.update(phase=phase, completed=0, active=[], errors=[]); save()
                pending = iter(names)
                active = {}
                failed = False
                while True:
                    while len(active) < args.workers and not failed:
                        name = next(pending, None)
                        if name is None:
                            break
                        active[pool.submit(execute, name, phase)] = name
                    state['active'] = list(active.values()); save()
                    if not active:
                        break
                    done, _ = wait(active, timeout=5, return_when=FIRST_COMPLETED)
                    for future in done:
                        name = active.pop(future)
                        try:
                            future.result()
                            state['completed'] += 1
                        except Exception as exc:
                            state['errors'].append(str(exc)); failed = True
                    if phase == 'outside' and done:
                        study.summarize(OUT)
                    save()
                if failed:
                    state['phase'] = 'failed'; state['active'] = []; save()
                    raise RuntimeError('Queue stopped after an error; see parallel_status.json')
        state['phase'] = 'complete'; state['active'] = []; save()


if __name__ == '__main__':
    main()
