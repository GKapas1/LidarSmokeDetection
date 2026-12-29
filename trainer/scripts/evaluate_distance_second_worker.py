"""Evaluate the latter half of the frozen completed-model list concurrently."""
import json
import os
import subprocess
import sys

import run_distance_parallel as queue


def main():
    out = queue.OUT
    freeze = json.loads((out / 'completed_models_arc6_freeze.json').read_text(encoding='utf-8'))
    for name in reversed(freeze['models'][5:]):
        directory = out / name
        report = directory / 'arc6_test_metrics.json'
        if report.exists():
            continue
        dataset = queue.RESTRICTED if name.startswith('restricted-') else queue.DATA
        partial = directory / 'arc6_second_worker.partial.json'
        log = out / 'parallel_logs' / (name + '-arc6-second-worker.log')
        command = [sys.executable, '-u', '-m', 'smoke_trainer.cli', 'evaluate',
                   '--bundle', str(directory / 'bundle.pt'), '--manifest', str(dataset / 'dataset_manifest.json'),
                   '--split', str(directory / 'split.json'), '--partition', 'test', '--transfer-strata',
                   '--device', 'cuda', '--output', str(partial)]
        print(f'arc6 second worker: {name}', flush=True)
        with log.open('a', encoding='utf-8') as stream:
            result = subprocess.run(command, cwd=queue.ROOT, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{name} failed ({result.returncode}); see {log}')
        if report.exists():
            partial.unlink()
        else:
            os.replace(partial, report)


if __name__ == '__main__':
    main()
