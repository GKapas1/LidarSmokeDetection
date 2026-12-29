"""Evaluate the selected completed distance-study bundles, without resuming training."""
import hashlib
import json
from pathlib import Path
import traceback

import run_distance_parallel as queue


def main():
    out = queue.OUT
    names = sorted(p.name for p in out.iterdir() if p.is_dir() and (p / 'bundle.pt').is_file()
                   and (not p.name.startswith('baseline-') or p.name.endswith('-20260920')))
    if len(names) != 10:
        raise RuntimeError(f'Expected the 10 selected completed models, found {len(names)}: {names}')
    binding = json.loads((out / 'dataset_binding.json').read_text(encoding='utf-8'))
    freeze_path = out / 'completed_models_arc6_freeze.json'
    freeze = {'policy': 'All completed non-baseline models; baseline seed 20260920; saved thresholds; descriptive ARC6 comparison',
              'models': names, 'bundle_sha256': {n: hashlib.sha256((out / n / 'bundle.pt').read_bytes()).hexdigest() for n in names},
              'dataset_binding': binding}
    if freeze_path.exists():
        if json.loads(freeze_path.read_text(encoding='utf-8')) != freeze:
            raise RuntimeError('Existing completed-model freeze differs; do not overwrite it')
    else:
        queue.atomic_json(freeze_path, freeze)
    state = {'models': names, 'total_per_phase': len(names), 'phase': 'outside', 'completed': 0, 'active': None, 'error': None}
    status_path = out / 'completed_evaluation_status.json'
    def save():
        state['updated_utc'] = queue.now()
        queue.atomic_json(status_path, state)
    try:
        for phase in ('outside', 'arc6'):
            state.update(phase=phase, completed=0)
            for name in names:
                state['active'] = name; save()
                print(f'{phase}: {name}', flush=True)
                queue.execute(name, phase)
                state['completed'] += 1; save()
            if phase == 'outside':
                queue.study.summarize(out)
        state.update(phase='complete', active=None); save()
    except Exception as exc:
        state.update(phase='failed', error=str(exc)); save()
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()
