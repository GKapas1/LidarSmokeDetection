"""Create and verify a portable archive of completed distance-study results."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / 'runs/distance_feature_study_v2'
DEST = ROOT / 'output/distance_feature_study_results_20261229.zip'
SOURCE = ROOT / 'data/training/smoke_reviewed_split_arc6_test_20261223_v1'
RESTRICTED = ROOT / 'data/training/smoke_restricted_arc6_test_v2'

README = '''# Distance-feature study: completed results

This handoff contains the 15 completed LP10 radius-1 training runs, model bundles,
checkpoints, configurations, training histories, selection metrics and plots.
Ten of those models also have outside-selection and ARC6 test reports. Five
baseline models using seed 20260921 were trained but intentionally not evaluated.
The other 45 planned training runs were not completed. No radius-3 model was trained.

Start with `results/completed_models_diagnostic_comparison.csv` and the individual
`results/<run>/outside_selection_metrics.json` and `arc6_test_metrics.json` files.
The outside split is a development interval from a training recording and was used
for selection. Its scores are not an independent test. ARC6 labels were informed
by earlier model predictions; ARC6 is not a historically blinded benchmark. Scores
use the threshold saved in each model bundle. The model list and bundle checksums
were frozen before these ARC6 evaluations.

`trainer/` is a snapshot of the local trainer source, scripts, tests and instructions.
`dataset_metadata/` includes the manifests, splits and review provenance; NPZ data
chunks are not included. Individual point-level predictions are not included:
evaluation produced aggregate metrics and range strata. The full reviewed dataset
and matching restricted dataset are needed to reproduce inference or inspect points.
Their manifest paths are relative to their original dataset directories; copy the
matching chunks into those directories and verify them against the manifests.

The saved training configs contain absolute paths from the original Windows machine.
They are retained as provenance and must be adjusted for a new machine. Saved model
splits and manifests are checksum-bound, so use the matching dataset with each model:
`restricted-*` models use the restricted manifest, and other models use the reviewed
manifest. For evaluation install the included trainer and an appropriate PyTorch build,
then run `python -m smoke_trainer.cli evaluate` with the bundle, matching manifest,
saved model `split.json`, `--partition test --transfer-strata`, and a fresh output.
Do not tune on ARC6. This archive contains no results for the unrun experiments.

`SHA256SUMS.json` lists the SHA-256 hash of every other archive member. The separate
`.zip.sha256` file verifies the archive itself. `environment.json` records installed
versions and the repository commit; the included source snapshot is authoritative
because additional scripts were uncommitted at packaging time.
'''


def main():
    completed = sorted(p for p in STUDY.iterdir() if p.is_dir() and (p / 'bundle.pt').is_file())
    if len(completed) != 15:
        raise RuntimeError(f'Expected 15 completed runs, found {len(completed)}')
    files = {}
    def add_tree(path, prefix, excluded=()):
        for item in path.rglob('*'):
            if item.is_file() and not any(part in excluded for part in item.parts):
                files[f'{prefix}/{item.relative_to(path).as_posix()}'] = item

    excluded = ('.matplotlib', '__pycache__', '.pytest_cache', '.venv', 'smoke_trainer.egg-info')
    for run in completed:
        add_tree(run, f'results/{run.name}', excluded)
    for name in ('completed_models_diagnostic_comparison.csv', 'completed_models_arc6_freeze.json',
                 'completed_evaluation_status.json', 'dataset_binding.json', 'selection_comparison.csv',
                 'outside_selection_split.json', 'study_split_single.json', 'parallel_status.json', 'parallel_paused.json'):
        path = STUDY / name
        if path.is_file(): files[f'results/{name}'] = path
    add_tree(STUDY / 'setup', 'results/setup')
    add_tree(STUDY / 'parallel_logs', 'results/parallel_logs')
    for path in STUDY.glob('*.log'):
        files[f'results/{path.name}'] = path
    add_tree(ROOT / 'trainer', 'trainer', excluded)
    add_tree(SOURCE, 'dataset_metadata/reviewed', ('chunks',))
    add_tree(RESTRICTED, 'dataset_metadata/restricted', ('chunks',))
    versions = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True, check=True).stdout
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    env = {'python': sys.version, 'platform': platform.platform(), 'repository_commit': commit,
           'pip_freeze': versions.splitlines(), 'gpu': 'NVIDIA GeForce RTX 3090',
           'notes': 'Source snapshot includes uncommitted handoff scripts; configs contain original machine paths.'}
    generated = {'README.md': README.encode('utf-8'),
                 'environment.json': (json.dumps(env, indent=2) + '\n').encode('utf-8')}
    DEST.parent.mkdir(parents=True, exist_ok=True)
    partial = DEST.with_suffix('.partial.zip')
    checksums = {}
    with zipfile.ZipFile(partial, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
        for name, data in generated.items():
            archive.writestr(name, data)
            checksums[name] = hashlib.sha256(data).hexdigest()
        for name, path in sorted(files.items()):
            data = path.read_bytes()
            archive.writestr(name, data)
            checksums[name] = hashlib.sha256(data).hexdigest()
        archive.writestr('SHA256SUMS.json', json.dumps(checksums, indent=2) + '\n')
    with zipfile.ZipFile(partial) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('ZIP integrity check failed')
        for name, digest in checksums.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise RuntimeError(f'Checksum failed: {name}')
        archived = set(archive.namelist())
        if set(checksums) | {'SHA256SUMS.json'} != archived:
            raise RuntimeError('Archive manifest does not match contents')
    partial.replace(DEST)
    digest = hashlib.sha256(DEST.read_bytes()).hexdigest()
    DEST.with_suffix('.zip.sha256').write_text(f'{digest}  {DEST.name}\n', encoding='utf-8')
    print(f'{DEST}\n{len(checksums)} files, {DEST.stat().st_size:,} bytes\nSHA-256 {digest}')


if __name__ == '__main__':
    main()
