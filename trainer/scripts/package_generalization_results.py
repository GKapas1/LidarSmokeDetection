"""Package the completed one-seed generalization study for analysis elsewhere."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / 'runs/generalization_study_v1'
PILOT = ROOT / 'runs/generalization_pilot_v1'
DATA = ROOT / 'data/training/smoke_reviewed_split_arc6_test_20261223_v1'
OUTSIDE = ROOT / 'runs/distance_feature_study_v2/outside_selection_split.json'
MINING_SPLIT = ROOT / 'runs/offline_mining_v1/study_split_single.json'
MINING_ARCHIVE = ROOT / 'output/a9_mined_weights_and_split.zip'
DEST = ROOT / 'output/generalization_study_results_20261230.zip'
NAMES = [f'{exp}-20260920' for exp in ('a0', 'a1', 'a2', 'a3', 'a4', 'a5', 'a6', 'a7', 'a9')]

README = '''# Generalization study: results handoff

This package contains nine completed models, A0–A7 and A9, all with seed
20260920. Each has selection metrics, outside-selection diagnostics, ARC6 test
metrics, the model bundle, checkpoints, training history, configuration and logs.
The two earlier A0/A2 pilot runs are included separately. Seed 20260921 was not
run; its configuration files are present for provenance only.

Start with `runs/generalization_study_v1/evaluation_comparison.csv`. Individual
JSON reports and their binding files are in each model directory. The evaluation
freeze records bundle, dataset and split hashes; thresholds were selected during
development and saved in the bundles before these diagnostics. A9's training log
includes an earlier failed attempt, followed by the successful rerun. The earlier
failure was fixed by accepting string paths in MinedWeights.

The outside interval is part of development selection and comes from a recording
also used for training, so it is not an independent test. ARC6 was examined before
this study and its labels were informed by prior model predictions; the all-model
ARC6 comparison is descriptive, not a historically blinded benchmark. Metrics
cover labelled points. No individual point-level prediction files were generated.

`trainer/` is the actual local source snapshot, including the A9 fix and evaluation
launcher. `environment.json` records installed versions and the repository commit;
`local_trainer_changes.patch` records tracked trainer changes. Some saved config
files contain absolute paths from the original Windows machine and require adjustment.

The reviewed dataset manifest, splits and review provenance are included, but the
large NPZ point-cloud chunks are not. To reproduce inference, supply the matching
reviewed dataset chunks and verify them against its manifest. For A9 training, the
original mining archive in `inputs/` contains the 7,033 sidecars and the byte-exact
mining split. The same split is also included at
`runs/offline_mining_v1/study_split_single.json`; do not change its line endings,
because the sidecar metadata binds its file hash. The outside diagnostic split is
at `runs/distance_feature_study_v2/outside_selection_split.json`.

`SHA256SUMS.json` lists the SHA-256 hash of every other archive member. The separate
`.zip.sha256` file verifies the archive itself. Dataset chunks and future results
are intentionally not included; this is a local handoff, not a Git push.
'''


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def validate():
    freeze = json.loads((STUDY / 'evaluation_freeze.json').read_text(encoding='utf-8'))
    if freeze['models'] != NAMES or freeze['evaluations'] != 'both':
        raise ValueError('Frozen evaluation does not match the nine requested models')
    if freeze['manifest_sha256'] != sha(DATA / 'dataset_manifest.json'):
        raise ValueError('Dataset manifest differs from evaluation freeze')
    if freeze['training_split_sha256'] != sha(MINING_SPLIT) or freeze['outside_split_sha256'] != sha(OUTSIDE):
        raise ValueError('Split differs from evaluation freeze')
    for name in NAMES:
        run = STUDY / 'models' / name
        bundle_hash = sha(run / 'bundle.pt')
        if bundle_hash != freeze['bundle_sha256'][name]:
            raise ValueError(f'Bundle differs from evaluation freeze: {name}')
        for phase, partition, split in (('outside_selection', 'selection', OUTSIDE),
                                        ('arc6_test', 'test', run / 'split.json')):
            report_path = run / f'{phase}_metrics.json'
            binding_path = report_path.with_suffix('.binding.json')
            report = json.loads(report_path.read_text(encoding='utf-8'))
            binding = json.loads(binding_path.read_text(encoding='utf-8'))
            if (binding['bundle_sha256'] != bundle_hash or binding['manifest_sha256'] != freeze['manifest_sha256']
                or binding['split_sha256'] != sha(split) or binding['partition'] != partition
                or report['partition'] != partition):
                raise ValueError(f'Report binding mismatch: {report_path}')
    return freeze


def main():
    validate()
    files = {}
    excluded = {'.matplotlib', '__pycache__', '.pytest_cache', '.venv', 'smoke_trainer.egg-info'}
    def add_tree(path, prefix, omit=()):
        for item in path.rglob('*'):
            if item.is_file() and not any(part in excluded or part in omit for part in item.parts):
                files[f'{prefix}/{item.relative_to(path).as_posix()}'] = item
    add_tree(STUDY, 'runs/generalization_study_v1', ('.study.lock',))
    add_tree(PILOT, 'runs/generalization_pilot_v1', ('.study.lock',))
    add_tree(ROOT / 'trainer', 'trainer')
    add_tree(DATA, 'data/training/smoke_reviewed_split_arc6_test_20261223_v1', ('chunks',))
    files['runs/distance_feature_study_v2/outside_selection_split.json'] = OUTSIDE
    files['runs/offline_mining_v1/study_split_single.json'] = MINING_SPLIT
    files['runs/offline_mining_v1/full/metadata.json'] = ROOT / 'runs/offline_mining_v1/full/metadata.json'
    files['inputs/a9_mined_weights_and_split.zip'] = MINING_ARCHIVE
    versions = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True, check=True).stdout
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    diff = subprocess.run(['git', 'diff', '--binary', '--', 'trainer'], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    environment = {'python': sys.version, 'platform': platform.platform(), 'repository_commit': commit,
                   'pip_freeze': versions.splitlines(), 'gpu': 'NVIDIA GeForce RTX 3090',
                   'notes': 'Source snapshot includes local changes and untracked scripts; configs contain original machine paths.'}
    generated = {'README.md': README.encode('utf-8'), 'local_trainer_changes.patch': diff.encode('utf-8'),
                 'environment.json': (json.dumps(environment, indent=2) + '\n').encode('utf-8')}
    partial = DEST.with_suffix('.partial.zip')
    checksums = {}
    with zipfile.ZipFile(partial, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
        for name, data in generated.items():
            archive.writestr(name, data); checksums[name] = hashlib.sha256(data).hexdigest()
        for name, path in sorted(files.items()):
            data = path.read_bytes()
            archive.writestr(name, data); checksums[name] = hashlib.sha256(data).hexdigest()
        archive.writestr('SHA256SUMS.json', json.dumps(checksums, indent=2) + '\n')
    with zipfile.ZipFile(partial) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('ZIP integrity check failed')
        if set(archive.namelist()) != set(checksums) | {'SHA256SUMS.json'}:
            raise RuntimeError('Archive manifest differs from contents')
        for name, digest in checksums.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise RuntimeError(f'Checksum failed: {name}')
    partial.replace(DEST)
    digest = sha(DEST)
    DEST.with_suffix('.zip.sha256').write_text(f'{digest}  {DEST.name}\n', encoding='utf-8')
    print(f'{DEST}\n{len(checksums)} files, {DEST.stat().st_size:,} bytes\nSHA-256 {digest}')


if __name__ == '__main__':
    main()
