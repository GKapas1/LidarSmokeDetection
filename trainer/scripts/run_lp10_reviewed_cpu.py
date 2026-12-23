"""Train the reviewed radius-3 LP10 on the 2026-12-23 split and evaluate ARC6."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from filelock import FileLock
import torch

from smoke_trainer.config import load_config
from smoke_trainer.data import UnifiedDataset, frame_refs, load_split_plan
from smoke_trainer.schema import sha256_file

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / 'data/training/smoke_reviewed_split_arc6_test_20261223_v1'
DEFAULT_OUTPUT = ROOT / 'runs/lp10-reviewed-20261223-cpu'
ARC6 = '2024-11-18-17-13-09'
ARC7 = '2024-11-18-17-31-36'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=DEFAULT_DATA, help='extracted dataset folder')
    p.add_argument('--output', type=Path, default=DEFAULT_OUTPUT, help='experiment folder')
    p.add_argument('--prepare-only', action='store_true', help='verify data and write config, without training')
    args = p.parse_args()
    data, output = args.data.expanduser().resolve(), args.output.expanduser().resolve()
    manifest, split_path = data / 'dataset_manifest.json', data / 'split_single.json'
    print('Verifying all dataset chunk checksums (this can take a while)...', flush=True)
    dataset = UnifiedDataset(manifest, verify_checksums=True)
    split = load_split_plan(dataset, split_path)
    for role in ('train', 'selection', 'calibration', 'test'):
        refs = frame_refs(split, role)
        if not refs:
            raise ValueError(f'Empty {role} partition')
        sessions = {dataset.chunks[r.chunk_index].session_id for r in refs}
        if (role == 'test' and sessions != {ARC6}) or (role != 'test' and ARC6 in sessions):
            raise ValueError(f'Unexpected ARC6 membership in {role}: {sessions}')
        if role == 'train' and ARC7 not in sessions:
            raise ValueError('ARC7 missing from training')
        print(f'{role}: {len(refs)} frames', flush=True)
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / '.lock', timeout=0):
        cfg = output / 'config.toml'
        # Four-hour GPU budget is intentionally removed for CPU training.
        text = f'''[model]
name = "context_local_pointnet"
adapter = "context_voxel_points"
point_widths = [64, 128]
head_widths = [64]
context_radius_voxels = 3

[data]
manifest = {json.dumps(str(manifest))}
split = {json.dumps(str(split_path))}
verify_checksums = false
point_validity = "finite_nonzero_xyz_and_intensity"
voxel_size_m = 0.1
history_length = 5
maximum_time_gap_s = 0.25

[training]
seed = 20260920
device = "cpu"
epochs = 30
learning_rate = 0.001
weight_decay = 0.0001
positive_weight = 8.0
patience = 5
max_hours = 1000000.0
max_optimizer_steps_per_epoch = 1400
yaw_augmentation_deg = 180.0
pitch_augmentation_deg = 0.0
roll_augmentation_deg = 0.0
frame_sampling = "interleaved"

[output]
root = {json.dumps(str(output))}
'''
        if cfg.exists() and cfg.read_text() != text:
            raise ValueError(f'Existing configuration differs: {cfg}; use a new --output')
        cfg.write_text(text)
        load_config(cfg)
        binding = output / 'dataset_binding.json'
        metadata = {'manifest_sha256': dataset.manifest_sha256, 'split_sha256': split['split_sha256']}
        if binding.exists() and json.loads(binding.read_text()) != metadata:
            raise ValueError('Dataset or split changed; use a new --output')
        binding.write_text(json.dumps(metadata, indent=2) + '\n')
        print(f'Configuration: {cfg}', flush=True)
        if args.prepare_only:
            return
        run = output / 'model'
        bundle = run / 'bundle.pt'
        cli = [sys.executable, '-u', '-m', 'smoke_trainer.cli']
        if not bundle.exists():
            if run.exists() and not ((run / 'last.pt').is_file() and (run / 'history.json').is_file()):
                raise RuntimeError(f'{run} has no complete checkpoint. Move or rename this incomplete folder before retrying.')
            target = ['--resume-run', str(run)] if run.exists() else ['--run-name', 'model']
            print('Starting or resuming training; progress.json updates every 25 training frames.', flush=True)
            subprocess.run([*cli, 'train', '--config', str(cfg), *target], cwd=ROOT, check=True)
        model = torch.load(bundle, map_location='cpu', weights_only=False)
        if model['manifest_sha256'] != metadata['manifest_sha256'] or model['split_sha256'] != metadata['split_sha256']:
            raise ValueError('Bundle does not match the dataset and split')
        frozen = {'bundle_sha256': sha256_file(bundle), 'threshold': float(model['threshold']), **metadata}
        frozen_path = output / 'frozen_operating_point.json'
        if frozen_path.exists() and json.loads(frozen_path.read_text()) != frozen:
            raise ValueError('Frozen operating point changed; use a new --output')
        frozen_path.write_text(json.dumps(frozen, indent=2) + '\n')
        report = run / 'arc6_test_metrics.json'
        if not report.exists():
            partial = run / 'arc6_test_metrics.partial.json'
            print('Training and threshold frozen. Evaluating all ARC6 test frames; this may take a long time.', flush=True)
            subprocess.run([*cli, 'evaluate', '--bundle', str(bundle), '--manifest', str(manifest),
                            '--split', str(split_path), '--partition', 'test', '--output', str(partial),
                            '--device', 'cpu'], cwd=ROOT, check=True)
            partial.replace(report)
        print(f'Complete. ARC6 report: {report}', flush=True)


if __name__ == '__main__':
    main()
