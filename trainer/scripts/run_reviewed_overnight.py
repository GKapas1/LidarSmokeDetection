"""Run the reviewed-data model and spatial sweep on a CUDA training machine."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from filelock import FileLock
import torch

from prepare_all_car_options import MODELS
from run_corrected_comparison import matched_split, write_fixed
from smoke_trainer.config import load_config
from smoke_trainer.data import ROLES, UnifiedDataset, frame_refs, load_split_plan, temporal_target_refs
from smoke_trainer.schema import sha256_file

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (20260920, 20260921, 20260922, 20260923)
WINDOW = {'history_length': 5, 'maximum_time_gap_s': .25}
PARAMS = MODELS['voxel'][2]
VARIANTS = {
    'pos4': ('positive_weight', 4), 'pos12': ('positive_weight', 12),
    'lr-half': ('learning_rate', .0005), 'lr-double': ('learning_rate', .002),
    'decay-high': ('weight_decay', .001), 'wide': ('width', 'wide'),
    'narrow': ('width', 'narrow'), 'geometry': ('adapter', 'geometry_context_voxel_points'),
    'weak-clean': ('weak_clean_weight', 2.0),
}


def recipes():
    jobs = []
    def add(name, family, model, adapter, voxel, radius, seed, variant=None):
        jobs.append(dict(name=f'{name}-{seed}', recipe=name, family=family, model=model,
                         adapter=adapter, voxel=voxel, radius=radius, seed=seed, variant=variant))
    for family in ('l1', 'g1', 'gt'):
        model, adapter, _ = MODELS[family]
        add(family, family, model, adapter, .1, None, SEEDS[0])
    for voxel in (8, 12, 20):
        for radius in (1, 2, 3):
            add(f'lv-v{voxel}-r{radius}', 'lv', 'context_voxel_pointnet', 'context_voxel_points', voxel / 100, radius, SEEDS[0])
    for voxel in (6, 8, 10, 12, 15, 20):
        for radius in (1, 2, 3):
            add(f'lp-v{voxel}-r{radius}', 'spatial', 'context_local_pointnet', 'context_voxel_points', voxel / 100, radius, SEEDS[0])
    for voxel in (8, 20):
        add(f'lp-v{voxel}-no-context', 'spatial', 'local_pointnet', 'voxel_points', voxel / 100, None, SEEDS[0])
    for variant in VARIANTS:
        for seed in SEEDS[:2]:
            add(f'lp-{variant}', 'hyper', 'context_local_pointnet', 'context_voxel_points', .2, 1, seed, variant)
    assert len(jobs) == 50 and len({j['name'] for j in jobs}) == 50
    return jobs


def confirmation(variants):
    by_name = {j['variant']: j for j in recipes() if j['family'] == 'hyper' and j['seed'] == SEEDS[0]}
    return [dict(by_name[v], name=f'lp-{v}-{s}', seed=s) for v in variants for s in SEEDS[2:]]


def config(job, data, output, split):
    family = job['family']
    params = MODELS[family][2] if family in ('l1', 'g1', 'gt') else PARAMS
    variant = job['variant']
    training = {'seed': job['seed'], 'device': 'cuda', 'epochs': 30, 'learning_rate': .001,
                'weight_decay': .0001, 'positive_weight': 8.0, 'patience': 5, 'max_hours': 4.0,
                'max_optimizer_steps_per_epoch': 1400, 'yaw_augmentation_deg': 180.0,
                'pitch_augmentation_deg': 0.0, 'roll_augmentation_deg': 0.0, 'frame_sampling': 'interleaved'}
    adapter = job['adapter']
    if variant:
        key, value = VARIANTS[variant]
        if key == 'adapter': adapter = value
        elif key == 'width':
            params = 'point_widths = [96, 192]\nhead_widths = [96]' if value == 'wide' else 'point_widths = [32, 64]\nhead_widths = [32]'
        else: training[key] = value
    model = f'[model]\nname = {json.dumps(job["model"])}\nadapter = {json.dumps(adapter)}\n{params}\n'
    if job['radius'] is not None: model += f'context_radius_voxels = {job["radius"]}\n'
    sections = {'data': {'manifest': str(data / 'dataset_manifest.json'), 'split': str(split),
                         'verify_checksums': False, 'point_validity': 'finite_nonzero_xyz_and_intensity',
                         'voxel_size_m': job['voxel'], **WINDOW},
                'training': training, 'output': {'root': str(output)}}
    for section, values in sections.items():
        model += f'\n[{section}]\n' + ''.join(f'{k} = {json.dumps(v)}\n' for k, v in values.items())
    return model


def source_hash():
    h = hashlib.sha256()
    for path in sorted((ROOT / 'trainer/src/smoke_trainer').glob('*.py')) + sorted((ROOT / 'trainer/scripts').glob('*.py')):
        h.update(path.name.encode()); h.update(path.read_bytes())
    return h.hexdigest()


def prepare(data, output):
    dataset = UnifiedDataset(data / 'dataset_manifest.json', verify_checksums=True)
    original = load_split_plan(dataset, data / 'split_single.json')
    setup = output / 'setup'; setup.mkdir(parents=True, exist_ok=True)
    matched_split(dataset, original, setup / 'matched_single.json')
    matched = load_split_plan(dataset, setup / 'matched_single.json')
    for role in ROLES:
        a = set(frame_refs(matched, role)); b = set(temporal_target_refs(dataset, original, role, **WINDOW))
        if not a or a != b: raise ValueError(f'No matched targets or mismatch in {role}')
        print(f'{role}: {len(a)} matched targets', flush=True)
    for role in ROLES:
        for ref in frame_refs(original, role):
            session = dataset.chunks[ref.chunk_index].session_id
            if session == '2024-11-18-17-13-09' and role != 'test':
                raise ValueError('ARC6 must remain held out')
    jobs = recipes()
    identity = {'source_sha256': source_hash(), 'manifest_sha256': dataset.manifest_sha256,
                'original_split_sha256': original['split_sha256'], 'matched_split_sha256': matched['split_sha256'],
                'jobs': jobs, 'planned_confirmation_fits': 10}
    write_fixed(output / 'plan.json', json.dumps(identity, indent=2) + '\n')
    for job in jobs + confirmation(list(VARIANTS)):
        split = data / 'split_single.json' if job['family'] == 'gt' else setup / 'matched_single.json'
        path = setup / (job['name'] + '.toml')
        write_fixed(path, config(job, data, output, split)); load_config(path)
    return dataset, original, matched, jobs


def run_job(job, output, dataset, original, matched):
    directory = output / job['name']; bundle = directory / 'bundle.pt'
    expected = original if job['family'] == 'gt' else matched
    expected_config = load_config(output / 'setup' / (job['name'] + '.toml'))
    if directory.exists():
        saved_config = directory / 'config.json'
        if not saved_config.is_file() or json.loads(saved_config.read_text(encoding='utf-8')) != expected_config:
            raise ValueError(f'Run configuration differs or is missing: {directory}')
    if bundle.exists():
        saved = torch.load(bundle, map_location='cpu', weights_only=False)
        if saved['manifest_sha256'] != dataset.manifest_sha256 or saved['split_sha256'] != expected['split_sha256']:
            raise ValueError(f'Bundle does not match release: {bundle}')
        if saved['model_parameters'] != expected_config['model']:
            raise ValueError(f'Bundle model differs from configured model: {bundle}')
        if not (directory / 'selection_metrics.json').is_file(): raise ValueError(f'Missing selection report: {directory}')
        return
    if directory.exists() and not all((directory / f).is_file() for f in ('last.pt', 'history.json')):
        raise RuntimeError(f'Cannot resume {directory}: last.pt and history.json are required')
    target = ['--resume-run', str(directory)] if directory.exists() else ['--run-name', job['name']]
    command = [sys.executable, '-u', '-m', 'smoke_trainer.cli', 'train', '--config',
               str(output / 'setup' / (job['name'] + '.toml')), '--device', 'cuda', *target]
    logs = output / 'logs'; logs.mkdir(exist_ok=True)
    print('Training', job['name'], flush=True)
    with (logs / (job['name'] + '.log')).open('a', encoding='utf-8') as stream:
        subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
    if not bundle.is_file(): raise RuntimeError(f'Training did not export {bundle}')
    run_job(job, output, dataset, original, matched)


def score(job, output):
    metric = json.loads((output / job['name'] / 'selection_metrics.json').read_text(encoding='utf-8'))['metrics']['overall']
    return float(metric['f1']), float(metric['average_precision'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/training/reviewed_lp_transfer_v1')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/reviewed_overnight_v1')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args(); data = args.data.resolve(); output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / '.batch.lock', timeout=0):
        dataset, original, matched, jobs = prepare(data, output)
        if args.prepare_only: print('Preflight plan saved. No training started.'); return
        if not torch.cuda.is_available(): parser.error('CUDA unavailable')
        print('CUDA:', torch.cuda.get_device_name(0), flush=True)
        failed = []
        for job in jobs:
            try: run_job(job, output, dataset, original, matched)
            except (subprocess.CalledProcessError, RuntimeError) as exc:
                print(f'Failed {job["name"]}: {exc}', flush=True); failed.append(job)
        for job in failed[:]:
            try: run_job(job, output, dataset, original, matched); failed.remove(job)
            except (subprocess.CalledProcessError, RuntimeError) as exc: print(f'Retry failed: {job["name"]}: {exc}', flush=True)
        if failed: raise RuntimeError('Missing jobs; repair and resume: ' + ', '.join(j['name'] for j in failed))
        ranked = sorted(VARIANTS, key=lambda v: (-sum(score(j, output)[0] for j in jobs if j['variant'] == v)/2,
                                                  -sum(score(j, output)[1] for j in jobs if j['variant'] == v)/2, v))
        promoted = ranked[:5]
        write_fixed(output / 'promoted.json', json.dumps(promoted, indent=2) + '\n')
        extra = confirmation(promoted)
        for job in extra: run_job(job, output, dataset, original, matched)
        jobs += extra
        with (output / 'selection.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=['name', 'family', 'recipe', 'seed', 'voxel', 'radius', 'f1', 'average_precision'])
            writer.writeheader()
            for j in jobs:
                f1, ap = score(j, output); writer.writerow({k: j[k] for k in ('name','family','recipe','seed','voxel','radius')} | {'f1': f1, 'average_precision': ap})
        subprocess.run([sys.executable, '-u', str(ROOT / 'trainer/scripts/evaluate_reviewed_overnight.py'),
                        '--data', str(data), '--output', str(output)], cwd=ROOT, check=True)
        print('Batch complete:', output, flush=True)

if __name__ == '__main__': main()
