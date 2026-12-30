"""Run the A0-A7 and mined-negative LP10-R1 study on the reviewed split."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from filelock import FileLock, Timeout

from smoke_trainer.config import load_config
from smoke_trainer.data import UnifiedDataset, load_split_plan, frame_refs
from smoke_trainer.loss_weights import MinedWeights
from smoke_trainer.train import train_model

EXPERIMENTS = ('a0', 'a1', 'a2', 'a3', 'a4', 'a5', 'a6', 'a7', 'a9')
SEEDS = (20260920, 20260921)
ARC6 = '2024-11-18-17-13-09'


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def validate_evaluation_splits(dataset, plan, outside_path, mode):
    if mode in ('outside', 'both'):
        outside = load_split_plan(dataset, outside_path)
        refs = frame_refs(outside, 'selection')
        if (len(refs) != 40 or not set(refs) <= set(frame_refs(plan, 'selection'))
                or any(dataset.chunks[r.chunk_index].recording_id != 'outside_smoke' for r in refs)):
            raise ValueError('Outside diagnostic must contain the 40 reserved selection frames')
    if mode in ('arc6', 'both'):
        for role in ('train', 'selection', 'calibration', 'test'):
            sessions = {dataset.chunks[r.chunk_index].session_id for r in frame_refs(plan, role)}
            if (role == 'test' and sessions != {ARC6}) or (role != 'test' and ARC6 in sessions):
                raise ValueError('ARC6 must be the exclusive test session and excluded from development')


def write_json_atomic(path, data):
    partial = path.with_suffix('.partial.json')
    partial.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    os.replace(partial, path)


def summarize_evaluations(output, names):
    rows = []
    for name in names:
        run = output / 'models' / name
        row = {'model': name}
        for label, file in (('selection', 'selection_metrics.json'), ('outside', 'outside_selection_metrics.json'),
                            ('arc6', 'arc6_test_metrics.json')):
            path = run / file
            if path.exists():
                report = json.loads(path.read_text(encoding='utf-8'))
                metric = report['metrics']['overall']
                for key in ('precision', 'recall', 'f1', 'false_positive_rate', 'threshold'):
                    row[f'{label}_{key}'] = metric.get(key)
                if label == 'outside':
                    band = report['transfer_strata']['by_range']['ge8m']
                    for key in ('positives', 'true_positive', 'recall', 'false_positive_rate'):
                        row[f'outside_ge8m_{key}'] = band.get(key)
        rows.append(row)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    target = output / 'evaluation_comparison.csv'
    partial = output / 'evaluation_comparison.partial.csv'
    with partial.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    os.replace(partial, target)


def run_evaluations(jobs, output, data, split, outside_split, mode, device):
    names = [name for name, _ in jobs]
    (output / 'logs').mkdir(parents=True, exist_ok=True)
    manifest = data / 'dataset_manifest.json'
    freeze = {'policy': 'all requested models; saved bundle thresholds; descriptive ARC6 comparison',
              'models': names, 'bundle_sha256': {name: file_hash(output / 'models' / name / 'bundle.pt') for name in names},
              'manifest_sha256': file_hash(manifest), 'training_split_sha256': file_hash(split),
              'outside_split_sha256': file_hash(outside_split) if mode in ('outside', 'both') else None,
              'evaluations': mode}
    freeze_path = output / 'evaluation_freeze.json'
    if freeze_path.exists():
        if json.loads(freeze_path.read_text(encoding='utf-8')) != freeze:
            raise ValueError('Evaluation freeze differs from current models, splits or requested evaluations')
    else:
        write_json_atomic(freeze_path, freeze)
    for phase in (['outside', 'arc6'] if mode == 'both' else [mode]):
        for index, name in enumerate(names, 1):
            run = output / 'models' / name
            report = run / ('outside_selection_metrics.json' if phase == 'outside' else 'arc6_test_metrics.json')
            binding_path = report.with_suffix('.binding.json')
            eval_split = outside_split if phase == 'outside' else run / 'split.json'
            binding = {'bundle_sha256': freeze['bundle_sha256'][name], 'manifest_sha256': freeze['manifest_sha256'],
                       'split_sha256': file_hash(eval_split), 'partition': 'selection' if phase == 'outside' else 'test'}
            if report.exists() and binding_path.exists():
                if json.loads(binding_path.read_text(encoding='utf-8')) != binding:
                    raise ValueError(f'Existing evaluation binding differs: {report}')
                print(f'Skipping completed {phase} evaluation: {name}', flush=True)
                continue
            if report.exists() or binding_path.exists():
                raise ValueError(f'Incomplete evaluation report/binding pair: {report}; inspect before retrying')
            partial = report.with_suffix('.partial.json')
            command = [sys.executable, '-u', '-m', 'smoke_trainer.cli', 'evaluate',
                       '--bundle', str(run / 'bundle.pt'), '--manifest', str(manifest), '--split', str(eval_split),
                       '--partition', binding['partition'], '--transfer-strata', '--device', device, '--output', str(partial)]
            log = output / 'logs' / f'{name}-{phase}.log'
            print(f'[{index}/{len(names)}] {phase} evaluation: {name}; log: {log}', flush=True)
            with log.open('a', encoding='utf-8') as stream:
                result = subprocess.run(command, cwd=Path(__file__).resolve().parents[2], stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode or not partial.is_file():
                raise RuntimeError(f'{phase} evaluation failed for {name}; see {log}')
            json.loads(partial.read_text(encoding='utf-8'))
            os.replace(partial, report)
            write_json_atomic(binding_path, binding)
            summarize_evaluations(output, names)
    summarize_evaluations(output, names)


def config_text(data, split, weights, output, experiment, seed, device, epochs, steps):
    q = lambda x: json.dumps(str(x))
    small = experiment == 'a5'
    model = f'''[model]
name = "context_local_pointnet"
adapter = "context_voxel_points"
point_widths = {"[32, 64]" if small else "[64, 128]"}
head_widths = {"[32]" if small else "[64]"}
context_radius_voxels = 1
head_dropout = {0.2 if experiment == 'a6' else 0.0}

[data]
manifest = {q(data / 'dataset_manifest.json')}
split = {q(split)}
verify_checksums = false
point_validity = "finite_nonzero_xyz_and_intensity"
voxel_size_m = 0.1

[training]
seed = {seed}
device = {q(device)}
epochs = {epochs}
learning_rate = 0.001
weight_decay = {0.001 if experiment == 'a6' else 0.0001}
positive_weight = 8.0
patience = 5
max_hours = 1000000.0
max_optimizer_steps_per_epoch = {steps}
yaw_augmentation_deg = {0.0 if experiment == 'a4' else 180.0}
pitch_augmentation_deg = 0.0
roll_augmentation_deg = 0.0
frame_sampling = "interleaved"
'''
    if experiment == 'a7': model += 'positive_range_weights = [8.0, 12.0, 16.0, 16.0]\n'
    if experiment == 'a9': model += f'mined_weights_dir = {q(weights)}\n'
    model += '''
[training.sampling_profile]
car_smoke = 0.8
car_clean = 0.1
grandtour = 0.1
outside_smoke_multiplier = 2.0
clean_recordings = ["chaos_clean", "slanted_clean"]
'''
    if experiment == 'a1': model += '''
[training.sampling_profile.distance_smoke]
share_5to8m = 0.15
share_ge8m = 0.25
min_points = 5
'''
    model += f'\n[output]\nroot = {q(output)}\n'
    augment = {
      'a2': '\n[augmentation.intensity_jitter]\nprobability = 0.5\ngain_min = 0.8\ngain_max = 1.2\noffset = 2.0\nnoise_std = 0.5\n',
      'a3': '\n[augmentation.point_thinning]\nprobability = 0.5\nmin_fraction = 0.1\nmax_fraction = 0.4\n',
      'a4': '\n[augmentation.scan_rotation]\nprobability = 1.0\nyaw_deg = 180.0\npitch_deg = 15.0\nroll_deg = 15.0\n\n[augmentation.grid_offset]\nprobability = 1.0\n',
    }
    return model + augment.get(experiment, '')


def run_job(name, path, output):
    run = output / 'models' / name
    if (run / 'bundle.pt').exists() and (run / 'selection_metrics.json').exists():
        print(f'Skipping completed {name}', flush=True)
        return 0
    resume = run if run.exists() else None
    if resume and not ((run / 'last.pt').is_file() and (run / 'history.json').is_file()):
        raise RuntimeError(f'Incomplete run without checkpoint: move {run} aside before retrying')
    log_dir = output / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, '-m', 'smoke_trainer.cli', 'train', '--config', str(path), '--run-name', name]
    if resume:
        command.extend(['--resume-run', str(resume)])
    print(f'Starting {name}; log: {log_dir / (name + ".log")}', flush=True)
    with (log_dir / (name + '.log')).open('a', encoding='utf-8') as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    print(f'Finished {name}, exit code {result.returncode}', flush=True)
    return result.returncode


def run_queue(jobs, output, workers, job_runner=run_job):
    """Stop scheduling after a failure, allowing already running jobs to finish."""
    pending_jobs = iter(jobs)
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = {}
        def submit_next():
            try:
                name, path = next(pending_jobs)
            except StopIteration:
                return False
            active[pool.submit(job_runner, name, path, output)] = name
            return True
        for _ in range(workers):
            if not submit_next():
                break
        while active:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                name = active.pop(future)
                try:
                    code = future.result()
                    if code: failures.append(f'{name}: exit code {code}')
                except Exception as exc:
                    failures.append(f'{name}: {exc}')
            if not failures:
                while len(active) < workers and submit_next():
                    pass
    if failures:
        raise RuntimeError('Study stopped after failure(s): ' + '; '.join(failures))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--split', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    p.add_argument('--experiments', nargs='+', choices=EXPERIMENTS, default=EXPERIMENTS)
    p.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--steps', type=int, default=1400)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--workers', type=int, choices=[1, 2], default=2)
    p.add_argument('--evaluations', choices=['none', 'outside', 'arc6', 'both'], default='none')
    p.add_argument('--outside-split', type=Path, default=Path('runs/distance_feature_study_v2/outside_selection_split.json'))
    a = p.parse_args()
    data, split, weights, output = (x.expanduser().resolve() for x in (a.data,a.split,a.weights,a.output))
    ds = UnifiedDataset(data/'dataset_manifest.json', verify_checksums=True)
    plan = load_split_plan(ds, split)
    outside_split = a.outside_split.expanduser().resolve()
    if a.evaluations != 'none':
        validate_evaluation_splits(ds, plan, outside_split, a.evaluations)
    # Only A9 consumes mined weights. Other experiments still validate the
    # reviewed dataset and split, but do not require unrelated sidecars.
    if 'a9' in a.experiments:
        MinedWeights(weights, ds.manifest_path, split)
    if a.epochs < 1 or a.steps < 1: raise ValueError('epochs and steps must be positive')
    if len(set(a.experiments)) != len(a.experiments) or len(set(a.seeds)) != len(a.seeds):
        raise ValueError('Duplicate experiments or seeds would assign the same run twice')
    output.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(output / '.study.lock'), timeout=0)
    try:
        lock.acquire()
    except Timeout as exc:
        raise RuntimeError(f'Another study launcher owns {output}') from exc
    try:
        run_locked(a, data, split, weights, output, ds, plan, outside_split)
    finally:
        lock.release()


def run_locked(a, data, split, weights, output, dataset, plan, outside_split):
    setup = output/'setup'; setup.mkdir(parents=True, exist_ok=True)
    jobs = []
    for seed in a.seeds:
        for exp in a.experiments:
            name=f'{exp}-{seed}'; path=setup/f'{name}.toml'
            contents=config_text(data,split,weights,output/'models',exp,seed,a.device,a.epochs,a.steps)
            if path.exists() and path.read_text(encoding='utf-8') != contents:
                raise ValueError(f'Configuration changed: {path}; use a fresh output directory')
            path.write_text(contents,encoding='utf-8')
            jobs.append((name,path))
    if a.prepare_only: return
    if a.device == 'cuda':
        import torch
        if not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
    run_queue(jobs, output, a.workers)
    if a.evaluations != 'none':
        for name, _ in jobs:
            run_plan = load_split_plan(dataset, output / 'models' / name / 'split.json')
            if run_plan['split_sha256'] != plan['split_sha256']:
                raise ValueError(f'{name} was trained with a different split')
        run_evaluations(jobs, output, data, split, outside_split, a.evaluations, a.device)

if __name__ == '__main__': main()
