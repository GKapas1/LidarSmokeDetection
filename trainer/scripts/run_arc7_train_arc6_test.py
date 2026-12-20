"""Train LP60 on car plus ARC7, then evaluate held-out car and ARC6."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

from filelock import FileLock
import torch

from prepare_arc6_train_arc7_test import ARC6, ARC7, make_split
from run_arc6_train_arc7_test import config as original_config, verify_release
from run_corrected_comparison import matched_split, write_fixed
from smoke_trainer.config import load_config
from smoke_trainer.data import ROLES, frame_refs, load_split_plan
from smoke_trainer.schema import sha256_file
from smoke_trainer.train import train_model

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / 'data/training/arc6_train_arc7_test_v1'
ROOT = REPO / 'runs/arc7_train_arc6_test_v1'
SEED = 20260920


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    ROOT.mkdir(parents=True, exist_ok=True)
    setup = ROOT / 'setup'
    setup.mkdir(exist_ok=True)
    with FileLock(ROOT / '.study.lock', timeout=0):
        dataset, plans = verify_release(DATA)
        original = plans['gt']
        roles = deepcopy(original['roles'])
        arc6 = [r for r in roles['train'] if dataset.chunks[r['chunk_index']].session_id == ARC6]
        arc7 = [r for r in roles['test'] if dataset.chunks[r['chunk_index']].session_id == ARC7]
        if not arc6 or not arc7:
            raise ValueError('Both ARC sessions must be present')
        roles['train'] = [r for r in roles['train'] if dataset.chunks[r['chunk_index']].session_id != ARC6] + arc7
        roles['test'] = [r for r in roles['test'] if dataset.chunks[r['chunk_index']].session_id != ARC7] + arc6
        full = make_split(dataset, setup / 'split_gt.json', roles, deepcopy(original.get('excluded', [])),
                          'car_v6_arc7_train_arc6_test')
        for role in ROLES:
            for ref in frame_refs(full, role):
                session = dataset.chunks[ref.chunk_index].session_id
                if session == ARC6 and role != 'test' or session == ARC7 and role != 'train':
                    raise ValueError(f'ARC session assigned to unexpected role: {session}, {role}')
        matched_split(dataset, full, setup / 'split_single.json')
        single = load_split_plan(dataset, setup / 'split_single.json')
        for label in ('car', 'arc6'):
            subset = deepcopy(single['roles'])
            def belongs(row):
                chunk = dataset.chunks[row['chunk_index']]
                return chunk.source_domain == 'car_ros2' if label == 'car' else chunk.session_id == ARC6
            removed = [r for r in subset['test'] if not belongs(r)]
            subset['test'] = [r for r in subset['test'] if belongs(r)]
            if not subset['test']:
                raise ValueError(f'No {label} test frames')
            make_split(dataset, setup / f'split_{label}_test.json', subset,
                       deepcopy(single.get('excluded', [])) + removed, f'single_{label}_test')
        cfg = load_config(original_config(ROOT, DATA, 'lp60', SEED))
        cfg['data']['split'] = str(setup / 'split_single.json')
        cfg['training']['device'] = 'cuda'
        cfg['output']['root'] = str(ROOT)
        run = ROOT / f'lp60-{SEED}'
        bundle = run / 'bundle.pt'
        if not bundle.exists():
            print('Training LP60 with ARC7 in training and ARC6 held out.', flush=True)
            train_model(cfg, run_name=run.name, resume_run=run if run.exists() else None)
        saved = torch.load(bundle, map_location='cpu', weights_only=False)
        if saved['manifest_sha256'] != dataset.manifest_sha256 or saved['split_sha256'] != single['split_sha256']:
            raise ValueError('Bundle does not match the dataset and reversed split')
        frozen = {'bundle_sha256': sha256_file(bundle), 'threshold': float(saved['threshold']),
                  'threshold_rule': 'F1 chosen on car selection after calibration on car calibration',
                  'manifest_sha256': dataset.manifest_sha256, 'split_sha256': single['split_sha256']}
        write_fixed(ROOT / 'frozen_operating_point.json', json.dumps(frozen, indent=2) + '\n')
        for label in ('car', 'arc6'):
            dest = run / f'{label}_test_metrics.json'
            if not dest.exists():
                temp = run / f'{label}_test_metrics.partial.json'
                print(f'Evaluating held-out {label}.', flush=True)
                subprocess.run([sys.executable, '-m', 'smoke_trainer.cli', 'evaluate', '--bundle', str(bundle),
                                '--manifest', str(DATA / 'dataset_manifest.json'), '--split',
                                str(setup / f'split_{label}_test.json'), '--partition', 'test',
                                '--output', str(temp), '--device', 'cuda'], cwd=REPO, check=True)
                temp.replace(dest)
        print(f'Complete. Results: {ROOT}', flush=True)


if __name__ == '__main__':
    main()
