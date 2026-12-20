"""Run the four LP base-model fits for the reviewed ARC7/ARC6 release."""
from pathlib import Path
import subprocess
import sys

import torch

from smoke_trainer.data import UnifiedDataset, load_split_plan

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'runs/reviewed_lp_transfer_batch_v1'


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Use a configured CUDA machine for this batch.')
    data = ROOT / 'data/training/reviewed_lp_transfer_v1'
    dataset = UnifiedDataset(data / 'dataset_manifest.json', verify_checksums=True)
    split = load_split_plan(dataset, data / 'split_single.json')
    for model in ('lp60', 'lp24'):
        for variant in ('normal', 'geometry'):
            name = f'{model}-{variant}-20260920'
            run = RUNS / name
            if (run / 'bundle.pt').exists():
                saved = torch.load(run / 'bundle.pt', map_location='cpu', weights_only=False)
                if saved['manifest_sha256'] != dataset.manifest_sha256 or saved['split_sha256'] != split['split_sha256']:
                    raise ValueError(f'Existing bundle has a different dataset or split: {run}')
                print(f'Already complete: {name}', flush=True)
                continue
            if run.exists() and not (run / 'last.pt').is_file():
                raise RuntimeError(f'Cannot resume {run}: last.pt is missing')
            target = ['--resume-run', str(run)] if run.exists() else ['--run-name', name]
            command = [sys.executable, '-m', 'smoke_trainer.cli', 'train', '--config',
                       str(RUNS / 'setup' / f'{name}.toml'), '--device', 'cuda', *target]
            print('Starting', name, flush=True)
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
