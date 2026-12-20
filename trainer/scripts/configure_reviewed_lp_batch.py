"""Generate machine-local configurations for the portable reviewed LP release."""
from pathlib import Path

from smoke_trainer.config import load_config
from smoke_trainer.data import UnifiedDataset, load_split_plan
from run_arc6_train_arc7_test import RECIPES, config

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/training/reviewed_lp_transfer_v1'
RUNS = ROOT / 'runs/reviewed_lp_transfer_batch_v1'


def main():
    dataset = UnifiedDataset(DATA / 'dataset_manifest.json', verify_checksums=True)
    load_split_plan(dataset, DATA / 'split_single.json')
    (RUNS / 'setup').mkdir(parents=True, exist_ok=True)
    RECIPES['lp24'] = (*RECIPES['lp60'][:3], 0.08, '')
    for model in ('lp60', 'lp24'):
        base = config(RUNS, DATA, model, 20260920)
        for variant in ('normal', 'geometry'):
            text = base.read_text()
            if variant == 'geometry':
                text = text.replace('context_voxel_points', 'geometry_context_voxel_points')
            destination = RUNS / 'setup' / f'{model}-{variant}-20260920.toml'
            if destination.exists() and destination.read_text() != text:
                raise ValueError(f'Existing configuration differs: {destination}')
            destination.write_text(text)
            load_config(destination)
            print('Configured', destination)


if __name__ == '__main__':
    main()
