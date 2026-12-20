"""Copy the reviewed LP release into a self-contained, checksum-verified folder."""
from copy import deepcopy
import json
from pathlib import Path
import shutil

from smoke_trainer.data import UnifiedDataset, load_split_plan
from smoke_trainer.schema import sha256_file
from prepare_arc6_train_arc7_test import make_split

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'data/training/reviewed_arc7_arc6_batch_v1'
DEST = ROOT / 'data/training/reviewed_lp_transfer_v1'


def main():
    source = UnifiedDataset(SOURCE / 'dataset_manifest.json', verify_checksums=True)
    load_split_plan(source, SOURCE / 'split_single.json')
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / 'chunks').mkdir(exist_ok=True)
    manifest = deepcopy(source.raw_manifest)
    for chunk, row in zip(source.chunks, manifest['chunks']):
        target = DEST / 'chunks' / f'{chunk.index:03d}_{chunk.path.name}'
        if target.exists():
            if sha256_file(target) != chunk.sha256:
                raise ValueError(f'Existing transfer chunk differs: {target}')
        else:
            temporary = target.with_suffix('.partial')
            shutil.copyfile(chunk.path, temporary)
            if sha256_file(temporary) != chunk.sha256:
                raise ValueError(f'Copy checksum mismatch: {temporary}')
            temporary.replace(target)
        row['path'] = f'chunks/{target.name}'
        print(f'Packaged chunk {chunk.index + 1}/{len(source.chunks)}', flush=True)
    temporary = DEST / 'dataset_manifest.partial.json'
    temporary.write_text(json.dumps(manifest, indent=2) + '\n')
    temporary.replace(DEST / 'dataset_manifest.json')
    release = UnifiedDataset(DEST / 'dataset_manifest.json', verify_checksums=True)
    old_plan = load_split_plan(source, SOURCE / 'split_single.json')
    pending = DEST / 'split_single.portable.json'
    make_split(release, pending, deepcopy(old_plan['roles']),
               deepcopy(old_plan.get('excluded', [])), 'reviewed_car_arc7_train_arc6_test')
    pending.replace(DEST / 'split_single.json')
    load_split_plan(release, DEST / 'split_single.json')
    print('Verified portable release:', DEST, flush=True)


if __name__ == '__main__':
    main()
