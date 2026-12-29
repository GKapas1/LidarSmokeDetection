"""Validate mined sidecars against the exact dataset and training split."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from smoke_trainer.data import UnifiedDataset, frame_refs, iter_frames, load_split_plan


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--split', required=True)
    parser.add_argument('--weights', required=True, type=Path)
    args = parser.parse_args()
    metadata = json.loads((args.weights / 'metadata.json').read_text())
    if metadata['status'] != 'complete' or metadata['max_frames'] is not None:
        raise ValueError('Mining run is incomplete or limited')
    if metadata['manifest_sha256'] != digest(args.manifest) or metadata['split_sha256'] != digest(args.split):
        raise ValueError('Weights do not match manifest and split')
    dataset = UnifiedDataset(args.manifest, verify_checksums=True)
    split = load_split_plan(dataset, args.split)
    expected = {f'{r.chunk_index:03d}_{r.frame_index:06d}.npz' for r in frame_refs(split, 'train')}
    actual = {p.name for p in args.weights.glob('*.npz')}
    if expected != actual:
        raise ValueError(f'Sidecar coverage mismatch: {len(expected-actual)} missing, {len(actual-expected)} extra')
    counts = {2: 0, 4: 0}
    for frame in iter_frames(dataset, split, 'train'):
        path = args.weights / f'{frame.ref.chunk_index:03d}_{frame.ref.frame_index:06d}.npz'
        with np.load(path, allow_pickle=False) as data:
            ids, weights = data['indices'], data['weights']
            if int(data['point_count']) != len(frame.label) or len(ids) != len(weights):
                raise ValueError(f'Bad shape: {path}')
            if ids.dtype.kind not in 'ui' or np.any(ids >= len(frame.label)) or len(np.unique(ids)) != len(ids):
                raise ValueError(f'Bad indices: {path}')
            if np.any(frame.label[ids] != 0) or not np.isin(weights, [2, 4]).all():
                raise ValueError(f'Invalid label or weight: {path}')
            for w in counts:
                counts[w] += int(np.sum(weights == w))
    if counts[2] != metadata['weight2'] or counts[4] != metadata['weight4']:
        raise ValueError('Totals differ from mining metadata')
    print(json.dumps({'frames': len(expected), 'weight2': counts[2], 'weight4': counts[4], 'status': 'passed'}, indent=2))

if __name__ == '__main__':
    main()
