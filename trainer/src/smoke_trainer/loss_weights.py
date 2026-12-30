"""Optional point weights for supervised single-scan training."""
from pathlib import Path
import json
import numpy as np
from .schema import sha256_file


class MinedWeights:
    def __init__(self, path, manifest, split):
        self.path = Path(path).expanduser().resolve()
        meta = json.loads((self.path / 'metadata.json').read_text(encoding='utf-8'))
        if meta.get('status') != 'complete' or meta.get('max_frames') is not None:
            raise ValueError('Mined weights must come from a complete unlimited run')
        if meta['manifest_sha256'] != sha256_file(Path(manifest)) or meta['split_sha256'] != sha256_file(Path(split)):
            raise ValueError('Mined weights do not match dataset and split')

    def for_frame(self, frame):
        path = self.path / f'{frame.ref.chunk_index:03d}_{frame.ref.frame_index:06d}.npz'
        with np.load(path, allow_pickle=False) as data:
            ids, values = data['indices'], data['weights']
            if int(data['point_count']) != len(frame.label) or len(ids) != len(values):
                raise ValueError(f'Invalid mined weight shape: {path}')
            if ids.dtype.kind not in 'ui' or np.any(ids >= len(frame.label)) or len(np.unique(ids)) != len(ids):
                raise ValueError(f'Invalid mined point indices: {path}')
            if np.any(frame.label[ids] != 0) or not np.isin(values, [2, 4]).all():
                raise ValueError(f'Invalid mined labels or weights: {path}')
            weights = np.ones(len(frame.label), dtype=np.float32)
            weights[ids] = values
            return weights


def range_weights(frame, positive_weight, bucket_weights):
    weights = np.asarray(bucket_weights, dtype=np.float32)
    if weights.shape != (4,) or not np.isfinite(weights).all() or np.any(weights <= 0) or positive_weight <= 0:
        raise ValueError('Expected four finite positive range weights and positive class weight')
    ranges = np.linalg.norm(frame.xyz, axis=1)
    bucket = np.searchsorted([3., 5., 8.], ranges, side='right')
    return np.where(frame.label == 1, weights[bucket] / positive_weight, 1).astype(np.float32)
