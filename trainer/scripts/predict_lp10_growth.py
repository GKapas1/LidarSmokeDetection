"""Predict one dataset frame with the reviewed LP10 model and spatial growth."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from smoke_trainer.data import UnifiedDataset
from smoke_trainer.refined_predict import RefinedPredictor

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'artifacts/reviewed-overnight-20261221/lp-v10-r3-20260920'
DATA = ROOT / 'data/training/reviewed_lp_transfer_v1/dataset_manifest.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=MODEL / 'bundle.pt')
    parser.add_argument('--refinement', type=Path, default=MODEL / 'frozen_refinement.json')
    parser.add_argument('--manifest', type=Path, default=DATA)
    parser.add_argument('--chunk', type=int, required=True)
    parser.add_argument('--frame', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Output .npz file')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--method', choices=('plain', 'growth', 'correction', 'correction_then_growth'),
                        default='correction_then_growth')
    args = parser.parse_args()
    if args.output.suffix.lower() != '.npz': parser.error('--output must end in .npz')
    dataset = UnifiedDataset(args.manifest)
    if args.chunk < 0 or args.chunk >= len(dataset.chunks): parser.error('Invalid chunk index')
    chunk = dataset.chunks[args.chunk]
    if args.frame < 0 or args.frame >= chunk.frames: parser.error('Invalid frame index')
    frame = dataset.frame(chunk, dataset.load_chunk(args.chunk), args.frame)
    predictor = RefinedPredictor.load(args.bundle, args.refinement, device=args.device)
    result = predictor.predict(frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, xyz=frame.xyz, source_label=frame.label,
                        predicted_label=result[args.method].astype(np.uint8), **result)
    print(json.dumps({'output': str(args.output.resolve()), 'method': args.method,
                      'valid_points': int(result['valid'].sum()),
                      'predicted_smoke_points': int(result[args.method].sum())}, indent=2))


if __name__ == '__main__': main()
