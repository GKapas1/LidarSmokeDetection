"""Evaluate one-step growth applied to the frozen LP60 corrected scores."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from evaluate_reviewed_lp_batch import DATA, RUNS, frames, metrics, supervised, update
from smoke_trainer.data import UnifiedDataset, frame_refs, load_split_plan
from smoke_trainer.predict import SmokePredictor
from smoke_trainer.refinement import correction_scores, neighborhood_features, seed_growth
from smoke_trainer.schema import sha256_file


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    run = RUNS / 'lp60-normal-20260920'
    bundle = run / 'bundle.pt'
    original_path = run / 'reviewed_batch_comparison.json'
    original = json.loads(original_path.read_text(encoding='utf-8'))
    dataset = UnifiedDataset(DATA / 'dataset_manifest.json', verify_checksums=True)
    split = load_split_plan(dataset, DATA / 'split_single.json')
    if (sha256_file(bundle) != original['bundle_sha256']
            or dataset.manifest_sha256 != original['dataset_sha256']
            or split['split_sha256'] != original['split_sha256']):
        raise ValueError('Original report, bundle, dataset or split do not match')
    predictor = SmokePredictor.load(bundle, device='cuda')
    weights = np.array(original['correction']['weights_intercept_seed_fraction_neighbor_count_surface'])
    high = float(original['correction']['threshold'])
    low = min(0.4, high)
    results = {}
    for number, frame in enumerate(frames(dataset, frame_refs(split, 'test')), 1):
        started = time.perf_counter()
        scores, valid = predictor.predict(frame)
        features = neighborhood_features(frame.xyz, scores, valid, predictor.threshold)
        corrected = correction_scores(scores, features, weights)
        prediction, added = seed_growth(frame.xyz, corrected, valid, high, low)
        group = 'arc6' if frame.session_id == '2024-11-18-17-13-09' else 'car'
        if group not in results:
            results[group] = {'frames': 0, 'corrected_counts': np.zeros(4, dtype=np.int64),
                              'grown_counts': np.zeros(4, dtype=np.int64),
                              'added': np.zeros(4, dtype=np.int64), 'frame_ms': []}
        row = results[group]
        mask = supervised(frame, valid)
        update(row['corrected_counts'], frame.label[mask], (corrected >= high)[mask])
        update(row['grown_counts'], frame.label[mask], prediction[mask])
        background = added & valid & (frame.label == 0)
        row['added'] += [np.count_nonzero(added & valid & (frame.label == 1)),
                         np.count_nonzero(background), np.count_nonzero(background & (frame.intensity < 2)),
                         np.count_nonzero(added & valid & (frame.label == 255))]
        torch.cuda.synchronize(predictor.device)
        row['frame_ms'].append((time.perf_counter() - started) * 1000)
        row['frames'] += 1
        if number % 100 == 0:
            print(f'Test frames: {number}', flush=True)
    groups = {}
    for group, row in results.items():
        corrected_metrics = metrics(row['corrected_counts'])
        expected = original['groups'][group]['metrics']['correction']
        if any(corrected_metrics[k] != expected[k] for k in ('tp', 'fp', 'tn', 'fn')):
            raise ValueError(f'Corrected predictions differ from the original report on {group}')
        groups[group] = {'frames': row['frames'], 'correction': corrected_metrics,
                         'correction_then_growth': metrics(row['grown_counts']),
                         'growth_added_smoke_background_dark_background_ignored': row['added'].tolist(),
                         'p95_ms_prediction_correction_and_growth': float(np.percentile(row['frame_ms'], 95))}
    report = {'bundle_sha256': sha256_file(bundle), 'dataset_sha256': dataset.manifest_sha256,
              'split_sha256': split['split_sha256'], 'source_report_sha256': sha256_file(original_path),
              'corrected_seed_threshold': high, 'corrected_candidate_threshold': low,
              'growth_radius_m': 0.2, 'groups': groups,
              'notes': ['Thresholds were fixed before this test; the low threshold is applied to corrected scores.',
                        'ARC6 labels are model-informed; correction fitting reused base calibration frames.',
                        'Timing covers prediction, correction and growth and is not end-to-end ROS timing.']}
    path = run / 'corrected_growth_comparison.json'
    temporary = path.with_suffix('.partial.json')
    temporary.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)
    print(f'Complete: {path}', flush=True)


if __name__ == '__main__':
    main()
