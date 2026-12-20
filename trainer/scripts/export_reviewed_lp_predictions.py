"""Export compact, frame-aligned reviewed-test decisions from frozen bundles."""
from __future__ import annotations

import json
from pathlib import Path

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
    data = UnifiedDataset(DATA / 'dataset_manifest.json', verify_checksums=True)
    split = load_split_plan(data, DATA / 'split_single.json')
    refs = sorted(frame_refs(split, 'test'))
    for model in ('lp60', 'lp24'):
        for variant in ('normal', 'geometry'):
            run = RUNS / f'{model}-{variant}-20260920'
            bundle = run / 'bundle.pt'
            report_path = run / 'reviewed_batch_comparison.json'
            report = json.loads(report_path.read_text(encoding='utf-8'))
            if (report['bundle_sha256'] != sha256_file(bundle)
                    or report['dataset_sha256'] != data.manifest_sha256
                    or report['split_sha256'] != split['split_sha256']):
                raise ValueError(f'Input provenance mismatch: {run}')
            combined_path = run / 'corrected_growth_comparison.json'
            combined = json.loads(combined_path.read_text(encoding='utf-8')) if combined_path.exists() else None
            if combined and (combined['bundle_sha256'] != report['bundle_sha256']
                             or combined['source_report_sha256'] != sha256_file(report_path)):
                raise ValueError(f'Combined evaluation provenance mismatch: {run}')
            predictor = SmokePredictor.load(bundle, device='cuda')
            methods = ['plain'] + (['growth', 'correction'] if variant == 'normal' else [])
            if combined:
                methods.append('correction_then_growth')
            packed = {key: [] for key in ['valid', 'background', 'smoke', *methods]}
            offsets = [0]
            lengths = []
            counts = {group: {method: np.zeros(4, dtype=np.int64) for method in methods}
                      for group in ('car', 'arc6')}
            for number, (ref, frame) in enumerate(zip(refs, frames(data, refs)), 1):
                scores, valid = predictor.predict(frame)
                decisions = {'plain': scores >= predictor.threshold}
                if variant == 'normal':
                    decisions['growth'], _ = seed_growth(frame.xyz, scores, valid, predictor.threshold,
                                                          min(0.4, predictor.threshold))
                    local = neighborhood_features(frame.xyz, scores, valid, predictor.threshold)
                    correction = report['correction']
                    weights = np.array(correction['weights_intercept_seed_fraction_neighbor_count_surface'])
                    corrected = correction_scores(scores, local, weights)
                    decisions['correction'] = corrected >= correction['threshold']
                    if combined:
                        decisions['correction_then_growth'], _ = seed_growth(
                            frame.xyz, corrected, valid, combined['corrected_seed_threshold'],
                            combined['corrected_candidate_threshold'])
                group = 'arc6' if frame.session_id == '2024-11-18-17-13-09' else 'car'
                mask = supervised(frame, valid)
                for method, predicted in decisions.items():
                    update(counts[group][method], frame.label[mask], predicted[mask])
                values = {'valid': valid, 'background': frame.label == 0, 'smoke': frame.label == 1,
                          **{k: v & valid for k, v in decisions.items()}}
                for key, value in values.items():
                    packed[key].append(np.packbits(value, bitorder='little'))
                lengths.append(len(valid))
                offsets.append(offsets[-1] + (len(valid) + 7) // 8)
                if number % 500 == 0:
                    print(f'{model}-{variant}: {number}/{len(refs)} frames', flush=True)
            for group in counts:
                for method in methods:
                    expected = (combined['groups'][group][method] if method == 'correction_then_growth'
                                else report['groups'][group]['metrics'][method])
                    actual = metrics(counts[group][method])
                    if any(actual[key] != expected[key] for key in ('tp', 'fp', 'tn', 'fn')):
                        raise ValueError(f'Predictions do not reproduce {group}/{method}: {run}')
            destination = run / 'test_predictions.npz'
            temporary = run / 'test_predictions.partial.npz'
            np.savez_compressed(temporary, chunk_index=np.array([r.chunk_index for r in refs], dtype=np.int32),
                                frame_index=np.array([r.frame_index for r in refs], dtype=np.int32),
                                point_count=np.array(lengths, dtype=np.int32),
                                byte_offsets=np.array(offsets, dtype=np.int64),
                                **{key: np.concatenate(value) for key, value in packed.items()})
            temporary.replace(destination)
            print(f'Verified and saved {destination}', flush=True)


if __name__ == '__main__':
    main()
