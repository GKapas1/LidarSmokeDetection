"""Freeze selection winners and evaluate plain, correction and growth methods."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_reviewed_lp_batch import fit_correction, selection_threshold, frames, supervised, update, metrics
from run_corrected_comparison import write_fixed
from run_reviewed_overnight import ROOT, WINDOW, confirmation, recipes, score
from smoke_trainer.data import UnifiedDataset, frame_refs, load_split_plan
from smoke_trainer.predict import SmokePredictor
from smoke_trainer.refinement import correction_scores, neighborhood_features, seed_growth
from smoke_trainer.schema import sha256_file


class WindowPredictor:
    """Rebuild each GT target's exact same-role history, independently of call order."""
    def __init__(self, predictor, dataset):
        self.predictor, self.dataset = predictor, dataset
        self.threshold, self.device = predictor.threshold, predictor.device
        self.chunk = None
        self.arrays = None

    def predict(self, frame):
        ref = frame.ref
        if self.chunk != ref.chunk_index:
            self.chunk = ref.chunk_index
            self.arrays = self.dataset.load_chunk(self.chunk, validate=False)
        self.predictor.reset()
        for index in range(ref.frame_index - 4, ref.frame_index):
            previous = self.dataset.frame(self.dataset.chunks[self.chunk], self.arrays, index)
            self.predictor.predict(previous)
        result = self.predictor.predict(frame)
        if self.predictor.last_history_length != WINDOW['history_length']:
            raise ValueError(f'GT history discontinuity at {ref}')
        return result


def choose(jobs, output, promoted):
    spatial = sorted((j for j in jobs if j['family'] == 'spatial'), key=lambda j: (-score(j, output)[0], -score(j, output)[1], j['name']))[:3]
    lv = sorted((j for j in jobs if j['family'] == 'lv'), key=lambda j: (-score(j, output)[0], -score(j, output)[1], j['name']))[:1]
    variants = sorted(promoted)
    best = sorted(variants, key=lambda v: (-np.mean([score(j, output)[0] for j in jobs if j['variant'] == v]),
                                          -np.mean([score(j, output)[1] for j in jobs if j['variant'] == v]), v))[0]
    return [j for j in jobs if j['family'] in ('l1','g1','gt')] + lv + spatial + [j for j in jobs if j['variant'] == best]


def evaluate(dataset, refs, predictor, weights, threshold):
    groups = {}
    for number, frame in enumerate(frames(dataset, refs), 1):
        scores, valid = predictor.predict(frame)
        local = neighborhood_features(frame.xyz, scores, valid, predictor.threshold)
        corrected = correction_scores(scores, local, weights)
        growth, added = seed_growth(frame.xyz, scores, valid, predictor.threshold, min(.4, predictor.threshold))
        combined, corrected_added = seed_growth(frame.xyz, corrected, valid, threshold, min(.4, threshold))
        predictions = {'plain': scores >= predictor.threshold, 'growth': growth,
                       'correction': corrected >= threshold, 'correction_then_growth': combined}
        group = 'arc6' if frame.session_id == '2024-11-18-17-13-09' else 'car'
        if group not in groups:
            groups[group] = {'frames': 0, 'counts': {k: np.zeros(4, dtype=np.int64) for k in predictions},
                             'growth_added': np.zeros(4, dtype=np.int64), 'corrected_growth_added': np.zeros(4, dtype=np.int64)}
        row = groups[group]; row['frames'] += 1; mask = supervised(frame, valid)
        for method, prediction in predictions.items(): update(row['counts'][method], frame.label[mask], prediction[mask])
        for name, additions in (('growth_added', added), ('corrected_growth_added', corrected_added)):
            bg = additions & valid & (frame.label == 0)
            row[name] += [np.count_nonzero(additions & valid & (frame.label == 1)), np.count_nonzero(bg),
                          np.count_nonzero(bg & (frame.intensity < 2)), np.count_nonzero(additions & valid & (frame.label == 255))]
        if number % 100 == 0: print('Test frames', number, flush=True)
    return {group: {'frames': row['frames'], 'metrics': {k: metrics(v) for k, v in row['counts'].items()},
                    'growth_added_smoke_background_dark_ignored': row['growth_added'].tolist(),
                    'corrected_growth_added_smoke_background_dark_ignored': row['corrected_growth_added'].tolist()}
            for group, row in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); data = args.data.resolve(); output = args.output.resolve()
    if not torch.cuda.is_available(): parser.error('CUDA unavailable')
    dataset = UnifiedDataset(data / 'dataset_manifest.json', verify_checksums=True)
    matched = load_split_plan(dataset, output / 'setup/matched_single.json')
    promoted = json.loads((output / 'promoted.json').read_text(encoding='utf-8'))
    jobs = recipes() + confirmation(promoted)
    selected = choose(jobs, output, promoted)
    frozen = {'manifest_sha256': dataset.manifest_sha256, 'matched_split_sha256': matched['split_sha256'],
              'models': [{'name': j['name'], 'sha256': sha256_file(output / j['name'] / 'bundle.pt')} for j in selected]}
    write_fixed(output / 'frozen_finalists.json', json.dumps(frozen, indent=2) + '\n')
    rows = []
    for job in selected:
        directory = output / job['name']; bundle = directory / 'bundle.pt'
        path = directory / 'overnight_refinement.json'; prep = directory / 'frozen_refinement.json'
        bundle_hash = sha256_file(bundle)
        if not path.exists():
            print('Postprocessing', job['name'], flush=True)
            predictor = SmokePredictor.load(bundle, device='cuda')
            if job['family'] == 'gt': predictor = WindowPredictor(predictor, dataset)
            if not prep.exists():
                weights, fit = fit_correction(dataset, frame_refs(matched, 'calibration'), predictor, job['seed'])
                threshold = selection_threshold(dataset, frame_refs(matched, 'selection'), predictor, weights)
                fixed = {'bundle_sha256': bundle_hash, 'dataset_sha256': dataset.manifest_sha256,
                         'matched_split_sha256': matched['split_sha256'], 'weights': weights.tolist(),
                         'threshold': threshold, 'base_threshold': predictor.threshold, 'fit': fit,
                         'growth_radius_m': .2, 'low_threshold_rule': 'min(0.4, high)'}
                write_fixed(prep, json.dumps(fixed, indent=2) + '\n')
            fixed = json.loads(prep.read_text(encoding='utf-8'))
            if (fixed['bundle_sha256'], fixed['dataset_sha256'], fixed['matched_split_sha256']) != (bundle_hash, dataset.manifest_sha256, matched['split_sha256']):
                raise ValueError(f'Stale refinement: {prep}')
            result = {'fixed': fixed, 'groups': evaluate(dataset, frame_refs(matched, 'test'), predictor,
                                                        np.array(fixed['weights']), fixed['threshold']),
                      'notes': ['Correction and base calibration use the same calibration frames.',
                                'ARC6 labels are model-informed; tests were previously inspected.',
                                'Matched target frames exclude incomplete GT histories.']}
            temporary = path.with_suffix('.partial'); temporary.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8'); temporary.replace(path)
        report = json.loads(path.read_text(encoding='utf-8'))
        if report['fixed']['bundle_sha256'] != bundle_hash or report['fixed']['matched_split_sha256'] != matched['split_sha256'] or report['fixed']['dataset_sha256'] != dataset.manifest_sha256:
            raise ValueError(f'Stale report: {path}')
        for group, values in report['groups'].items():
            for method, m in values['metrics'].items(): rows.append({'model': job['name'], 'group': group, 'method': method, 'frames': values['frames'], **m})
    if rows:
        temp = output / 'comparison.partial.csv'
        with temp.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        temp.replace(output / 'comparison.csv')

if __name__ == '__main__': main()
