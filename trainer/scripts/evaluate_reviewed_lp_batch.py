"""Fit spatial score corrections and compare all reviewed LP variants."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit, logit

from smoke_trainer.data import UnifiedDataset, frame_refs, load_split_plan
from smoke_trainer.predict import SmokePredictor
from smoke_trainer.refinement import correction_scores, neighborhood_features, seed_growth
from smoke_trainer.schema import sha256_file

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/training/reviewed_lp_transfer_v1'
RUNS = ROOT / 'runs/reviewed_lp_transfer_batch_v1'
BINS = 4096


def frames(dataset, refs):
    previous = None
    for ref in sorted(refs):
        if ref.chunk_index != previous:
            previous = ref.chunk_index
            arrays = dataset.load_chunk(previous, validate=False)
        yield dataset.frame(dataset.chunks[previous], arrays, ref.frame_index)


def add_histogram(hist, labels, scores):
    indices = np.minimum((np.clip(scores, 0, 1) * BINS).astype(np.int32), BINS - 1)
    hist[0] += np.bincount(indices[labels == 0], minlength=BINS)
    hist[1] += np.bincount(indices[labels == 1], minlength=BINS)


def threshold_from_hist(hist):
    fp = np.cumsum(hist[0, ::-1])[::-1]
    tp = np.cumsum(hist[1, ::-1])[::-1]
    total = hist[1].sum()
    if not total:
        raise ValueError('threshold selection has no smoke points')
    f1 = 2 * tp / np.maximum(total + tp + fp, 1)
    return int(np.argmax(f1)) / BINS


def matched_precision(hist, target):
    fp = np.cumsum(hist[0, ::-1])[::-1]
    tp = np.cumsum(hist[1, ::-1])[::-1]
    precision = tp / np.maximum(tp + fp, 1)
    eligible = np.flatnonzero((precision >= target) & ((tp + fp) > 0))
    if not len(eligible):
        return None
    index = eligible[np.argmax(tp[eligible])]
    return {'threshold': float(index / BINS), 'precision': float(precision[index]),
            'recall': float(tp[index] / max(hist[1].sum(), 1))}


def metrics(counts):
    tp, fp, tn, fn = (int(x) for x in counts)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn, 'precision': precision,
            'recall': recall, 'f1': 2 * precision * recall / max(precision + recall, 1e-12)}


def update(counts, label, predicted):
    positive = label == 1
    counts += [np.count_nonzero(predicted & positive), np.count_nonzero(predicted & ~positive),
               np.count_nonzero(~predicted & ~positive), np.count_nonzero(~predicted & positive)]


def supervised(frame, valid):
    return valid & ((frame.label == 0) | (frame.label == 1))


def fit_correction(dataset, refs, predictor, seed):
    rng = np.random.default_rng(seed)
    all_features, all_scores, all_labels = [], [], []
    for number, frame in enumerate(frames(dataset, refs), 1):
        scores, valid = predictor.predict(frame)
        eligible = supervised(frame, valid)
        # Equal samples per class per frame limit dominance from dense background.
        selected = []
        for label in (0, 1):
            candidates = np.flatnonzero(eligible & (frame.label == label))
            selected.append(rng.choice(candidates, min(128, len(candidates)), replace=False))
        chosen = np.concatenate(selected)
        if len(chosen):
            local = neighborhood_features(frame.xyz, scores, valid, predictor.threshold)
            all_features.append(local[chosen]); all_scores.append(scores[chosen]); all_labels.append(frame.label[chosen])
        if number % 100 == 0:
            print('correction fit frames', number, flush=True)
    x = np.concatenate(all_features).astype(np.float64)
    y = np.concatenate(all_labels).astype(np.float64)
    if len(np.unique(y)) != 2:
        raise ValueError('correction fitting requires both classes')
    offset = logit(np.clip(np.concatenate(all_scores), 1e-6, 1 - 1e-6))
    design = np.column_stack((np.ones(len(x)), x))
    def objective(weights):
        logits = offset + design @ weights
        loss = np.mean(np.logaddexp(0, logits) - y * logits) + 0.001 * np.sum(weights[1:] ** 2)
        grad = design.T @ (expit(logits) - y) / len(y)
        grad[1:] += 0.002 * weights[1:]
        return loss, grad
    result = minimize(objective, np.zeros(4), jac=True, method='L-BFGS-B')
    if not result.success:
        raise RuntimeError(f'correction fit failed: {result.message}')
    return result.x, {'samples': len(y), 'smoke_samples': int(y.sum()), 'objective': float(result.fun)}


def selection_threshold(dataset, refs, predictor, weights):
    hist = np.zeros((2, BINS), dtype=np.int64)
    for number, frame in enumerate(frames(dataset, refs), 1):
        scores, valid = predictor.predict(frame)
        mask = supervised(frame, valid)
        local = neighborhood_features(frame.xyz, scores, valid, predictor.threshold)
        corrected = correction_scores(scores[mask], local[mask], weights)
        add_histogram(hist, frame.label[mask], corrected)
        if number % 100 == 0:
            print('selection frames', number, flush=True)
    return threshold_from_hist(hist)


def evaluate(dataset, refs, predictor, correction=None):
    methods = ['plain'] if correction is None else ['plain', 'growth', 'correction']
    groups = {}
    for number, frame in enumerate(frames(dataset, refs), 1):
        started = time.perf_counter()
        scores, valid = predictor.predict(frame)
        mask = supervised(frame, valid)
        predictions = {'plain': scores >= predictor.threshold}
        if correction is not None:
            weights, threshold = correction
            predictions['growth'], added = seed_growth(frame.xyz, scores, valid, predictor.threshold,
                                                       min(0.4, predictor.threshold))
            local = neighborhood_features(frame.xyz, scores, valid, predictor.threshold)
            adjusted = correction_scores(scores, local, weights)
            predictions['correction'] = adjusted >= threshold
        if predictor.device.type == 'cuda':
            torch.cuda.synchronize(predictor.device)
        elapsed = (time.perf_counter() - started) * 1000
        group = 'arc6' if frame.session_id == '2024-11-18-17-13-09' else 'car'
        if group not in groups:
            groups[group] = {'counts': {k: np.zeros(4, dtype=np.int64) for k in methods},
                             'hist': {k: np.zeros((2, BINS), dtype=np.int64) for k in methods if k != 'growth'},
                             'growth_added': np.zeros(4, dtype=np.int64), 'frame_ms': [], 'frames': 0}
        target = groups[group]; target['frames'] += 1; target['frame_ms'].append(elapsed)
        for method in methods:
            update(target['counts'][method], frame.label[mask], predictions[method][mask])
        add_histogram(target['hist']['plain'], frame.label[mask], scores[mask])
        if correction is not None:
            add_histogram(target['hist']['correction'], frame.label[mask], adjusted[mask])
            bg = added & valid & (frame.label == 0)
            target['growth_added'] += [np.count_nonzero(added & valid & (frame.label == 1)),
                                       np.count_nonzero(bg), np.count_nonzero(bg & (frame.intensity < 2)),
                                       np.count_nonzero(added & valid & (frame.label == 255))]
        if number % 100 == 0:
            print('test frames', number, flush=True)
    output = {}
    for group, value in groups.items():
        group_result = {'frames': value['frames'], 'metrics': {k: metrics(v) for k, v in value['counts'].items()},
                        'elapsed_p95_ms_all_requested_methods': float(np.percentile(value['frame_ms'], 95))}
        if correction is not None:
            group_result['growth_added_smoke_background_dark_background_ignored'] = value['growth_added'].tolist()
            precision = group_result['metrics']['growth']['precision']
            group_result['plain_matched_growth_precision_test_descriptive'] = matched_precision(value['hist']['plain'], precision)
            precision = group_result['metrics']['correction']['precision']
            group_result['plain_matched_correction_precision_test_descriptive'] = matched_precision(value['hist']['plain'], precision)
        output[group] = group_result
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--models', nargs='+', choices=('lp60', 'lp24'), default=['lp60', 'lp24'])
    parser.add_argument('--variants', nargs='+', choices=('normal', 'geometry'), default=['normal', 'geometry'])
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    dataset = UnifiedDataset(DATA / 'dataset_manifest.json', verify_checksums=True)
    split = load_split_plan(dataset, DATA / 'split_single.json')
    for model in args.models:
        for variant in args.variants:
            name = f'{model}-{variant}-20260920'; directory = RUNS / name; bundle = directory / 'bundle.pt'
            if not bundle.exists():
                raise FileNotFoundError(bundle)
            saved = torch.load(bundle, map_location='cpu', weights_only=False)
            if saved['manifest_sha256'] != dataset.manifest_sha256 or saved['split_sha256'] != split['split_sha256']:
                raise ValueError(f'{bundle} belongs to a different dataset or split')
            predictor = SmokePredictor.load(bundle, device=args.device)
            correction = None; correction_info = None
            if variant == 'normal':
                weights, fit = fit_correction(dataset, frame_refs(split, 'calibration'), predictor, 20260920)
                threshold = selection_threshold(dataset, frame_refs(split, 'selection'), predictor, weights)
                correction = (weights, threshold)
                correction_info = {'weights_intercept_seed_fraction_neighbor_count_surface': weights.tolist(),
                                   'threshold': threshold, 'fit': fit}
            report = {'model': name, 'bundle_sha256': sha256_file(bundle), 'dataset_sha256': dataset.manifest_sha256,
                      'split_sha256': split['split_sha256'], 'base_threshold': predictor.threshold,
                      'correction': correction_info,
                      'growth': {'high': predictor.threshold, 'low': min(.4, predictor.threshold),
                                 'radius_m': .2, 'surface_ratio_max': .025, 'neighbors': 12},
                      'groups': evaluate(dataset, frame_refs(split, 'test'), predictor, correction),
                      'notes': ['Correction is fit on calibration frames also used for base score calibration.',
                                'Correction threshold is selected on selection frames using 4096 score bins.',
                                'Matched-precision numbers use test labels and are descriptive, not deployment thresholds.',
                                'ARC6 labels were informed by earlier model predictions.',
                                'Timing includes all requested methods and is not an end-to-end ROS benchmark.']}
            path = directory / 'reviewed_batch_comparison.json'
            temporary = path.with_suffix('.partial.json'); temporary.write_text(json.dumps(report, indent=2) + '\n'); temporary.replace(path)
            print('Saved', path, flush=True)


if __name__ == '__main__':
    main()
