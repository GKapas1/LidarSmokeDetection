"""Apply a frozen score correction and one-step growth to a single-scan model."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .predict import GlobalTemporalPredictor, SmokePredictor
from .refinement import correction_scores, neighborhood_features, seed_growth
from .schema import sha256_file


class RefinedPredictor:
    def __init__(self, predictor: SmokePredictor, weights: np.ndarray, threshold: float, radius: float):
        if isinstance(predictor, GlobalTemporalPredictor):
            raise ValueError('This refinement wrapper requires a single-scan model')
        if weights.shape != (4,) or not np.isfinite(weights).all():
            raise ValueError('Correction requires four finite weights')
        if not 0 <= threshold <= 1 or not np.isfinite(radius) or radius <= 0:
            raise ValueError('Invalid correction threshold or growth radius')
        self.predictor, self.weights = predictor, weights
        self.threshold, self.radius = threshold, radius

    @classmethod
    def load(cls, bundle: str | Path, refinement: str | Path, device: str = 'auto') -> 'RefinedPredictor':
        params = json.loads(Path(refinement).read_text(encoding='utf-8-sig'))
        if sha256_file(bundle) != params['bundle_sha256']:
            raise ValueError('Refinement parameters do not match this bundle')
        if params.get('low_threshold_rule') != 'min(0.4, high)':
            raise ValueError('Unsupported growth threshold rule')
        predictor = SmokePredictor.load(bundle, device=device)
        if float(params['base_threshold']) != predictor.threshold:
            raise ValueError('Refinement and bundle base thresholds differ')
        return cls(predictor, np.asarray(params['weights'], dtype=np.float64),
                   float(params['threshold']), float(params['growth_radius_m']))

    def predict(self, frame) -> dict[str, np.ndarray]:
        scores, valid = self.predictor.predict(frame)
        features = neighborhood_features(frame.xyz, scores, valid, self.predictor.threshold)
        corrected = correction_scores(scores, features, self.weights)
        growth, growth_added = seed_growth(frame.xyz, scores, valid, self.predictor.threshold,
                                           min(.4, self.predictor.threshold), radius=self.radius)
        combined, combined_added = seed_growth(frame.xyz, corrected, valid, self.threshold,
                                                min(.4, self.threshold), radius=self.radius)
        return {'valid': valid, 'smoke_probability': scores, 'corrected_probability': corrected,
                'plain': valid & (scores >= self.predictor.threshold), 'growth': growth,
                'correction': valid & (corrected >= self.threshold), 'correction_then_growth': combined,
                'growth_added': growth_added, 'corrected_growth_added': combined_added}
