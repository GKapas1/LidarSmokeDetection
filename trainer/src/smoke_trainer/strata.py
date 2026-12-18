"""Point-level transfer diagnostics at a fixed source operating threshold."""
from __future__ import annotations

import numpy as np

from .data import Frame


RANGE_BANDS = ("lt3m", "3to5m", "5to8m", "ge8m")
INTENSITY_BANDS = ("le5", "gt5")
DENSITY_BANDS = ("1", "2to4", "ge5")


def _rates(counts: np.ndarray) -> dict:
    tn, fp, fn, tp = map(int, counts)
    total = tn + fp + fn + tp
    return dict(points=total, negatives=tn + fp, positives=tp + fn,
                true_negative=tn, false_positive=fp, false_negative=fn, true_positive=tp,
                prevalence=(tp + fn) / total if total else None,
                recall=tp / (tp + fn) if tp + fn else None,
                false_positive_rate=fp / (tn + fp) if tn + fp else None)


class TransferStrata:
    """Pool confusion counts before dividing, also for bins with few positives."""

    def __init__(self, threshold: float):
        self.threshold = threshold
        self.counts = np.zeros((4, 2, 3, 4), dtype=np.int64)

    def update(self, frame: Frame, probabilities: np.ndarray, valid: np.ndarray) -> None:
        scored = valid & (frame.label != 255)
        if not np.any(scored):
            return
        # Occupancy describes the observed input, including unsupervised neighbors.
        xyz = frame.xyz[valid].astype(np.float64)
        grid = np.floor(xyz / 0.1).astype(np.int64)
        _, inverse, counts = np.unique(grid, axis=0, return_inverse=True, return_counts=True)
        occupancy = counts[inverse][scored[valid]]
        density = np.searchsorted([2, 5], occupancy, side="right")
        ranges = np.linalg.norm(frame.xyz[scored], axis=1)
        distance = np.searchsorted([3, 5, 8], ranges, side="right")
        intensity = (frame.intensity[scored] > 5).astype(int)
        outcome = frame.label[scored] * 2 + (probabilities[scored] >= self.threshold)
        index = np.ravel_multi_index((distance, intensity, density, outcome), self.counts.shape)
        self.counts += np.bincount(index, minlength=self.counts.size).reshape(self.counts.shape)

    def report(self) -> dict:
        totals = self.counts
        return {
            "threshold": self.threshold, "occupancy_voxel_m": 0.1,
            "by_range": {key: _rates(row.sum(axis=(0, 1))) for key, row in zip(RANGE_BANDS, totals)},
            "ge5m": _rates(totals[2:].sum(axis=(0, 1, 2))),
            "by_intensity": {key: _rates(totals[:, i].sum(axis=(0, 1)))
                             for i, key in enumerate(INTENSITY_BANDS)},
            "by_range_intensity_occupancy": [
                dict(range=r, intensity=k, occupancy=d, **_rates(totals[i, j, h]))
                for i, r in enumerate(RANGE_BANDS) for j, k in enumerate(INTENSITY_BANDS)
                for h, d in enumerate(DENSITY_BANDS)
            ],
        }
