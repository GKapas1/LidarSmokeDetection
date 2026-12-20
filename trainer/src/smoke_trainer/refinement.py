"""Lightweight spatial refinements for per-point smoke scores."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit, logit


def neighborhood_features(xyz, scores, valid, seed_threshold, radius=0.2, neighbors=12):
    """Return seed fraction, neighbor count and local surface evidence for each valid point."""
    ids = np.flatnonzero(valid)
    features = np.zeros((len(xyz), 3), dtype=np.float32)
    if not len(ids):
        return features
    points = xyz[ids]
    tree = cKDTree(points)
    distance, index = tree.query(points, k=neighbors, distance_upper_bound=radius)
    present = np.isfinite(distance)
    safe = np.minimum(index, len(ids) - 1)
    count = present.sum(axis=1)
    seeds = (scores[ids][safe] >= seed_threshold) & present
    features[ids, 0] = seeds.sum(axis=1) / np.maximum(count, 1)
    features[ids, 1] = count / neighbors
    enough = count == neighbors
    if enough.any():
        local = points[safe[enough]].astype(np.float64)
        local -= local.mean(axis=1, keepdims=True)
        eigenvalues = np.linalg.eigvalsh(np.einsum('nki,nkj->nij', local, local))
        ratio = eigenvalues[:, 0] / np.maximum(eigenvalues.sum(axis=1), 1e-12)
        features[ids[enough], 2] = (ratio < 0.025).astype(np.float32)
    return features


def seed_growth(xyz, scores, valid, high_threshold, low_threshold=0.4, radius=0.2):
    """Add eligible points within one radius of an original seed, never iteratively."""
    if low_threshold > high_threshold:
        raise ValueError('low threshold exceeds seed threshold')
    seeds = valid & (scores >= high_threshold)
    candidates = np.flatnonzero(valid & (scores >= low_threshold) & ~seeds)
    added = np.zeros(len(xyz), dtype=bool)
    if not seeds.any() or not len(candidates):
        return seeds, added
    near = cKDTree(xyz[seeds]).query(xyz[candidates], distance_upper_bound=radius)[0] < radius
    candidates = candidates[near]
    if not len(candidates):
        return seeds, added
    # The surface test must use all valid returns, including ignored labels.
    points = xyz[valid]
    distance, index = cKDTree(points).query(xyz[candidates], k=12, distance_upper_bound=radius)
    enough = np.isfinite(distance[:, -1])
    planar = np.zeros(len(candidates), dtype=bool)
    if enough.any():
        local = points[index[enough]].astype(np.float64)
        local -= local.mean(axis=1, keepdims=True)
        eigenvalues = np.linalg.eigvalsh(np.einsum('nki,nkj->nij', local, local))
        planar[enough] = eigenvalues[:, 0] / np.maximum(eigenvalues.sum(axis=1), 1e-12) < 0.025
    added[candidates[~planar]] = True
    return seeds | added, added


def correction_scores(scores, features, weights):
    """Correct the base log odds with an intercept and three local features."""
    base = logit(np.clip(scores, 1e-6, 1 - 1e-6))
    return expit(base + weights[0] + features @ weights[1:])
