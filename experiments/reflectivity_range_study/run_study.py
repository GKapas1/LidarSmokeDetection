"""Experimental GPU range-curve comparison on pre-aggregated Outside clean patches."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

NB = 50
REF_BIN = 6
LAMBDAS = (0.03, 0.1, 0.3, 1., 2., 4., 8., 16., 32., 64.)


def partitions(patch):
    block = np.floor_divide(patch[:, :3].astype(np.int64), 8)
    h = ((block[:, 0] * 73856093) ^ (block[:, 1] * 19349663) ^ (block[:, 2] * 83492791)) & 0xffffffff
    return block, np.where(h % 5 == 0, 2, np.where(h % 5 == 1, 1, 0))


def pairs(pi, bins, y, role, roles):
    idx = np.flatnonzero(roles[pi] == role)
    p, b = pi[idx], bins[idx]
    order = np.lexsort((b, np.abs(b - REF_BIN), p))
    ordered_p = p[order]
    anchors = order[np.r_[True, ordered_p[1:] != ordered_p[:-1]]]
    lookup = np.full(len(roles), -1, dtype=int)
    lookup[p[anchors]] = anchors
    a = lookup[p]
    keep = b != b[a]
    return p[keep], b[keep], b[a[keep]], (y[idx] - y[idx[a]])[keep]


def metrics(pair, curve, support):
    p, b, a, delta = pair
    adjustment = np.where(support, curve, 0.)
    pred = adjustment[b] - adjustment[a]
    err = np.abs(delta - pred)
    use = support[b] & support[a]
    def avg(v): return float(np.mean(v)) if len(v) else None
    def med(v): return float(np.median(v)) if len(v) else None
    return {'pairs': int(len(delta)), 'patch_angle_groups': int(len(np.unique(p))),
            'mean_error': avg(err), 'median_error': med(err),
            'supported_pairs': int(use.sum()), 'supported_mean_error': avg(err[use]),
            'supported_median_error': med(err[use])}


def make_support(patch, pi, bins, roles, block):
    train = roles[pi] == 0
    n = np.bincount(bins[train], minlength=NB)
    nblocks = np.zeros(NB, dtype=int)
    for i in range(NB):
        nblocks[i] = len(np.unique(block[pi[train & (bins == i)]], axis=0))
    eligible = (n >= 100) & (nblocks >= 4)
    # Only use a contiguous segment anchored at the reference bin; no extrapolation.
    support = np.zeros(NB, dtype=bool)
    if eligible[REF_BIN]:
        support[REF_BIN] = True
        for direction in (-1, 1):
            j = REF_BIN + direction
            while 0 <= j < NB and eligible[j]:
                support[j] = True
                j += direction
    return support, n, nblocks


def fit_curve(patch, pi, bins, y, roles, lam, device):
    mask = roles[pi] == 0
    p = pi[mask]; b = bins[mask]; values = y[mask]
    # Eliminate patch intercepts by centering each row against its patch mean.
    _, ids, counts = np.unique(p, return_inverse=True, return_counts=True)
    device = torch.device(device)
    g = torch.as_tensor(ids, device=device, dtype=torch.long)
    bi = torch.as_tensor(b, device=device, dtype=torch.long)
    v = torch.as_tensor(values, device=device, dtype=torch.float64)
    count = torch.as_tensor(counts, device=device, dtype=torch.float64)
    onehot = torch.nn.functional.one_hot(bi, NB).to(torch.float64)
    sums = torch.zeros((len(counts), NB), device=device, dtype=torch.float64)
    sums.index_add_(0, g, onehot)
    ysum = torch.zeros(len(counts), device=device, dtype=torch.float64)
    ysum.index_add_(0, g, v)
    weight = torch.rsqrt(count[g])
    X = (onehot - (sums / count[:, None])[g]) * weight[:, None]
    target = (v - (ysum / count)[g]) * weight
    curvature = torch.diff(torch.eye(NB, dtype=torch.float64, device=device), n=2, dim=0)
    H = X.T @ X + float(lam)**2 * (curvature.T @ curvature)
    rhs = X.T @ target
    H[REF_BIN, REF_BIN] += 100.
    # A tiny ridge stabilizes bins lacking data and leaves supported estimates unchanged.
    H += 1e-8 * torch.eye(NB, dtype=torch.float64, device=device)
    curve = torch.linalg.solve(H, rhs).cpu().numpy()
    return curve - curve[REF_BIN]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', type=Path, default=Path(__file__).parent / 'fit_data.npz')
    ap.add_argument('--output', type=Path, default=Path(__file__).parent / 'results')
    ap.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = ap.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA is unavailable. Check the Windows PyTorch CUDA installation, or use --device cpu for a smoke test.')
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.input, allow_pickle=False) as z:
        patch = z['patch']; pi = z['pi']; bins = z['bins']; y = z['v']
    block, role = partitions(patch)
    support, counts, block_counts = make_support(patch, pi, bins, role, block)
    if not support[REF_BIN]: raise SystemExit('Insufficient training support at the reference distance.')
    validation = pairs(pi, bins, y, 1, role)
    test = pairs(pi, bins, y, 2, role)
    candidates = [('no_correction', np.zeros(NB))]
    for lam in LAMBDAS:
        print(f'Fitting smoothness {lam:g}', flush=True)
        candidates.append((f'smooth_{lam:g}', fit_curve(patch, pi, bins, y, role, lam, args.device)))
    val = [(name, metrics(validation, c, support)) for name, c in candidates]
    base = val[0][1]
    # Require improvement in mean and no worsening of median; otherwise select no correction.
    eligible = [i for i in range(1, len(val)) if val[i][1]['mean_error'] < base['mean_error'] * .99
                and val[i][1]['median_error'] <= base['median_error']]
    best = min(eligible, key=lambda i: val[i][1]['mean_error']) if eligible else 0
    chosen, curve = candidates[best]
    test_base = metrics(test, candidates[0][1], support)
    test_chosen = metrics(test, curve, support)
    summary = {'input_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(),
               'device': args.device, 'gpu': torch.cuda.get_device_name(0) if args.device == 'cuda' else None,
               'torch_version': torch.__version__, 'reference_range_m': 3.25,
               'split_patch_angle_groups': {name: int(np.sum(role == i)) for i, name in enumerate(('fit', 'selection', 'test'))},
               'supported_range_bins': np.flatnonzero(support).tolist(), 'selection': dict(val),
               'selection_rule': 'At least 1% reduction in selection mean absolute error and no increase in median; choose lowest mean, else no correction.',
               'chosen': chosen, 'test_no_correction': test_base, 'test_chosen': test_chosen,
               'warning': 'Same Outside recording and prior test blocks were already examined. This is exploratory; it is not an independent recording or calibrated reflectance.'}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    with (args.output / 'selected_curve.csv').open('w', newline='') as f:
        w=csv.writer(f);w.writerow(['range_min_m','range_max_m','correction_log1p','supported','training_patch_angle_groups','training_spatial_blocks'])
        for i in range(NB):
            w.writerow([i*.5,(i+1)*.5,float(curve[i]) if support[i] else 0.,int(support[i]),int(counts[i]),int(block_counts[i])])
    print(json.dumps({'chosen': chosen, 'test_no_correction': test_base, 'test_chosen': test_chosen}, indent=2), flush=True)


if __name__ == '__main__': main()
