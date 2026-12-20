"""Collect completed reviewed LP test results into one comparison table."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'runs/reviewed_lp_transfer_batch_v1'
rows = []
for model in ('lp60', 'lp24'):
    for variant in ('normal', 'geometry'):
        name = f'{model}-{variant}-20260920'
        path = RUNS / name / 'reviewed_batch_comparison.json'
        if not path.exists():
            raise FileNotFoundError(f'Missing comparison for {name}: {path}')
        report = json.loads(path.read_text())
        for group, result in report['groups'].items():
            for method, metric in result['metrics'].items():
                rows.append({'model': model, 'variant': variant, 'method': method, 'test': group,
                             'frames': result['frames'], **metric})
if not rows:
    raise RuntimeError('No results found')
out = RUNS / 'comparison.csv'
temporary = out.with_suffix('.partial.csv')
with temporary.open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
temporary.replace(out)
print('Saved', out)
