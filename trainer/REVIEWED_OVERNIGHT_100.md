# Reviewed-data Windows overnight batch

This batch trains **60 fits**, including 20 single-seed LP spatial fits, and
then evaluates correction and growth on selection-chosen finalists. It uses the
reviewed car and ARC7 release with ARC6 held out. The batch is serial and has
no automatic morning cutoff; 60 fits may take longer than one night. Each has a
four-hour training cap, plus calibration and postprocessing time.

## Windows setup and launch

Transfer the complete `data/training/reviewed_lp_transfer_v1` directory to the
same relative location on the CUDA PC. The portable ZIP
`data/training/reviewed_lp_transfer_v1.zip` can be used if needed; extract it
so that the directory contains `dataset_manifest.json`, `split_single.json`
and `chunks/`. Install the trainer environment as described in
[README.md](README.md), and pull the same repository revision before launching.
From PowerShell at the repository root:

```powershell
$Python = ".\.venv\Scripts\python.exe"
$Runner = ".\trainer\scripts\run_reviewed_overnight.py"
& $Python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw "Configure CUDA before launching" }
& $Python -u $Runner --prepare-only
if ($LASTEXITCODE -ne 0) { throw "Preflight failed" }
& $Python -u $Runner
if ($LASTEXITCODE -ne 0) { throw "Batch stopped; inspect its output and logs before resuming" }
```

Keep Windows awake and leave the process running. Use the same command to
resume. For other locations pass `--data D:\path\reviewed_lp_transfer_v1`
and/or `--output D:\path\reviewed-overnight`; use the same paths on resume.
The default output is `runs\reviewed_overnight_v1`. Preflight verifies chunk
checksums, constructs a matched split, prints target counts, generates all
candidate configs, and records the source and dataset hashes. Existing plans,
configs and splits are immutable: use a fresh output directory for changed
code or paths. The batch uses a lock, per-job logs and a single worker. Failed
initial jobs get one serial retry; a missing checkpoint or persistent failure
stops the batch. Resume requires both `last.pt` and `history.json`. Keep or move
an incomplete run directory for inspection before restarting that job.

Monitor from another PowerShell window:

```powershell
Get-ChildItem .\runs\reviewed_overnight_v1\logs\*.log |
  Sort-Object LastWriteTime -Descending | Select-Object -First 4 Name, LastWriteTime
Get-ChildItem .\runs\reviewed_overnight_v1\*\progress.json |
  Sort-Object LastWriteTime -Descending | Select-Object -First 3 |
  ForEach-Object { $_.Directory.Name; Get-Content $_ }
```

## Experiment

| Group | Fits | Configuration |
| --- | ---: | --- |
| L1, G1, GT | 3 | One each, seed 20260920, existing model definitions, 10 cm preprocessing. |
| LV | 9 | 8, 12 and 20 cm voxels × radii 1, 2 and 3, seed 20260920. |
| LP spatial | 20 | Six voxel sizes × three radii, plus two no-context controls; seed 20260920. |
| LP hyperparameters | 18 | Nine variants × seeds 20260920 and 20260921. |
| Confirmation | 10 | Five best hyperparameter variants by mean selection F1, each repeated with seeds 20260922 and 20260923. |

LP spatial uses 6, 8, 10, 12, 15 and 20 cm voxels with radii 1, 2 and 3;
8 and 20 cm no-neighbor LP models provide controls. Nominal span per axis is
voxel size × (2 × radius + 1), including the central voxel. Hyperparameter
variants use 20 cm voxels and radius 1: positive weight 4 or 12, learning rate
0.0005 or 0.002, weight decay 0.001, wider or narrower network, geometry-only
inputs, and double weak-clean weighting. Remaining settings follow the prior
reviewed LP recipe: up to 30 epochs, patience five, 1,400 optimizer steps per
epoch, 0.001 learning rate, 0.0001 weight decay, positive weight eight,
interleaved frames and yaw augmentation. The first 50 fits run before the ten
confirmation fits. `plan.json`, config files, histories, `selection.csv`,
`promoted.json` and logs record the exact jobs and results.

The release has no temporal split. The coordinator uses its original split for
GT history and derives a single-scan split containing exactly those GT targets
with five consecutive same-role frames, at most 0.25 seconds apart. All models
are trained and scored on matched targets. The original role assignments remain
unchanged; no history crosses a role or chunk boundary. GT postprocessing
reconstructs the four preceding frames for each target. Preflight on the
current release found 6,335 train, 701 selection, 556 calibration and 4,305
test targets; counts may differ only if the release differs, which changes its
hash.

## After training

Finalists are the three highest-F1 LP spatial recipes, the highest-F1 LV,
L1, G1, GT, and all four seeds of the highest-ranked confirmed hyperparameter
variant. Selection F1 is the primary ranking, then average precision and name;
test scores do not select models. For each finalist, correction weights are
fit on calibration frames and its threshold is chosen on selection frames.
The frozen weights and thresholds are saved before that model's held-out test.
Each report compares plain, one-step growth, correction, and correction followed
by growth, separately for car and ARC6. Growth uses a 20 cm radius and the
existing surface check, with candidate threshold `min(0.4, seed threshold)`.

Bring back `plan.json`, `selection.csv`, `promoted.json`,
`frozen_finalists.json`, `comparison.csv`, each finalist's
`frozen_refinement.json` and `overnight_refinement.json`, and the full logs,
histories and bundles. Each report includes precision, recall, F1, confusion
counts and added smoke/background counts. Correction fitting reuses the base
calibration partition. ARC6 labels were informed by earlier model predictions,
and its test has been inspected previously; it is not an untouched final test.
Point metrics include repeated observations. Inspect wall seeds and detached
wisps and measure sustained end-to-end ROS timing before deployment.
