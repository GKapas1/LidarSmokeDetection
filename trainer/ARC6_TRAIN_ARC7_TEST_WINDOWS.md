# ARC-6 training and ARC-7 test on Windows

This experiment trains L1, LP60, LP12, G1 and GT using the December v6 car training recordings plus the complete reviewed ARC-6 sequence. Model selection uses the existing hall selection recordings. Probability calibration uses the existing corridor/tree calibration recordings. The held-out car test is the tree pair. ARC-7 is a separate test, never a training, selection, calibration or threshold-tuning source.

ARC-6 and ARC-7 record the same site, so ARC-7 measures a new smoke run in a familiar environment. ARC-7 labels use a repeat-pass reference and spatial reviews. Smoke and background assignments are provisional point-level labels. Two previously trained models have already been evaluated against ARC-7. The ARC-7 result is therefore not a completely untouched model-development test.

## Transfer the prepared release

Copy `data/training/arc6_train_arc7_test_v1.zip` from the Linux machine to the Windows PC separately from the Git checkout. The ZIP contains the canonical car, ARC-6 and ARC-7 chunks, their portable manifest and all split files. The archive is generated data and is ignored by Git. It does not contain raw bags. Allow enough space for both the ZIP and extracted release, plus model outputs.

Pull the committed code on Windows. From PowerShell in the repository root, extract the archive to `data\training`. Use a fresh release folder and do not overwrite another release.

```powershell
$Python = ".\.venv\Scripts\python.exe"
$Zip = "$env:USERPROFILE\Downloads\arc6_train_arc7_test_v1.zip"
if (Test-Path .\data\training\arc6_train_arc7_test_v1) { throw "Release already exists. Move it aside before extraction." }
& $Python -m zipfile -e $Zip .\data\training
if ($LASTEXITCODE -ne 0) { throw "Extraction failed" }
& $Python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw "CUDA environment is unavailable" }
```

If the trainer environment is missing, follow `trainer/scripts/setup_windows.ps1` and provide the correct PyTorch CUDA index URL for the Windows machine, or use the existing working editable trainer environment.

## Verify, train and evaluate

```powershell
$Runner = ".\trainer\scripts\run_arc6_train_arc7_test.py"
& $Python $Runner --phase prepare
if ($LASTEXITCODE -ne 0) { throw "Release or split verification failed" }
& $Python $Runner --phase train
if ($LASTEXITCODE -ne 0) { throw "Training failed" }
& $Python $Runner --phase evaluate
if ($LASTEXITCODE -ne 0) { throw "Evaluation failed" }
```

The default is one seed, 20260920, for each of five models. L1 is the local MLP, LP60 uses 20 cm voxels with 60 cm context, LP12 uses 12 cm voxels with 60 cm context, G1 is the single-frame global PointNet, and GT is the five-scan temporal PointNet. Each run has up to 30 epochs and a four-hour training cap. These are new models trained on the same mixed split; prior car-only bundles are not the results of this experiment.

For three seeds, use `--seeds 20260920 20260921 20260922` on **all three commands**. To select a subset, pass the same `--models l1 lp60 lp12 g1 gt` selection to each command. A separate `--output` directory is required for a different model or seed set after thresholds have been frozen. `--data` and `--output` accept alternate absolute locations. A completed bundle is reused on retry; an interrupted run resumes from `last.pt`. If a run directory exists without a checkpoint, move the incomplete run aside before rerunning.

The runner verifies every chunk hash and the ARC session roles. It checks that G1, L1 and LP score the same target frames as GT. GT has four earlier same-role frames as history and never crosses a chunk boundary. This omits the first four valid frames of each continuous span from comparisons. Unknown labels (255) are excluded from metrics and losses but their valid sensor points remain available as spatial context.

Training selects checkpoints on car selection AP. The trainer fits probability calibration on car calibration and chooses the bundled F1 threshold on car selection. The evaluation phase saves each selected bundle hash and threshold in `frozen_operating_points.json` before running either test. These are **F1 thresholds**, not the 90%-recall operating points from the earlier December comparison. Both car and ARC-7 reports use the same frozen threshold for each model.

Results are written under `runs\arc6_train_arc7_test_v1`. Each model folder has `bundle.pt`, training history, selection metrics, `car_test_metrics.json` and `arc7_test_metrics.json`. The top-level `comparison.csv` combines the reports. Report per-point smoke recall, precision, AP, background false-positive rate and denominators; repeated observations are not independent samples. Check each run's history for an early stop or time-budget stop.

## Rebuild on the Linux source machine

This was already prepared for transfer. To create another release from the local December v6 car release, its bundled ARC-6 dataset and the accepted ARC-7 source, choose a new output directory and run:

```bash
trainer/.venv/bin/python trainer/scripts/prepare_arc6_train_arc7_test.py \
  --output data/training/arc6_train_arc7_test_v2 --zip
```

The preparation verifies source chunk checksums, converts the ARC-7 point arrays to the trainer schema, excludes only non-finite unknown returns, creates role-specific splits and a matched-target split, and verifies the relocated release. Keep the source ARC-7 review dataset and its provenance manifest. Nothing in this workflow treats ARC-7's derived labels as independently verified ground truth.
