# Windows GPU: smoke sampling and local-feature study

This study compares three training mixtures, five input-feature sets, two local PointNet context sizes, and two random seeds: **60 training runs**. It prepares the reviewed data and runs sequentially. There is no automatic ARC6 evaluation; ARC6 remains the final test. Plan for a long run, substantial RAM and GPU memory, and ample free disk space. Start with the short pilot below before committing to the full batch.

## What you need to copy

1. Copy the study's updated repository/trainer files to the Windows machine. If using the accompanying `distance_feature_study_windows_code.zip`, extract it into a new project folder so the folder has `trainer\scripts` and `trainer\src`. If an existing checkout is used, update its trainer files with the files in the ZIP: the new model bundles need the new adapters during both training and prediction.
2. Copy the existing `smoke_reviewed_split_arc6_test_20261223_v1.zip` into that machine and extract it under `data\training`. The expected path is `data\training\smoke_reviewed_split_arc6_test_20261223_v1\dataset_manifest.json`. This source archive contains both the regular data and ARC6. The launcher creates the separate restricted dataset from it; a second data download is unnecessary.
3. Install NVIDIA drivers, Python and a compatible PyTorch CUDA build using the repository's existing `trainer\scripts\setup_windows.ps1`. Supply the PyTorch package index URL for the CUDA build that works on your machine, for example:

   ```powershell
   cd C:\path\to\LidarSmokeDetection
   .\trainer\scripts\setup_windows.ps1 -TorchIndexUrl '<your PyTorch CUDA wheel index URL>'
   ```

   If this machine already has the project virtual environment, reinstall the updated trainer instead:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -e ".\trainer[dev]"
   .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
   ```

   The last command must show `True` and the NVIDIA GPU. Use a current, compatible PyTorch wheel for your driver. This guide does not prescribe a CUDA wheel version.

## Prepare and launch

Open PowerShell at the project root. Preparation checks source chunk hashes, creates an independent restricted dataset at `data\training\smoke_restricted_arc6_test_v2`, creates the common study split and writes all configurations under `runs\distance_feature_study_v2\setup`. The restricted copy takes about 1.4 GB; the run output needs additional space. No model is trained in the preparation phase.

```powershell
.\trainer\scripts\train_distance_feature_study_windows.ps1 -Phase prepare
```

First run a two-model pilot on the smaller-context LP to check GPU memory and estimate time:

```powershell
.\trainer\scripts\train_distance_feature_study_windows.ps1 -Phase train `
  -Protocols weighted -LP lp10r1 -Features base,all -Seeds 20260920
```

Then launch the full study:

```powershell
.\trainer\scripts\train_distance_feature_study_windows.ps1 -Phase train
```

The launcher skips completed bundles, evaluates any missing outside diagnostics, and resumes a run from its last complete epoch checkpoint. Reissue the same command after interruption. If interrupted before its first checkpoint, it stops with the incomplete directory name; move that directory aside before retrying. Do not mix results from edited code or data in an existing output folder. Use `-Output C:\path\to\new-run-folder` for a new study. Use `-Data C:\path\to\reviewed-dataset-folder` if the original dataset is elsewhere; the restricted copy is created next to that folder. Paths are generated on the Windows machine, so Linux-specific configuration paths are not copied over.

To run only a subset, select any combination, for example:

```powershell
.\trainer\scripts\train_distance_feature_study_windows.ps1 -Phase train `
  -Protocols baseline,weighted,restricted -LP lp10r1 `
  -Features base,range,density,contrast,all -Seeds 20260920
```

`-SkipChecksums` skips the full source-dataset checksum pass, but copied restricted chunks are still verified. Leave it off for the first run. If the radius-3 model runs out of GPU memory, run `-LP lp10r1` and report the limitation; do not silently change the configuration and mix those results with the intended study. Training caches data in system RAM, and memory use and run time depend on the machine. A full batch can take a very long time.

## Experiment design

All three protocols use the same common development split and held-out ARC6 test, the same optimisation settings, and equal-size epoch schedules. The source `split_single.json` is not overwritten.

| Protocol | Training distribution per 1,400 scheduled draws | Purpose |
| --- | --- | --- |
| `baseline` | 700 car smoke; 490 car clean; 210 ARC7 | Existing 50/35/15 sampler |
| `weighted` | 1,120 car smoke; 140 car clean; 140 ARC7 | 80/10/10; outside smoke gets 320 draws, each of the other five car smoke recordings 160 |
| `restricted` | 1,260 car smoke; 140 ARC7; no clean car | Only slanted smoke, chaos smoke, outside smoke and ARC7 in training; each of the three car smoke recordings gets 420 draws |

Frames are randomly selected **with replacement** within each recording. Quotas are scheduled draws: frames with no valid supervised points are skipped, so the number of actual optimiser updates can be lower. The restricted experiment uses equal weighting among its three car smoke recordings to distinguish changing the training scenes from the outside-weighted regular experiment. It does not contain the clean versions of slanted, chaos or outside in training. The restricted dataset also contains the common development recordings and ARC6, but they are not training members.

For all runs, outside smoke frames 120–159 (about 12–16 seconds) are removed from training and added to selection. Eligible frames 100–119 and 160–179 are excluded as a guard. This reserved interval contains 1,320 smoke-labelled points at range ≥8 m in the source dataset. Hall smoke 2 and hall clean moving 2 remain in selection; corridor smoke 2 and tree clean moving 2 remain in calibration. The outside interval is from the same recording as training, so it is not an independent recording or environment. Existing ARC7 labels are partial and may include missed smoke in background labels.

Each protocol runs `lp10r1` and `lp10r3`: 10 cm voxels with a 1-voxel or 3-voxel context radius, respectively; widths 64/128 and head width 64. Both retain local XYZ and the original intensity input. Additional inputs are:

- `base`: none.
- `range`: Euclidean range from the sensor to each return, in metres.
- `density`: `log1p(N / voxel_volume)` where `N` is the number of valid returns in the same 10 cm voxel.
- `contrast`: point intensity minus mean intensity of valid returns in the same voxel; it is zero for a singleton voxel.
- `all`: all three additions together.

Density and contrast use measured input returns, including points whose labels are ignored; labels are never inputs. Statistics are computed per scan without using future frames. Features and intensity are standardised from the training split; integer voxel coordinates are not standardised. Density and contrast are voxel-local, not radius-neighbourhood features, and depend on the 10 cm voxel boundaries.

Each run uses seeds 20260920 or 20260921, up to 30 epochs, 1,400 scheduled draws per epoch, positive loss weight 8, yaw augmentation ±180°, and early stopping after five epochs without improvement. The selection threshold and model checkpoint use development data. Inspect both seeds and report variability.

## Results and limitations

Each run folder has `config.json`, `split.json`, `history.json`, `selection_metrics.json`, `outside_selection_metrics.json`, checkpoints and `bundle.pt`. `progress.json` shows the current phase and is updated during training. The top-level `selection_comparison.csv` is updated after each completed run and includes overall selection metrics and recall / false-positive rate for outside range ≥5 m and ≥8 m. The outside report includes the point counts and more detailed range, intensity and occupancy bins.

The outside interval is part of selection, including threshold selection, so its score is an **optimistic development result**; it is not an independent test. Many labels are partial, so metrics assess only labelled points. Clean-scene false positives should be examined on the clean selection recording. There is no held-out ARC7 development session. Freeze the chosen training recipe, seed/model-selection rule and operating threshold before a separate final ARC6 evaluation. ARC6 labels were informed by earlier predictions and are not a historically blinded test.

Only after freezing choices, use the standard `smoke_trainer.cli evaluate` with the chosen bundle, its matching manifest and its saved `split.json`, `--partition test --transfer-strata`, and a fresh output filename. Do not run that command repeatedly to tune this study.
