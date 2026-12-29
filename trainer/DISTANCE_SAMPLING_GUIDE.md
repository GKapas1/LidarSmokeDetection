# Distance-aware smoke frame sampling

This setup reuses the reviewed dataset and the distance-feature study split. No data chunks or labels are changed. Its clean-frame sampler uses only chaos_clean and slanted_clean. Its targeted pools are indexed only from the training role; selection, calibration and ARC6 test are not sampled for training. The outside selection interval (frames 120–159) and guard frames remain excluded from training.

For each epoch of 1,400 scheduled draws:

| Pool | Draws | Share |
| --- | ---: | ---: |
| Ordinary car-smoke sampler, outside weighted 2x | 560 | 40% |
| Targeted 5–8 m smoke frames | 210 | 15% |
| Targeted ≥8 m smoke frames | 350 | 25% |
| Chaos clean | 70 | 5% |
| Slanted clean | 70 | 5% |
| ARC7 | 140 | 10% |

A frame qualifies if it has at least five valid smoke-labelled returns in the bucket. Frames qualifying at ≥8 m enter that bucket; otherwise they enter 5–8 m if they qualify there. Only car smoke frames are eligible for targeted draws; ARC7 remains in its usual pool. The ordinary pool can also draw targeted frames, so 210 and 350 are minimum scheduled targeted draws, not mutually exclusive totals. All draws use replacement and are shuffled deterministically by epoch seed. Frames without valid supervision can be skipped, so scheduled draws are not guaranteed optimizer steps. The clean optimizer draws use only chaos_clean and slanted_clean. Normalisation still uses the original eligible training split, including other clean recordings; it is not fitted to the sampled schedule.

On the checked dataset, 55 frames qualify at 5–8 m and 118 at ≥8 m; all are from outside_smoke. These are correlated frames from one recording, so this intervention strongly increases exposure to that scene as well as range. A frame meeting the criterion can also contain near smoke and background: this does not guarantee a corresponding fraction of distant points or loss weight. Range is computed in the raw sensor frame before yaw augmentation. The five-point cutoff, 15% and 25% quotas are initial experimental choices, not established optima.

## Prepare on Windows

Copy the updated `trainer/src/smoke_trainer/data.py`, `trainer/scripts/prepare_distance_sampling.py` and the existing reviewed dataset and distance-feature study split to the Windows checkout. Install the updated trainer into the virtual environment if necessary. From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe trainer\scripts\prepare_distance_sampling.py `
  --data data\training\smoke_reviewed_split_arc6_test_20261223_v1 `
  --split runs\distance_feature_study_v2\study_split_single.json `
  --output runs\distance_sampling_v1 --device cuda
```

The command writes four machine-specific configurations (R1 and R3, two seeds) and `sampling_audit.json`, including exact eligible frame indices and manifest/split hashes. It validates split binding and fails if a required pool is empty. The output path is an experiment directory; use a fresh one if preserving an existing setup. The original split and dataset remain unchanged.

Run the first configuration, then its second seed. For example:

```powershell
.\.venv\Scripts\python.exe -m smoke_trainer.cli train `
  --config runs\distance_sampling_v1\distance-weighted-lp10r1-base-20260920.toml `
  --run-name distance-weighted-lp10r1-base-20260920
.\.venv\Scripts\python.exe -m smoke_trainer.cli train `
  --config runs\distance_sampling_v1\distance-weighted-lp10r1-base-20260921.toml `
  --run-name distance-weighted-lp10r1-base-20260921
```

Use the R3 configurations similarly if GPU memory permits. Resume an interrupted run with the same config and `--resume-run` pointing to its existing model directory. Use a fresh run name for a new run. Do not mix the sampler code or data versions when resuming.

Compare against the previous weighted-base model using the same development split and report the outdoor interval separately: aggregate selection metrics largely reflect other frames. The outdoor interval is part of selection and comes from the same recording as training, so it is an optimistic diagnostic, not independent evidence. ARC6 has already been examined across models and is no longer a pristine untouched model-selection test. Prefer a new independent recording for final confirmation. No model is trained by the preparation command.
