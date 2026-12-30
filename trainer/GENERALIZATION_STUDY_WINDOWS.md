# Windows agent handoff: generalization study

Run this from the repository root in PowerShell. The study has 18 LP10-R1 runs: A0–A7 and A9, each with seeds 20260920 and 20260921. The default launcher runs **two independent training processes** on the same GPU. Every run allows 30 epochs and 1,400 scheduled draws per epoch with early stopping; the queue can exceed one night. Seed 20260920 jobs are queued first. After all training finishes, it evaluates the outside selection interval and then ARC6 for every model, using saved thresholds.

## 1. Transfer the exact files

- Transfer this checkout's modified `trainer/src/smoke_trainer`, `trainer/scripts`, `trainer/tests`, and `trainer/pyproject.toml` to the Windows checkout. This includes the distance sampler changes in `data.py`, the new loss weights module, and the two generalization launcher scripts. Preserve any Windows-only files you need.
- Reuse the reviewed dataset under `data\training\smoke_reviewed_split_arc6_test_20261223_v1`. Its `dataset_manifest.json` and chunks must match the mining dataset byte-for-byte.
- Copy the mining archive's exact `study_split_single.json` to `runs\offline_mining_v1\study_split_single.json`. Its bytes must match the mining metadata. The existing distance-study split can contain the same JSON with different line endings, which changes its file hash. Keep the existing file unchanged for any active pilot.
- Copy the entire `runs\offline_mining_v1\full` directory, including `metadata.json` and **7,033 NPZ sidecars**. Metadata paths for the source model bundles are historical; they are not needed to train.
- Preserve `runs\distance_feature_study_v2\outside_selection_split.json` for the outside diagnostic.
- These `runs` and data files are gitignored; they will not arrive through an ordinary Git update. No transfer archive has been created by this guide.

## 2. Verify the environment and data

From the repository root, install the updated trainer in the existing CUDA-enabled environment, then check the GPU:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".\trainer[dev]"
if ($LASTEXITCODE -ne 0) { throw 'Trainer installation failed' }
.\.venv\Scripts\python.exe -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'unavailable')"
```

CUDA must report `True`. Do not replace the existing PyTorch build blindly. If the machine lacks a compatible environment, resolve the driver and PyTorch installation before continuing.

Audit every sidecar after copying. This validates chunk checksums, dataset/split hashes, full coverage, point indices, labels and counts; it can take a while:

```powershell
.\.venv\Scripts\python.exe trainer\scripts\audit_mined_weights.py --manifest data\training\smoke_reviewed_split_arc6_test_20261223_v1\dataset_manifest.json --split runs\offline_mining_v1\study_split_single.json --weights runs\offline_mining_v1\full
if ($LASTEXITCODE -ne 0) { throw 'Mining audit failed' }
```

Expected final counts: 7,033 frames, 582,011 points at weight 2, and 578,319 at weight 4. Stop if the audit fails; do not bypass the hash checks.

## 3. Prepare the queue

```powershell
.\trainer\scripts\train_generalization_windows.ps1 -PrepareOnly
```

This validates data binding and writes the 18 configuration files under `runs\generalization_study_v1\setup`. It does not train. It checks all source chunk hashes, so startup may take time. If paths differ on Windows, pass `-Data`, `-Split`, `-Weights` and `-Output` to the script. Paths in generated configs are absolute and generated on the Windows machine.

## 4. Pilot two workers

First run two real configurations with one seed, in a **separate output directory**:

```powershell
.\trainer\scripts\train_generalization_windows.ps1 -Output 'runs\generalization_pilot_v1' -Experiments @('a0','a2') -Seeds @(20260920) -Workers 2 -Evaluations none
```

These are full training jobs, not abbreviated checks. During the first epochs, inspect `nvidia-smi`, Windows Task Manager's system RAM and CPU, and both logs. Note GPU memory and steps per minute; compare with one worker if throughput is disappointing. If memory is exhausted or the machine becomes unstable, stop the pilot and run with `-Workers 1`. An out-of-memory failure does not automatically retry with fewer workers. The other active worker is allowed to finish; no further jobs are scheduled after a detected failure.

## 5. Start the full queue

After the pilot validates resource use, start:

```powershell
.\trainer\scripts\train_generalization_windows.ps1 -Workers 2
```

To use one worker, substitute `-Workers 1`. Two workers are the maximum. Keep the computer awake and the PowerShell window open. The launcher owns a file lock for its output directory; do not launch another instance into the same output directory. Separate output directories are separate queues and can oversubscribe the GPU.

Each process writes `runs\generalization_study_v1\logs\<run>.log` and `runs\generalization_study_v1\models\<run>\progress.json`. For example:

```powershell
Get-ChildItem runs\generalization_study_v1\models\*\progress.json | ForEach-Object { $_.FullName; Get-Content $_.FullName }
Get-Content runs\generalization_study_v1\logs\a0-20260920.log -Tail 30 -Wait
nvidia-smi
```

`progress.json` describes the current training phase and step, not a guaranteed remaining-time estimate. The launcher skips jobs with both `bundle.pt` and `selection_metrics.json`. It resumes interrupted jobs with `last.pt` and `history.json`; if interrupted before those files exist, move that incomplete run directory aside before restarting. Inspect logs before retrying. Reissue the exact command and keep code, data, split, sidecars and generated settings unchanged. A hard termination of the parent can leave child processes running; check Task Manager before restarting. If changing settings or software, use a fresh output directory.

## 6. Collect results

For each completed run, return `bundle.pt`, `config.json`, `history.json`, `selection_metrics.json`, `normalizer.json`, `split.json`, outside and ARC6 reports, and corresponding logs. Preserve the directory names. The launcher evaluates models sequentially after training, records hashes in `evaluation_freeze.json`, and updates `evaluation_comparison.csv`. It resumes completed reports only when their accompanying binding files match. Inspect a report without its binding before retrying. It does not create a results archive. The default `-Evaluations both` can be changed to `none`, `outside`, or `arc6` for a fresh output directory.

## Study interpretation

A0 uses 80% car smoke, 10% Chaos and Slanted clean, and 10% ARC7; Outside smoke receives double weight. A1 uses distance-targeted frame draws. A2–A4 use intensity, thinning, and rotation/grid augmentation; A5 is smaller; A6 combines dropout and stronger weight decay; A7 changes positive loss by range; A9 uses mined negative weights. The values are initial choices. Normalization uses the eligible training split rather than the sampled schedule, including other eligible clean recordings. The selection set is dominated by Hall and includes an Outside interval from the same recording as training, so it is optimistic for generalization. ARC6 has already been examined and is not a pristine final test. All-model ARC6 results are descriptive; thresholds are fixed in the bundles before evaluation.
