# Smoke trainer

This package provides the first three end-to-end training milestones for the LiDAR
smoke thesis: canonical dataset validation, a reproducible chronological split,
local voxel and global point features, compact local and PointNet-style models,
checkpointing, calibration, full-frame evaluation, portable inference, and
end-to-end timing.

The models are the L1 local voxel baseline, G1 global single-scan
PointNet-style classifier, GT global temporal PointNet-GRU classifier, LV local
voxel PointNet, and LP local per-point PointNet.

For the proposed 100-fit reviewed-data study, including correction and growth,
see [overnight experiment instructions](REVIEWED_OVERNIGHT_100.md). The study
requires a new coordinator before it can be launched.

## Environment

Use a stable Python 3.11 or newer release. Create an environment in the repository
and install the PyTorch build appropriate for the machine before installing this
package. Do not use a Python release candidate.

Linux CPU development:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e './trainer[dev]'
```

Windows PowerShell, without administrator privileges:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Install the CUDA wheel selected at https://pytorch.org/get-started/locally/
python -m pip install torch --index-url <PYTORCH-CUDA-INDEX>
python -m pip install -e ".\trainer[dev]"
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The Windows installation stays under the user's repository and profile. A working
NVIDIA driver is the only system-level prerequisite. The full CUDA toolkit is not
needed for the prebuilt PyTorch wheel. If `py` is unavailable, Python's standard
Windows installer can install the launcher and interpreter for the current user.

The repository includes a no-admin CUDA setup wrapper. Run it with the PyTorch
wheel index for the Windows PC:

```powershell
powershell -ExecutionPolicy Bypass -File .\trainer\scripts\setup_windows.ps1 `
  -TorchIndexUrl https://download.pytorch.org/whl/<CUDA-VARIANT>
```

## Hall-to-ARC6 transfer study

Run the LP-30cm study from the repository root on the Windows CUDA machine. Use the same editable trainer environment and both datasets from the corrected comparison below. Preparation verifies chunk hashes and generates machine-local paths.

```powershell
.\.venv\Scripts\python.exe trainer/scripts/run_transfer_study.py --prepare-only
.\.venv\Scripts\python.exe trainer/scripts/run_transfer_study.py --pilot
.\.venv\Scripts\python.exe trainer/scripts/run_transfer_study.py
```

On Linux the equivalent entry point is `trainer/.venv/bin/python trainer/scripts/run_transfer_study.py`. Use `--device cpu` for a CPU pilot. The one-epoch pilot uses up to 16 optimizer steps and up to 12 evenly spaced matched frames per recording per role. It defaults to one seed on the corridor-held-out protocol, and writes under `runs/hall-arc6-transfer-v1/pilot/`. Pilot metrics check the pipeline only.

### Experiments

The default full run trains four variants on two protocols with seeds 20260920, 20260921 and 20260922 (24 runs). Each uses 10 cm voxels, a 30 cm neighborhood, the original interleaved car/ARC5 schedule, optimizer budget, yaw augmentation and stopping rule. Use `--variants`, `--protocols` and `--seeds` to run a subset. For example, `--protocols original --variants baseline geometry-only --seeds 20260920` runs the first paired reflectivity comparison. Rerunning the command resumes checkpointed training and completes missing evaluations.

| Variant | Treatment |
| --- | --- |
| `baseline` | Corrected LP-30cm with geometry and raw reflectivity. |
| `geometry-only` | A constant zero replaces reflectivity during normalization, training and inference. Model widths and neighborhood support stay matched. |
| `weak-clean` | On known clean car/ARC5 training frames, labeled background points with raw intensity ≤5 contribute three times the loss weight of other points. Weights are normalized within each scan. This is equivalent to repeating those supervised points in the loss while preserving scan geometry. |
| `cross-background` | On half of clean training frames, attempt to insert a labeled near car plume patch at 3–8 m. Donors come only from the training split. Thin by squared distance ratio, reject obstructed placements including ignored foreground, and replace measured clean echoes on matching rays. Each affected firing keeps one echo. The copied intensities approximate real distant smoke. History records attempted and accepted frames, copied points and points at ≥5 m. |
| `time-thinning` | Optional follow-up. On half of training scans, remove one contiguous interval spanning 10% of acquisition time before voxelization. Use this arm when the source-selected baseline flags sparse clean voxels more often at comparable range and intensity. Run it explicitly with `--variants time-thinning`. |

### Recording assignments and scoring

| Protocol | Train | Select checkpoint and threshold | Fit probability calibration | Car test |
| --- | --- | --- | --- | --- |
| `original` | Hall 1, corridor 1 and clean ARC5 | Hall 2 | Corridor smoke 2 and tree clean 1 | Tree smoke 1 and tree clean 2 |
| `corridor-held-out` | Hall 1 and clean ARC5 | Both corridor smoke runs and corridor clean 1 | Hall smoke 2 and hall clean 2 | Same tree recordings |

Compare variants against the baseline **within each protocol and seed**. The corridor holdout changes both source diversity and selection layout. Both protocols score the same 760 car test frames and 3,581 ARC6 frames. Training, calibration, donor selection and threshold selection use source recordings only. ARC6 is an exploratory external comparison against the reviewed pseudo-labels.

Each run saves the trainer bundle, history and test reports. The top-level `comparison.csv` collects per-seed source selection AP, car and ARC6 AP, prevalence, threshold, weak-clean false-positive rate and recall at ≥5 m. The delta columns subtract the same-seed, same-protocol baseline when both runs are available. The test JSON reports give counts and rates by range (<3, 3–5, 5–8 and ≥8 m), raw intensity (≤5 or >5), and joint range × intensity × occupancy (1, 2–4 or ≥5 valid returns in a 10 cm voxel). Empty denominators are null. Inspect these counts before interpreting rare bins. The optional CLI flag `evaluate --transfer-strata` also produces these diagnostics for an existing single-scan bundle.

## Corrected model comparison

Run the current CUDA comparison from the repository root:

```powershell
.\trainer\scripts\train_corrected_comparison_windows.ps1
```

The workflow trains seven configurations per seed. Add `-Seeds 20260920,20260921,20260922`
for three seeds, or `-PrepareOnly` to verify the data and generate configurations.

| Code | Configuration | Prediction |
| --- | --- | --- |
| L1 | Hand-built features in a 10 cm voxel | One score per voxel |
| G1 | Single-scan global PointNet | One score per point |
| GT | Five-scan global PointNet-GRU | One score per point in the final scan |
| LV | 10 cm voxel or 30 cm neighborhood | One score per central voxel |
| LP | 10 cm voxel or 30 cm neighborhood | One score per point in the central voxel |

Copy `data/training/car_training_options_v1/`, the `unified_v1` manifest and
its seven GrandTour chunks, and the current repo to Windows. The runner checks
the car and ARC-6 chunk hashes and writes a separate ARC-6-only manifest. All variants use their standard yaw
augmentation settings with synthetic smoke and background masking disabled. Towel
chunks are excluded from every stage and are unnecessary on the training PC.

Training uses surface-v2 car labels and clean ARC-5 with the existing whole
recording assignments. Each architecture uses the interleaved schedule of 50%
smoke car, 35% clean car, and 15% clean ARC-5, and up to 1,400 updates per epoch.
The selected ARC-5 training segment gives GT 250 valid targets with five-frame
history. The single-scan models use the same target frames in every role.
GT uses the preceding four scans in each window. Car selection and calibration
determine the checkpoint, operating threshold, and calibration as usual. Each
model is scored on the same car and ARC-6 test targets. ARC-6 is an external
comparison on a recording used in prior studies.

Run outputs live in `runs/corrected-model-comparison-v1/`. Each run saves the
bundle, checkpoints and two test reports. The top-level `comparison.csv` compares
AP, precision, recall, F1 and false-positive rate and updates after each run.
Rerun the command with the same prefix and seeds to resume checkpointed training
and complete missing evaluations. Use `-RunPrefix` for a separate experiment.

For three concurrent workers on one CUDA device, launch the comparison from
PowerShell with a new prefix:

```powershell
.\.venv\Scripts\python.exe .\trainer\scripts\run_parallel_comparison.py --prefix my-comparison --workers 3
```

In a separate PowerShell window, watch progress with:

```powershell
.\trainer\scripts\watch_parallel_comparison.ps1 -RunPrefix my-comparison
```

The runner writes status, logs, provenance, checkpoints, and test reports under
`runs/<prefix>/`. It starts a new experiment and will not overwrite an existing
prefix. GPU memory and elapsed time vary with concurrent workloads. The archived
single-seed results are in `artifacts/corrected-parallel-20261129/`.

The old mixed stationary/GrandTour configs and nine-run voxel study are
historical. Their towel results measure a pipeline check and are excluded from
the current model comparison.

## Windows: all car and ARC-5 options

The car-options dataset supports a 4-model by 8-recipe CUDA experiment: L1,
G1, GT, and the local voxel PointNet, each with car-only or clean ARC-5 data,
and with baseline, distant-smoke copying, background masking, or both.

On the Windows PC, extract the existing `car_training_options_v1_windows.zip`
at the repository root. Copy the **current** `trainer/` source and scripts after
extracting it: the older archive contains an earlier trainer. The dataset must be
at `data/training/car_training_options_v1/`. Install the NVIDIA driver and set
up the repository environment as described in `docs/CAR_WINDOWS_TRAINING.md`.
Then run from the repository root:

```powershell
.\trainer\scripts\train_all_car_options_windows.ps1 -RunPrefix car-all-options-v1
```

This runs 32 experiments sequentially, each with up to 30 epochs, 1,400
optimizer steps per epoch and four hours. It checks CUDA and dataset hashes,
refuses to overwrite runs, generates configurations under
`runs/<RunPrefix>-setup/`, and saves each model and its held-out car test report
under `runs/<RunPrefix>-<model>-<recipe>/`. For a smaller selection:

```powershell
.\trainer\scripts\train_all_car_options_windows.ps1 `
  -Models voxel,gt `
  -Recipes a_baseline_with_arc5,d_both_with_arc5 `
  -RunPrefix car-local-temporal-v1
```

Model keys are `l1`, `g1`, `gt`, and `voxel`. Recipe names are listed in
`data/training/car_training_options_v1/experiments.json`; see
`artifacts/car-training-options-v1/README.md` for their construction and label
caveats. After an interruption, use a new prefix for a subset of unfinished
runs, or resume a specific run with `smoke-train train --resume-run` and its
generated configuration.

Single-scan models use the original split, including every fourth clean ARC-5
scan. GT instead uses 254 consecutive clean ARC-5 training frames, yielding 250
five-frame targets; its car selection, calibration and test recordings stay the
same. GT evaluation excludes the first four scans of each contiguous segment,
so its reported test points differ from the single-scan models. Frame-level
smoke copying and context masking in GT modify only the target scan: without
registration they do not model coherent smoke movement across the history.
Treat those GT augmented runs as a temporal robustness experiment and compare
them with the GT baseline, rather than assuming realistic synthetic motion.

## Moving-data-only comparison

To compare the models without any stationary frames in either training or testing,
run this separate experiment:

```powershell
powershell -ExecutionPolicy Bypass -File .\trainer\scripts\train_moving_models_windows.ps1 `
  -ExperimentName moving-only-v1
```

It creates a split limited to `grandtour_ros1`, then trains L1, G1, and GT with the
matching GrandTour-only configurations. Its comparison outputs are
`runs\moving-only-v1-comparison.json` and `.csv`. Do not compare its absolute scores
directly with the mixed-domain run: it uses a different training distribution and a
GrandTour-only split, intentionally answering a different question. GT requires a
five-scan causal context, so its report omits the first four frames of each contiguous
test segment; use the exported `points` count when comparing it with L1 and G1.

## GrandTour-only experiment

To measure the moving-sensor baseline without stationary ROS 2 frames, use the
dedicated Windows wrapper after copying `data/training/unified_v1/`. It rebuilds a
chronological split containing only `grandtour_ros1`, trains the local MLP, and
then evaluates the previously untouched GrandTour test partition. The resulting
files are written under `runs/<RunName>/`, including `test_metrics.json`.

```powershell
powershell -ExecutionPolicy Bypass -File .\trainer\scripts\train_grandtour_windows.ps1 `
  -RunName grandtour-local-v1
```

For a manual run on any platform, add `--source-domain grandtour_ros1` to the
`smoke-train split` command and use `trainer/configs/grandtour_local.toml` for
training. The configuration rejects a split that was not created for
`grandtour_ros1`. The split leaves twenty frames on each side of every
chronological partition boundary unused to reduce temporal leakage.

## LV local voxel PointNet

This model divides each scan into fixed-size, axis-aligned voxels and uses a
shared point encoder and max pooling to predict one smoke logit for each occupied
voxel. The prediction is assigned to every point in that voxel. Inputs are each
point's XYZ offset from its voxel's point centroid and its intensity; absolute
position and range are excluded. Supervision and evaluation use original point
labels, excluding ignored and invalid points. Mixed-label voxels share one
prediction and contribute the loss of each labeled point.

Change `voxel_size_m` to choose the physical neighborhood size. Local coordinates
remove direct dependence on sensor position, but the voxel grid can change when a
scan moves relative to its boundaries. Point density and intensity can also vary
with distance, so distance independence must be measured on held-out data.
LV 30 cm also pools embeddings from the 26 neighboring voxels.

## LP local PointNet

LP shares LV's local point encoder and pooling. Its prediction head also
receives each point's individual embedding, so mixed-label voxels can produce
different scores for different returns. LP 10 cm pools within the point's own
voxel. LP 30 cm adds a pooled summary of the 3×3×3 grid around it. Both consume
centroid-relative coordinates and intensity, with grid indices used for grouping
and neighbor lookup.

## G1 global PointNet-style model

G1 consumes every finite point in a scan as `[x, y, z, range, intensity]`. A shared
point MLP forms per-point embeddings, global max pooling forms a scan summary, and a
small head predicts one smoke logit per original point. The canonical G1 configuration enables a compact, identity-initialized PointNet
input transform over XYZ. Its orthogonality penalty discourages non-rigid learned
warps. Training also applies random yaw rotations, reflecting changes in vehicle
heading; pitch and roll augmentation are deliberately disabled until their real
operating range has been measured. Neither mechanism registers scans across time or
makes smoke deformation disappear; those are temporal-model questions.

## GT global temporal model

GT encodes each of five consecutive scans with a shared G1-style PointNet encoder,
then feeds their global scan summaries into a causal GRU. Its segmentation head uses
the current point embedding, current scan summary, and GRU state to predict only the
final scan's points. It never consumes future frames, crosses a chunk or split
boundary, or carries state over a timestamp gap larger than `maximum_time_gap_s`.

GT uses the same direct `[x, y, z, range, intensity]` point inputs as G1, with an
identity-initialized per-scan PointNet input transform. Its default training
augmentation applies one shared random yaw rotation to the whole five-scan window,
preserving real inter-scan motion. Online inference maintains a bounded cache and
resets automatically at stream/chunk changes, non-increasing timestamps, and time
gaps over the configured maximum. A one-frame `smoke-train predict` request warms
that cache from immediately preceding frames in the selected chunk.

The split command reads each chunk once to record exact class counts. Add
`--verify-checksums` when the data have been copied to another computer.

Each run contains the resolved configuration and split, train-only normalization,
last and best checkpoints, training history, calibrated selection metrics, a
calibration-fit diagram, and `bundle.pt`. The bundle uses standard PyTorch state
dictionaries and loads on CPU or CUDA independently of where it was trained. Training
does not inspect the test partition; run the explicit evaluation command only after
the compared recipes have been fixed.

Evaluate a bundle again or create aligned per-point predictions:

```bash
smoke-train evaluate \
  --bundle runs/corrected-model-comparison-v1/lp-10cm-20260920/bundle.pt \
  --manifest runs/corrected-model-comparison-v1/setup/arc6_manifest.json \
  --split runs/corrected-model-comparison-v1/setup/arc6_matched_split.json \
  --partition test \
  --output runs/corrected-model-comparison-v1/lp-10cm-20260920/arc6-repeat.json

smoke-train predict \
  --bundle runs/corrected-model-comparison-v1/lp-10cm-20260920/bundle.pt \
  --manifest runs/corrected-model-comparison-v1/setup/arc6_manifest.json \
  --chunk 0 --frame 0 \
  --output runs/corrected-model-comparison-v1/lp-10cm-20260920/example-prediction.npz
```

### Reviewed LP10 with correction and growth

The reviewed 10 cm LP model and its frozen correction parameters are in
`artifacts/reviewed-overnight-20261221/lp-v10-r3-20260920`. To run one frame
from the reviewed release (change the chunk and frame to the desired indices):

```bash
python trainer/scripts/predict_lp10_growth.py --chunk 16 --frame 417 \
  --output runs/lp10-growth-example.npz --device auto
```

By default, `predicted_label` is the correction-then-growth decision. Use
`--method plain`, `growth`, `correction`, or `correction_then_growth` to
select it. The NPZ also contains all four Boolean decisions, valid mask,
base and corrected smoke scores, and the points added by each growth stage,
aligned with the input points. Invalid points are never predicted as smoke.
Override `--bundle`, `--refinement`, and `--manifest` when copying files to a
different location. The refinement file is bound to the bundle by SHA-256;
copy both together. Python callers can use `RefinedPredictor.load(...)` and
`predict(frame)` from `smoke_trainer.refined_predict`.

Growth uses the frozen selection threshold for its seed scores, a candidate
threshold of `min(0.4, seed threshold)`, a 20 cm radius and the same surface
check as the overnight evaluation. On ARC6, correction followed by growth
increased recall but also substantially increased false positives; see the
[overnight archive](../artifacts/reviewed-overnight-20261221/README.md).
The wrapper processes one frame at a time; it does not integrate a ROS node.
Radius-3 model inference is blocked in groups of 512 voxels to match the
memory-bounded overnight retry, while training retains the original operation.

For a quick pipeline check, `train` accepts `--max-train-frames`,
`--max-eval-frames`, and `--max-epochs`. Such a run is diagnostic only because the
limited prefixes may not contain both classes. Normal experiments use complete split
partitions.

Run the test suite with:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest trainer/tests -q
```

Disabling external pytest plugins keeps a sourced ROS installation from injecting
its launch-testing plugins into this independent environment.

## Archived nine-run voxel study

The [archived study](../artifacts/voxel-study-v1/README.md) compared LV with
chunk shuffling, interleaved LV, and interleaved LV with 30 cm context. Its
stationary diagnostic was a waved-towel trial plus a clean control. No
physical smoke was present. The corrected comparison above replaces this
workflow for new runs.
