# From the 16 December 2026 MID-360 recordings to a training set

**Start with Slanted.** Build a map from the four clean stops, test it on
the intervening drive, then label a small sample and load it with the trainer.
Next use Chaos to check mistakes on clutter. Use both reviewed Outside drives
for training. Keep `slanted_smokeabove` diagnostic-only and use ARC for external testing.

The capture audit, reviewed labels and training release are ready. Use the
existing [car workflow](CAR_LABELING.md) for alignment and review tools.

## 1. Check the inputs and set the priorities

Use the seven bags in `data/raw_car/prepared/20261216_tf_static/` once each.
Keep the originals in `data/raw_car/smoke/` unchanged. The local
[capture review](../data/raw_car/prepared/20261216_tf_static/REVIEW.md) and
[repair manifest](../data/raw_car/prepared/20261216_tf_static/manifest.json)
document the reconstruction. Recheck the following when copying the session.

- Reading both versions with MCAP CRC checking reproduced all seven recorded
  SHA-256 message digests after excluding the added `/tf_static`. Check the
  topic counts against the manifest and save separate file hashes for provenance.
- **4,257 scans, 85,134,240 point records, 64,985,244 finite returns in
  [0.3, 25] m.** Of the raw entries, 19,311,249 have zero range. There were
  no nonfinite coordinates. The largest LiDAR interval was 101.8 ms.
- Only scan 0 in each bag lacks full wheel-odometry coverage. Retain its identity
  and exclude it from motion compensation. All scans have some out-of-order
  point offsets. Use the LiDAR timebase plus each offset and preserve point order.
  IMU acceleration at rest is near 1. Confirm units before integrating it.
- Each copy contains one `base_link → livox_frame` transform with translation
  (0, 0, 0.12) m and nominal yaw −90°. LiDAR +Y points forward on the car.
  Check against straight travel and fixed surfaces. Roll and pitch are assumed
  zero and the stationary take inherits yaw. Start with **0° additional yaw**
  in registration and labeling. The November hall's 180° correction would
  rotate the reconstructed mount again.

| Recording | Scans | Zero range | Reflectivity ≤5 among in-range returns | First review |
|---|---:|---:|---:|---|
| `slanted_clean` | 669 | 14.8% | 19.61% | Four stops and intervening motion |
| `slanted_smoke` | 575 | 16.4% | 16.32% | 16–28 s, then parked tail after about 31.5 s |
| `chaos_clean` | 729 | 19.0% | 22.36% | Weak surfaces and clutter edges |
| `chaos_smoke` | 766 | 29.0% | 29.89% | 5–10 s and 31–36 s |
| `slanted_smokeabove` | 318 | 49.9% | 44.56% | Stationary pose, dropout and visible surfaces |
| `outside_clean` | 784 | 20.6% | 17.52% | Tilt, turns and distant weak returns |
| `outside_smoke` | 416 | 22.2% | 19.52% | Early 3–5 m candidates and 30–34 s |

Two checks matter for the thesis. In the [November surface-v2 training
split](../experiments/splits/car_whole_recording_surface_v2.json), 172,256 of
176,686 smoke labels were below 3 m, 4,427 were at 3–5 m and only **three**
were at least 5 m away. Measure distance to the actual return. Also retain
dim, real surfaces as negatives. The Slanted clean drive has a higher fraction
of weak returns than its main smoke drive. Reflectivity alone cannot identify
smoke.

## 2. Prepare seven source recordings and twelve candidate views

Run the configured importer from the repository root. For repeat runs,
choose a fresh output directory so existing alignment reviews are preserved.

```bash
labeler/.venv/bin/smoke-label car-prepare data/raw_car/prepared/20261216_tf_static \
  --session-config labeler/config/car_20261216.toml \
  --original-root data/raw_car/smoke \
  --output data/raw_car/prepared/20261216_v1
```

Open the [preparation report](../data/raw_car/prepared/20261216_v1/REPORT.md)
and [inventory](../data/raw_car/prepared/20261216_v1/manifest.json) for the
seven drives, twelve views and review paths. The verified source and repaired
hashes are in [capture_integrity.json](../data/raw_car/prepared/20261216_v1/capture_integrity.json).
Per-recording audit files contain frame exclusions alongside `motion.npz` and
single-scan previews. The three clean drives use `clean_control` and the four
smoke takes use `smoke`. Motion state is recorded separately.

Extract **reference-only views** from the clean recordings. Each view retains
its parent ID, original frame interval, timestamps and cloud hash. Give each
view a unique reference ID for `alignment.json`. Never count it as another
drive. The following windows had zero reported wheel speed and turn rate.
Times are seconds from each bag's first LiDAR timebase. Frame ranges are
zero-based, end-exclusive, with the entire scan inside the time interval.

| Clean drive | Stop 1 | Stop 2 | Stop 3 | Stop 4 |
|---|---|---|---|---|
| Slanted | 0.5–11.1 s · `[5,110)` | 19.4–28.6 s · `[194,285)` | 40.7–48.6 s · `[408,485)` | 58.8–66.4 s · `[588,663)` |
| Chaos | 0.5–9.4 s · `[5,93)` | 24.4–31.1 s · `[245,311)` | 51.4–61.4 s · `[515,613)` | 69.3–72.4 s · `[694,723)` |
| Outside | 17.7–21.8 s · `[178,218)` | 45.4–49.3 s · `[454,493)` | 60.0–64.0 s · `[600,640)` | 76.4–77.9 s · `[765,779)` |

The importer checks wheel motion throughout each selected stop and records
gyro and scan agreement at the endpoints. Each cloud uses 4 cm voxels seen in
at least three distinct sampled scans. It samples every fifth scan and adds
the final scan. The 14-frame final Outside stop uses every scan.
`reference_excluded_frame_ranges` records scans touching the reference intervals
and their 0.5 s buffers. Apply these exclusions to model samples and clean
quality checks. Shorten or drop a view if inspection reveals contamination.

All 12 stops passed the wheel-motion check. The eight indoor clouds contain
1,980–8,262 supported voxels per view, with endpoint p90 nearest-neighbour
distances of 6.4–9.6 cm. Outside has 543–1,564 supported voxels per view and
endpoint p90 distances of 25.4–37.8 cm. Inspect which surfaces are sampled
consistently outdoors before relying on them for registration. These distances
compare scan samples at the same stop and include differences in sampling.

## 3. Check the geometry on clean data

The [refined December registration report](../data/raw_car/prepared/20261216_v1/registration_v2/REPORT.md)
records the fitted maps, pose checks and exclusions for all seven recordings.
Slanted and Chaos have supported poses for every eligible scan. Smokeabove
uses a fixed shelf pose and needs a room-facing, below-sensor review.
Outside has a shared alignment and explicit frame gaps to exclude.

**First pilot.** These proposed frame ranges leave more than a second between
the clean checks and the stationary reference windows. The motion states were
checked against wheel odometry. Check that the clean legs contain no residual
smoke before using them as negatives.

| Source | Frames, end-exclusive | Purpose |
|---|---|---|
| `slanted_clean` | `[122,182)` and `[300,395)` | Tune registration and inspect clean false proposals on two moving legs |
| `slanted_clean` | `[500,575)` | Reserve 75 moving scans for a check after tuning |
| `slanted_smoke` | `[160,280)` | Inspect 16–28 s, including motion and turns |
| `slanted_smoke` | `[350,450)` | Compare with 100 parked scans at 35–45 s |

1. **Build one map per layout.** Keep measured points in 4 cm voxels supported
   by at least three distinct scans as a starting rule. Inspect each cloud in
   CloudCompare. Mask the car, people, transient objects and ghost surfaces.
   Anchor one view, align the others using walls, floor and corners, then refine
   with trimmed ICP. Save the full original-to-layout transforms and exclusions.
   Inspect overlaps for doubled edges before approving `car-reference`.
2. **Check the layout against each target.** The operator confirmed the Slanted
   setup stayed in place across both smoke takes. Reuse its map, estimate each
   sensor pose separately and check the same landmarks. For every layout, mask
   changed or unobserved regions on the target side as well. Record review
   decisions before setting the alignment and layout confirmation flags.
3. **Register the remaining clean motion first.** Review an initial covered
   scan. Use wheel odometry to deskew at the point times, gyro to check turns
   and robust scan-to-map matching on static structure to correct drift. Save
   poses, timestamps, per-frame residuals and overlays. Check start, middle,
   end, turns, stops and the worst fits for jumps and paired displaced walls.
   Mark each interval keep, review or exclude. Never bridge failed poses.
4. **Run the smoke rule on clean scans before assigning clean labels.** Within
   each indoor drive, set aside the last usable moving leg for a final check
   and use earlier legs to tune. Keep map, tuning and audit frame IDs disjoint.
   These are within-drive checks, with only one clean drive per layout. Skip
   the November clean veto for the pilot.

**Decision to proceed.** Report median and p90 surface errors, supported
directions, accepted frames, covered/valid returns and false proposals per
million covered clean returns. Also show the worst clusters and the counts
before any veto. Use the [existing pose checks](src/smoke_labeler/car_label.py)
as pilot flags (55% within 20 cm and at least three supported sectors). On
development legs, set and record acceptable error and minimum coverage together
before checking the reserved legs. If coverage collapses or a wall repeatedly
looks like a plume, fix the pose/map or exclude that region. A leg used to
revise the rule becomes development data. Keep unresolved frames out of
supervision.

## 4. Review the pilot and expand by scene

For a first raw inspection from the repository root, this command works before
the importer changes. Choose a fresh output directory for each review.

```bash
labeler/.venv/bin/python labeler/scripts/review_intensity.py \
  data/raw_car/prepared/20261216_tf_static/slanted_smoke \
  --frames 219 220 221 --cutoff 5 \
  --output data/raw_car/prepared/diagnostics/slanted_22s_v1
```

Inspect shape first in CloudCompare, then intensity and adjacent frames.
Amber only highlights weak returns. Once the clean checks pass, register each
smoke run independently against its layout map using the same point timing
and pose checks. Fit to stable structures with robust outlier rejection.
Overlay the projected returns on the map, including the densest plume and
sharpest turns. Inspect before/behind-surface pairs for displaced scan
segments. Save accepted poses and masks by original frame and timestamp.

- **Slanted.** Inspect the moving pilot and a parked segment separately.
  Compare the sloped surfaces with clean views at similar incidence angles.
  Check whether early returns form a plume or follow a panel. Use steps 5–6
  to test the pilot on the original recordings with only the pilot ranges
  enabled in a temporary split. Verify a loaded label against its raw point.
- **Chaos.** Check mixed neighborhoods around clutter, occlusions and edges.
  Compare dim surfaces in clean and smoky frames. Keep verified objects even
  beside smoke. After both indoor pilots pass, process the full accepted drives.
- **Smoke above.** Verify the measured static scene against the Slanted map
  over the beginning, middle and end. Use a single reviewed rigid pose only
  if stable. Inspect remaining returns and missing sectors separately. With
  no reliable overlap, keep this take diagnostic-only. If accepted, cap
  repeated stationary samples and report its contribution separately.
- **Outside.** Freeze the indoor candidate rules first. Compare ground normals,
  vertical landmarks and quiet IMU intervals across both runs. Check whether
  tilt changes with terrain. The [planar aligner](src/smoke_labeler/car_align.py)
  only corrects x, y and yaw. Use validated 3D poses where needed, including
  during turns. Treat open sky and sparse background as unsupported. If the
  smoky trajectory fails, report verified clean negatives separately and
  defer outdoor smoke scoring.

## 5. Decide one label per original return

| Label | Evidence needed |
|---|---|
| `0` unimpacted | Valid returns in a verified clean interval, including dim clutter. In smoke runs, require a consistent visible surface or an explicitly reviewed solid object. |
| `1` smoke-impacted | A measured return with credible foreground separation from a supported clean ray or verified free space, corroborated by the plume in neighboring scans or direct review. |
| `255` ignore | Zero or invalid range, outside [0.3, 25] m, failed or uncertain geometry in smoke, mixed-depth edges, ambiguous artifacts and unresolved points. Missing echoes provide no positive points. |

Run the November proposal rule as a comparison. It looks for a ≥60 cm shortfall,
≥35 cm map clearance, intensity ≤5 and at least three nearby candidates within
30 cm in each adjacent scan. In a second pass inspect geometry **without the
intensity cutoff**, including isolated distant returns and brighter plume
edges. Do not automatically promote every difference from the map. A real
surface can be dark, and a weak or distant plume can fail the neighbor rule.

For each smoke take, review contiguous examples from onset, dense smoke,
dissipation and clear periods where available. Sample provisional labels of
all three classes, missed candidates, weak negatives and objects beside smoke.
Review every proposed ≥5 m cluster in the first pass. Reserve randomly chosen
clips for a second review with candidate colors hidden. Record disagreements
and resolve them or use `255`. Keep automatic proposals, final decisions,
reasons, reviewer, rule version and evidence linked by recording ID, frame
index and original point index. Describe propagated labels as pseudo-labels.

Report counts of each class, ignored fraction, labeled frames and separate
plume episodes by recording, motion state, range (<3, 3–5, 5–8, ≥8 m) and
raw reflectivity (≤5, >5). Show clear and smoky backgrounds separately.
If far smoke remains rare, document the gap. A copied or synthetic point
does not add measured long-range coverage.

## 6. Freeze and verify a training release

**Split for the next release.** Extend the November `car_surface_v2` whole-recording
split while preserving its assignments and chunk hashes. Add the accepted Slanted,
Chaos and Outside clean and smoke recordings to training. Outside contributes
12,399 reviewed smoke returns at least 5 m from the sensor across accepted scans.
Fit normalization on car training data and use the car selection and calibration
roles to choose checkpoints and thresholds. Freeze these before evaluating ARC.
Exclude the towel trial and the all-unknown Smokeabove take.

| Role | Recordings |
|---|---|
| Train | Original hall 1 and corridor 1 pairs, plus accepted Slanted, Chaos and Outside clean and smoke |
| Selection | Hall smoke 2 and hall clean 2 |
| Calibration | Corridor smoke 2 and tree clean 1 |
| Internal car test | Tree smoke 1 and tree clean 2 |
| External smoke test | ARC-6, scored against its reviewed pseudo-labels |
| External clean check | ARC-5 confirmed outdoor clean interval, reported separately for false positives |

**Export.** The [release builder](../trainer/scripts/prepare_december_release.py)
copies the reviewed chunks into `data/training/car_dec2026_v5/` and checks their
hashes. It uses the selective Slanted training export, Chaos v5, Outside v5
and the December clean v1 exports for Chaos and Outside.

The [Slanted background pass](scripts/refine_slanted_background.py) labels
registered returns outside the smoke room as background. It uses a 15 cm
margin at the room boundary. Inside the room, new background labels require
clean geometry support and clearance from the plume. The training export
keeps the person, prioritizes objects, edges and strongly contrasting returns
on supported geometry, and samples the main walls, floor and ceiling sparsely.
The reviewed and training classes are both available in the CloudCompare export.
The [doorway pass](scripts/refine_slanted_doorway.py) adds clean-supported
returns on both jambs, the lintel and the threshold. It samples that geometry
separately so the doorway remains represented in the training set.
The existing chunks preserve all three classes, including smoky backgrounds
and exclusions. Maps, poses, review history and quality reports stay in the
preparation directory.

- Write one [schema 1.0](../trainer/src/smoke_trainer/schema.py) NPZ per accepted
  recording with the original sensor XYZ, raw reflectivity as `intensity`, tag,
  line, point offsets in seconds, final label, frame indices, pointers and
  relative times. For December use `car_ros2`, session `20261216_v1` and the original IDs.
  Preserve point order and all frame boundaries. Keep teacher geometry and
  review fields out of model inputs.
- Ship `dataset_schema.json`, `dataset_manifest.json`, relative chunk paths,
  SHA-256 hashes, a new hash-bound `split.json` and a matching trainer config.
  Rebuild the split from recording IDs. The generic `smoke-train split` cuts
  recordings chronologically. Omit map intervals, buffers, rejected frames
  and unsupervised targets from the role ranges so they cannot enter temporal
  histories. Keep five-frame windows consecutive within a recording and role.
  Break at time gaps (the corrected comparison uses a 0.25 s maximum).
  Use the same target frames for single-scan comparisons.

The included LP-30cm and GT configurations filter exact zero XYZ rows before
feature extraction and normalization. Their bundles carry the same policy into
evaluation and prediction. Real returns marked `255` still provide geometry.

Use `matched_split.json` for LP-30cm and `split.json` for GT. Each of the
`arc6/` and `arc5_clean/` directories has a manifest and both split files.
ARC-6 reports smoke detection against the previously reviewed pseudo-labels.
Use ARC-5 for its false-positive rate over the confirmed clean interval.

**Release checks.** Run from the repository root after export.

```bash
root=data/training/car_dec2026_v5
trainer/.venv/bin/smoke-train inspect --manifest "$root/dataset_manifest.json" --verify-checksums
trainer/.venv/bin/python - "$root" <<'PY'
import sys
from pathlib import Path
from smoke_trainer.data import UnifiedDataset, load_split_plan, split_summary

root = Path(sys.argv[1])
dataset = UnifiedDataset(root / "dataset_manifest.json", verify_checksums=True)
plan = load_split_plan(dataset, root / "split.json")
for chunk in dataset.chunks:
    dataset.load_chunk(chunk.index, validate=True)
print(split_summary(dataset, plan))
PY
```

Before publishing locally, reconcile counts and raw fields against each MCAP
and the frozen decisions. Require zero invalid positives, zero clean positives,
zero duplicated source frames across roles and no reference or rejected frames
in any window. Check class support per role and verify that `255` contributes
neither loss nor scores. Run a small LP-30cm training and validation pass with
both new indoor layouts and load one five-scan GRU batch. Check finite loss,
correct point-to-label alignment and sensible sampling of parked segments.
Save the config, version, exclusions, review report and verification results
alongside the release. Only then mark it training-ready.
