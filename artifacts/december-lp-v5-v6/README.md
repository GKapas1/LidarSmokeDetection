# December LP-30cm v5–v6 comparison

Two LP-30cm models were trained concurrently on the car December v5 and v6
releases using seed 20260920. The matched recording and frame assignments,
external test splits, and dataset checksums were verified before training.
Only the Slanted clean car chunk differs between releases. Both runs stopped
after epoch 13 under the configured early-stopping rule. See each history for
epoch metrics and the selected checkpoint.

The operating points were fixed on car selection at 90% smoke recall before
the car test, ARC6, and clean ARC5 datasets were scored. They are separate
from the F1 thresholds included in the model bundles. False alarms below are
per million labeled background returns; repeated observations of a surface
count separately.

| Held-out measure | v5 | v6 |
| --- | ---: | ---: |
| Car test smoke recall | 82.08% | 81.32% |
| Car test close, dim clean false alarms per million | 15,559 | 7,796 |
| ARC6 smoke recall | 53.02% | 51.27% |
| ARC6 overall false alarms per million | 6,276 | 5,007 |
| ARC5 clean overall false alarms per million | 1,312 | 1,079 |

See [comparison.csv](comparison.csv) and the frozen evaluation JSON files for
the complete metrics and denominators. ARC6 uses reference-derived labels and
has no separate clean control in this evaluation. The December Outdoor pair
was included in training; an independent smoky outdoor recording is needed to
measure transfer to a new outdoor wake. These are single-seed results.

Each version directory contains the selected model bundle, checkpoints,
training history, configuration, split, normalization, selection metrics,
calibration plot, and frozen evaluation. Dataset manifests, splits and release
verification metadata are preserved under `dataset-metadata`; point-cloud
chunks are not included. Configurations contain paths from the original
Windows machine and need adjustment elsewhere. The runner is
`trainer/scripts/run_december_lp_comparison.py`; usage and interpretation are
documented in `trainer/DECEMBER_LP_WINDOWS.md`.
