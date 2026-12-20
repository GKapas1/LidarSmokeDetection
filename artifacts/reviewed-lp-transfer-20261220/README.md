# Reviewed LP transfer batch

This archive contains the four reviewed LP60 and LP24 single-seed training
runs, their models, checkpoints, metrics, and the later LP60 correction followed
by growth evaluation. The batch uses the portable `reviewed_lp_transfer_v1`
release: reviewed car and ARC7 data train the models, while car and ARC6 test
frames are held out. The manifest and split are in `dataset-metadata/`; the
large point-cloud chunks are not included. Saved configurations contain paths
from the original Windows machine.

The summary `comparison.csv` covers the original four base fits and methods.
The LP60 normal run additionally contains `corrected_growth_comparison.json`
for growth after correction, plus the original detailed report. LP24 is defined
as 8 cm voxels with a 3 × 3 × 3 neighborhood (24 cm nominal span). See
`trainer/REVIEWED_LP_BATCH_HANDOFF.md` for the protocol and limitations.

Each run's `test_predictions.npz` stores per-point **binary decisions**, not
continuous scores or coordinates. It contains `chunk_index`, `frame_index`,
`point_count` and `byte_offsets`, and bit-packed `valid`, `background`, `smoke`,
and method arrays. For frame `i`, slice a packed array from `byte_offsets[i]`
to `byte_offsets[i+1]`, then use `numpy.unpackbits(..., bitorder='little')` and
keep the first `point_count[i]` bits. These positions follow the point order in
the corresponding dataset chunk and frame. Ground-truth points that are neither
background nor smoke are ignored. Prediction bits are zero for invalid points.
The normal models contain `plain`, `growth`, and `correction`; LP60 normal also
contains `correction_then_growth`. Geometry-only models contain `plain`.
The export verified every method's TP/FP/TN/FN counts against the saved reports.

Selection and calibration frames were reused during development, correction
fitting reused the base calibration partition, and ARC6 labels were informed by
prior model predictions. Growth can expand wall seeds and miss detached wisps;
its low-intensity background counts are only a proxy for dark-wall errors.
Point-cloud inspection and sustained end-to-end ROS timing remain follow-up work.
