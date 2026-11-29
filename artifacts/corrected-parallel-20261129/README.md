This archive contains the seven completed corrected model comparison runs from
commit eaa23ae77702546b2064f3cd2fdc34e80c85c7bb, using seed 20260920.
See results-report.md for the methods, metrics, and limitations.

Each run includes model bundles, best and last checkpoints, training history,
selection and test metrics, resolved configuration, split, and calibration.
The setup folder holds generated experiment inputs and dataset hashes. The
datasets themselves are excluded from Git and must be provided separately.
Generated configs and logs contain paths from the original Windows computer.
GT, LV-30cm, and LP-30cm resumed from checkpoints following a progress
monitor error. The original logs and recovery source are preserved.

The provenance folder snapshots the training source, package versions, GPU,
and original modifications. SHA256SUMS covers all archived files except itself.
