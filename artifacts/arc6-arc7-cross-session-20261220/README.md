# ARC6 / ARC7 cross-session experiments

This archive contains two single-seed experiments using the same car release,
ARC6 and ARC7 sessions, and LP60 recipe (20 cm voxels, 60 cm context).

- `arc6_train_arc7_test_v1/` contains L1, G1, GT, LP60 and LP12 trained with
  ARC6 and evaluated on the held-out car and ARC7 partitions.
- `arc7_train_arc6_test_v1/` contains LP60 trained with ARC7 and evaluated on
  the held-out car and ARC6 partitions. Its `setup/` contains the reversed,
  hash-bound splits. Its saved run `config.json` records the actual split;
  `setup/lp60-20260920.toml` is the original recipe used to generate that
  configuration and still points at the original training split.
- `comparison.csv` combines the 12 evaluation rows from both experiments.
  Each experiment folder also retains the original detailed metrics, model
  bundles, checkpoints, histories, configurations and frozen thresholds.
- `dataset-metadata/` contains the combined dataset manifest, source ARC7
  manifest and original splits. The large dataset chunks are not included.

Both directions use seed 20260920, the same car assignments and a threshold
chosen for F1 on car selection after calibration on car calibration. These
are not the 90%-recall thresholds used in the earlier spatial study. The
held-out ARC6 and ARC7 recordings have different label distributions and
smoke prevalence, so cross-session precision is not a controlled comparison
of training direction. ARC7 labels are provisional; ARC6 uses reference-derived
labels. Both sessions were previously examined during model development and
are not untouched final tests. Point-level metrics count repeated observations.

The original experiment was run with the code in commit `ae85e0a`; the reversed
experiment uses `trainer/scripts/run_arc7_train_arc6_test.py`. See
`trainer/ARC6_TRAIN_ARC7_TEST_WINDOWS.md` for the original protocol. Paths in
saved configurations refer to the training computer and require adjustment
on another machine.
