# Reviewed overnight model sweep

This archive contains the completed batch launched from commit `d1ccbe0` on
the Windows RTX 3090 PC: 50 initial fits, ten confirmation fits, and refinement
evaluations for 11 selected models. The preflight plan is in `plan.json`, all
60 selection results are in `selection.csv`, and the selected models' car and
ARC6 test results for plain, growth, correction, and correction-then-growth
are in `comparison.csv`. The finalist bundle hashes are frozen in
`frozen_finalists.json`; per-model `frozen_refinement.json` and
`overnight_refinement.json` contain thresholds, correction weights, counts,
and additional diagnostics.

Each completed model directory includes its model bundle, checkpoints,
configuration, split, normalization, selection metrics and training history.
Logs, generated configurations, the initial failed attempt, and retry files
are preserved. Source dataset chunks are not included. The original dataset
manifest and split are in `dataset-metadata/`; the matched evaluation split is
in `setup/matched_single.json`. Saved configurations contain paths from the
original Windows machine and require adjustment elsewhere. Point-level
predictions were not saved by this batch.

The first attempt at `lp-v10-r3-20260920` exhausted GPU memory during its first
selection pass, before a checkpoint was saved. Its incomplete folder is kept as
`lp-v10-r3-20260920.interrupted-oom`. The retry used the files in
`memory_retry/`: for radius-3 inference only, it computes the same neighborhood
operation in blocks of 512 voxels; training uses the original calculation.
The original and blockwise GPU outputs matched exactly on the test inputs used
before resumption. The retry's environment propagated to its confirmation and
final evaluation subprocesses. The batch plan's source hash refers to the
original trainer sources; the separate inference adjustment is preserved here.

The matched test targets omit incomplete temporal histories. ARC6 labels were
informed by earlier model predictions and its test set was previously inspected.
Correction fitting reuses the base calibration frames. Counts are point returns,
so repeated observations are not independent samples. Follow the experiment
instructions in the trainer documentation and inspect the per-run reports when
interpreting the results.
