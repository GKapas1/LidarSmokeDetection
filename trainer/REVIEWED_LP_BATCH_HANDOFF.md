# Reviewed LP60 and LP24 batch

The user asked for normal input, geometry-only, one-step seed growth, and a learned correction for both LP60 and LP24. The four base fits use one seed, 20260920. The growth and correction methods run on the normal model for each neighborhood. No model in this batch has been trained yet.

The prepared release is `data/training/reviewed_lp_transfer_v1/dataset_manifest.json` and the split is `split_single.json` in that directory. It incorporates reviewed ARC7 smoke additions and Slanted and Chaos hard negatives, with the current ARC6 labels held out for testing. The split has 6,445 training frames, 709 selection frames, 564 calibration frames and 4,341 test frames including car and ARC6. ARC6 labels are model-informed. LP24 is defined here as 8 cm voxels and a 3 × 3 × 3 voxel context, corresponding to 24 cm support. Confirm that this definition matches the intended LP24 before drawing conclusions.

Transfer the entire `data/training/reviewed_lp_transfer_v1` folder into the same relative location in the destination checkout. Its manifest refers to chunks by relative path. Generate machine-local configuration files after transfer. The current host has CPU-only PyTorch and an unavailable NVIDIA driver. Use a configured CUDA machine and a working trainer environment. Do not silently substitute a different dataset or use ARC6 for training.

From the repository root, after checking that the manifest paths and CUDA work, run

```bash
trainer/.venv/bin/python trainer/scripts/configure_reviewed_lp_batch.py
trainer/.venv/bin/python trainer/scripts/run_reviewed_lp_batch.py
trainer/.venv/bin/python trainer/scripts/evaluate_reviewed_lp_batch.py --device cuda
trainer/.venv/bin/python trainer/scripts/summarize_reviewed_lp_batch.py
```

The trainer resumes an incomplete run only if `last.pt` exists and skips a run with `bundle.pt`. Inspect existing checkpoints and their dataset and split hashes before reusing them. The evaluator checks the bundle's hashes against the release. Per-model outputs are `runs/reviewed_lp_transfer_batch_v1/<model>-<variant>-20260920/reviewed_batch_comparison.json`, and the summary is `runs/reviewed_lp_transfer_batch_v1/comparison.csv`.

Growth starts from the base bundle threshold and admits points with a score at least 0.4, or the base threshold if it is lower, within 20 cm of an original seed. It rejects locally planar neighborhoods when 12 returns are present. This reproduces the ARC6 exploratory rule for the old model. A high-confidence wall seed can still grow, sparse neighborhoods pass the surface check, and a detached wisp without a nearby seed is not recovered.

The correction fits four weights on a balanced per-frame sample from the calibration split, using base log odds, local seed fraction, neighbor count and a planar indicator. Base probability calibration also used those frames, so the correction fitting set is not independent of base calibration. The correction threshold is selected from all labeled selection points using 4,096 score bins. The final car and ARC6 tests are held out from correction fitting and threshold selection. Matched-precision results in the JSON use test labels and are descriptive comparisons, not thresholds to deploy.

Compare both neighborhoods and all four methods on each test group. Report precision, recall and F1, plus the matched-precision recall in the JSON. Review added smoke and dark background points in point clouds and specifically inspect detached wisps and wall seeds. The script counts added low-intensity background as a proxy for dark-wall errors; it does not identify walls or measure plume edges directly. Measure inference and each postprocessing stage separately on the intended hardware, with sustained end-to-end ROS replay. The recorded p95 time covers all requested methods together and is not an end-to-end deployment benchmark.

The scripts have been checked with synthetic correction fitting and against three saved ARC6 frames for the growth counts. The full pipeline has not been exercised with newly trained bundles. Keep that limitation visible and investigate errors rather than assuming the batch is complete.
