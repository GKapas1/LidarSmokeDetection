# Published training artifacts

This directory contains curated, version-controlled exports from selected training
runs. It is deliberately separate from `runs/`, which remains ignored because it
can contain large or numerous local experiment artifacts.

Each published run should include the portable model bundle, its resolved
configuration and split, the metrics used for model selection, epoch history, and
any small diagnostic plots needed to interpret the result. Training data and local
environments must not be committed.

- [Car v4 to GrandTour comparison](car-v4-to-grandtour-v1/README.md): L1, G1, and GT checkpoints and cross-dataset results.
- [Car options and ARC6 comparison](car-options-arc6-20261127/README.md): all 32 L1, G1, GT, and local voxel experiments, with checkpoints, training histories, calibration plots, and car and ARC6 test results.
- [Nine-run voxel study](voxel-study-v1/README.md): baseline, interleaved, and context variants across three seeds, with checkpoints and car and stationary reports.
- [December LP-30cm v5–v6 comparison](december-lp-v5-v6/README.md): trained models and frozen car, ARC6, and ARC5 evaluations.
- [December overnight comparison](december-overnight-20261219/README.md): 26 runs and frozen held-out results for the five finalists.
- [December spatial follow-up](december-spatial-20261220/README.md): 12 runs comparing voxel size and context, with frozen held-out evaluations.
- [ARC6 / ARC7 cross-session experiments](arc6-arc7-cross-session-20261220/README.md): both training directions, trained models, splits, and held-out reports.
- [Reviewed LP transfer batch](reviewed-lp-transfer-20261220/README.md): four models, refinement results, and frame-aligned test decisions.
- [Reviewed overnight model sweep](reviewed-overnight-20261221/README.md): 60 trained runs and 11 finalist refinement evaluations.
