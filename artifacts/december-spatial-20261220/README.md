# December spatial follow-up

This archive contains the completed spatial follow-up launched from commit
`b8b9f3a` on the Windows RTX 3090 training PC. It preserves all 12 runs,
checkpoints, bundles, histories, selection metrics, logs, frozen operating
points, and 36 held-out evaluations. Dataset chunks are not included; release
manifests and split metadata are in `artifacts/december-lp-v5-v6/`. Before the
run, the original v6 ARC6 benchmark files were restored from the identical v5
benchmark; the separate ARC6 review draft was not used. Configurations and
the plan contain paths from the original computer.

The selection winner was `lp-12cm-context60`, with a mean selection cost of
0.0778 across three seeds. Thresholds were fixed at 90% smoke recall on car
selection before scoring held-out data. The following held-out numbers are
means across the three seeds. False-alarm rates are per million labeled
background returns.

| Held-out measure | 12 cm voxels, 60 cm context | 20 cm voxels, 60 cm context |
| --- | ---: | ---: |
| Car test smoke recall | 74.1% | 74.4% |
| Car test close, dim clean false alarms per million | 1,776 | 1,784 |
| ARC6 smoke recall | 43.6% | 47.7% |
| ARC6 overall false alarms per million | 1,431 | 1,722 |
| ARC5 clean overall false alarms per million | 160 | 297 |

See `ranking.csv`, `selection.csv`, `heldout.csv`, `frozen_finalists.json`,
and the per-run reports for the full metrics, thresholds, and denominators.
The held-out sets were already examined in the prior study and are not an
independent final confirmation. ARC6 labels are reference-derived, point-level
rates include repeated observations, and transfer to a new December outdoor
wake requires an independent recording. The experiment design and resumption
instructions are in `trainer/DECEMBER_OVERNIGHT.md`.
