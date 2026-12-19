# December overnight comparison

This archive contains the completed batch launched from commit `4468d1b` on
the Windows RTX 3090 training PC. It includes all 26 runs, their checkpoints,
bundles, histories, selection metrics, logs, the frozen finalist operating
points, and all 45 held-out evaluations. Source dataset chunks are not included;
their manifests and split metadata are in `artifacts/december-lp-v5-v6/`.
Configuration and plan files contain paths from the original computer.

The selection winner was `lp-context60`, with a mean selection cost of 0.202
across three seeds. Thresholds were fixed at 90% smoke recall on car selection
before scoring held-out data. The following held-out numbers are means across
the three seeds; false-alarm rates are per million labeled background returns.

| Held-out measure | LP-context60 | v6 baseline |
| --- | ---: | ---: |
| Car test smoke recall | 74.4% | 82.0% |
| Car test close, dim clean false alarms per million | 1,784 | 9,719 |
| ARC6 smoke recall | 47.7% | 52.4% |
| ARC6 overall false alarms per million | 1,722 | 5,352 |
| ARC5 clean overall false alarms per million | 297 | 1,177 |

See `ranking.csv`, `selection.csv`, `heldout.csv`, `frozen_finalists.json`,
and the per-run reports for the full results, thresholds and denominators.
The winner reduced false alarms at the cost of held-out smoke recall. ARC6
labels are reference-derived, point-level rates include repeated observations,
and transfer to a new December outdoor wake requires an independent recording.
The experiment design and resumption instructions are in
`trainer/DECEMBER_OVERNIGHT.md`.
