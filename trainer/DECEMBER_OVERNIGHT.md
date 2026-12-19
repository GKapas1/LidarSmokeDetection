# December overnight training batch

## Spatial follow-up

The December comparison changed voxel size and neighborhood span together. The
spatial follow-up trains four v6 recipes on all three original seeds, for **12
runs**. All four use the same train, selection, calibration, and test assignments.
Training uses the December v6 release, including the revised Slanted clean labels.
The saved split keeps Tree smoke and clean recordings for car testing. ARC6 and
clean ARC5 are external evaluation sets. Both v5 and v6 releases must be present
because the preflight verifies their matched splits and external datasets.

| Voxel size | Neighborhood | Span per axis | Purpose |
| --- | --- | --- | --- |
| 20 cm | 3 × 3 × 3 | 60 cm | Repeat the previous selection winner |
| 12 cm | 5 × 5 × 5 | 60 cm | Compare finer voxels at the same nominal span |
| 12 cm | 3 × 3 × 3 | 36 cm | Compare shorter context at the same voxel size |
| 25 cm | 3 × 3 × 3 | 75 cm | Test whether the trend continues beyond 60 cm |

Pull the commit containing this follow-up on the Windows CUDA PC. With the same
extracted releases from the previous batch, run from the repository root:

```powershell
& .\.venv\Scripts\python.exe -u .\trainer\scripts\run_december_overnight.py --spatial --workers 2
```

Use the same command to resume. Add `--prepare-only` to verify the data and save
the plan without training. The 5 × 5 × 5 neighborhood uses more GPU memory. The
runner retries failed jobs serially, and `--workers 1` is available for resuming.
Results go to `runs\december-spatial`, with all 12 operating points frozen at
90% car-selection recall and 36 evaluations across car test, ARC6, and clean ARC5.
Use `selection.csv`, `ranking.csv`, `heldout.csv`, `frozen_finalists.json`, and
`plan.json` to compare against the original batch. The previously examined held-out
sets support a follow-up comparison. Confirmation on an independent outdoor wake
would require another recording.
After choosing a recipe, a final model can be trained with the Tree test recordings
added to training. Its car performance would then need a new independent test recording.

## Original screening batch

The batch screens 16 recipes on the December data, repeats five on two additional seeds, and evaluates all five frozen finalists on held-out data. It schedules **26 training runs**. Both baseline controls are retrained alongside the challengers. All runs use matched recording and frame assignments, the same calibration partition, and the same early-stopping rule. Two workers share the Windows GPU by default.

## Start on the Windows training PC

Use the repository and CUDA environment from the December v5/v6 comparison. Keep the launcher at the same commit when resuming an existing batch. The only required inputs outside Git are the two extracted December releases. [Release setup](DECEMBER_LP_WINDOWS.md)

From PowerShell at the repository root, after pulling the commit:

```powershell
$Python = ".\.venv\Scripts\python.exe"
$Runner = ".\trainer\scripts\run_december_overnight.py"
& $Python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw "Check the trainer CUDA environment before launching" }
& $Python -u $Runner --workers 2
```

Leave this PowerShell process running. The coordinator requests that Windows stay awake while it runs. The command checks data hashes and splits before launching training. If the releases are on another drive, append e.g. `--data-root D:\training` (the directory containing both release folders). Use `--prepare-only` for a separate preflight if desired. Set `--output D:\runs\december-overnight` to place outputs on another drive. Reuse those same paths when resuming.

The queue runs to completion. The previous December jobs stopped after 13 epochs, but these recipes can take different lengths of time. Each keeps the December limit of 30 epochs, patience of five, 1,400 optimizer steps per epoch, and four-hour training cap. Calibration and evaluation take additional time. There is no morning cutoff.

## Experiments and selection

| Question | Runs |
| --- | --- |
| Does the Slanted relabeling help consistently? | v5 and v6 LP-30cm baselines, with both controls guaranteed all three seeds |
| Which spatial scale works best? | 7.5, 10, 15, and 20 cm voxel grids, giving 22.5, 30, 45, and 60 cm neighborhoods |
| Can we reduce false positives or recover more smoke? | Double the loss weight of dim background points in clean scans, or change smoke class weight from 8 to 4 or 12 |
| Does augmentation help? | Distant-smoke relocation, relocation plus weak-clean weighting, and acquisition-time thinning |
| Do different features or capacity help? | Geometry-only LP, wider LP, voxel-level neighborhood PointNet, and whole-scan PointNet |
| Does slower optimization help? | Halve the learning rate from 0.001 to 0.0005 |

Every challenger starts from the v6 recipe. The trainer selects each checkpoint by car selection average precision and fits calibration on the car calibration partition. The batch then fixes a model-specific threshold at 90% point-level smoke recall on car selection.

The ranking balances two costs equally: false positives per million overall background returns and false positives per million close, dim returns on a known clean drive. Each is divided by its archived v6 selection rate (1,483.28 overall and 4,278.18 close/dim). The score is the mean of the two ratios, so **lower is better** and 1.0 corresponds to the archived baseline. The close/dim subgroup is deliberately given extra weight. The per-run table includes raw counts and rates, achieved recall, close-smoke recall, precision and average precision. It also records epochs, best epoch, whether the training cap fired, and the number of smoke points copied or returns thinned during augmentation. Check these counts when interpreting an augmentation result.

1. Screen all 16 recipes with seed 20260920. Promote the three lowest-cost challengers, plus both controls.
2. Run those five recipes with seeds 20260921 and 20260922. Rank by mean cost across the same three seeds. Break ties by higher mean average precision, then recipe name. Per-seed scores and worst-seed cost are retained.
3. Freeze the winning recipe and all 15 finalist bundles and thresholds. Evaluate them serially on car test, ARC6, and clean ARC5, starting with the winner and controls. The completed table has 45 rows. Each held-out row uses the corresponding selection threshold. The batch never retries model selection based on these results.

## Monitor and resume

From a second PowerShell window:

```powershell
$Run = ".\runs\december-overnight"
Get-ChildItem "$Run\logs\*.log" | Sort-Object LastWriteTime -Descending | Select-Object -First 4 Name, LastWriteTime
Get-ChildItem "$Run\*\progress.json" | Sort-Object LastWriteTime -Descending | Select-Object -First 2 | ForEach-Object { $_.Directory.Name; Get-Content $_ }
if (Test-Path "$Run\selection.csv") { Import-Csv "$Run\selection.csv" | Format-Table recipe,seed,cost,recall,overall_fp_per_million,close_clean_fp_per_million }
```

The selection table updates as jobs finish. Use `Import-Csv` while the batch is running so the writer can replace the file. The coordinator preserves individual worker logs. A failed job gets one serial retry after its stage's other jobs finish. If a screening job still fails, the coordinator runs provisional repeats for successful recipes and withholds the final ranking until the missing jobs succeed. If memory pressure persists, restart the same command with `--workers 1`. A restart skips scored bundles, reuses exported bundles, and resumes consistent epoch checkpoints. It preserves incomplete checkpoint sets under a unique `.interrupted-*` directory before restarting the affected job. The batch locks its output directory against concurrent coordinators.

## Morning handoff

The coordinator prints `Complete. Selection winner: ...` after the final held-out table is written. From the output directory, bring back:

| File | What it answers |
| --- | --- |
| `selection.csv` and `screen.csv` | Which changes helped at matched selection recall? The first file is also useful while jobs are still running. |
| `ranking.csv` and `promoted.json` | Which finalists held up across seeds, and how did each compare with v5 and v6? |
| `frozen_finalists.json` and `heldout.csv` | Which exact bundles and thresholds were used, and how did recall, precision and false alarms transfer? |
| `plan.json` | Which configs, seeds, dataset hashes and splits were available? It lists all 48 candidate recipe/seed pairs; the two stages schedule 26. |

To package the small reports when complete:

```powershell
$Run = ".\runs\december-overnight"
$Files = Get-ChildItem -Path "$Run\*.csv","$Run\*.json" -File
Compress-Archive -LiteralPath $Files.FullName -DestinationPath "$Run\overnight-results.zip" -Force
```

The default output is Git-ignored. To return results via Git, extract the small archive into a new folder under `artifacts/` and include it in the results commit. Keep the full run folder on the training PC. Each run has its own bundle, training history and selection counts. Evaluated runs also have per-dataset counts in `heldout_*.json`. The point-level rates count repeated observations. The car selection set has only six labeled smoke points at 5 m or beyond, so distant-smoke performance is a descriptive ARC6 result. ARC6 has reference-derived labels, and transfer to an independent December outdoor wake still needs a new recording.
