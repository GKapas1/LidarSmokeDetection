# December LP-30cm comparison on Windows

Train the same LP-30cm model on v5 and v6 to measure the effect of adding close, dim Slanted clean returns. The runner uses the saved whole-recording assignments and matched frame lists. Both releases train on the December Outdoor pair. ARC6 and the clean ARC5 interval are external test sets.

## Put the releases on the Windows PC

Pull the code and transfer `car_dec2026_v5_windows.zip` and `car_dec2026_v6_windows.zip` separately. The archives and generated datasets are ignored by Git. Each archive contains one complete release, about 2.2 GiB, with portable relative paths to the chunks and both external sets. Allow about 9 GiB for the archives and extracted copies together, plus room for model outputs. Raw recordings are unnecessary. You can also copy the two release directories directly.

From PowerShell at the repository root, extract into `data\training`. Use the editable trainer environment already set up on this PC. If needed, use the [Windows CUDA setup instructions](README.md#environment) in the trainer README.

```powershell
$Python = ".\.venv\Scripts\python.exe"
# Set this to the directory containing the two downloaded archives.
$Archives = "$env:USERPROFILE\Downloads"
foreach ($Version in @("v5", "v6")) {
    $Zip = Join-Path $Archives "car_dec2026_${Version}_windows.zip"
    & $Python -m zipfile -e $Zip .\data\training
    if ($LASTEXITCODE -ne 0) { throw "Extraction failed for $Zip" }
}
& $Python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

The extracted manifests should be at `data\training\car_dec2026_v5\dataset_manifest.json` and `data\training\car_dec2026_v6\dataset_manifest.json`. Extract into fresh release folders if you already have local copies that you want to keep. Preserve the manifest bytes, which are bound to each split.

## Train and evaluate

```powershell
$Runner = ".\trainer\scripts\run_december_lp_comparison.py"
& $Python $Runner --prepare-only
if ($LASTEXITCODE -ne 0) { throw "Dataset verification failed" }
& $Python $Runner
```

The first command verifies the chunk hashes, checks that Slanted clean is the sole changed car chunk, compares the saved frame lists and settings, and verifies the external test inputs. You can pass `--data-root` to both commands if both release folders are on a separate drive.

The second command trains v5 then v6 on CUDA. It uses the releases’ LP-30cm recipe with seed 20260920, the same frame sampler, up to 30 epochs and 1,400 optimizer steps per epoch, and a four-hour training cap per run. Early stopping can lead to different best epochs. Check each `history.json` for `stopped_for_budget` if a model reaches its time cap. Run the same command after an interruption to reuse completed bundles and resume from a saved epoch. If an interruption left a folder before the first checkpoint or during checkpoint writing, move that incomplete folder aside and rerun. Use `--run-name` for a fresh pair.

The trainer selects the checkpoint by car selection AP and fits score calibration on the separate car calibration partition. The comparison then chooses the **highest score threshold that reaches at least 90% point-level smoke recall** on car selection for each model. Score ties can cause achieved recall to exceed the target. Both thresholds and bundle hashes are written to `frozen_operating_points.json` before scoring car test, ARC6, or ARC5. The runner applies those thresholds to all three held-out sets. The bundled F1 threshold and the frozen comparison threshold are stored separately. Pick any custom `--recall` before inspecting external results.

## Read the results

Find the following under `runs\december-lp-v5-v6\`.

| File | What to check |
| --- | --- |
| `comparison.csv` | One row per release and evaluation set. Compare `car_selection` rows for achieved recall and `close_dim_clean_false_alarms_per_million`. |
| `frozen_operating_points.json` | Target and achieved selection recall, thresholds, bundle hashes and split hashes. |
| `v5\frozen_evaluation.json` and `v6\frozen_evaluation.json` | Counts and denominators for each dataset, including close dim smoke and smoke at 5 m or more. |
| `v5\bundle.pt` and `v6\bundle.pt` | Selected trained models and calibration parameters. Keep the operating point file with them. |

The primary false-alarm rate divides false positives by the number of valid, labeled background returns within 3 m and at raw reflectivity ≤5 on the confirmed clean car selection drive. It counts point returns, so a surface observed in successive scans can contribute more than once. Also compare `close_dim_smoke_recall` to see whether either model loses smoke that resembles these surfaces.

Read the car test and ARC6 rows at the frozen thresholds and report their achieved recall alongside false alarms. Their recalls can differ from 90% because the thresholds came from car selection. ARC6 AP measures ranking across thresholds against its existing reference-derived labels. ARC6 lacks a separate clean control in this evaluation, so its close dim clean column is empty. The ARC5 row gives overall and close dim false alarms per million background returns. Recall and AP are empty on the clean-only set. The December Outdoor wake contributes to training, so an independent smoky outdoor recording would be required to measure transfer to a new outdoor wake.
