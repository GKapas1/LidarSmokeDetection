# Outside intensity range-correction study

This standalone experiment compares 10 smooth range curves against no correction, using the existing Outside clean surface-patch measurements. It uses GPU PyTorch if available; this particular fit is small, so a GPU is not required and is not expected to make it meaningfully more informative. It does not train a smoke model, calculate calibrated physical reflectance, or need the full point-cloud dataset. It creates no modified training data.

## Run on Windows

Extract the accompanying ZIP anywhere. In PowerShell, use the Python interpreter in your existing Windows CUDA training environment (edit the example path):

```powershell
cd C:\path\to\extracted\reflectivity_range_study
$Python = 'C:\path\to\LidarSmokeDetection\.venv\Scripts\python.exe'
& $Python -c "import torch,numpy; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
& $Python .\run_study.py --device cuda --output .\results
```

The first command must show `CUDA: True` to use the GPU. If you only want to check the package without a GPU, run with `--device cpu`. Run outputs are `results\summary.json` and `results\selected_curve.csv`. Send those two files back for review. The output folder is overwritten when rerunning with the same path.

## Method and interpretation

Input `fit_data.npz` comes from Outside clean training frames: registered returns on local planar patches, grouped by 25 cm patch, 0.2 incidence-cosine band, 0.5 m range bin, and frame. The inputs are aggregated log(1 + intensity) values, not separate reflectance measurements. Only patches with at least three observed range bins spanning at least 1 m and two frames per bin are included. No model labels or ARC6 points are used.

Blocks of 2 m are deterministically split into fit, selection and test. Each candidate fits one global range curve plus per-patch offsets, with varying curvature penalties. Range-bin support is determined exclusively from fitting blocks, requires at least 100 patch-angle observations in at least 4 blocks, and is restricted to the contiguous segment containing 3.25 m. Outside that segment, adjustment is zero; the CSV marks support. Selection requires at least 1% improvement in mean absolute pair error and no deterioration in median error, else no correction is selected. Errors compare observations from the same held-out patch against that patch's bin nearest 3.25 m.

This split is spatial, not an independent recording. The same registration reference is shared and the test blocks have already been examined in earlier exploratory work. Candidate selection and measured performance can therefore be optimistic. A correction that passes this test still requires an independent recording and a model-input ablation before use. If used in a later experiment, add it as a new feature alongside raw intensity and range: `log1p(intensity) - correction`, with a support indicator. Avoid extrapolation. This is a relative, empirical feature, not calibrated reflectivity; it does not remove angle effects or establish a smoke scattering correction.

## Previous exploratory result

The included data produced `smooth_64` on the local CPU run: test mean error changed 0.2150 → 0.2086 and median error 0.1198 → 0.1319. The selected candidate is not a demonstrated improvement in typical held-out patch error. GPU and CPU results may differ slightly due to numeric precision. A GPU run of the same input is a reproducibility check, not new independent evidence.
