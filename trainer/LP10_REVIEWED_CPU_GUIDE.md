# LP10 reviewed dataset: CPU training and ARC6 evaluation

Run these commands in a JupyterLab **Terminal**, from the repository root. This trains one new model from scratch; it does not fine-tune the archived weights. The model matches the previously reviewed `lp-v10-r3-20260920`: 10 cm voxels, radius-three context, point widths 64/128, and a 64-wide head. It uses raw intensity, not the geometry-only variant. This is the plain model; it does not refit or apply the old correction and growth post-processing, whose parameters belong to the old bundle.

The dataset's `split_single.json` gives 7,113 training, 701 selection, 558 calibration and 3,581 ARC6 test frames. Selection chooses the best checkpoint and threshold; calibration fits probabilities; evaluation runs only after the bundle and threshold are frozen. ARC6 was inspected in earlier work and its labels were model-informed, so it is not a historically blinded test. ARC7 labels are partial and provisional. Do not tune against ARC6 and then present it as a fresh final test.

Training retains the earlier seed and recipe: up to 30 epochs, 1,400 sampled training frames per epoch, patience 5, yaw augmentation and positive weight 8. Sampling is with replacement, not one pass through every training frame: approximately 50% car smoke, 35% car clean and 15% ARC7; recordings within the car categories are balanced. ARC7 chunks are grouped together. CPU training may take a very long time and use substantial memory. The old four-hour GPU limit has been effectively removed; early stopping still applies. No runtime or memory requirement has been benchmarked for this server. Keep the server running; closing the browser is normally fine, but a server shutdown or enforced idle timeout stops the job.

## 1. Get the code and data in place

Make sure this script and guide are present in the server checkout. If they were created in another checkout, copy them or push and pull a commit containing them. From the repository root:

```bash
cd /path/to/LidarSmokeDetection
ls trainer/scripts/run_lp10_reviewed_cpu.py
ls data/training/smoke_reviewed_split_arc6_test_20261223_v1/dataset_manifest.json
ls data/training/smoke_reviewed_split_arc6_test_20261223_v1/split_single.json
```

If you copied the ZIP rather than its extracted folder:

```bash
unzip data/training/smoke_reviewed_split_arc6_test_20261223_v1.zip -d data/training/
```

If the dataset is elsewhere, append `--data /absolute/path/to/smoke_reviewed_split_arc6_test_20261223_v1` to **both** launcher commands below. Keep its folder contents together. The launcher checks every chunk against the manifest and verifies that ARC6 is test-only. Checking can take time.

## 2. Install the CPU environment

The server needs Python 3.11 or newer, internet access for package installation, sufficient disk and RAM, and a working C/C++ runtime. A virtual environment is recommended:

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ./trainer
python -c 'import torch, smoke_trainer; print("PyTorch:", torch.__version__, "CPU threads:", torch.get_num_threads())'
```

If venv or installation is unavailable, ask the server administrator or use a suitable existing Python environment. Run all following commands from the repository root with this environment active. Control CPU load if necessary, for example `export OMP_NUM_THREADS=8` and `export MKL_NUM_THREADS=8` before starting; use a value appropriate for your allocation. More threads are not always faster.

## 3. Verify and launch

```bash
python -u trainer/scripts/run_lp10_reviewed_cpu.py --prepare-only
mkdir -p runs/lp10-reviewed-20261223-cpu
nohup python -u trainer/scripts/run_lp10_reviewed_cpu.py > runs/lp10-reviewed-20261223-cpu/launcher.log 2>&1 < /dev/null &
echo "Process ID: $!"
```

The first command validates all data and generates the config. Only launch the second command if it succeeds. The launch performs the same checksum verification again, then trains, calibrates, freezes the operating point and evaluates ARC6. `nohup` lets the process normally continue after closing a terminal; it does not protect it from server shutdown, job limits or an administrator terminating it. On a managed cluster, use the site's scheduler rather than bypassing its policies. Run only one launcher for an output directory; a lock prevents concurrent runs.

## 4. Track the run

In another JupyterLab terminal:

```bash
cd /path/to/LidarSmokeDetection
 tail -f runs/lp10-reviewed-20261223-cpu/launcher.log
```

Press Ctrl+C to stop watching, not training. The trainer writes little console output while training. To see the current phase and completed epochs, run:

```bash
cat runs/lp10-reviewed-20261223-cpu/model/progress.json
cat runs/lp10-reviewed-20261223-cpu/model/history.json
```

These files appear only after initialization or the first completed epoch, respectively. During training, `step` updates every 25 processed frames; during selection and calibration it may stay unchanged for a long time. The initial normalization phase precedes `progress.json`. ARC6 evaluation does not update `progress.json`, so use the launcher log: it announces the start and completion of evaluation. An old `calibration_and_export` phase does not imply the job is stuck. The actual process status can be checked with `ps -p PID -o pid,etime,%cpu,%mem,stat,cmd` using the printed PID. Server resource monitors can show CPU and memory use.

Completed outputs are under `runs/lp10-reviewed-20261223-cpu/`:

- `model/bundle.pt`: trained model, preprocessing, calibration and selected threshold.
- `model/history.json`: epoch losses and selection average precision.
- `model/selection_metrics.json` and `model/calibration_fit.png`: development results.
- `frozen_operating_point.json`: bundle hash, dataset/split hashes and threshold frozen before testing.
- `model/arc6_test_metrics.json`: final test metrics, including precision, recall, F1, average precision and confusion counts.
- `launcher.log`: launcher output and any errors.

The best checkpoint is selected by selection mean-domain average precision, while the threshold is chosen on selection after calibration. Copy the whole run folder if you want to retain the model, configuration, results and logs.

## 5. Interruptions and reruns

If interrupted, reactivate the same environment and rerun the `nohup` command above with the same arguments. It verifies the dataset again, resumes from `model/last.pt` and `history.json` when both exist, skips training if the bundle already exists, and retries an incomplete ARC6 evaluation. Checkpointing occurs after selection at the end of each epoch; work in an unfinished epoch is lost. If interrupted before the first checkpoint exists, the launcher refuses to overwrite the incomplete `model` folder: move or rename that folder, then restart. Changing the data or configuration requires a fresh `--output` directory. For a different output path, update the log paths in the shell commands as well. If a job fails, inspect the end of `launcher.log`; a killed process or out-of-memory error may require more RAM or a larger server.
