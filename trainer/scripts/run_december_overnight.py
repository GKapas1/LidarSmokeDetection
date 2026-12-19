"""Screen December training recipes, repeat finalists, then score frozen models."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from copy import deepcopy
import csv
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import uuid

from filelock import FileLock
import torch

from run_december_lp_comparison import dataset_split, paired_inputs, score, write_json
from smoke_trainer import models
from smoke_trainer.predict import SmokePredictor
from smoke_trainer.schema import sha256_file
from smoke_trainer.train import train_model

REPO = Path(__file__).resolve().parents[2]
SEEDS = (20260920, 20260921, 20260922)
CONTROLS = ("v6-baseline", "v5-baseline")
RECALL = 0.90
# Scale both rates by the archived v6 car-selection rates at 90% recall.
CLOSE_REFERENCE = 4278.175061674421
OVERALL_REFERENCE = 1483.2833442261522

RELOCATION = dict(probability=0.5, target_min_m=3.0, target_max_m=8.0, patch_radius_m=0.35,
                  clearance_m=0.25, ray_tolerance_rad=0.02, minimum_points=8, attempts=16)
RECIPES = {
    "v6-baseline": {},
    "v5-baseline": {},
    "lp-context45": {"data": {"voxel_size_m": 0.15}},
    "lp-weak-clean2": {"training": {"weak_clean_weight": 2.0}},
    "lp-distant": {"augmentation": {"smoke_relocation": RELOCATION}},
    "lp-pos4": {"training": {"positive_weight": 4.0}},
    "lv-context30": {"model": {"name": "context_voxel_pointnet"}},
    "lp-context225mm": {"data": {"voxel_size_m": 0.075}},
    "lp-pos12": {"training": {"positive_weight": 12.0}},
    "lp-lr-half": {"training": {"learning_rate": 0.0005}},
    "lp-wide": {"model": {"point_widths": [96, 192], "head_widths": [96]}},
    "lp-geometry": {"model": {"adapter": "geometry_context_voxel_points"}},
    "lp-distant-weak2": {"augmentation": {"smoke_relocation": RELOCATION},
                         "training": {"weak_clean_weight": 2.0}},
    "lp-context60": {"data": {"voxel_size_m": 0.20}},
    "lp-time-thinning": {"augmentation": {"time_thinning": {"probability": 0.5, "fraction": 0.1}}},
    "global-pointnet": {"model": {"name": "global_pointnet", "adapter": "global_points",
                                  "input_alignment": "tnet", "alignment_widths": [32, 64],
                                  "alignment_regularization": 0.001}},
}
SPATIAL_RECIPES = {
    "lp-context60": RECIPES["lp-context60"],
    "lp-12cm-context60": {"data": {"voxel_size_m": 0.12}, "model": {"context_radius_voxels": 2}},
    "lp-12cm-context36": {"data": {"voxel_size_m": 0.12}},
    "lp-context75": {"data": {"voxel_size_m": 0.25}},
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def freeze(path, payload):
    if path.exists():
        if read(path) != payload:
            raise ValueError(f"Saved inputs differ in {path}. Use a fresh --output directory.")
    else:
        write_json(path, payload)


def table(path, rows):
    temporary = path.with_suffix(".partial.csv")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def prepare(data, root, device, *, spatial=False):
    releases, bases, external = paired_inputs(data, root, device)
    recipes = SPATIAL_RECIPES if spatial else RECIPES
    jobs = {}
    for recipe, overrides in recipes.items():
        release = "v5" if recipe == "v5-baseline" else "v6"
        dataset, plan = releases[release]
        for seed in SEEDS:
            config = deepcopy(bases[release])
            for section, values in overrides.items():
                config.setdefault(section, {}).update(values)
            config["training"]["seed"] = seed
            jobs[f"{recipe}-{seed}"] = dict(recipe=recipe, seed=seed, release=release, config=config,
                manifest_sha256=dataset.manifest_sha256, split_sha256=plan["split_sha256"])
    plan = dict(launcher_sha256=sha256_file(Path(__file__)), jobs=jobs, seeds=list(SEEDS),
        target_recall=RECALL, close_reference=CLOSE_REFERENCE, overall_reference=OVERALL_REFERENCE,
        external={k: [d.manifest_sha256, p["split_sha256"]] for k, (d, p) in external.items()})
    if spatial:
        plan.update(study="spatial", recipes=list(recipes), model_source_sha256=sha256_file(Path(models.__file__)))
    else:
        plan.update(screening_order=list(recipes), promoted_challengers=3, controls=list(CONTROLS))
    freeze(root / "plan.json", plan)
    return jobs, releases, external


def measures(report):
    return dict(threshold=report["threshold"], recall=report["recall"], precision=report["precision"],
                average_precision=report["average_precision"],
                smoke_points=report["smoke_points"], background_points=report["background_points"],
                true_positive=report["true_positive"], false_positive=report["false_positive"],
                overall_fp_per_million=report["false_alarms_per_million_background_returns"],
                close_clean_points=report["close_dim_clean"]["background_points"],
                close_clean_fp=report["close_dim_clean"]["false_positive"],
                close_clean_fp_per_million=report["close_dim_clean"]["false_alarms_per_million_background_returns"],
                close_smoke_points=report["close_dim_smoke"]["smoke_points"],
                close_smoke_recall=report["close_dim_smoke"]["recall"],
                far_smoke_points=report["smoke_ge5m"]["smoke_points"],
                far_smoke_recall=report["smoke_ge5m"]["recall"])


def selection_cost(values):
    return 0.5 * (values["overall_fp_per_million"] / OVERALL_REFERENCE
                  + values["close_clean_fp_per_million"] / CLOSE_REFERENCE)


def completed(root, name):
    run = root / name
    result = run / "selection_90.json"
    if result.is_file():
        row = read(result)
        if sha256_file(run / "bundle.pt") != row["bundle_sha256"]:
            raise ValueError(f"Bundle changed after selection scoring in {run}")
        return row
    return None


def resumable_history(run):
    if not all((run / f).is_file() for f in ("best.pt", "last.pt", "history.json")):
        return []
    try:
        history = read(run / "history.json")
    except json.JSONDecodeError:
        return []
    last = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    best = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    if not history or last["epoch"] != history[-1]["epoch"]:
        return []
    best_epoch = max(history, key=lambda row: row["selection_mean_domain_ap"])["epoch"]
    return history if best["epoch"] == best_epoch else []


def worker(root, name):
    batch = read(root / "plan.json")
    if batch["launcher_sha256"] != sha256_file(Path(__file__)):
        raise ValueError("The launcher changed during this batch. Restore the launch version to resume.")
    if batch.get("study") == "spatial" and batch["model_source_sha256"] != sha256_file(Path(models.__file__)):
        raise ValueError("The model source changed during this batch. Restore the launch version to resume.")
    job = batch["jobs"][name]
    config = job["config"]
    run = root / name
    with FileLock(root / "logs" / f"{name}.lock"):
        if completed(root, name):
            return
        bundle = run / "bundle.pt"
        history = resumable_history(run) if run.exists() and not bundle.exists() else []
        if run.exists() and not bundle.exists() and not history:
            backup = root / f"{name}.interrupted-{uuid.uuid4().hex[:8]}"
            run.rename(backup)
            print(f"Preserved incomplete run in {backup}", flush=True)
        if run.exists() and read(run / "config.json") != config:
            raise ValueError(f"Configuration changed in {run}")
        if not bundle.exists():
            if history:
                # If interrupted during calibration/export, resume straight into export.
                best_epoch = max(history, key=lambda row: row["selection_mean_domain_ap"])["epoch"]
                last = history[-1]
                if last["stopped_for_budget"] or last["epoch"] - best_epoch >= config["training"]["patience"]:
                    config = deepcopy(config)
                    config["training"]["epochs"] = last["epoch"]
            train_model(config, run_name=name, resume_run=run if run.exists() else None)
        saved = torch.load(bundle, map_location="cpu", weights_only=False)
        if any(saved[k] != job[k] for k in ("manifest_sha256", "split_sha256")):
            raise ValueError(f"Bundle input mismatch in {run}")
        dataset, plan = dataset_split(Path(config["data"]["manifest"]).parent, verify=False)
        predictor = SmokePredictor.load(bundle, device=config["training"]["device"])
        scores = score(predictor, dataset, plan, "selection")
        report = scores.report(scores.threshold_at_recall(RECALL))
        row = measures(report)
        if row["recall"] < RECALL or row["close_clean_fp_per_million"] is None:
            raise ValueError("Selection needs smoke and close, dim clean returns.")
        history = read(run / "history.json")
        training = dict(epochs=len(history), best_epoch=read(run / "selection_metrics.json")["best_epoch"],
                        stopped_for_budget=history[-1]["stopped_for_budget"])
        for key in ("copied_smoke_points", "thinned_points"):
            training[key] = sum(epoch["augmentation"].get(key, 0) for epoch in history)
        write_json(run / "selection_90.json", dict(name=name, recipe=job["recipe"], seed=job["seed"],
                   bundle_sha256=sha256_file(bundle), cost=selection_cost(row), **row, **training, report=report))


def launch(root, name):
    with (root / "logs" / f"{name}.log").open("a", encoding="utf-8") as log:
        print(f"Starting {name}", flush=True)
        return subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--output", str(root),
                               "--job", name], stdout=log, stderr=subprocess.STDOUT).returncode


def stage(root, names, workers, results):
    pending = []
    for name in names:
        row = completed(root, name)
        if row:
            results[name] = row
        else:
            pending.append(name)

    def publish():
        if results:
            ordered = sorted(results.values(), key=lambda row: (row["seed"], row["cost"], row["name"]))
            table(root / "selection.csv", [{k: v for k, v in row.items() if k != "report"} for row in ordered])

    publish()
    for slots in (workers, 1):
        if not pending:
            break
        failed = []
        with ThreadPoolExecutor(max_workers=slots) as pool:
            futures = {pool.submit(launch, root, name): name for name in pending}
            for future in as_completed(futures):
                name = futures[future]
                if future.result():
                    print(f"Failed {name}. See logs/{name}.log", flush=True)
                    failed.append(name)
                else:
                    results[name] = completed(root, name)
                    publish()
                    print(f"Finished {name}, selection cost {results[name]['cost']:.3f}", flush=True)
        pending = failed
    return pending


def rank(recipes, seeds, results):
    rows = []
    for recipe in recipes:
        entries = [results[f"{recipe}-{seed}"] for seed in seeds]
        row = dict(recipe=recipe, seeds=len(entries), mean_cost=mean(e["cost"] for e in entries),
                   worst_cost=max(e["cost"] for e in entries))
        for key in ("overall_fp_per_million", "close_clean_fp_per_million", "average_precision",
                    "recall", "close_smoke_recall"):
            values = [e[key] for e in entries if e[key] is not None]
            row[f"mean_{key}"] = mean(values) if values else None
        rows.append(row)
    return sorted(rows, key=lambda row: (row["mean_cost"], -row["mean_average_precision"], row["recipe"]))


def evaluate(root, jobs, releases, external, names, results, winner, device):
    models = {n: {k: results[n][k] for k in ("bundle_sha256", "threshold")} for n in names}
    freeze(root / "frozen_finalists.json", dict(winner=winner, target_recall=RECALL, models=models))
    rows = []
    for name, point in models.items():
        run = root / name
        bundle = run / "bundle.pt"
        if sha256_file(bundle) != point["bundle_sha256"]:
            raise ValueError(f"Frozen bundle changed in {run}")
        sets = {"car_test": releases[jobs[name]["release"]], **external}
        for label, (dataset, plan) in sets.items():
            dest = run / f"heldout_{label}.json"
            if not dest.exists():
                print(f"Evaluating {name} on {label}", flush=True)
                predictor = SmokePredictor.load(bundle, device=device)
                report = score(predictor, dataset, plan, "test").report(point["threshold"])
                if label == "arc5_clean" and report["smoke_points"]:
                    raise ValueError("Expected clean-only ARC5.")
                write_json(dest, dict(**point, split_sha256=plan["split_sha256"], report=report))
            saved = read(dest)
            if any(saved[k] != v for k, v in point.items()) or saved["split_sha256"] != plan["split_sha256"]:
                raise ValueError(f"Frozen evaluation mismatch in {dest}")
            rows.append(dict(name=name, recipe=jobs[name]["recipe"], seed=jobs[name]["seed"], dataset=label,
                             **measures(saved["report"])))
            table(root / "heldout.csv", rows)


@contextmanager
def keep_awake():
    if os.name != "nt":
        yield
        return
    import ctypes
    state = ctypes.windll.kernel32.SetThreadExecutionState
    if not state(0x80000001):  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED, on the coordinator thread.
        print("Windows sleep prevention unavailable. Keep the PC awake during the batch.", flush=True)
    try:
        yield
    finally:
        state(0x80000000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=REPO / "data/training")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--spatial", action="store_true", help="compare voxel size and context span on v6")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--job", help=argparse.SUPPRESS)
    args = parser.parse_args()
    default_run = "december-spatial" if args.spatial else "december-overnight"
    root = (args.output or REPO / "runs" / default_run).resolve()
    if args.job:
        worker(root, args.job)
        return
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.device == "cuda" and not args.prepare_only and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment.")
    root.mkdir(exist_ok=True, parents=True)
    with FileLock(root / ".batch.lock", timeout=0), keep_awake():
        print("Verifying December releases and matched splits...", flush=True)
        jobs, releases, external = prepare(args.data_root.resolve(), root, args.device, spatial=args.spatial)
        if args.prepare_only:
            print(f"Verified {len(jobs)} recipe/seed pairs. Batch plan: {root / 'plan.json'}")
            return
        (root / "logs").mkdir(exist_ok=True)
        results = {}
        if args.spatial:
            names = [f"{recipe}-{seed}" for seed in SEEDS for recipe in SPATIAL_RECIPES]
            failed = stage(root, names, args.workers, results)
            if failed:
                raise RuntimeError(f"Jobs still failed after serial retry: {', '.join(failed)}. See logs and resume.")
            ranking = rank(SPATIAL_RECIPES, SEEDS, results)
            table(root / "ranking.csv", ranking)
            winner = ranking[0]["recipe"]
            evaluate(root, jobs, releases, external, names, results, winner, args.device)
            print(f"Complete. Selection winner: {winner}. Results: {root}", flush=True)
            return
        failed = stage(root, [f"{r}-{SEEDS[0]}" for r in RECIPES], args.workers, results)
        screened = [r for r in RECIPES if f"{r}-{SEEDS[0]}" in results]
        screen = rank(screened, SEEDS[:1], results)
        if screen:
            table(root / "screen.csv", screen)
        challengers = [r["recipe"] for r in screen if r["recipe"] not in CONTROLS][:3]
        finalists = [r for r in (*CONTROLS, *challengers) if r in screened]
        if not failed:
            freeze(root / "promoted.json", {"recipes": finalists})
        else:
            print("Screen incomplete. Running provisional repeats for successful recipes.", flush=True)
        failed += stage(root, [f"{r}-{s}" for s in SEEDS[1:] for r in finalists], args.workers, results)
        if failed:
            raise RuntimeError(f"Jobs still failed after serial retry: {', '.join(failed)}. See logs and resume.")
        ranking = rank(finalists, SEEDS, results)
        table(root / "ranking.csv", ranking)
        winner = ranking[0]["recipe"]
        compare = list(dict.fromkeys((winner, *CONTROLS, *finalists)))
        evaluate(root, jobs, releases, external, [f"{r}-{s}" for r in compare for s in SEEDS],
                 results, winner, args.device)
        print(f"Complete. Selection winner: {winner}. Results: {root}", flush=True)


if __name__ == "__main__":
    main()
