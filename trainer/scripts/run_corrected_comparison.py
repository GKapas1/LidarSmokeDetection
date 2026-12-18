"""Compare the car/ARC-5 models on matched car and ARC-6 targets."""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from prepare_all_car_options import MODELS, temporal_split
from smoke_trainer.config import load_config
from smoke_trainer.data import ROLES, UnifiedDataset, _compact_ranges, frame_refs, load_split_plan, temporal_target_refs

WINDOW = {"history_length": 5, "maximum_time_gap_s": 0.25}
VARIANTS = {
    "l1": ("l1", *MODELS["l1"]),
    "g1": ("g1", *MODELS["g1"]),
    "gt": ("gt", *MODELS["gt"]),
    "lv-10cm": ("lv", *MODELS["voxel"]),
    "lv-30cm": ("lv", "context_voxel_pointnet", "context_voxel_points", MODELS["voxel"][2]),
    "lp-10cm": ("lp", "local_pointnet", "voxel_points", MODELS["voxel"][2]),
    "lp-30cm": ("lp", "context_local_pointnet", "context_voxel_points", MODELS["voxel"][2]),
}


def write_fixed(path: Path, content: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError(f"Existing experiment input differs: {path}. Use a new prefix.")
        return
    path.write_text(content, encoding="utf-8")


def write_split(dataset: UnifiedDataset, plan: dict, path: Path) -> None:
    plan["manifest_sha256"] = dataset.manifest_sha256
    plan.pop("split_sha256", None)
    encoded = json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
    plan["split_sha256"] = hashlib.sha256(encoded).hexdigest()
    write_fixed(path, json.dumps(plan, indent=2) + "\n")
    load_split_plan(dataset, path)


def matched_split(dataset: UnifiedDataset, original: dict, path: Path) -> None:
    roles = {}
    omitted = defaultdict(list)
    for row in original.get("excluded", []):
        for start, end in row["ranges"]:
            omitted[row["chunk_index"]].extend(range(start, end))
    for role in ROLES:
        targets = temporal_target_refs(dataset, original, role, **WINDOW)
        target_set = set(targets)
        by_chunk = defaultdict(list)
        for ref in targets:
            by_chunk[ref.chunk_index].append(ref.frame_index)
        roles[role] = [
            {"chunk_index": index, "ranges": _compact_ranges(frames)}
            for index, frames in by_chunk.items()
        ]
        for ref in frame_refs(original, role):
            if ref not in target_set:
                omitted[ref.chunk_index].append(ref.frame_index)
    plan = {
        "version": 1, "protocol": "same_targets_as_gt", "chunks": original["chunks"],
        "source_split_sha256": original["split_sha256"], "roles": roles,
        "excluded": [{"chunk_index": index, "ranges": _compact_ranges(frames)}
                     for index, frames in sorted(omitted.items())],
    }
    write_split(dataset, plan, path)


def prepare_arc6(repo: Path, setup: Path) -> tuple[UnifiedDataset, dict, Path]:
    source = repo / "data/training/unified_v1/dataset_manifest.json"
    original = json.loads(source.read_text(encoding="utf-8"))
    reference = json.loads((repo / "experiments/splits/grandtour_all_external_test_v1.json").read_text(encoding="utf-8"))
    if hashlib.sha256(source.read_bytes()).hexdigest() != reference["manifest_sha256"]:
        raise ValueError("Unified manifest differs from the archived ARC-6 experiment")
    rows = []
    for item in reference["chunks"]:
        row = deepcopy(original["chunks"][item["index"]])
        if row["source_domain"] != "grandtour_ros1" or row["sha256"] != item["sha256"]:
            raise ValueError("ARC-6 source chunk differs from the archived experiment")
        chunk = source.parent / row["path"].replace("\\", "/")
        row["path"] = Path(os.path.relpath(chunk, setup)).as_posix()
        rows.append(row)
    manifest_path = setup / "arc6_manifest.json"
    manifest = {**{key: original[key] for key in ("schema_version", "status")},
                "chunks": rows, "frames": sum(row["frames"] for row in rows),
                "points": sum(row["points"] for row in rows)}
    write_fixed(manifest_path, json.dumps(manifest, indent=2) + "\n")
    dataset = UnifiedDataset(manifest_path, verify_checksums=True)
    plan = {
        "version": 1, "protocol": "arc6_external_test",
        "chunks": [{"index": c.index, "sha256": c.sha256} for c in dataset.chunks],
        "roles": {role: [] for role in ROLES},
    }
    plan["roles"]["test"] = [{"chunk_index": c.index, "ranges": [[0, c.frames]]} for c in dataset.chunks]
    path = setup / "arc6_gt_split.json"
    write_split(dataset, plan, path)
    return dataset, plan, path


def prepare(repo: Path, setup: Path, seeds: list[int], device: str) -> list[dict]:
    car_root = repo / "data/training/car_training_options_v1"
    car = UnifiedDataset(car_root / "dataset_manifest.json", verify_checksums=True)
    if {c.source_domain for c in car.chunks} != {"car_ros2", "grandtour_ros1"}:
        raise ValueError("Expected corrected car and clean ARC-5 data only")
    base = load_config(car_root / "configs/a_baseline_with_arc5.toml")
    original = load_split_plan(car, base["data"]["split"])
    car_gt = setup / "car_gt_split.json"
    # The existing GT preparation validates clean contiguous ARC-5 training data.
    temporary = setup / "car_gt_split.candidate.json"
    temporal_split(car, original, temporary)
    write_fixed(car_gt, temporary.read_text(encoding="utf-8"))
    temporary.unlink()
    car_plan = load_split_plan(car, car_gt)
    car_single = setup / "car_matched_split.json"
    matched_split(car, car_plan, car_single)
    arc, arc_plan, arc_gt = prepare_arc6(repo, setup)
    arc_single = setup / "arc6_matched_split.json"
    matched_split(arc, arc_plan, arc_single)

    jobs = []
    for seed in seeds:
        for variant, (code, model, adapter, parameters) in VARIANTS.items():
            car_split, arc_split = (car_gt, arc_gt) if code == "gt" else (car_single, arc_single)
            data = dict(manifest=str(car.manifest_path), split=str(car_split),
                        verify_checksums=False, voxel_size_m=0.1, **WINDOW)
            training = dict(base["training"], seed=seed, device=device, frame_sampling="interleaved")
            config = setup / f"{variant}-{seed}.toml"
            sections = {"data": data, "training": training, "output": {"root": str(setup.parent)}}
            toml = f'[model]\nname = "{model}"\nadapter = "{adapter}"\n{parameters}\n'
            for section, values in sections.items():
                toml += f"\n[{section}]\n"
                toml += "".join(f"{key} = {json.dumps(value, ensure_ascii=False)}\n" for key, value in values.items())
            write_fixed(config, toml)
            jobs.append(dict(code=code, variant=variant, seed=seed, name=f"{variant}-{seed}",
                             config=str(config), car_manifest=str(car.manifest_path), car_split=str(car_split),
                             arc6_manifest=str(arc.manifest_path), arc6_split=str(arc_split)))
    write_fixed(setup / "jobs.json", json.dumps(jobs, indent=2) + "\n")
    return jobs


def compare(root: Path, jobs: list[dict]) -> None:
    rows = []
    metrics = ("points", "positives", "average_precision", "precision", "recall", "f1", "false_positive_rate")
    for job in jobs:
        directory = root / job["name"]
        row = {key: job[key] for key in ("code", "variant", "seed")}
        for test in ("car", "arc6"):
            path = directory / f"{test}_test_metrics.json"
            if path.exists():
                report = json.loads(path.read_text(encoding="utf-8"))
                row[f"{test}_frames"] = report["frames"]
                row.update({f"{test}_{key}": report["metrics"]["overall"][key] for key in metrics})
        rows.append(row)
    fields = ["code", "variant", "seed"] + [
        f"{test}_{key}" for test in ("car", "arc6") for key in ("frames", *metrics)
    ]
    with (root / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_job(repo: Path, root: Path, job: dict, device: str, evaluate_args: tuple[str, ...] = ()) -> None:
    cli = [sys.executable, "-m", "smoke_trainer.cli"]
    print(f"Running {job['name']}", flush=True)
    run = root / job["name"]
    bundle = run / "bundle.pt"
    if not bundle.is_file():
        if run.exists() and not (run / "last.pt").is_file():
            raise RuntimeError(f"No checkpoint in {run}. Move the incomplete folder aside before retrying.")
        target = ["--resume-run", str(run)] if run.exists() else ["--run-name", job["name"]]
        subprocess.run([*cli, "train", "--config", job["config"], "--device", device, *target], cwd=repo, check=True)
    for test in ("car", "arc6"):
        output = run / f"{test}_test_metrics.json"
        if not output.exists():
            temporary = output.with_suffix(".partial.json")
            subprocess.run([*cli, "evaluate", "--bundle", str(bundle), "--manifest", job[f"{test}_manifest"],
                            "--split", job[f"{test}_split"], "--partition", "test",
                            "--output", str(temporary), "--device", device, *evaluate_args], cwd=repo, check=True)
            temporary.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", default="corrected-model-comparison-v1")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", default=[20260920])
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.prefix):
        parser.error("--prefix must contain only letters, digits, hyphens, and underscores")
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s < 2**32 for s in args.seeds):
        parser.error("--seeds must be distinct unsigned 32-bit integers")
    if args.device == "cuda" and not args.prepare_only:
        import torch
        if not torch.cuda.is_available():
            parser.error("CUDA unavailable. Run setup_windows.ps1 first.")
    repo = Path(__file__).resolve().parents[2]
    root = repo / "runs" / args.prefix
    setup = root / "setup"
    setup.mkdir(parents=True, exist_ok=True)
    jobs = prepare(repo, setup, args.seeds, args.device)
    print(f"Prepared {len(jobs)} runs in {setup}", flush=True)
    if args.prepare_only:
        return
    for job in jobs:
        run_job(repo, root, job, args.device)
        compare(root, jobs)


if __name__ == "__main__":
    main()
