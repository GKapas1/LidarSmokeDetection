"""Prepare and run the paired LP-30cm hall-to-ARC6 experiments."""
from __future__ import annotations

import argparse
import csv
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import tomllib

from filelock import FileLock

from run_corrected_comparison import prepare_arc6, run_job, write_fixed, write_split
from smoke_trainer.data import ROLES, UnifiedDataset, _compact_ranges, load_split_plan

SEEDS = (20260920, 20260921, 20260922)
PROTOCOLS = ("original", "corridor-held-out")
PRIMARY = ("baseline", "geometry-only", "weak-clean", "cross-background")
VARIANTS = (*PRIMARY, "time-thinning")
ARCHIVE = Path("artifacts/corrected-parallel-20261129/setup")


def study_split(dataset, base, path, *, corridor=False, pilot=False):
    """Reuse matched frame support and assign entire recordings to roles."""
    roles = {role: [] for role in ROLES}
    layout_roles = {
        "train": {"hall_smoke1", "hall_clean_moving1"},
        "selection": {"corridor_smoke1", "corridor_smoke2", "corridor_clean_moving1"},
        "calibration": {"hall_smoke2", "hall_clean_moving2"},
        "test": {"tree_smoke1", "tree_clean_moving2"},
    }
    assigned = {name: role for role, names in layout_roles.items() for name in names}
    if corridor and not assigned.keys() <= {c.recording_id for c in dataset.chunks}:
        raise ValueError("Car dataset is missing a required layout recording")
    used = {chunk.index: set() for chunk in dataset.chunks}
    for old_role, rows in base["roles"].items():
        for row in rows:
            chunk = dataset.chunks[row["chunk_index"]]
            role = old_role
            if corridor and chunk.source_domain == "car_ros2":
                role = assigned.get(chunk.recording_id)
            if role is None:
                continue
            indices = [i for start, end in row["ranges"] for i in range(start, end)]
            if pilot:
                # Cover each recording in each role, including late-arriving smoke.
                n = min(len(indices), 12)
                indices = [indices[(2 * i + 1) * len(indices) // (2 * n)] for i in range(n)]
            used[chunk.index].update(indices)
            roles[role].append({"chunk_index": chunk.index, "ranges": _compact_ranges(indices)})
    excluded = []
    for c in dataset.chunks:
        missing = sorted(set(range(c.frames)) - used[c.index])
        if missing:
            excluded.append({"chunk_index": c.index, "ranges": _compact_ranges(missing)})
    plan = dict(version=1, protocol=path.stem, source_split_sha256=base["split_sha256"],
                chunks=base["chunks"], roles=roles, excluded=excluded)
    write_split(dataset, plan, path)


def prepare(repo: Path, root: Path, pilot: bool) -> list[dict]:
    setup = root / "setup"
    setup.mkdir(parents=True, exist_ok=True)
    car = UnifiedDataset(repo / "data/training/car_training_options_v1/dataset_manifest.json",
                         verify_checksums=True)
    archive = repo / ARCHIVE
    source = load_split_plan(car, archive / "car_matched_split.json")
    arc, _, _ = prepare_arc6(repo, setup)
    # The archived ARC manifest has machine-specific paths. Bind its original
    # target indices to the local manifest only after verifying ordered chunk identities.
    arc_source = json.loads((archive / "arc6_matched_split.json").read_text(encoding="utf-8"))
    unsigned = {k: v for k, v in arc_source.items() if k != "split_sha256"}
    encoded = json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(encoded).hexdigest() != arc_source["split_sha256"]:
        raise ValueError("Archived ARC6 matched split failed its content hash")
    if any(arc_source["roles"][role] for role in ("train", "selection", "calibration")):
        raise ValueError("ARC6 must remain test-only")
    if [(c.index, c.sha256) for c in arc.chunks] != [(c["index"], c["sha256"]) for c in arc_source["chunks"]]:
        raise ValueError("ARC6 target chunks differ from the corrected comparison")
    arc_split = setup / "arc6_matched_split.json"
    study_split(arc, arc_source, arc_split, pilot=pilot)
    base = tomllib.loads((archive / "lp-30cm-20260920.toml").read_text(encoding="utf-8"))
    recipe = car.manifest_path.parent / "configs/b_distant_smoke_with_arc5.toml"
    relocation = tomllib.loads(recipe.read_text(encoding="utf-8"))["augmentation"]["smoke_relocation"]
    jobs = []
    for protocol in PROTOCOLS:
        car_split = setup / f"{protocol}.json"
        study_split(car, source, car_split, corridor=protocol == "corridor-held-out", pilot=pilot)
        for seed in SEEDS:
            for variant in VARIANTS:
                name = f"{protocol}-{variant}-{seed}"
                sections = deepcopy(base)
                sections["data"].update(manifest=str(car.manifest_path), split=str(car_split))
                sections["output"]["root"] = str(root)
                sections["training"].update(seed=seed, device="auto")
                if pilot:
                    sections["training"].update(epochs=1, max_optimizer_steps_per_epoch=16)
                if variant == "geometry-only":
                    sections["model"]["adapter"] = "geometry_context_voxel_points"
                elif variant == "weak-clean":
                    sections["training"]["weak_clean_weight"] = 3.0
                elif variant == "cross-background":
                    sections["augmentation.cross_background"] = relocation
                elif variant == "time-thinning":
                    sections["augmentation.time_thinning"] = dict(probability=0.5, fraction=0.1)
                config = setup / f"{name}.toml"
                lines = []
                for section, values in sections.items():
                    lines.append(f"[{section}]")
                    lines.extend(f"{k} = {json.dumps(v, ensure_ascii=False)}" for k, v in values.items())
                    lines.append("")
                write_fixed(config, "\n".join(lines))
                jobs.append(dict(protocol=protocol, variant=variant, seed=seed, name=name, config=str(config),
                                 car_manifest=str(car.manifest_path), car_split=str(car_split),
                                 arc6_manifest=str(arc.manifest_path), arc6_split=str(arc_split)))
    write_fixed(setup / "jobs.json", json.dumps(jobs, indent=2) + "\n")
    return jobs


def summarize(root, jobs):
    rows = []
    for job in jobs:
        run = root / job["name"]
        if not (run / "arc6_test_metrics.json").is_file() or not (run / "car_test_metrics.json").is_file():
            continue
        row = {k: job[k] for k in ("protocol", "variant", "seed")}
        selection = json.loads((run / "selection_metrics.json").read_text(encoding="utf-8"))
        row["selection_ap"] = selection["best_selection_mean_domain_ap"]
        for name in ("car", "arc6"):
            report = json.loads((run / f"{name}_test_metrics.json").read_text(encoding="utf-8"))
            overall, strata = report["metrics"]["overall"], report["transfer_strata"]
            for key in ("points", "prevalence", "threshold", "average_precision", "precision",
                        "recall", "f1", "false_positive_rate"):
                row[f"{name}_{key}"] = overall[key]
            row[f"{name}_weak_clean_fpr"] = strata["by_intensity"]["le5"]["false_positive_rate"]
            row[f"{name}_recall_ge5m"] = strata["ge5m"]["recall"]
        rows.append(row)
    if rows:
        controls = {(r["protocol"], r["seed"]): r for r in rows if r["variant"] == "baseline"}
        for row in rows:
            control = controls.get((row["protocol"], row["seed"]))
            for key in ("car_average_precision", "arc6_average_precision", "arc6_weak_clean_fpr", "arc6_recall_ge5m"):
                reference = control.get(key) if control else None
                row[f"delta_{key}"] = row[key] - reference if reference is not None and row[key] is not None else None
        temporary = root / "comparison.partial.csv"
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(root / "comparison.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", default="hall-arc6-transfer-v1")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS)
    parser.add_argument("--protocols", nargs="+", choices=PROTOCOLS)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--pilot", action="store_true", help="use a separate reduced-data run directory")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.prefix):
        parser.error("Use a simple alphanumeric run prefix with optional hyphens or underscores")
    seeds = args.seeds or (SEEDS[:1] if args.pilot else SEEDS)
    protocols = args.protocols or (("corridor-held-out",) if args.pilot else PROTOCOLS)
    variants = args.variants or PRIMARY
    if not args.prepare_only:
        from smoke_trainer.train import resolve_device
        resolve_device(args.device)
    repo = Path(__file__).resolve().parents[2]
    root = repo / "runs" / args.prefix
    if args.pilot:
        root = root / "pilot"
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / ".study.lock", timeout=0):
        jobs = prepare(repo, root, args.pilot)
        selected = [j for j in jobs if j["seed"] in seeds and j["protocol"] in protocols and j["variant"] in variants]
        print(f"Prepared {len(selected)} selected runs. Full inventory: {root / 'setup/jobs.json'}", flush=True)
        if args.prepare_only:
            return
        for job in selected:
            run_job(repo, root, job, args.device, ("--transfer-strata",))
            summarize(root, jobs)


if __name__ == "__main__":
    main()
