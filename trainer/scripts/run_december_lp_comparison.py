"""Train LP-30cm on December v5 and v6, then compare frozen operating points."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import subprocess
import sys

from filelock import FileLock
import numpy as np
import torch

from run_corrected_comparison import write_fixed
from smoke_trainer.config import load_config
from smoke_trainer.data import ROLES, UnifiedDataset, frame_refs, iter_frames, load_split_plan
from smoke_trainer.metrics import average_precision
from smoke_trainer.predict import SmokePredictor
from smoke_trainer.schema import sha256_file
from smoke_trainer.train import train_model


@dataclass
class Scores:
    probabilities: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    frames: int

    def threshold_at_recall(self, target: float) -> float:
        positives = self.probabilities[self.labels == 1]
        if not len(positives):
            raise ValueError("Car selection must contain labeled smoke")
        index = len(positives) - math.ceil(target * len(positives))
        return float(np.partition(positives, index)[index])

    def report(self, threshold: float) -> dict:
        alarm = self.probabilities >= threshold
        positive = self.labels == 1
        close_dim_clean = self.groups == 1
        smoke_close_dim = positive & (self.groups == 2)
        smoke_ge5m = positive & (self.groups == 3)
        return {
            "frames": self.frames,
            "threshold": threshold,
            "average_precision": average_precision(self.labels, self.probabilities),
            **counts(alarm, positive),
            "close_dim_clean": counts(alarm[close_dim_clean], positive[close_dim_clean]),
            "close_dim_smoke": counts(alarm[smoke_close_dim], positive[smoke_close_dim]),
            "smoke_ge5m": counts(alarm[smoke_ge5m], positive[smoke_ge5m]),
        }


def counts(alarm: np.ndarray, positive: np.ndarray) -> dict:
    positives = int(positive.sum())
    negatives = len(positive) - positives
    tp = int(np.count_nonzero(alarm & positive))
    fp = int(np.count_nonzero(alarm & ~positive))
    return {
        "smoke_points": positives, "background_points": negatives,
        "true_positive": tp, "false_positive": fp,
        "recall": tp / positives if positives else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "false_alarms_per_million_background_returns": 1e6 * fp / negatives if negatives else None,
    }


def score(predictor: SmokePredictor, dataset: UnifiedDataset, plan: dict, role: str) -> Scores:
    probabilities, labels, groups = [], [], []
    for frame in iter_frames(dataset, plan, role):
        prob, valid = predictor.predict(frame)
        scored = valid & (frame.label != 255)
        label = frame.label[scored]
        distance = np.linalg.norm(frame.xyz[scored], axis=1)
        close_dim = (distance < 3) & (frame.intensity[scored] <= 5)
        group = np.zeros(len(label), dtype=np.uint8)
        if frame.condition == "clean_control":
            group[close_dim & (label == 0)] = 1
        group[close_dim & (label == 1)] = 2
        group[(distance >= 5) & (label == 1)] = 3
        probabilities.append(prob[scored])
        labels.append(label)
        groups.append(group)
    if not labels or not any(len(label) for label in labels):
        raise ValueError(f"No scored returns in {dataset.manifest_path} role {role}")
    return Scores(np.concatenate(probabilities), np.concatenate(labels), np.concatenate(groups), len(labels))


def dataset_split(folder: Path, *, verify: bool = True) -> tuple[UnifiedDataset, dict]:
    dataset = UnifiedDataset(folder / "dataset_manifest.json", verify_checksums=verify)
    return dataset, load_split_plan(dataset, folder / "matched_split.json")


def paired_inputs(data_root: Path, root: Path, device: str) -> tuple[dict, dict, dict]:
    releases = {}
    configs = {}
    external = {}
    for version in ("v5", "v6"):
        folder = data_root / f"car_dec2026_{version}"
        releases[version] = dataset_split(folder)
        config = load_config(folder / "lp-30cm.toml")
        config["training"]["device"] = device
        config["output"]["root"] = str(root)
        configs[version] = config
        dataset, plan = releases[version]
        if (Path(config["data"]["manifest"]) != dataset.manifest_path
                or Path(config["data"]["split"]) != folder / "matched_split.json"
                or config["model"]["adapter"] != "context_voxel_points"
                or config["data"].get("point_validity") != "finite_nonzero_xyz_and_intensity"
                or not config["data"].get("verify_checksums")
                or any(c.source_domain != "car_ros2" for c in dataset.chunks)):
            raise ValueError(f"Unexpected LP-30cm configuration or car dataset in {folder}")
    settings = [{**{k: v for k, v in c.items() if k not in ("config_path", "data")},
                 "data": {k: v for k, v in c["data"].items() if k not in ("manifest", "split")}}
                for c in configs.values()]
    if settings[0] != settings[1]:
        raise ValueError("The releases must use identical model and training settings")
    (control, first), (revised, second) = releases.values()
    if [c.recording_id for c in control.chunks] != [c.recording_id for c in revised.chunks]:
        raise ValueError("The ordered car recordings differ")
    changed = [a for a, b in zip(control.chunks, revised.chunks) if a.sha256 != b.sha256]
    if [c.recording_id for c in changed] != ["slanted_clean"]:
        raise ValueError("Only the Slanted clean chunk should differ")
    for role in ROLES:
        if frame_refs(first, role) != frame_refs(second, role):
            raise ValueError(f"The car {role} targets differ")
        if role != "train" and any(ref.chunk_index == changed[0].index for ref in frame_refs(first, role)):
            raise ValueError("Slanted clean must contribute only to training")
    for name in ("arc6", "arc5_clean"):
        folder = data_root / "car_dec2026_v5" / name
        dataset, plan = dataset_split(folder)
        other, other_plan = dataset_split(data_root / "car_dec2026_v6" / name, verify=False)
        if dataset.manifest_sha256 != other.manifest_sha256 or plan != other_plan:
            raise ValueError(f"External {name} differs between releases")
        if any(plan["roles"][role] for role in ROLES if role != "test") or not plan["roles"]["test"]:
            raise ValueError(f"External {name} must be test only")
        external[name] = dataset, plan
    return releases, configs, external


def train_or_resume(config: dict, root: Path, version: str) -> Path:
    run = root / version
    if run.exists():
        saved = run / "config.json"
        if not saved.is_file() or json.loads(saved.read_text(encoding="utf-8")) != config:
            raise ValueError(f"Existing model configuration differs in {run}. Use a new run directory.")
    bundle = run / "bundle.pt"
    if not bundle.is_file():
        print(f"Training LP-30cm with {version}", flush=True)
        train_model(config, run_name=version, resume_run=run if run.exists() else None)
    return bundle


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def comparison(root: Path, releases: dict, external: dict, bundles: dict, device: str, recall: float) -> None:
    operating_points = {}
    reports = {}
    for version, bundle in bundles.items():
        dataset, plan = releases[version]
        saved = torch.load(bundle, map_location="cpu", weights_only=False)
        if (saved["manifest_sha256"] != dataset.manifest_sha256
                or saved["split_sha256"] != plan["split_sha256"]):
            raise ValueError(f"Bundle does not match the paired dataset and split: {bundle}")
        del saved
        predictor = SmokePredictor.load(bundle, device=device)
        print(f"Scoring car selection with {version}", flush=True)
        selection = score(predictor, dataset, plan, "selection")
        threshold = selection.threshold_at_recall(recall)
        report = selection.report(threshold)
        if not report["close_dim_clean"]["background_points"]:
            raise ValueError("Car selection must contain close, dim returns on a clean drive")
        reports[version] = {"car_selection": report}
        operating_points[version] = {
            "bundle_sha256": sha256_file(bundle),
            "car_split_sha256": plan["split_sha256"],
            "threshold": threshold,
            "selection_recall": report["recall"],
        }

    # Persist both operating points before looking at any held-out test scores.
    freeze = {
        "target_car_selection_smoke_recall": recall,
        "operating_points": operating_points,
        "external_split_sha256": {name: plan["split_sha256"] for name, (_, plan) in external.items()},
    }
    write_fixed(root / "frozen_operating_points.json", json.dumps(freeze, indent=2) + "\n")

    rows = []
    for version, bundle in bundles.items():
        predictor = SmokePredictor.load(bundle, device=device)
        threshold = operating_points[version]["threshold"]
        for name, (dataset, plan) in {"car_test": releases[version], **external}.items():
            print(f"Scoring {name} with {version} at {threshold:.6g}", flush=True)
            result = score(predictor, dataset, plan, "test").report(threshold)
            if name == "arc5_clean" and result["smoke_points"]:
                raise ValueError("The external ARC5 clean partition contains positive labels")
            reports[version][name] = result
        write_json(root / version / "frozen_evaluation.json", reports[version])
        for name, result in reports[version].items():
            rows.append({
                "release": version,
                "dataset": name,
                **{k: v for k, v in result.items() if not isinstance(v, dict)},
                "close_dim_clean_background_points": result["close_dim_clean"]["background_points"],
                "close_dim_clean_false_alarms": result["close_dim_clean"]["false_positive"],
                "close_dim_clean_false_alarms_per_million":
                    result["close_dim_clean"]["false_alarms_per_million_background_returns"],
                "close_dim_smoke_recall": result["close_dim_smoke"]["recall"],
                "smoke_ge5m_recall": result["smoke_ge5m"]["recall"],
            })
    temporary = root / "comparison.partial.csv"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(root / "comparison.csv")


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=repo / "data/training")
    parser.add_argument("--run-name", default="december-lp-v5-v6")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--recall", type=float, default=0.90)
    parser.add_argument("--prepare-only", action="store_true", help="verify data and settings without training")
    parser.add_argument("--parallel", action="store_true", help="train both releases concurrently")
    parser.add_argument("--worker", choices=("v5", "v6"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run_name):
        parser.error("--run-name must use only letters, digits, hyphens and underscores")
    if not 0 < args.recall <= 1:
        parser.error("--recall must be in (0, 1]")
    if not args.prepare_only and args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Check the Windows trainer environment.")
    root = repo / "runs" / args.run_name
    releases, configs, external = paired_inputs(args.data_root.resolve(), root, args.device)
    print("Verified both car releases, matching frame assignments and external test splits.", flush=True)
    if args.prepare_only:
        return
    if args.worker:
        train_or_resume(configs[args.worker], root, args.worker)
        return
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / ".run.lock", timeout=0):
        if args.parallel:
            workers = {version: subprocess.Popen([
                sys.executable, str(Path(__file__).resolve()), "--worker", version,
                "--data-root", str(args.data_root.resolve()), "--run-name", args.run_name,
                "--device", args.device,
            ]) for version in configs}
            statuses = {version: worker.wait() for version, worker in workers.items()}
            if any(statuses.values()):
                raise RuntimeError(f"Training worker failed: {statuses}")
            bundles = {version: root / version / "bundle.pt" for version in configs}
        else:
            bundles = {version: train_or_resume(config, root, version) for version, config in configs.items()}
        comparison(root, releases, external, bundles, args.device, args.recall)
    print(f"Comparison written to {root / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
