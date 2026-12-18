"""Build the car-only December release and its two external ARC evaluations."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import shutil

import numpy as np

from run_corrected_comparison import VARIANTS, WINDOW, matched_split, prepare_arc6, write_split
from smoke_trainer.adapters import MEASURED_POINTS
from smoke_trainer.data import ROLES, UnifiedDataset, _compact_ranges, frame_refs, load_split_plan

REPO = Path(__file__).resolve().parents[2]
TRAINING = REPO / "data/training"
PREPARED = REPO / "data/raw_car/prepared"
SLANTED_REVISIONS = {
    "v1": "dec2026_slanted_smoke_review_v3",
    "v2": "dec2026_slanted_smoke_review_v4",
    "v3": "dec2026_slanted_smoke_review_v5",
    "v4": "dec2026_slanted_background_training_v1",
    "v5": "dec2026_slanted_doorway_training_v1",
}
SLANTED_PAIR_REVISIONS = {SLANTED_REVISIONS["v4"], SLANTED_REVISIONS["v5"]}


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def copy_rows(source, target, indices, rows):
    for index in indices:
        chunk = source.chunks[index]
        relative = Path("chunks") / chunk.path.name
        destination = target / relative
        destination.parent.mkdir(exist_ok=True)
        if destination.exists() or any(row["sha256"] == chunk.sha256 for row in rows):
            raise ValueError(f"duplicate chunk: {chunk.path}")
        shutil.copyfile(chunk.path, destination)
        rows.append(dict(source.raw_manifest["chunks"][index], path=relative.as_posix()))


def finish(target, rows, roles, excluded, protocol, provenance):
    save(target / "dataset_manifest.json", dict(
        schema_version="1.0", status="complete", chunks=rows, sources=provenance,
        frames=sum(row["frames"] for row in rows), points=sum(row["points"] for row in rows)))
    dataset = UnifiedDataset(target / "dataset_manifest.json", verify_checksums=True)
    plan = dict(version=1, protocol=protocol, roles=roles, excluded=excluded,
                chunks=[dict(index=c.index, sha256=c.sha256) for c in dataset.chunks])
    write_split(dataset, plan, target / "split.json")
    matched_split(dataset, plan, target / "matched_split.json")
    return dataset


def build_car(target, slanted_revision):
    legacy = UnifiedDataset(TRAINING / "car_surface_v2/dataset_manifest.json")
    previous = load_split_plan(legacy, legacy.manifest_path.parent / "split.json")
    rows = []
    copy_rows(legacy, target, range(len(legacy.chunks)), rows)
    provenance = {"car_surface_v2": legacy.manifest_sha256}
    roles = previous["roles"]
    excluded = previous["excluded"]
    prep = PREPARED / "20261216_v1"
    inventory = {r["id"]: r for r in json.loads((prep / "manifest.json").read_text())["recordings"]}
    for revision in ("dec2026_clean_v1", slanted_revision, "dec2026_chaos_smoke_review_v5",
                     "dec2026_outside_smoke_review_v5"):
        source = UnifiedDataset(PREPARED / "labels" / revision / "dataset_manifest.json")
        provenance[revision] = source.manifest_sha256
        for chunk in source.chunks:
            if (slanted_revision in SLANTED_PAIR_REVISIONS and revision == "dec2026_clean_v1"
                    and chunk.recording_id == "slanted_clean"):
                continue
            idx = len(rows)
            copy_rows(source, target, [chunk.index], rows)
            record = inventory[chunk.recording_id]
            pose = prep / "registration_v2" / record["layout"] / chunk.recording_id / "trajectory.npz"
            with np.load(pose) as trajectory:
                accepted = set(trajectory["frame_index"].tolist())
            for start, end in record.get("reference_excluded_frame_ranges", []):
                accepted.difference_update(range(start, end))
            with np.load(chunk.path) as data:
                ptr, label = data["frame_ptr"], data["label"]
                supervised = {i for i in range(chunk.frames) if np.any(label[ptr[i]:ptr[i+1]] != 255)}
            if not supervised <= accepted:
                raise ValueError(f"{chunk.recording_id}: supervised returns outside eligible poses")
            roles["train"].append(dict(chunk_index=idx, ranges=_compact_ranges(sorted(supervised))))
            omitted = sorted(set(range(chunk.frames)) - supervised)
            if omitted:
                excluded.append(dict(chunk_index=idx, ranges=_compact_ranges(omitted)))
    if len({r["recording_id"] for r in rows}) != len(rows) or any(r["source_domain"] != "car_ros2" for r in rows):
        raise ValueError("car release must contain one chunk per car recording")
    finish(target, rows, roles, excluded, "car_december_whole_recordings", provenance)
    schema = json.loads((legacy.manifest_path.parent / "dataset_schema.json").read_text())
    save(target / "dataset_schema.json", {k: schema[k] for k in (
        "schema_version", "description", "coordinate_frame", "arrays", "target_array", "loss_mask",
        "normalization", "forbidden_model_inputs")})


def build_external(target):
    with TemporaryDirectory(dir=target) as scratch:
        arc6, arc_plan, _ = prepare_arc6(REPO, Path(scratch))
        arc5 = UnifiedDataset(TRAINING / "arc5_outdoor_clean_v1/dataset_manifest.json")
        clean_plan = load_split_plan(arc5, arc5.manifest_path.parent / "split.json")
        for name, dataset, selected in (
            ("arc6", arc6, frame_refs(arc_plan, "test")),
            ("arc5_clean", arc5, frame_refs(clean_plan, "train")),
        ):
            folder = target / name
            folder.mkdir()
            rows = []
            roles = {role: [] for role in ROLES}
            excluded = []
            for index in sorted({ref.chunk_index for ref in selected}):
                ids = [r.frame_index for r in selected if r.chunk_index == index]
                idx = len(rows)
                copy_rows(dataset, folder, [index], rows)
                roles["test"].append(dict(chunk_index=idx, ranges=_compact_ranges(ids)))
                omitted = sorted(set(range(dataset.chunks[index].frames)) - set(ids))
                if omitted:
                    excluded.append(dict(chunk_index=idx, ranges=_compact_ranges(omitted)))
            finish(folder, rows, roles, excluded, name + "_external_test", {name: [r["sha256"] for r in rows]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="v5", choices=SLANTED_REVISIONS)
    version = parser.parse_args().version
    final = TRAINING / f"car_dec2026_{version}"
    if final.exists():
        raise FileExistsError(final)
    with TemporaryDirectory(dir=TRAINING) as temporary:
        stage = Path(temporary) / final.name
        stage.mkdir()
        build_car(stage, SLANTED_REVISIONS[version])
        build_external(stage)
        for variant in ("lp-30cm", "gt"):
            _, model, adapter, parameters = VARIANTS[variant]
            split = "split.json" if variant == "gt" else "matched_split.json"
            template = (TRAINING / "car_training_options_v1/configs/a_baseline_with_arc5.toml").read_text()
            training = template.split("[training]", 1)[1].split("[", 1)[0].strip()
            config = (f'[model]\nname = "{model}"\nadapter = "{adapter}"\n{parameters}\n\n'
                      f'[data]\nmanifest = "dataset_manifest.json"\nsplit = "{split}"\n'
                      f'point_validity = "{MEASURED_POINTS}"\nverify_checksums = true\n'
                      f'voxel_size_m = 0.1\nhistory_length = {WINDOW["history_length"]}\n'
                      f'maximum_time_gap_s = {WINDOW["maximum_time_gap_s"]}\n\n'
                      f'[training]\n{training}\nframe_sampling = "interleaved"\n\n'
                      '[output]\nroot = "../../../runs/car-dec2026"\n')
            (stage / f"{variant}.toml").write_text(config)
        stage.rename(final)


if __name__ == "__main__":
    main()
