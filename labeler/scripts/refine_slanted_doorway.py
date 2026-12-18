"""Add the clean-supported doorway to the Slanted background and training set."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil

import numpy as np
from scipy.spatial import cKDTree

from refine_slanted_background import (
    LABELS, ROOM_LABELS, TRAINING_LABELS, VIEWS, positions, read_ply,
    voxel_selection, write_dataset, write_recording,
)
from smoke_labeler.unified_dataset import _sha256, load_unified_chunk

DOOR_REVIEW = LABELS / "dec2026_slanted_smoke_review_v7"
DOOR_TRAINING = LABELS / "dec2026_slanted_doorway_training_v1"
DOOR_SETTINGS = {
    "wall_x_m": -2.31,
    "maximum_wall_distance_m": .17,
    "jamb_y_m": [1.57, 2.41],
    "jamb_half_width_m": .09,
    "lintel_z_m": 1.75,
    "lintel_half_height_m": .105,
    "threshold_z_m": [-.29, -.19],
    "clean_match_m": .075,
    "smoke_clearance_m": .20,
    "training_voxel_m": .075,
}


def doorway_part(xyz):
    """Mark the measured frame and threshold bands of the opening."""
    x, y, z = xyz.T
    s = DOOR_SETTINGS
    near_wall = abs(x - s["wall_x_m"]) <= s["maximum_wall_distance_m"]
    left, right = s["jamb_y_m"]
    half_width = s["jamb_half_width_m"]
    base, top = s["threshold_z_m"]
    opening_width = (y >= left - half_width) & (y <= right + half_width)
    jamb_height = (z > top) & (z <= s["lintel_z_m"] + s["lintel_half_height_m"])
    left_jamb = jamb_height & (abs(y - left) <= half_width)
    right_jamb = jamb_height & (abs(y - right) <= half_width)
    lintel = opening_width & (abs(z - s["lintel_z_m"]) <= s["lintel_half_height_m"])
    threshold = opening_width & (z >= base) & (z <= top)
    return np.where(near_wall, np.select(
        [lintel, left_jamb, right_jamb, threshold], [3, 1, 2, 4], default=0), 0).astype(np.uint8)


def clean_support():
    candidates = []
    for path in sorted((VIEWS / "slanted_clean/full_run").glob("*.ply")):
        points = read_ply(path)
        coords = positions(points)
        keep = (doorway_part(coords) != 0) & (points["label"] == 0)
        candidates.append(coords[keep])
    pooled = np.concatenate(candidates)
    return cKDTree(pooled[voxel_selection(pooled, .025)])


def load_recording(folder, name):
    manifest = json.loads((folder / "dataset_manifest.json").read_text())
    row = next(item for item in manifest["chunks"] if item["recording_id"] == name)
    path = folder / row["path"]
    if _sha256(path) != row["sha256"]:
        raise ValueError(f"{path}: source hash changed")
    return load_unified_chunk(path), row


def add_door_labels(name, clean_tree):
    data, train_row = load_recording(TRAINING_LABELS, name)
    review_folder = ROOM_LABELS if name == "slanted_smoke" else LABELS / "dec2026_clean_v1"
    before, review_row = load_recording(review_folder, name)
    review_labels = before["label"].copy()
    train_labels = data["label"].copy()
    ptr = data["frame_ptr"]
    part_all = np.zeros(len(train_labels), np.uint8)
    with np.load(TRAINING_LABELS / f"{name}_selection.npz") as archive:
        selection = {key: archive[key] for key in archive.files}
    reason = selection["reason"]

    for path in sorted((VIEWS / name / "full_run").glob("*.ply")):
        points = read_ply(path)
        xyz = positions(points)
        parts = doorway_part(xyz)
        for f in np.unique(points["frame_index"][parts != 0]):
            frame = points["frame_index"] == f
            frame_ids = ptr[f] + points["source_point_index"][frame]
            candidates = np.flatnonzero(frame & (parts != 0))
            ids = ptr[f] + points["source_point_index"][candidates]
            distance, _ = clean_tree.query(xyz[candidates])
            keep = (distance <= DOOR_SETTINGS["clean_match_m"]) & (review_labels[ids] != 1)
            keep &= points["person"][candidates] == 0
            smoke = xyz[frame][review_labels[frame_ids] == 1]
            if len(smoke):
                gap, _ = cKDTree(smoke).query(xyz[candidates])
                keep &= gap >= DOOR_SETTINGS["smoke_clearance_m"]
            ids, candidates = ids[keep], candidates[keep]
            review_labels[ids] = 0
            part_all[ids] = parts[candidates]
            # Retain previously chosen points and fill empty doorway voxels.
            occupied = (train_labels[ids] == 0).astype(float)
            chosen = voxel_selection(xyz[candidates], DOOR_SETTINGS["training_voxel_m"], occupied)
            train_labels[ids[chosen]] = 0
            reason[ids[train_labels[ids] == 0]] = 5

    assert np.array_equal(train_labels == 1, data["label"] == 1)
    assert np.all(train_labels[data["label"] == 0] == 0)
    assert np.all(train_labels[reason == 1] == 0)
    assert np.all(review_labels[part_all != 0] == 0)
    assert np.all(train_labels[reason == 5] == 0)
    assert np.array_equal(train_labels == 0, reason != 0)
    selection["doorway_part"] = part_all
    counts = dict(
        reviewed_doorway_returns=int(np.count_nonzero(part_all)),
        added_background_labels=int(np.count_nonzero(review_labels != before["label"])),
        doorway_training_returns=int(np.count_nonzero(reason == 5)),
        added_training_returns=int(np.count_nonzero(train_labels != data["label"])),
        by_part=dict(zip(
            ("left_jamb", "right_jamb", "lintel", "threshold"),
            np.bincount(part_all, minlength=5)[1:].tolist(), strict=True)),
    )
    return data, train_row, train_labels, review_row, review_labels, selection, counts


def main():
    if DOOR_REVIEW.exists() or DOOR_TRAINING.exists():
        raise FileExistsError("choose a new revision before exporting")
    clean_tree = clean_support()
    audit = dict(settings=DOOR_SETTINGS, clean_support_voxels=clean_tree.n, recordings={})
    with TemporaryDirectory(dir=LABELS) as tmp:
        review_stage, train_stage = Path(tmp) / "room", Path(tmp) / "train"
        review_stage.mkdir()
        train_stage.mkdir()
        training_rows = []
        for name in ("slanted_smoke", "slanted_clean"):
            data, train_row, train, review_row, labels, selection, counts = add_door_labels(name, clean_tree)
            audit["recordings"][name] = counts
            training_rows.append(write_recording(train_stage, data, train_row, train))
            if name == "slanted_smoke":
                room_row = write_recording(review_stage, data, review_row, labels)
                shutil.copyfile(ROOM_LABELS / "person_returns.csv", review_stage / "person_returns.csv")
            np.savez_compressed(train_stage / f"{name}_selection.npz", **selection)
            print(name, counts, flush=True)
        write_dataset(review_stage, [room_row], audit, DOOR_REVIEW.name)
        write_dataset(train_stage, training_rows, audit, DOOR_TRAINING.name)
        review_stage.rename(DOOR_REVIEW)
        train_stage.rename(DOOR_TRAINING)


if __name__ == "__main__":
    main()
