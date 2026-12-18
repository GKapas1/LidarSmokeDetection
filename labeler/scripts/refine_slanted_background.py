"""Label outside the Slanted smoke room and select structurally varied negatives."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil

import numpy as np
from scipy.spatial import cKDTree

from smoke_labeler.unified_dataset import _sha256, _write_chunk, load_unified_chunk

PREP = Path("data/raw_car/prepared").resolve()
LABELS = PREP / "labels"
VIEWS = Path("output/lidar-review/slanted-full-scene-v5")
SOURCE = {
    "slanted_smoke": LABELS / "dec2026_slanted_smoke_review_v5",
    "slanted_clean": LABELS / "dec2026_clean_v1",
}
ROOM_LABELS = LABELS / "dec2026_slanted_smoke_review_v6"
TRAINING_LABELS = LABELS / "dec2026_slanted_background_training_v1"
ROOM_MIN = np.array([-7.38, -1.19])
ROOM_MAX = np.array([-2.31, 3.65])
DOORWAY_BUFFER_M = .15
FIELDS = [
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "u1", (3,)),
    ("label", "u1"), ("person", "u1"), ("reflectivity", "u1"),
    ("frame_index", "<u4"), ("source_point_index", "<u4"), ("time_s", "<f4"),
]


def read_ply(path):
    header, data = path.read_bytes().split(b"end_header\n", 1)
    assert b"property uint source_point_index" in header and b"property uchar label" in header
    return np.frombuffer(data, np.dtype(FIELDS))


def positions(points):
    return np.column_stack([points[axis] for axis in "xyz"])


def voxel_selection(xyz, width, priority=None):
    """Choose one measured return per voxel, preferring the highest priority."""
    order = np.arange(len(xyz)) if priority is None else np.argsort(-priority, kind="stable")
    coordinates = np.floor(xyz[order] / width).astype(np.int32)
    return order[np.unique(coordinates, axis=0, return_index=True)[1]]


def reference_geometry():
    ref = PREP / "20261216_v1/registration_v2/slanted/reference/reference.npz"
    with np.load(ref) as data:
        registered = [np.column_stack((data["xyz"], data["intensity"]))]
    for path in sorted((VIEWS / "slanted_clean/full_run").glob("*.ply")):
        points = read_ply(path)
        # Multiple viewpoints improve coverage of hallway clutter and weak surfaces.
        sample = points[points["frame_index"] % 4 == 0]
        xyz = positions(sample)
        ids = voxel_selection(xyz, .055)
        registered.append(np.column_stack((xyz[ids], sample["reflectivity"][ids])))
    merged = np.concatenate(registered)
    merged = merged[voxel_selection(merged[:, :3], .07)]
    tree = cKDTree(merged[:, :3])
    _, neighborhood = tree.query(merged[:, :3], k=24)
    near = merged[neighborhood, :3]
    centered = near - near.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", centered, centered) / near.shape[1]
    strength, normals = np.linalg.eigh(cov)
    axial = np.abs(normals[:, :, 0]).max(axis=1) > .94
    flat = (strength[:, 0] < .025 * strength[:, 2]) & (strength[:, 1] > .22 * strength[:, 2])
    return tree, axial & flat, np.median(merged[neighborhood, 3], axis=1)


def load_source(recording):
    folder = SOURCE[recording]
    manifest = json.loads((folder / "dataset_manifest.json").read_text())
    row = next(item for item in manifest["chunks"] if item["recording_id"] == recording)
    chunk = folder / row["path"]
    if _sha256(chunk) != row["sha256"]:
        raise ValueError(f"{chunk}: source hash changed")
    return load_unified_chunk(chunk), row


def select_frame(xyz, labels, person, outside, planar, contrast, clean_distance, frame):
    background = labels == 0
    # Keep supported dim detail and unusually bright returns from objects.
    # Limit support-distance requirements to geometry within the measured map.
    feature = background & ~planar & (clean_distance <= .23) & ~person
    reflection = feature & contrast
    geometry = np.flatnonzero(feature)
    priority = np.where(reflection[geometry], 12, 0) + np.where(outside[geometry], 1, 0)
    detail = geometry[voxel_selection(xyz[geometry], .12, priority)]
    routine = np.flatnonzero(background & ~feature & ~person & (clean_distance <= .23))
    if len(routine) < 12:
        routine = np.flatnonzero(background & ~feature & ~person)
    # Plane interiors recur densely. Even a diverse scan gets a small cap on them.
    rng = np.random.default_rng(frame)
    shuffled = rng.permutation(routine)
    sample = shuffled[voxel_selection(xyz[shuffled], .36)]
    budget = min(90, max(12, (len(detail) + np.count_nonzero(person)) // 5))
    sample = rng.choice(sample, min(len(sample), budget), replace=False)
    reason = np.zeros(len(xyz), dtype=np.uint8)
    reason[sample] = 4
    reason[detail] = 2
    reason[detail[reflection[detail]]] = 3
    reason[person] = 1
    return reason


def review(recording, tree, flat_reference, reference_refl):
    data, original_row = load_source(recording)
    original = data["label"]
    canonical = original.copy()
    train = original.copy()
    train[train == 0] = 255
    reason_all = np.zeros(len(train), dtype=np.uint8)
    room_all = np.zeros(len(train), dtype=bool)
    outside_all = np.zeros(len(train), dtype=bool)
    ptr = data["frame_ptr"]
    coverage = set()
    interior_new = 0
    outside_flips = 0
    for path in sorted((VIEWS / recording / "full_run").glob("*.ply")):
        points = read_ply(path)
        for f in np.unique(points["frame_index"]):
            if f in coverage:
                raise ValueError(f"duplicate registered frame {f}")
            coverage.add(int(f))
            frame = points[points["frame_index"] == f]
            ids = ptr[f] + frame["source_point_index"]
            np.testing.assert_array_equal(original[ids], frame["label"])
            xyz = positions(frame)
            refl = frame["reflectivity"].astype(np.float32)
            outside = ((xyz[:, :2] < ROOM_MIN - DOORWAY_BUFFER_M) |
                       (xyz[:, :2] > ROOM_MAX + DOORWAY_BUFFER_M)).any(axis=1)
            inside = ((xyz[:, :2] >= ROOM_MIN) & (xyz[:, :2] <= ROOM_MAX)).all(axis=1)
            outside_all[ids], room_all[ids] = outside, inside
            distance, nearest = tree.query(xyz)
            # Map neighborhoods flag broad planar surfaces. Height catches the
            # ceiling and low floor returns even where reference support is sparse.
            x, y, z = xyz.T
            room_width = (x > ROOM_MIN[0] - .15) & (x < ROOM_MAX[0] + .15)
            room_length = (y > ROOM_MIN[1] - .15) & (y < ROOM_MAX[1] + .15)
            side_walls = (np.minimum(abs(x - ROOM_MIN[0]), abs(x - ROOM_MAX[0])) < .11) & room_length
            end_walls = (np.minimum(abs(y - ROOM_MIN[1]), abs(y - ROOM_MAX[1])) < .11) & room_width
            corridor_wall = (abs(x - 5.0) < .11) & room_length
            ceiling = (z > 3.17) | (inside & (z > 2.65))
            planar = ((flat_reference[nearest] & (distance < .20)) |
                      side_walls | end_walls | corridor_wall | ceiling | (z < .22))
            contrast = (refl >= 55) & (refl >= 1.8 * reference_refl[nearest] + 10)
            current = canonical[ids]
            person = frame["person"] == 1
            if recording == "slanted_smoke":
                outside_flips += np.count_nonzero(outside & (current == 1))
                current[outside] = 0
                pos = xyz[current == 1]
                smoke_gap = cKDTree(pos).query(xyz)[0] if len(pos) else np.full(len(xyz), np.inf)
                # Inside the room, add only clean-supported structure away
                # from smoke. The conservative boundary band gets no new labels.
                extra = inside & ~planar & (distance <= .08) & (smoke_gap > .28) & (current == 255)
                interior_new += np.count_nonzero(extra)
                current[extra] = 0
            reason = select_frame(xyz, current, person, outside, planar, contrast, distance, int(f))
            assert np.all(current[reason != 0] == 0)
            selected = current.copy()
            selected[(current == 0) & (reason == 0)] = 255
            canonical[ids], train[ids], reason_all[ids] = current, selected, reason
    assert np.all(train[canonical == 1] == 1)
    assert np.all(canonical[outside_all] == 0)
    assert np.array_equal(train == 0, reason_all != 0)
    return data, original_row, canonical, train, reason_all, outside_all, room_all, dict(
        displayable_outside=int(outside_all.sum()), previously_unmarked_outside=int(
            np.count_nonzero(outside_all & (original == 255))),
        previous_smoke_outside_to_background=int(outside_flips), supported_interior_added=int(interior_new),
        background_training_by_reason=dict(zip(
            ("person", "objects_and_edges", "reflectivity_contrast", "sparse_context"),
            np.bincount(reason_all, minlength=5)[1:].tolist(), strict=True)),
    )


def write_dataset(stage, rows, audit, revision):
    manifest = dict(schema_version="1.0", status="complete", revision=revision,
                    dataset_schema="dataset_schema.json", chunks=rows,
                    frames=sum(r["frames"] for r in rows), points=sum(r["points"] for r in rows))
    for filename, doc in [("dataset_manifest.json", manifest), ("background_audit.json", audit)]:
        (stage / filename).write_text(json.dumps(doc, indent=2) + "\n")
    shutil.copyfile(SOURCE["slanted_smoke"] / "dataset_schema.json", stage / "dataset_schema.json")


def write_recording(stage, data, original_row, label):
    path = original_row["path"]
    fields = dict(data, label=label)
    row = _write_chunk(stage / path, fields)
    return dict(original_row, **dict(row, path=path), parent_chunk_sha256=original_row["sha256"])


def main():
    if ROOM_LABELS.exists() or TRAINING_LABELS.exists():
        raise FileExistsError("choose a new revision before exporting")
    audit = dict(room_min=ROOM_MIN.tolist(), room_max=ROOM_MAX.tolist(),
                 boundary_buffer_m=DOORWAY_BUFFER_M, recordings={})
    tree,flat_reference,reference_refl = reference_geometry()
    with TemporaryDirectory(dir=LABELS) as tmp:
        room_stage, train_stage = Path(tmp) / "room", Path(tmp) / "train"
        room_stage.mkdir()
        train_stage.mkdir()
        training_rows = []
        for recording in SOURCE:
            data, row, labels, training, reason, outside, inside, report = review(
                recording, tree, flat_reference, reference_refl)
            audit["recordings"][recording] = report
            if recording == "slanted_smoke":
                room_row = write_recording(room_stage, data, row, labels)
                shutil.copyfile(SOURCE[recording] / "person_returns.csv", room_stage / "person_returns.csv")
            training_rows.append(write_recording(train_stage, data, row, training))
            np.savez_compressed(train_stage / f"{recording}_selection.npz",
                                reason=reason, outside_room=outside, room_interior=inside)
            print(recording, report, flush=True)
        write_dataset(room_stage, [room_row], audit, ROOM_LABELS.name)
        write_dataset(train_stage, training_rows, audit, TRAINING_LABELS.name)
        train_stage.rename(TRAINING_LABELS)
        room_stage.rename(ROOM_LABELS)


if __name__ == "__main__":
    main()
