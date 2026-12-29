from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Iterable, Iterator, Sequence

import numpy as np

from .schema import SCHEMA_VERSION, load_chunk, sha256_file


ROLES = ("train", "selection", "calibration", "test")
DEFAULT_FRACTIONS = (0.55, 0.15, 0.15, 0.15)


@dataclass(frozen=True)
class ChunkInfo:
    index: int
    path: Path
    source_domain: str
    session_id: str
    recording_id: str
    condition: str
    frames: int
    points: int
    sha256: str
    source_start_s: float | None = None

    @property
    def stream_id(self) -> str:
        if self.source_domain == "grandtour_ros1":
            return f"{self.source_domain}/{self.session_id}"
        return f"{self.source_domain}/{self.session_id}/{self.recording_id}"


@dataclass(frozen=True, order=True)
class FrameRef:
    chunk_index: int
    frame_index: int


@dataclass(frozen=True)
class Frame:
    ref: FrameRef
    source_domain: str
    session_id: str
    recording_id: str
    condition: str
    timestamp_s: float
    xyz: np.ndarray
    intensity: np.ndarray
    label: np.ndarray
    point_offset_s: np.ndarray | None = None


@dataclass(frozen=True)
class TemporalWindow:
    """Ordered same-chunk frames, with the final frame as the prediction target."""

    frames: tuple[Frame, ...]

    @property
    def target(self) -> Frame:
        if not self.frames:
            raise ValueError("temporal window must contain at least one frame")
        return self.frames[-1]


class UnifiedDataset:
    def __init__(self, manifest_path: str | Path, *, verify_checksums: bool = False):
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if raw.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"{self.manifest_path}: unsupported schema version")
        if raw.get("status") != "complete":
            raise ValueError(f"{self.manifest_path}: dataset is not complete")
        rows = raw.get("chunks")
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{self.manifest_path}: chunks must be a nonempty list")

        chunks: list[ChunkInfo] = []
        for index, row in enumerate(rows):
            path = Path(str(row["path"]))
            if not path.is_absolute():
                path = self.manifest_path.parent / path
            path = path.resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            expected_hash = str(row["sha256"])
            if verify_checksums and sha256_file(path) != expected_hash:
                raise ValueError(f"{path}: checksum does not match manifest")
            selection = row.get("source_time_selection_s") or row.get("time_selection_s") or {}
            # The reviewed GrandTour export predates the unified trainer manifest
            # and stores one session per manifest rather than repeating the
            # stream metadata on every chunk.
            source_domain = str(row.get("source_domain", raw.get("source_domain", "grandtour_ros1")))
            session_id = str(row.get("session_id", raw.get("session_id", "")))
            recording_id = str(row.get("recording_id", session_id))
            condition = str(row.get("condition", "reviewed"))
            chunks.append(
                ChunkInfo(
                    index=index,
                    path=path,
                    source_domain=source_domain,
                    session_id=session_id,
                    recording_id=recording_id,
                    condition=condition,
                    frames=int(row["frames"]),
                    points=int(row["points"]),
                    sha256=expected_hash,
                    source_start_s=(
                        float(selection["start"]) if "start" in selection else None
                    ),
                )
            )
        if sum(chunk.frames for chunk in chunks) != int(raw["frames"]):
            raise ValueError(f"{self.manifest_path}: frame total does not match chunks")
        if sum(chunk.points for chunk in chunks) != int(raw["points"]):
            raise ValueError(f"{self.manifest_path}: point total does not match chunks")
        self.raw_manifest = raw
        self.chunks = tuple(chunks)
        self.manifest_sha256 = sha256_file(self.manifest_path)

    def load_chunk(self, index: int, *, validate: bool = True) -> dict[str, np.ndarray]:
        chunk = self.chunks[index]
        # Native reviewed exports have a deliberately smaller field set than
        # unified trainer chunks; normalize those before schema validation.
        native_review = "frame_time_ns" in np.load(chunk.path, mmap_mode="r", allow_pickle=True).files
        arrays = load_chunk(chunk.path, validate=(validate and not native_review))
        # Reviewed ARC6 chunks use the labeler's native names. Normalize them
        # in memory so evaluation can use the regular trainer contract.
        if "frame_time_s" not in arrays and "frame_time_ns" in arrays:
            frame_times = arrays["frame_time_ns"].astype(np.float64)
            arrays["frame_time_s"] = (frame_times - frame_times[0]) * 1.0e-9
        if "point_offset_s" not in arrays and "relative_time_ns" in arrays:
            arrays["point_offset_s"] = arrays["relative_time_ns"].astype(np.float64) * 1.0e-9
        if len(arrays["frame_time_s"]) != chunk.frames or len(arrays["xyz"]) != chunk.points:
            raise ValueError(f"{chunk.path}: array counts do not match manifest")
        metadata = {
            "source_domain": chunk.source_domain,
            "session_id": chunk.session_id,
            "recording_id": chunk.recording_id,
            "condition": chunk.condition,
        }
        for name, expected in metadata.items():
            if name in arrays and str(arrays[name].item()) != expected:
                raise ValueError(f"{chunk.path}: {name} does not match manifest")
        return arrays

    def frame(self, chunk: ChunkInfo, arrays: dict[str, np.ndarray], index: int) -> Frame:
        if not 0 <= index < chunk.frames:
            raise IndexError(index)
        start = int(arrays["frame_ptr"][index])
        end = int(arrays["frame_ptr"][index + 1])
        return Frame(
            ref=FrameRef(chunk.index, index),
            source_domain=chunk.source_domain,
            session_id=chunk.session_id,
            recording_id=chunk.recording_id,
            condition=chunk.condition,
            timestamp_s=float(arrays["frame_time_s"][index]),
            xyz=arrays["xyz"][start:end],
            intensity=arrays["intensity"][start:end],
            label=arrays["label"][start:end],
            point_offset_s=(arrays["point_offset_s"][start:end] if "point_offset_s" in arrays else None),
        )


def _stream_chunks(chunks: Sequence[ChunkInfo]) -> dict[str, list[ChunkInfo]]:
    streams: dict[str, list[ChunkInfo]] = defaultdict(list)
    for chunk in chunks:
        streams[chunk.stream_id].append(chunk)
    for chunks in streams.values():
        if chunks[0].source_domain == "grandtour_ros1":
            chunks.sort(
                key=lambda value: (
                    value.source_start_s is None,
                    value.source_start_s if value.source_start_s is not None else value.index,
                )
            )
        else:
            chunks.sort(key=lambda value: value.index)
    return dict(streams)


def _role_for_global_frame(
    index: int, boundaries: Sequence[int], purge_frames: int
) -> str | None:
    starts = (0, boundaries[0] + purge_frames, boundaries[1] + purge_frames, boundaries[2] + purge_frames)
    ends = (boundaries[0] - purge_frames, boundaries[1] - purge_frames, boundaries[2] - purge_frames, boundaries[3])
    for role, start, end in zip(ROLES, starts, ends, strict=True):
        if start <= index < end:
            return role
    return None


def _compact_ranges(indices: Sequence[int]) -> list[list[int]]:
    if not indices:
        return []
    values = sorted(indices)
    ranges: list[list[int]] = []
    start = previous = values[0]
    for value in values[1:]:
        if value != previous + 1:
            ranges.append([start, previous + 1])
            start = value
        previous = value
    ranges.append([start, previous + 1])
    return ranges


def create_split_plan(
    dataset: UnifiedDataset,
    output_path: str | Path,
    *,
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
    purge_frames: int = 20,
    source_domains: Sequence[str] | None = None,
) -> dict:
    if len(fractions) != len(ROLES) or any(value <= 0 for value in fractions):
        raise ValueError("fractions must contain four positive values")
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("fractions must sum to one")
    if purge_frames < 0:
        raise ValueError("purge_frames must be nonnegative")

    requested_domains = None
    if source_domains is not None:
        requested_domains = {str(value) for value in source_domains}
        if not requested_domains:
            raise ValueError("source_domains must not be empty")
    selected_chunks = tuple(
        chunk
        for chunk in dataset.chunks
        if requested_domains is None or chunk.source_domain in requested_domains
    )
    if not selected_chunks:
        names = ", ".join(sorted(requested_domains or ()))
        raise ValueError(f"no dataset chunks match source domain(s): {names}")

    members: dict[str, dict[int, list[int]]] = {
        role: defaultdict(list) for role in ROLES
    }
    excluded: dict[int, list[int]] = defaultdict(list)
    stream_rows: list[dict] = []

    for stream_id, chunks in sorted(_stream_chunks(selected_chunks).items()):
        frame_count = sum(chunk.frames for chunk in chunks)
        cumulative = np.cumsum(np.asarray(fractions, dtype=np.float64))
        boundaries = [int(np.floor(value * frame_count)) for value in cumulative[:-1]]
        boundaries.append(frame_count)
        if any(boundaries[index] - boundaries[index - 1] <= 2 * purge_frames for index in range(1, 3)):
            raise ValueError(f"{stream_id}: partition is too short for purge={purge_frames}")

        global_index = 0
        for chunk in chunks:
            for local_index in range(chunk.frames):
                role = _role_for_global_frame(global_index, boundaries, purge_frames)
                if role is None:
                    excluded[chunk.index].append(local_index)
                else:
                    members[role][chunk.index].append(local_index)
                global_index += 1
        stream_rows.append(
            {
                "stream_id": stream_id,
                "chunk_indices": [chunk.index for chunk in chunks],
                "frames": frame_count,
                "boundaries": boundaries,
            }
        )

    role_rows: dict[str, list[dict]] = {}
    for role in ROLES:
        role_rows[role] = [
            {"chunk_index": chunk_index, "ranges": _compact_ranges(indices)}
            for chunk_index, indices in sorted(members[role].items())
            if indices
        ]

    plan = {
        "version": 1,
        "protocol": "pilot_temporal_v1",
        "manifest": dataset.manifest_path.name,
        "manifest_sha256": dataset.manifest_sha256,
        "fractions": dict(zip(ROLES, fractions, strict=True)),
        "purge_frames_each_side": purge_frames,
        "chunks": [
            {
                "index": chunk.index,
                "path": str(chunk.path.relative_to(dataset.manifest_path.parent)),
                "sha256": chunk.sha256,
                "frames": chunk.frames,
                "stream_id": chunk.stream_id,
            }
            for chunk in selected_chunks
        ],
        "streams": stream_rows,
        "roles": role_rows,
        "excluded": [
            {"chunk_index": chunk_index, "ranges": _compact_ranges(indices)}
            for chunk_index, indices in sorted(excluded.items())
            if indices
        ],
    }
    if requested_domains is not None:
        plan["source_domains"] = sorted(requested_domains)
    plan["summary"] = split_summary(dataset, plan)
    canonical = json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
    plan["split_sha256"] = hashlib.sha256(canonical).hexdigest()
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return plan


def load_split_plan(dataset: UnifiedDataset, path: str | Path) -> dict:
    source = Path(path).expanduser().resolve()
    plan = json.loads(source.read_text(encoding="utf-8"))
    claimed_hash = plan.get("split_sha256")
    unsigned = dict(plan)
    unsigned.pop("split_sha256", None)
    canonical = json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode()
    actual_hash = hashlib.sha256(canonical).hexdigest()
    if claimed_hash != actual_hash:
        raise ValueError(f"{source}: split content hash is invalid")
    if plan.get("manifest_sha256") != dataset.manifest_sha256:
        raise ValueError(f"{source}: split was created for another manifest")
    if set(plan.get("roles", {})) != set(ROLES):
        raise ValueError(f"{source}: split must define {ROLES}")
    expected = {chunk.index: chunk for chunk in dataset.chunks}
    for row in plan.get("chunks", []):
        index = int(row["index"])
        if index not in expected or row["sha256"] != expected[index].sha256:
            raise ValueError(f"{source}: chunk {index} differs from dataset")
    seen: set[FrameRef] = set()
    for role in ROLES:
        for ref in frame_refs(plan, role):
            chunk = expected.get(ref.chunk_index)
            if chunk is None or not 0 <= ref.frame_index < chunk.frames:
                raise ValueError(f"{source}: invalid frame reference {ref}")
            if ref in seen:
                raise ValueError(f"{source}: frame appears in multiple roles: {ref}")
            seen.add(ref)
    return plan


def frame_refs(plan: dict, role: str) -> list[FrameRef]:
    if role not in ROLES:
        raise ValueError(f"unknown role: {role}")
    refs: list[FrameRef] = []
    for row in plan["roles"][role]:
        chunk_index = int(row["chunk_index"])
        for start, end in row["ranges"]:
            refs.extend(FrameRef(chunk_index, index) for index in range(int(start), int(end)))
    return refs


def iter_frames(
    dataset: UnifiedDataset,
    plan: dict,
    role: str,
    *,
    shuffle: bool = False,
    seed: int = 0,
    max_frames: int | None = None,
) -> Iterator[Frame]:
    grouped: dict[int, list[int]] = defaultdict(list)
    for ref in frame_refs(plan, role):
        grouped[ref.chunk_index].append(ref.frame_index)
    chunk_indices = list(grouped)
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(chunk_indices)
    emitted = 0
    for chunk_index in chunk_indices:
        local_indices = grouped[chunk_index]
        if shuffle:
            rng.shuffle(local_indices)
        chunk = dataset.chunks[chunk_index]
        arrays = dataset.load_chunk(chunk_index)
        for frame_index in local_indices:
            if max_frames is not None and emitted >= max_frames:
                return
            yield dataset.frame(chunk, arrays, frame_index)
            emitted += 1


def _window_indices(
    indices: Sequence[int], timestamps: np.ndarray, history_length: int, maximum_time_gap_s: float
) -> Iterator[tuple[int, ...]]:
    consecutive = 0
    previous = None
    for index in sorted(indices):
        contiguous = (
            previous is not None and index == previous + 1
            and 0 < timestamps[index] - timestamps[previous] <= maximum_time_gap_s
        )
        if contiguous:
            consecutive += 1
        else:
            consecutive = 1
        if consecutive >= history_length:
            yield tuple(range(index + 1 - history_length, index + 1))
        previous = index


def temporal_target_refs(
    dataset: UnifiedDataset, plan: dict, role: str, *,
    history_length: int, maximum_time_gap_s: float,
) -> list[FrameRef]:
    grouped: dict[int, list[int]] = defaultdict(list)
    for ref in frame_refs(plan, role):
        grouped[ref.chunk_index].append(ref.frame_index)
    targets = []
    for chunk_index, indices in grouped.items():
        with np.load(dataset.chunks[chunk_index].path, allow_pickle=False) as arrays:
            if "frame_time_s" in arrays:
                timestamps = arrays["frame_time_s"]
            else:
                times_ns = arrays["frame_time_ns"].astype(np.float64)
                timestamps = (times_ns - times_ns[0]) * 1.0e-9
            windows = _window_indices(indices, timestamps, history_length, maximum_time_gap_s)
            targets.extend(FrameRef(chunk_index, window[-1]) for window in windows)
    return targets


def iter_temporal_windows(
    dataset: UnifiedDataset,
    plan: dict,
    role: str,
    *,
    history_length: int,
    maximum_time_gap_s: float,
    shuffle: bool = False,
    seed: int = 0,
    max_windows: int | None = None,
) -> Iterator[TemporalWindow]:
    """Yield bounded past-only windows without crossing a split or chunk boundary."""

    if role not in ROLES:
        raise ValueError(f"unknown role: {role}")
    if history_length <= 0:
        raise ValueError("history_length must be positive")
    if maximum_time_gap_s <= 0:
        raise ValueError("maximum_time_gap_s must be positive")
    grouped: dict[int, list[int]] = defaultdict(list)
    for ref in frame_refs(plan, role):
        grouped[ref.chunk_index].append(ref.frame_index)
    chunk_indices = list(grouped)
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(chunk_indices)

    emitted = 0
    for chunk_index in chunk_indices:
        chunk = dataset.chunks[chunk_index]
        arrays = dataset.load_chunk(chunk_index)
        window_indices = list(_window_indices(
            grouped[chunk_index], arrays["frame_time_s"], history_length, maximum_time_gap_s
        ))
        if shuffle:
            rng.shuffle(window_indices)
        for indices in window_indices:
            if max_windows is not None and emitted >= max_windows:
                return
            yield TemporalWindow(
                tuple(dataset.frame(chunk, arrays, frame_index) for frame_index in indices)
            )
            emitted += 1


def split_summary(dataset: UnifiedDataset, plan: dict) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    refs_by_role = {role: frame_refs(plan, role) for role in ROLES}
    refs_by_chunk: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for role, refs in refs_by_role.items():
        for ref in refs:
            refs_by_chunk[ref.chunk_index][role].append(ref.frame_index)

    counts = {
        role: {"frames": 0, "points": 0, "unimpacted": 0, "smoke_impacted": 0, "ignore": 0}
        for role in ROLES
    }
    for chunk_index, roles in refs_by_chunk.items():
        arrays = dataset.load_chunk(chunk_index)
        ptr = arrays["frame_ptr"]
        labels = arrays["label"]
        for role, frame_indices in roles.items():
            for frame_index in frame_indices:
                start, end = int(ptr[frame_index]), int(ptr[frame_index + 1])
                frame_labels = labels[start:end]
                counts[role]["frames"] += 1
                counts[role]["points"] += len(frame_labels)
                counts[role]["unimpacted"] += int(np.count_nonzero(frame_labels == 0))
                counts[role]["smoke_impacted"] += int(np.count_nonzero(frame_labels == 1))
                counts[role]["ignore"] += int(np.count_nonzero(frame_labels == 255))
    summary.update(counts)
    return summary


def iter_interleaved_frames(
    dataset: UnifiedDataset, plan: dict, *, seed: int, steps: int,
    max_frames: int | None = None, sampling_profile: dict | None = None,
) -> Iterator[Frame]:
    """Interleave fixed quotas per car recording and one pooled ARC-5 source.

    Smoke recordings receive half the updates, clean car recordings 35%, and
    clean GrandTour 15%. Sampling within each group uses replacement.
    """
    refs = frame_refs(plan, "train")
    yield from _load_sampled_frames(dataset, _interleaved_refs(dataset, refs, seed, steps, max_frames, sampling_profile))


def _interleaved_refs(
    dataset: UnifiedDataset, refs: Sequence[FrameRef], seed: int, steps: int, limit: int | None,
    sampling_profile: dict | None = None,
) -> Iterator[FrameRef]:
    groups: dict[str, list[FrameRef]] = defaultdict(list)
    weights: dict[str, float] = {}
    for ref in refs:
        chunk = dataset.chunks[ref.chunk_index]
        key = "grandtour_clean" if chunk.source_domain == "grandtour_ros1" else chunk.recording_id
        groups[key].append(ref)
        weights[key] = 0.15 if key == "grandtour_clean" else (0.5 if chunk.condition == "smoke" else 0.35)
    if not groups or steps <= 0:
        raise ValueError("interleaved sampling requires training frames and positive steps")
    # Divide each category's weight equally across its recordings.
    categories = {key: ("arc" if key == "grandtour_clean" else
                       ("smoke" if weights[key] == 0.5 else "clean")) for key in groups}
    if sampling_profile is None:
        for key in weights:
            weights[key] /= sum(category == categories[key] for category in categories.values())
    else:
        category_weights = {"smoke": float(sampling_profile["car_smoke"]),
                            "clean": float(sampling_profile["car_clean"]),
                            "arc": float(sampling_profile["grandtour"])}
        multiplier = float(sampling_profile.get("outside_smoke_multiplier", 1.0))
        if any(not np.isfinite(v) or v < 0 for v in category_weights.values()) or not np.isclose(sum(category_weights.values()), 1):
            raise ValueError("sampling shares must be nonnegative and sum to one")
        if not np.isfinite(multiplier) or multiplier <= 0:
            raise ValueError("outside multiplier must be positive")
        clean_recordings = sampling_profile.get("clean_recordings")
        if clean_recordings is not None:
            if (not isinstance(clean_recordings, list) or not clean_recordings
                    or any(not isinstance(name, str) or not name for name in clean_recordings)
                    or len(set(clean_recordings)) != len(clean_recordings)):
                raise ValueError("clean_recordings must be a nonempty list of distinct names")
            available_clean = {key for key in groups if categories[key] == "clean"}
            missing = set(clean_recordings) - available_clean
            if missing:
                raise ValueError(f"clean recordings not found in training split: {sorted(missing)}")
        for category, weight in category_weights.items():
            members = [key for key in groups if categories[key] == category]
            if category == "clean" and clean_recordings is not None:
                for key in members:
                    weights[key] = 0.0
                members = [key for key in members if key in clean_recordings]
            if weight and not members:
                raise ValueError(f"sampling category {category} has weight but no recordings")
            factors = {key: (multiplier if key == "outside_smoke" else 1.0) for key in members}
            for key in members:
                weights[key] = weight * factors[key] / sum(factors.values())
        distance = sampling_profile.get("distance_smoke")
        if distance is not None:
            mid = float(distance["share_5to8m"])
            far = float(distance["share_ge8m"])
            minimum = int(distance.get("min_points", 5))
            if (not np.isfinite(mid) or not np.isfinite(far) or mid < 0 or far < 0
                    or mid + far > category_weights["smoke"] or minimum < 1):
                raise ValueError("invalid distance smoke shares or minimum points")
            smoke_refs = tuple(ref for ref in refs if categories[
                "grandtour_clean" if dataset.chunks[ref.chunk_index].source_domain == "grandtour_ros1"
                else dataset.chunks[ref.chunk_index].recording_id] == "smoke")
            cache_key = (smoke_refs, minimum)
            cache = getattr(dataset, "_distance_sampling_cache", {})
            if cache_key not in cache:
                buckets: dict[str, list[FrameRef]] = {"5to8m": [], "ge8m": []}
                by_chunk: dict[int, list[FrameRef]] = defaultdict(list)
                for ref in smoke_refs:
                    by_chunk[ref.chunk_index].append(ref)
                for chunk_index, chunk_refs in by_chunk.items():
                    arrays = dataset.load_chunk(chunk_index)
                    for ref in chunk_refs:
                        frame = dataset.frame(dataset.chunks[chunk_index], arrays, ref.frame_index)
                        valid = ((frame.label == 1) & np.isfinite(frame.xyz).all(axis=1)
                                 & np.isfinite(frame.intensity) & np.any(frame.xyz != 0, axis=1))
                        ranges = np.linalg.norm(frame.xyz[valid], axis=1)
                        if np.count_nonzero(ranges >= 8) >= minimum:
                            buckets["ge8m"].append(ref)
                        elif np.count_nonzero((ranges >= 5) & (ranges < 8)) >= minimum:
                            buckets["5to8m"].append(ref)
                cache[cache_key] = buckets
                dataset._distance_sampling_cache = cache
            buckets = cache[cache_key]
            for bucket, share in (("5to8m", mid), ("ge8m", far)):
                if share and not buckets[bucket]:
                    raise ValueError(f"no eligible training frames for distance bucket {bucket}")
                if share:
                    key = f"__distance_smoke_{bucket}"
                    groups[key] = buckets[bucket]
                    weights[key] = share
            for key in categories:
                if categories[key] == "smoke":
                    weights[key] *= ((category_weights["smoke"] - mid - far)
                                     / category_weights["smoke"] if category_weights["smoke"] else 0)
    keys = sorted(groups)
    probabilities = np.asarray([weights[key] for key in keys])
    probabilities /= probabilities.sum()
    quotas = np.floor(probabilities * steps).astype(int)
    for i in np.argsort(-(probabilities * steps - quotas))[:steps - int(quotas.sum())]:
        quotas[i] += 1
    schedule = [key for key, quota in zip(keys, quotas) for _ in range(int(quota))]
    rng = random.Random(seed)
    rng.shuffle(schedule)
    for key in schedule[:limit]:
        yield rng.choice(groups[key])


def _load_sampled_frames(dataset: UnifiedDataset, refs: Iterable[FrameRef]) -> Iterator[Frame]:
    cache: dict[int, dict[str, np.ndarray]] = {}
    for ref in refs:
        if ref.chunk_index not in cache:
            cache[ref.chunk_index] = dataset.load_chunk(ref.chunk_index)
        yield dataset.frame(dataset.chunks[ref.chunk_index], cache[ref.chunk_index], ref.frame_index)


def iter_interleaved_windows(
    dataset: UnifiedDataset, plan: dict, *, seed: int, steps: int, history_length: int,
    maximum_time_gap_s: float, max_windows: int | None = None,
) -> Iterator[TemporalWindow]:
    targets = temporal_target_refs(
        dataset, plan, "train", history_length=history_length, maximum_time_gap_s=maximum_time_gap_s,
    )
    refs = (
        FrameRef(target.chunk_index, index)
        for target in _interleaved_refs(dataset, targets, seed, steps, max_windows)
        for index in range(target.frame_index + 1 - history_length, target.frame_index + 1)
    )
    frames = _load_sampled_frames(dataset, refs)
    for window in zip(*([frames] * history_length), strict=True):
        yield TemporalWindow(window)
