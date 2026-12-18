"""Extract stationary reference views from configured stops in clean drives."""

from pathlib import Path
import re
import tomllib

import numpy as np
from mcap.reader import make_reader
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .bag import _custom_msg_cdr_arrays
from .car import _json, _sha256, voxel_cloud, write_cloud
from .geometry import pose_matrix


MINIMUM_SUPPORT_SCANS = 3
VOXEL_M = 0.04
POINT_STRIDE = 4
FRAME_STRIDE = 5
STILL_SPEED = 0.02


def load_session(root: Path, config_path: Path) -> tuple[list[dict], list[str], dict]:
    with config_path.open("rb") as stream:
        config = tomllib.load(stream)
    if not config.get("layouts"):
        raise ValueError("Session configuration must specify at least one layout")
    buffer_s = config["reference_buffer_s"]
    if not np.isfinite(buffer_s) or buffer_s < 0:
        raise ValueError("Reference buffer must be finite and nonnegative")
    entries, seen, source_dirs = [], set(), set()
    for layout, settings in config["layouts"].items():
        if not re.fullmatch(r"[a-z0-9_]+", layout):
            raise ValueError(f"Invalid layout ID: {layout!r}")
        intervals = settings["reference_intervals_s"]
        end = 0.0
        if not intervals:
            raise ValueError(f"{layout}: specify at least one clean reference interval")
        for start, stop in intervals:
            if not np.isfinite([start, stop]).all() or not end <= start < stop:
                raise ValueError(f"{layout}: reference intervals must be sorted, disjoint and nonnegative")
            end = stop
        for name, role in [(settings["clean"], "clean_control"), *((s, "smoke") for s in settings["smoke"])]:
            if not re.fullmatch(r"[a-z0-9_]+", name):
                raise ValueError(f"Invalid recording ID: {name!r}")
            directory = (root / name).resolve()
            if name in seen or directory in source_dirs:
                raise ValueError(f"Duplicate session recording: {name}")
            if not any(directory.glob("*.mcap")):
                raise ValueError(f"No MCAP files in {directory}")
            seen.add(name)
            source_dirs.add(directory)
            entries.append({"id": name, "layout": layout, "role": role,
                            "source_directory": str(directory), "split": None})
    for entry in entries:
        if entry["role"] == "clean_control":
            intervals = config["layouts"][entry["layout"]]["reference_intervals_s"]
            if any(f"{entry['id']}_stop{i}" in seen for i in range(1, len(intervals) + 1)):
                raise ValueError(f"{entry['id']}: reference view ID conflicts with a recording")
    ignored = sorted(bag.name for bag in root.iterdir() if bag.is_dir() and bag.name not in seen)
    return entries, ignored, config


def _ranges(mask: np.ndarray) -> list[list[int]]:
    changes = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return changes.reshape(-1, 2).tolist()


def _stop_motion(motion: dict, first_ns: int, last_ns: int) -> tuple[int, dict]:
    times = motion["odom_time_ns"]
    first = int(np.searchsorted(times, first_ns, side="right")) - 1
    last = int(np.searchsorted(times, last_ns))
    if first < 0 or last >= len(times):
        raise ValueError("Reference interval lacks bracketing odometry")
    take = slice(first, last + 1)
    xyz = motion["odom_translation"][take]
    attitude = Rotation.from_quat(motion["odom_quaternion_xyzw"][take])
    speed = np.linalg.norm(motion["odom_linear_velocity"][take], axis=1).max()
    turn = np.linalg.norm(motion["odom_angular_velocity"][take], axis=1).max()
    drift = np.linalg.norm(xyz - xyz[0], axis=1).max()
    rotation = (attitude[0].inv() * attitude).magnitude().max()
    if max(speed, turn, drift, rotation) >= STILL_SPEED:
        raise ValueError("Reference interval contains wheel motion or pose drift")
    imu_time = motion["imu_time_ns"]
    edge = min((last_ns - first_ns) // 2, 500_000_000)
    gyro = np.linalg.norm(motion["imu_angular_velocity_raw"], axis=1)
    gyro_p95 = []
    for start, end in [(first_ns, first_ns + edge), (last_ns - edge, last_ns)]:
        mask = (imu_time >= start) & (imu_time <= end)
        if not mask.any():
            raise ValueError("Reference interval lacks IMU samples at an endpoint")
        gyro_p95.append(float(np.quantile(gyro[mask], 0.95)))
    return first, {
        "maximum_speed_m_s": float(speed), "maximum_turn_rad_s": float(turn),
        "maximum_translation_drift_m": float(drift), "maximum_rotation_drift_rad": float(rotation),
        "gyro_endpoint_p95_rad_s": gyro_p95,
    }


def _endpoint_stability(samples: list[tuple]) -> dict:
    # Compare multiple scans at each end to reduce differences from the Livox scan pattern.
    n = min(3, len(samples) // 2)
    head = np.concatenate([sample[0] for sample in samples[:n]])
    tail = np.concatenate([sample[0] for sample in samples[-n:]])
    if not len(head) or not len(tail):
        raise ValueError("Reference interval has no valid returns at an endpoint")
    distance = np.r_[cKDTree(head).query(tail)[0], cKDTree(tail).query(head)[0]]
    median, p90 = np.quantile(distance, [0.5, 0.9])
    return {"sampled_scans_per_endpoint": n, "median_m": float(median), "p90_m": float(p90),
            "fraction_within_0_20_m": float(np.mean(distance <= 0.20))}


def extract_reference_views(output: Path, recording: dict, config: dict) -> list[dict]:
    folder = output / "recordings" / recording["id"]
    with np.load(folder / "motion.npz", allow_pickle=False) as archive:
        motion = dict(archive)
    times = motion["frame_time_ns"]
    end_times = times + np.rint(motion["frame_offset_max_s"] * 1e9).astype(np.int64)
    intervals = config["layouts"][recording["layout"]]["reference_intervals_s"]
    buffer_ns = round(config["reference_buffer_s"] * 1e9)
    exclusions = np.zeros(len(times), dtype=bool)
    sample_for_frame, views, samples_by_view = {}, [], []
    for i, (start, stop) in enumerate(intervals, 1):
        name = f"{recording['id']}_stop{i}"
        lower = int(times[0]) + round(start * 1e9)
        upper = int(times[0]) + round(stop * 1e9)
        frames = np.flatnonzero((times >= lower) & (end_times < upper))
        if (len(frames) < MINIMUM_SUPPORT_SCANS or np.any(np.diff(frames) != 1)
                or not motion["full_odom_coverage"][frames].all()):
            raise ValueError(f"{name}: expected at least three contiguous, odometry-covered scans")
        first_ns, last_ns = int(times[frames[0]]), int(end_times[frames[-1]])
        try:
            odom_index, diagnostics = _stop_motion(motion, first_ns, last_ns)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
        stride = 1 if len(frames) < MINIMUM_SUPPORT_SCANS * FRAME_STRIDE else FRAME_STRIDE
        sampled = frames[::stride]
        if sampled[-1] != frames[-1]:
            sampled = np.r_[sampled, frames[-1]]
        samples = []
        samples_by_view.append(samples)
        sample_for_frame.update((index, samples) for index in sampled)
        exclusions |= (end_times >= lower - buffer_ns) & (times < upper + buffer_ns)
        pose = pose_matrix(motion["odom_translation"][odom_index],
                           motion["odom_quaternion_xyzw"][odom_index]) @ motion["T_base_lidar"]
        views.append({
            "id": name, "layout": recording["layout"], "parent_recording_id": recording["id"],
            "source_files": recording["source_files"], "interval_s": [start, stop],
            "frame_range": [int(frames[0]), int(frames[-1]) + 1],
            "first_scan_time_ns": first_ns, "last_point_time_ns": last_ns,
            "sampled_frame_indices": sampled.tolist(), "sampled_frame_times_ns": times[sampled].tolist(),
            "frame_stride": stride, "initial_T_odom_lidar": pose.tolist(), "motion_check": diagnostics,
        })

    frame = 0
    for source in recording["source_files"]:
        with Path(source["path"]).open("rb") as stream:
            reader = make_reader(stream, validate_crcs=True)
            for _, _, message in reader.iter_messages(topics=["/livox/lidar"]):
                if frame in sample_for_frame:
                    xyz, intensity, _, _, _, timestamp = _custom_msg_cdr_arrays(message.data)
                    if timestamp != times[frame] or len(xyz) != motion["frame_point_count"][frame]:
                        raise ValueError(f"{recording['id']}: scan {frame} differs from the prepared motion record")
                    ranges = np.linalg.norm(xyz, axis=1)
                    selected = np.flatnonzero(np.isfinite(ranges) & (ranges >= 0.3) & (ranges <= 30))[::POINT_STRIDE]
                    sample_for_frame[frame].append((xyz[selected], intensity[selected],
                                                    np.full(len(selected), frame, dtype=np.int32)))
                frame += 1
    if frame != len(times):
        raise ValueError(f"{recording['id']}: mismatched number of scans on reference extraction")

    for view, samples in zip(views, samples_by_view, strict=True):
        destination = output / "reference_views" / view["id"]
        destination.mkdir(parents=True)
        view["endpoint_stability"] = _endpoint_stability(samples)
        pooled = [np.concatenate(field) for field in zip(*samples)]
        xyz, intensity, support = voxel_cloud(*pooled, voxel_m=VOXEL_M, minimum_frames=MINIMUM_SUPPORT_SCANS)
        if not len(xyz):
            raise ValueError(f"{view['id']}: no voxels supported by three distinct scans")
        cloud = destination / "stationary.npz"
        preview = destination / "stationary.ply"
        np.savez_compressed(cloud, xyz=xyz, intensity=intensity, support_scans=support)
        write_cloud(preview, xyz, intensity, support)
        view.update(points=len(xyz), cloud=str(cloud.relative_to(output)), cloud_sha256=_sha256(cloud),
                    preview=str(preview.relative_to(output)), status="candidate_pending_geometry_review")
        _json(destination / "view.json", view)
    recording["reference_excluded_frame_ranges"] = _ranges(exclusions)
    recording["reference_views"] = [view["id"] for view in views]
    _json(folder / "audit.json", recording)
    return views
