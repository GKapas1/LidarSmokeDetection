"""Geometry augmentations applied to training frames before feature extraction."""
from __future__ import annotations

from dataclasses import replace
from typing import Iterable

import numpy as np
from scipy.spatial import cKDTree

from .data import Frame


def validate_augmentation(config: dict, model_name: str) -> None:
    if not config:
        return
    if model_name not in {"global_pointnet", "global_temporal_pointnet", "local_mlp", "voxel_pointnet", "context_local_pointnet"}:
        raise ValueError("Frame augmentation is unsupported for this model")
    unknown = set(config) - {"smoke_relocation", "background_mask", "cross_background", "time_thinning", "intensity_jitter", "point_thinning", "scan_rotation", "grid_offset"}
    if unknown:
        raise ValueError(f"Unknown augmentation sections: {sorted(unknown)}")
    for name, options in config.items():
        if not 0 <= float(options["probability"]) <= 1:
            raise ValueError(f"{name} probability must be between zero and one")
    if ("cross_background" in config or "time_thinning" in config) and model_name != "context_local_pointnet":
        raise ValueError("Cross-background mixing and time thinning require single-scan LP-30cm")
    for smoke in (config[key] for key in ("smoke_relocation", "cross_background") if key in config):
        if not (0 < smoke["target_min_m"] < smoke["target_max_m"]):
            raise ValueError("Invalid smoke target range")
        if min(smoke["patch_radius_m"], smoke["clearance_m"], smoke["ray_tolerance_rad"]) <= 0:
            raise ValueError("Smoke geometry tolerances must be positive")
        if smoke["target_max_m"] - smoke["target_min_m"] <= 2 * smoke["patch_radius_m"]:
            raise ValueError("Smoke target interval must fit the patch diameter")
        if int(smoke["minimum_points"]) < 2 or int(smoke["attempts"]) < 1:
            raise ValueError("Invalid smoke point or attempt count")
    if "point_thinning" in config:
        opts = config["point_thinning"]
        if not 0 <= opts["min_fraction"] <= opts["max_fraction"] < 1:
            raise ValueError("Invalid point thinning fractions")
    if "intensity_jitter" in config:
        opts = config["intensity_jitter"]
        if not 0 < opts["gain_min"] <= opts["gain_max"] or opts["offset"] < 0 or opts["noise_std"] < 0:
            raise ValueError("Invalid intensity jitter parameters")
    if "scan_rotation" in config and any(float(config["scan_rotation"][k]) < 0 for k in ("yaw_deg", "pitch_deg", "roll_deg")):
        raise ValueError("Rotation angles must be nonnegative")
    thinning = config.get("time_thinning")
    if thinning and not 0 < thinning["fraction"] < 1:
        raise ValueError("Time thinning fraction must be between zero and one")
    mask = config.get("background_mask")
    if mask:
        if not (0 < mask["range_min_m"] <= mask["range_max_m"]):
            raise ValueError("Invalid context masking range")
        if not (0 < mask["width_min_deg"] <= mask["width_max_deg"] < 360):
            raise ValueError("Invalid context masking sector")


def _copy_distant_smoke(frame: Frame, options: dict, rng: np.random.Generator) -> tuple[Frame, int]:
    if rng.random() >= float(options["probability"]):
        return frame, 0
    xyz = frame.xyz.astype(np.float64)
    ranges = np.linalg.norm(xyz, axis=1)
    finite = np.isfinite(xyz).all(axis=1) & (ranges > 0.3)
    smoke_ids = np.flatnonzero(finite & (frame.label == 1) & (ranges < options["target_min_m"]))
    minimum_points = int(options["minimum_points"])
    if len(smoke_ids) < minimum_points:
        return frame, 0
    measured = finite & (frame.label != 1)
    background_ids = np.flatnonzero(measured & (frame.label == 0))
    if len(background_ids) < minimum_points:
        return frame, 0
    measured_xyz = xyz[measured]
    measured_ranges = ranges[measured]
    measured_tree = cKDTree(measured_xyz)
    ray_tree = cKDTree(measured_xyz / measured_ranges[:, None])
    patch_radius = float(options["patch_radius_m"])
    clearance = float(options["clearance_m"])
    # Keep the chosen distance through placement retries to avoid favoring easier near placements.
    target_range = rng.uniform(options["target_min_m"] + patch_radius, options["target_max_m"] - patch_radius)
    for _ in range(int(options["attempts"])):
        seed = xyz[rng.choice(smoke_ids)]
        ids = smoke_ids[np.linalg.norm(xyz[smoke_ids] - seed, axis=1) <= patch_radius]
        if len(ids) < minimum_points:
            continue
        patch = xyz[ids]
        center = patch.mean(axis=0)
        extent = float(np.linalg.norm(patch - center, axis=1).max())
        destinations = background_ids[ranges[background_ids] > target_range + extent + clearance]
        if not len(destinations):
            continue
        destination = int(rng.choice(destinations))
        direction = xyz[destination] / ranges[destination]
        cone = extent / target_range + float(options["ray_tolerance_rad"])
        hits = ray_tree.query_ball_point(direction, cone)
        # A supported surface behind the whole patch provides an observed free-space check.
        # Include ignored returns in the obstruction check, since they can be real objects.
        if len(hits) < minimum_points or np.min(measured_ranges[hits]) <= target_range + extent + clearance:
            continue
        moved = patch + direction * target_range - center
        moved_ranges = np.linalg.norm(moved, axis=1)
        if moved_ranges.min() < options["target_min_m"] or moved_ranges.max() > options["target_max_m"]:
            continue
        if np.any(measured_tree.query(moved, k=1)[0] < clearance):
            continue
        # Retain physical patch size and approximate its reduced angular footprint.
        retain_probability = np.minimum(1.0, np.square(ranges[ids] / moved_ranges))
        keep = rng.random(len(ids)) < retain_probability
        if np.count_nonzero(keep) < minimum_points:
            continue
        copied_ids = ids[keep]
        result = replace(
            frame,
            xyz=np.concatenate((frame.xyz, moved[keep].astype(np.float32))),
            intensity=np.concatenate((frame.intensity, frame.intensity[copied_ids])),
            label=np.concatenate((frame.label, np.ones(len(copied_ids), dtype=np.uint8))),
            point_offset_s=(None if frame.point_offset_s is None else
                            np.concatenate((frame.point_offset_s, frame.point_offset_s[copied_ids]))),
        )
        return result, len(copied_ids)
    return frame, 0


def _mask_far_context(frame: Frame, options: dict, rng: np.random.Generator) -> tuple[Frame, int]:
    if rng.random() >= float(options["probability"]):
        return frame, 0
    cutoff = rng.uniform(options["range_min_m"], options["range_max_m"])
    center = rng.uniform(-np.pi, np.pi)
    width = np.deg2rad(rng.uniform(options["width_min_deg"], options["width_max_deg"]))
    azimuth = np.arctan2(frame.xyz[:, 1], frame.xyz[:, 0])
    angle = np.arctan2(np.sin(azimuth - center), np.cos(azimuth - center))
    remove = (np.linalg.norm(frame.xyz, axis=1) > cutoff) & (np.abs(angle) <= width / 2)
    keep = ~remove
    return _subset(frame, keep), int(remove.sum())


def _subset(frame: Frame, keep: np.ndarray) -> Frame:
    offsets = None if frame.point_offset_s is None else frame.point_offset_s[keep]
    return replace(frame, xyz=frame.xyz[keep], intensity=frame.intensity[keep],
                   label=frame.label[keep], point_offset_s=offsets)


def smoke_donors(frames: Iterable[Frame], options: dict) -> list[Frame]:
    """Keep only near, labeled smoke from eligible source training frames in memory."""
    donors = []
    for frame in frames:
        if frame.source_domain != "car_ros2" or frame.condition != "smoke":
            continue
        ranges = np.linalg.norm(frame.xyz, axis=1)
        keep = (frame.label == 1) & (ranges > 0.3) & (ranges < options["target_min_m"])
        if keep.sum() >= options["minimum_points"]:
            donors.append(_subset(frame, keep))
    if not donors:
        raise ValueError("Cross-background mixing found no eligible car smoke in the training split")
    return donors


def _mix_background(frame: Frame, donors: list[Frame], options: dict, rng: np.random.Generator):
    # Each synthetic echo replaces one measured clean return on that same ray.
    # Use all measured ranges, including ignored points, to reject obstructions.
    ranges = np.linalg.norm(frame.xyz, axis=1)
    measured = np.flatnonzero(np.isfinite(ranges) & (ranges > 0))
    if not len(measured):
        return frame, 0
    rays = frame.xyz[measured] / ranges[measured, None]
    radius = options["patch_radius_m"]
    target = rng.uniform(options["target_min_m"] + radius, options["target_max_m"] - radius)
    candidates = np.flatnonzero((frame.label[measured] == 0) &
                                (ranges[measured] > target + options["clearance_m"]))
    if not len(candidates):
        return frame, 0
    tree = cKDTree(rays)
    tolerance = 2 * np.sin(options["ray_tolerance_rad"] / 2)
    for _ in range(options["attempts"]):
        donor = donors[rng.integers(len(donors))]
        seed = donor.xyz[rng.integers(len(donor.xyz))]
        patch = np.flatnonzero(np.linalg.norm(donor.xyz - seed, axis=1) <= radius)
        direction = rays[rng.choice(candidates)]
        moved = donor.xyz[patch] - seed + direction * target
        depths = np.linalg.norm(moved, axis=1)
        keep = rng.random(len(patch)) < np.minimum(1, (np.linalg.norm(donor.xyz[patch], axis=1) / depths)**2)
        if keep.sum() < options["minimum_points"]:
            continue
        patch, depths, moved = patch[keep], depths[keep], moved[keep]
        # Bound the patch's angular footprint including near-tangent rays.
        footprint = 2 * np.sin(np.arcsin(radius / target) / 2) + tolerance
        nearby = tree.query_ball_point(direction, footprint)
        if np.any(ranges[measured[nearby]] <= depths.max() + options["clearance_m"]):
            continue
        distance, matches = tree.query(moved / depths[:, None], distance_upper_bound=tolerance)
        # Nearest synthetic echo wins if several candidates land on one firing.
        order = np.argsort(depths)
        order = order[np.isfinite(distance[order])]
        ray, first = np.unique(matches[order], return_index=True)
        picked = order[first]
        valid = frame.label[measured[ray]] == 0
        ray, picked = ray[valid], picked[valid]
        if len(ray) < options["minimum_points"]:
            continue
        ids = measured[ray]
        xyz, intensity, labels = frame.xyz.copy(), frame.intensity.copy(), frame.label.copy()
        xyz[ids] = rays[ray] * depths[picked, None]
        intensity[ids] = donor.intensity[patch[picked]]
        labels[ids] = 1
        return replace(frame, xyz=xyz, intensity=intensity, label=labels), len(ids)
    return frame, 0


def augment_training_frame(frame: Frame, config: dict, rng: np.random.Generator,
                           donors: list[Frame] | None = None) -> tuple[Frame, dict]:
    counts = {"copied_smoke_points": 0, "masked_context_points": 0}
    if "intensity_jitter" in config:
        opts = config["intensity_jitter"]
        if rng.random() < opts["probability"]:
            gain = rng.uniform(opts["gain_min"], opts["gain_max"])
            offset = rng.uniform(-opts["offset"], opts["offset"])
            values = frame.intensity * gain + offset + rng.normal(0, opts["noise_std"], len(frame.intensity))
            frame = replace(frame, intensity=np.maximum(values, 0).astype(np.float32))
            counts["intensity_augmented_frames"] = 1
    if "point_thinning" in config:
        opts = config["point_thinning"]
        if rng.random() < opts["probability"]:
            fraction = rng.uniform(opts["min_fraction"], opts["max_fraction"])
            keep = rng.random(len(frame.label)) >= fraction
            counts["random_thinned_points"] = int((~keep).sum())
            frame = _subset(frame, keep)
    if "scan_rotation" in config:
        opts = config["scan_rotation"]
        if rng.random() < opts["probability"]:
            yaw, pitch, roll = [np.deg2rad(rng.uniform(-opts[k], opts[k])) for k in ("yaw_deg", "pitch_deg", "roll_deg")]
            cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
            rotation = np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr], [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr], [-sp, cp*sr, cp*cr]])
            frame = replace(frame, xyz=(frame.xyz @ rotation.T).astype(np.float32))
            counts["scan_rotated_frames"] = 1
    if "smoke_relocation" in config:
        frame, counts["copied_smoke_points"] = _copy_distant_smoke(frame, config["smoke_relocation"], rng)
    if "background_mask" in config:
        frame, counts["masked_context_points"] = _mask_far_context(frame, config["background_mask"], rng)
    if "cross_background" in config:
        options = config["cross_background"]
        counts["mix_attempted_frames"] = counts["mix_accepted_frames"] = counts["mix_points_ge5m"] = 0
        if frame.condition == "clean_control" and rng.random() < options["probability"]:
            if not donors:
                raise ValueError("Cross-background mixing requires training donors")
            counts["mix_attempted_frames"] = 1
            frame, copied = _mix_background(frame, donors, options, rng)
            counts["copied_smoke_points"] += copied
            counts["mix_accepted_frames"] = int(copied > 0)
            if copied:
                counts["mix_points_ge5m"] = int((np.linalg.norm(frame.xyz[frame.label == 1], axis=1) >= 5).sum())
    if "time_thinning" in config:
        options = config["time_thinning"]
        counts["thinned_points"] = 0
        if rng.random() < options["probability"]:
            times = frame.point_offset_s
            if times is None:
                raise ValueError("Time thinning requires acquisition offsets")
            if len(times) and np.ptp(times) > 0:
                width = np.ptp(times) * options["fraction"]
                start = rng.uniform(times.min(), times.max() - width)
                keep = (times < start) | (times >= start + width)
                counts["thinned_points"] = int((~keep).sum())
                frame = _subset(frame, keep)
    return frame, counts
