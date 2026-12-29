from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Protocol

import numpy as np
import torch

from .data import Frame, TemporalWindow
from .features import (
    FEATURE_NAMES,
    FeatureNormalizer,
    fit_feature_normalizer,
    voxelize_frame,
)


GLOBAL_POINT_FEATURE_NAMES = (
    "x_m",
    "y_m",
    "z_m",
    "range_m",
    "intensity",
)

VOXEL_POINT_FEATURE_NAMES = ("relative_x_m", "relative_y_m", "relative_z_m", "intensity", "voxel_index")


@dataclass(frozen=True)
class PreparedFrame:
    """Model-ready inputs plus the information needed for point-level supervision."""

    features: np.ndarray
    labels: np.ndarray
    valid: np.ndarray
    # Maps each original point to a model-output row. A negative value marks an
    # invalid original point whose placeholder logit will not be supervised.
    point_index: np.ndarray | None


@dataclass(frozen=True)
class PreparedTemporalWindow:
    """Prepared past-to-current inputs; labels and mappings belong to the target only."""

    frames: tuple[PreparedFrame, ...]
    window: TemporalWindow

    @property
    def target(self) -> PreparedFrame:
        return self.frames[-1]


class FrameAdapter(Protocol):
    name: str

    @property
    def feature_names(self) -> tuple[str, ...]: ...

    def fit_normalizer(
        self, frames: Iterable[Frame], data_config: dict
    ) -> FeatureNormalizer: ...

    def prepare(self, frame: Frame, data_config: dict) -> PreparedFrame: ...

    def expand_logits(
        self, unit_logits: torch.Tensor, prepared: PreparedFrame
    ) -> torch.Tensor: ...

    def augment_features(
        self,
        features: np.ndarray,
        training_config: dict,
        rng: np.random.Generator,
    ) -> np.ndarray: ...

    def preprocessing(self, data_config: dict) -> dict: ...


def _expand_point_logits(unit_logits: torch.Tensor, prepared: PreparedFrame) -> torch.Tensor:
    if prepared.point_index is None:
        return unit_logits
    index = torch.as_tensor(prepared.point_index, device=unit_logits.device)
    if torch.all(index >= 0):
        return unit_logits[index]
    expanded = unit_logits.new_zeros(len(index))
    valid = index >= 0
    expanded[valid] = unit_logits[index[valid]]
    return expanded


def _rotation_from_training_config(
    training_config: dict, rng: np.random.Generator
) -> np.ndarray | None:
    limits = np.asarray(
        [
            float(training_config.get("roll_augmentation_deg", 0.0)),
            float(training_config.get("pitch_augmentation_deg", 0.0)),
            float(training_config.get("yaw_augmentation_deg", 0.0)),
        ],
        dtype=np.float64,
    )
    if np.any(limits < 0):
        raise ValueError("rotation augmentation limits must be nonnegative")
    if not np.any(limits):
        return None
    roll, pitch, yaw = np.deg2rad(rng.uniform(-limits, limits))
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.asarray(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float32,
    )


def _rotate_features(features: np.ndarray, rotation: np.ndarray | None) -> np.ndarray:
    if rotation is None or not len(features):
        return features
    augmented = features.copy()
    augmented[:, :3] = features[:, :3] @ rotation.T
    return augmented


FINITE_POINTS = "finite_xyz_and_intensity"
MEASURED_POINTS = "finite_nonzero_xyz_and_intensity"


def _valid_points(xyz: np.ndarray, intensity: np.ndarray, data_config: dict) -> np.ndarray:
    policy = data_config.get("point_validity", FINITE_POINTS)
    valid = np.isfinite(xyz).all(axis=1) & np.isfinite(intensity)
    if policy == MEASURED_POINTS:
        valid &= np.any(xyz != 0, axis=1)
    elif policy != FINITE_POINTS:
        raise ValueError(f"unknown point_validity: {policy}")
    return valid


class LocalVoxelAdapter:
    """The original L1 voxel representation, exposed through the shared interface."""

    name = "local_voxel"

    @property
    def feature_names(self) -> tuple[str, ...]:
        return FEATURE_NAMES

    def fit_normalizer(
        self, frames: Iterable[Frame], data_config: dict
    ) -> FeatureNormalizer:
        return fit_feature_normalizer(
            (self.prepare(frame, data_config).features for frame in frames), self.feature_names,
        )

    def prepare(self, frame: Frame, data_config: dict) -> PreparedFrame:
        if data_config.get("point_validity", FINITE_POINTS) == FINITE_POINTS:
            voxelized = voxelize_frame(frame, float(data_config["voxel_size_m"]))
            valid = np.ones(len(voxelized.labels), dtype=bool)
            return PreparedFrame(voxelized.features, voxelized.labels, valid, voxelized.inverse)

        valid = _valid_points(frame.xyz, frame.intensity, data_config)
        measured = replace(frame, xyz=frame.xyz[valid], intensity=frame.intensity[valid],
                           label=frame.label[valid],
                           point_offset_s=None if frame.point_offset_s is None else frame.point_offset_s[valid])
        voxelized = voxelize_frame(measured, float(data_config["voxel_size_m"]))
        index = np.full(len(valid), -1, dtype=np.int64)
        index[valid] = voxelized.inverse
        return PreparedFrame(voxelized.features, frame.label, valid, index)

    def expand_logits(
        self, unit_logits: torch.Tensor, prepared: PreparedFrame
    ) -> torch.Tensor:
        return _expand_point_logits(unit_logits, prepared)

    def augment_features(
        self,
        features: np.ndarray,
        training_config: dict,
        rng: np.random.Generator,
    ) -> np.ndarray:
        return features

    def preprocessing(self, data_config: dict) -> dict:
        return {"voxel_size_m": float(data_config["voxel_size_m"]),
                "point_validity": data_config.get("point_validity", FINITE_POINTS)}


class VoxelPointAdapter:
    """Group points into fixed-size voxels, keeping only local geometry and intensity."""

    name = "voxel_points"

    @property
    def feature_names(self) -> tuple[str, ...]:
        return VOXEL_POINT_FEATURE_NAMES

    def fit_normalizer(self, frames: Iterable[Frame], data_config: dict) -> FeatureNormalizer:
        normalizer = fit_feature_normalizer(
            (self.prepare(frame, data_config).features for frame in frames), self.feature_names
        )
        mean, scale = normalizer.mean.copy(), normalizer.scale.copy()
        # The final column is a grouping key, not a model feature.
        mean[-1], scale[-1] = 0.0, 1.0
        return FeatureNormalizer(normalizer.feature_names, mean, scale, normalizer.count)

    def prepare(self, frame: Frame, data_config: dict) -> PreparedFrame:
        size = float(data_config["voxel_size_m"])
        if not np.isfinite(size) or size <= 0:
            raise ValueError("voxel_size_m must be finite and positive")
        xyz = np.asarray(frame.xyz, dtype=np.float32)
        intensity = np.asarray(frame.intensity, dtype=np.float32)
        labels = np.asarray(frame.label, dtype=np.uint8)
        if xyz.shape != (len(intensity), 3) or labels.shape != intensity.shape:
            raise ValueError("frame point arrays have incompatible shapes")
        valid = _valid_points(xyz, intensity, data_config)
        point_index = np.full(len(labels), -1, dtype=np.int64)
        point_index[valid] = np.arange(valid.sum(), dtype=np.int64)
        points = xyz[valid]
        if len(points):
            coordinates = np.floor((points.astype(np.float64) + np.asarray(data_config.get("voxel_grid_offset", (0, 0, 0)))) / size).astype(np.int64)
            _, inverse, counts = np.unique(coordinates, axis=0, return_inverse=True, return_counts=True)
            if len(counts) > 2**24:
                raise ValueError("too many voxels for float32 grouping indices")
            centroids = np.zeros((len(counts), 3), dtype=np.float64)
            np.add.at(centroids, inverse, points)
            centroids /= counts[:, None]
            features = np.column_stack((points - centroids[inverse], intensity[valid], inverse)).astype(np.float32)
        else:
            features = np.empty((0, len(self.feature_names)), dtype=np.float32)
        return PreparedFrame(features, labels, valid, point_index)

    def expand_logits(self, unit_logits: torch.Tensor, prepared: PreparedFrame) -> torch.Tensor:
        return _expand_point_logits(unit_logits, prepared)

    def augment_features(self, features: np.ndarray, training_config: dict, rng: np.random.Generator) -> np.ndarray:
        return _rotate_features(features, _rotation_from_training_config(training_config, rng))

    def preprocessing(self, data_config: dict) -> dict:
        return {
            "voxel_size_m": float(data_config["voxel_size_m"]),
            "point_validity": data_config.get("point_validity", FINITE_POINTS),
        }


class ContextVoxelAdapter(VoxelPointAdapter):
    """Local point features with integer grid coordinates for neighbor lookup."""

    name = "context_voxel_points"

    @property
    def feature_names(self) -> tuple[str, ...]:
        return VOXEL_POINT_FEATURE_NAMES[:4] + ("grid_x", "grid_y", "grid_z")

    def prepare(self, frame: Frame, data_config: dict) -> PreparedFrame:
        prepared = super().prepare(frame, data_config)
        coordinates = np.floor((frame.xyz[prepared.valid].astype(np.float64) + np.asarray(data_config.get("voxel_grid_offset", (0, 0, 0)))) / float(data_config["voxel_size_m"]))
        if np.any(np.abs(coordinates) > 2**24):
            raise ValueError("grid coordinates exceed exact float32 integer range")
        return replace(prepared, features=np.column_stack((prepared.features[:, :4], coordinates)).astype(np.float32))

    def fit_normalizer(self, frames: Iterable[Frame], data_config: dict) -> FeatureNormalizer:
        normalizer = fit_feature_normalizer(
            (self.prepare(frame, data_config).features for frame in frames), self.feature_names)
        mean, scale = normalizer.mean.copy(), normalizer.scale.copy()
        mean[4:], scale[4:] = 0.0, 1.0
        return FeatureNormalizer(normalizer.feature_names, mean, scale, normalizer.count)


class EnhancedContextAdapter(ContextVoxelAdapter):
    """Point-wise range and within-voxel statistics; only measured points are used."""

    extras: tuple[str, ...] = ()

    @property
    def feature_names(self) -> tuple[str, ...]:
        return VOXEL_POINT_FEATURE_NAMES[:4] + self.extras + ("grid_x", "grid_y", "grid_z")

    def prepare(self, frame: Frame, data_config: dict) -> PreparedFrame:
        base = super().prepare(frame, data_config)
        xyz = np.asarray(frame.xyz[base.valid], dtype=np.float64)
        intensity = np.asarray(frame.intensity[base.valid], dtype=np.float64)
        grid = base.features[:, -3:]
        if len(xyz):
            _, inverse, counts = np.unique(grid, axis=0, return_inverse=True, return_counts=True)
            means = np.bincount(inverse, weights=intensity) / counts
            computed = {"range_m": np.linalg.norm(xyz, axis=1),
                        "voxel_log_density": np.log1p(counts[inverse] / float(data_config["voxel_size_m"]) ** 3),
                        "voxel_intensity_contrast": intensity - means[inverse]}
            extra = np.column_stack([computed[key] for key in self.extras])
        else:
            extra = np.empty((0, len(self.extras)))
        return replace(base, features=np.column_stack((base.features[:, :4], extra, grid)).astype(np.float32))

    def fit_normalizer(self, frames: Iterable[Frame], data_config: dict) -> FeatureNormalizer:
        normalizer = fit_feature_normalizer((self.prepare(f, data_config).features for f in frames), self.feature_names)
        mean, scale = normalizer.mean.copy(), normalizer.scale.copy()
        mean[-3:], scale[-3:] = 0.0, 1.0
        return FeatureNormalizer(normalizer.feature_names, mean, scale, normalizer.count)


class RangeContextAdapter(EnhancedContextAdapter):
    name = "context_range"
    extras = ("range_m",)


class DensityContextAdapter(EnhancedContextAdapter):
    name = "context_density"
    extras = ("voxel_log_density",)


class ContrastContextAdapter(EnhancedContextAdapter):
    name = "context_contrast"
    extras = ("voxel_intensity_contrast",)


class AllContextAdapter(EnhancedContextAdapter):
    name = "context_all_features"
    extras = ("range_m", "voxel_log_density", "voxel_intensity_contrast")


class GeometryContextAdapter(ContextVoxelAdapter):
    """Keep the LP architecture identical while withholding reflectivity everywhere."""

    name = "geometry_context_voxel_points"
    feature_names = ("relative_x_m", "relative_y_m", "relative_z_m", "constant_zero",
                     "grid_x", "grid_y", "grid_z")

    def prepare(self, frame: Frame, data_config: dict) -> PreparedFrame:
        prepared = super().prepare(frame, data_config)
        prepared.features[:, 3] = 0.0
        return prepared


class GlobalPointAdapter:
    """Direct point features for a PointNet-style whole-scan model."""

    name = "global_points"

    @property
    def feature_names(self) -> tuple[str, ...]:
        return GLOBAL_POINT_FEATURE_NAMES

    def fit_normalizer(
        self, frames: Iterable[Frame], data_config: dict
    ) -> FeatureNormalizer:
        normalizer = fit_feature_normalizer(
            (self.prepare(frame, data_config).features for frame in frames),
            self.feature_names,
        )
        # XYZ remains centered at the sensor origin and uses one shared scale, so
        # rigid rotations commute with normalization during pose augmentation.
        mean = normalizer.mean.copy()
        scale = normalizer.scale.copy()
        mean[:3] = 0.0
        scale[:3] = float(np.max(scale[:3]))
        return FeatureNormalizer(
            feature_names=normalizer.feature_names,
            mean=mean,
            scale=scale,
            count=normalizer.count,
        )

    def prepare(self, frame: Frame, data_config: dict) -> PreparedFrame:
        xyz = np.asarray(frame.xyz, dtype=np.float32)
        intensity = np.asarray(frame.intensity, dtype=np.float32)
        labels = np.asarray(frame.label, dtype=np.uint8)
        if xyz.shape != (len(intensity), 3) or labels.shape != intensity.shape:
            raise ValueError("frame point arrays have incompatible shapes")
        valid = _valid_points(xyz, intensity, data_config)
        point_index = np.full(len(labels), -1, dtype=np.int64)
        point_index[valid] = np.arange(int(valid.sum()), dtype=np.int64)
        valid_xyz = xyz[valid]
        if len(valid_xyz):
            ranges = np.linalg.norm(valid_xyz.astype(np.float64), axis=1).astype(np.float32)
            features = np.column_stack((valid_xyz, ranges, intensity[valid])).astype(
                np.float32, copy=False
            )
        else:
            features = np.empty((0, len(self.feature_names)), dtype=np.float32)
        return PreparedFrame(
            features=features,
            labels=labels,
            valid=valid,
            point_index=point_index,
        )

    def expand_logits(
        self, unit_logits: torch.Tensor, prepared: PreparedFrame
    ) -> torch.Tensor:
        return _expand_point_logits(unit_logits, prepared)

    def augment_features(
        self,
        features: np.ndarray,
        training_config: dict,
        rng: np.random.Generator,
    ) -> np.ndarray:
        return _rotate_features(features, _rotation_from_training_config(training_config, rng))

    def preprocessing(self, data_config: dict) -> dict:
        return {
            "point_validity": data_config.get("point_validity", FINITE_POINTS),
            "xyz_normalization": "sensor_origin_shared_scale",
        }


class GlobalTemporalAdapter(GlobalPointAdapter):
    """G1 point preprocessing applied consistently to a bounded temporal window."""

    name = "global_temporal"
    is_temporal = True

    def prepare_window(self, window: TemporalWindow, data_config: dict) -> PreparedTemporalWindow:
        if not window.frames:
            raise ValueError("temporal window must not be empty")
        return PreparedTemporalWindow(
            frames=tuple(self.prepare(frame, data_config) for frame in window.frames),
            window=window,
        )

    def augment_window(
        self,
        prepared: PreparedTemporalWindow,
        training_config: dict,
        rng: np.random.Generator,
    ) -> PreparedTemporalWindow:
        # One physical rotation applies to the complete sequence, preserving its
        # real temporal changes instead of manufacturing scan-to-scan motion.
        rotation = _rotation_from_training_config(training_config, rng)
        return replace(
            prepared,
            frames=tuple(
                replace(frame, features=_rotate_features(frame.features, rotation))
                for frame in prepared.frames
            ),
        )

    def preprocessing(self, data_config: dict) -> dict:
        result = super().preprocessing(data_config)
        result.update(
            {
                "history_length": int(data_config["history_length"]),
                "maximum_time_gap_s": float(data_config["maximum_time_gap_s"]),
            }
        )
        return result


_ADAPTERS = {
    LocalVoxelAdapter.name: LocalVoxelAdapter,
    VoxelPointAdapter.name: VoxelPointAdapter,
    ContextVoxelAdapter.name: ContextVoxelAdapter,
    GeometryContextAdapter.name: GeometryContextAdapter,
    RangeContextAdapter.name: RangeContextAdapter,
    DensityContextAdapter.name: DensityContextAdapter,
    ContrastContextAdapter.name: ContrastContextAdapter,
    AllContextAdapter.name: AllContextAdapter,
    GlobalPointAdapter.name: GlobalPointAdapter,
    GlobalTemporalAdapter.name: GlobalTemporalAdapter,
}
_LEGACY_MODEL_ADAPTERS = {"local_mlp": LocalVoxelAdapter.name}


def create_adapter(name: str) -> FrameAdapter:
    try:
        return _ADAPTERS[name]()
    except KeyError as error:
        choices = ", ".join(sorted(_ADAPTERS))
        raise ValueError(f"unknown frame adapter: {name}; expected one of {choices}") from error


def adapter_name_for_model(model_config: dict) -> str:
    configured = model_config.get("adapter")
    if configured is not None:
        return str(configured)
    try:
        return _LEGACY_MODEL_ADAPTERS[str(model_config["name"])]
    except KeyError as error:
        raise ValueError(
            "model configuration must name a frame adapter"
        ) from error


def create_adapter_for_model(model_config: dict) -> FrameAdapter:
    return create_adapter(adapter_name_for_model(model_config))
