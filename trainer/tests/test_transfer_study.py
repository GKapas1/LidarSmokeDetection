from dataclasses import replace
import unittest

import numpy as np

from smoke_trainer.adapters import create_adapter
from smoke_trainer.augmentation import augment_training_frame, smoke_donors
from smoke_trainer.strata import TransferStrata
from smoke_trainer.train import _weak_clean_weights

from test_augmentation import SMOKE, scene


class TransferStudyTests(unittest.TestCase):
    def test_only_weak_supervised_clean_points_get_extra_weight(self):
        frame = replace(scene(), condition="clean_control", intensity=np.array([5, 6, 8, 2]),
                        label=np.array([0, 0, 1, 255], np.uint8))
        valid = frame.label != 255
        weights, count = _weak_clean_weights(frame, valid, 3)
        self.assertEqual(count, 1)
        np.testing.assert_allclose(weights, np.array([3, 1, 1]) / (5 / 3))
        self.assertEqual(_weak_clean_weights(frame, valid, 1), (None, 0))
        self.assertEqual(_weak_clean_weights(replace(frame, condition="smoke"), valid, 3), (None, 0))

    def test_geometry_adapter_is_invariant_to_reflectivity(self):
        frame = scene()
        adapter = create_adapter("geometry_context_voxel_points")
        changed = replace(frame, intensity=np.arange(len(frame.xyz), dtype=np.float32))
        config = {"voxel_size_m": 0.1}
        first, second = [adapter.prepare(f, config).features for f in (frame, changed)]
        np.testing.assert_array_equal(first, second)
        self.assertTrue((first[:, 3] == 0).all())

    def test_mixing_replaces_observed_rays_and_respects_ignored_obstructions(self):
        donor = scene()
        donors = smoke_donors([donor], SMOKE)
        for obstructed in (False, True):
            scan = scene(obstructed)
            kept = scan.label != 1
            clean = replace(scan, condition="clean_control", xyz=scan.xyz[kept], label=scan.label[kept],
                            intensity=scan.intensity[kept] + 20)
            options = {"cross_background": SMOKE}
            mixed, counts = augment_training_frame(clean, options, np.random.default_rng(42), donors)
            if obstructed:
                self.assertIs(clean, mixed)
                self.assertEqual(counts["mix_accepted_frames"], 0)
                continue
            changed = mixed.label == 1
            self.assertGreaterEqual(changed.sum(), SMOKE["minimum_points"])
            self.assertEqual(len(clean.xyz), len(mixed.xyz))
            self.assertEqual(changed.sum(), counts["mix_points_ge5m"])
            self.assertTrue((clean.label[changed] == 0).all())
            self.assertTrue((mixed.intensity[changed] == donor.intensity[0]).all())
            np.testing.assert_array_equal(clean.xyz[~changed], mixed.xyz[~changed])
            before, after = clean.xyz[changed], mixed.xyz[changed]
            old_depth = np.linalg.norm(before, axis=1)
            depth = np.linalg.norm(after, axis=1)
            self.assertTrue(((depth < old_depth) & (depth >= 5) & (depth <= 7)).all())
            np.testing.assert_allclose(before / old_depth[:, None], after / depth[:, None], atol=1e-6)

    def test_thinning_uses_acquisition_time_and_preserves_surviving_labels(self):
        frame = scene()
        times = np.random.default_rng(18).permutation(len(frame.xyz)).astype(np.float32)
        frame = replace(frame, point_offset_s=times)
        result, counts = augment_training_frame(frame, {"time_thinning": {"fraction": 0.1, "probability": 1}},
                                                np.random.default_rng(0))
        keep = np.isin(times, result.point_offset_s)
        removed = np.sort(times[~keep])
        self.assertGreater(len(removed), 0)
        np.testing.assert_array_equal(np.diff(removed), 1)
        self.assertEqual(len(removed), counts["thinned_points"])
        np.testing.assert_array_equal(result.xyz, frame.xyz[keep])
        np.testing.assert_array_equal(result.label, frame.label[keep])
        np.testing.assert_array_equal(result.intensity, frame.intensity[keep])

    def test_strata_boundaries_and_ignored_neighbor(self):
        frame = replace(scene(), xyz=np.array([[1, 0, 0], [1.01, 0, 0], [3, 0, 0],
                                               [5, 0, 0], [8, 0, 0]], dtype=np.float32),
                        intensity=np.array([5, 5, 6, 0, 6]), label=np.array([0, 255, 0, 1, 1], np.uint8))
        strata = TransferStrata(0.5)
        strata.update(frame, np.array([0.5, 1, 0.9, 0.2, 0.7]), np.ones(5, bool))
        report = strata.report()
        self.assertEqual(report["ge5m"]["recall"], 0.5)
        self.assertEqual(report["by_intensity"]["le5"]["false_positive_rate"], 1)
        self.assertEqual(report["by_range"]["3to5m"]["false_positive"], 1)
        cells = report["by_range_intensity_occupancy"]
        self.assertEqual(sum(row["points"] for row in cells), 4)
        self.assertEqual(sum(row["false_positive"] for row in cells if row["occupancy"] == "2to4"), 1)
