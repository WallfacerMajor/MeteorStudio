import unittest

import numpy as np

import meteor_composer_core
import meteor_screening_core
from meteor_detection import (
    ML_FEATURE_NAMES,
    calibrate_secondary_candidate_scores,
    candidate_feature_vector,
    fixed_position_repeat_ids,
    prepare_ml_maps,
)


class MeteorDetectionModuleTests(unittest.TestCase):
    def test_fixed_repeat_sequence_index_handles_unordered_distant_tracks(self):
        tracks = [
            {"id": f"near-{sequence}", "sequence": sequence,
             "start": (.20, .30), "end": (.40, .30)}
            for sequence in (9, 7, 8)
        ]
        tracks.extend(
            {"id": f"far-{sequence}", "sequence": sequence,
             "start": (.20, .30), "end": (.40, .30)}
            for sequence in (30, 80)
        )
        self.assertEqual(
            fixed_position_repeat_ids(tracks),
            {"near-7", "near-8", "near-9"},
        )

    def test_screening_and_composite_use_shared_scoring_functions(self):
        for core in (meteor_composer_core, meteor_screening_core):
            self.assertIs(core.prepare_ml_maps, prepare_ml_maps)
            self.assertIs(core.candidate_feature_vector, candidate_feature_vector)
            self.assertIs(core.calibrate_secondary_candidate_scores, calibrate_secondary_candidate_scores)

    def test_feature_vector_shape_and_values_are_stable(self):
        base = np.full((96, 128, 3), 20, dtype=np.uint8)
        source = base.copy()
        for offset in range(35):
            source[30 + offset // 4, 35 + offset] = (160, 175, 210)
        features = candidate_feature_vector(
            prepare_ml_maps(source, base), (35, 30), (69, 38), 82.0
        )
        self.assertEqual(features.shape, (len(ML_FEATURE_NAMES),))
        self.assertTrue(np.all(np.isfinite(features)))
        self.assertAlmostEqual(float(features[0]), 0.82, places=5)

    def test_secondary_calibration_keeps_weak_candidate_available(self):
        candidates = [
            (88, (10, 20), (170, 20), 96.0),
            (91, (30, 40), (65, 40), 40.0),
        ]
        calibrated = calibrate_secondary_candidate_scores(candidates)
        self.assertEqual(calibrated[0][0], 92)
        self.assertEqual(calibrated[1][0], 49)

    def test_secondary_calibration_preserves_distant_independent_track(self):
        candidates = [
            (98, (100, 700), (340, 700), 100.0),
            (94, (650, 360), (690, 390), 40.0),
        ]
        calibrated = calibrate_secondary_candidate_scores(candidates)
        self.assertEqual(calibrated[1][0], 94)


if __name__ == "__main__":
    unittest.main()
