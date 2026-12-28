"""Read-only exposure adjustment and precise shared mask feathering."""

import unittest
from dataclasses import replace

import numpy as np

from meteor_composite_workflow_core import meteor_object_count
from meteor_composer_core import (
    Stroke, adjust_composite_base_exposure, auto_optimized_stroke,
    transformed_object_crop,
)


class CompositeExposureAndMaskTests(unittest.TestCase):
    def test_zero_exposure_shares_the_input_without_changing_it(self):
        composite = np.full((32, 48, 3), 91, np.uint8)
        base = np.full_like(composite, 40)
        shown = adjust_composite_base_exposure(composite, base, 0.0)
        self.assertIs(shown, composite)
        self.assertTrue(np.all(base == 40))
        changed = adjust_composite_base_exposure(composite, base, 0.5)
        self.assertIsNot(changed, composite)
        self.assertTrue(np.all(composite == 91))
        self.assertTrue(np.all(base == 40))

    def test_measured_and_manual_feather_survive_optimization_and_choke_narrows_alpha(self):
        painted = Stroke([(80 / 255, 128 / 255), (170 / 255, 128 / 255)], 47, 3)
        candidate = replace(painted, auto_score=90)
        manual = replace(candidate, feather_manual=True)
        self.assertEqual(auto_optimized_stroke(painted).feather, 18)
        self.assertEqual(auto_optimized_stroke(candidate).feather, 6)
        self.assertEqual(auto_optimized_stroke(manual).feather, 3)
        self.assertEqual((painted.feather, candidate.feather), (3, 3))
        source = np.zeros((256, 256, 3), np.uint8)
        original = transformed_object_crop(source, manual)
        manual.mask_choke = 50
        narrowed = transformed_object_crop(source, manual)
        self.assertIsNotNone(original)
        self.assertIsNotNone(narrowed)
        self.assertLess(int(np.count_nonzero(narrowed[1] > 0.05)),
                        int(np.count_nonzero(original[1] > 0.05)) * 0.6)

    def test_workflow_counts_connected_brushes_as_one_meteor(self):
        marks = {
            "A": [Stroke([(0.1, 0.1)], 8, 3, group_id="one"),
                  Stroke([(0.2, 0.2)], 8, 3, group_id="one"),
                  Stroke([(0.8, 0.8)], 8, 3)],
            "B": [Stroke([(0.4, 0.4)], 8, 3, group_id="one")],
        }
        self.assertEqual(meteor_object_count(marks, {"A": None, "B": None}), 3)
        self.assertEqual(meteor_object_count(marks, {"A": None}), 2)


if __name__ == "__main__":
    unittest.main()
