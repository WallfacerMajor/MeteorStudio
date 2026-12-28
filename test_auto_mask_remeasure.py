"""Numerical regressions for measured automatic mask profiles."""

from __future__ import annotations

import unittest
from dataclasses import replace

import cv2
import numpy as np

from meteor_composer_core import (
    Stroke, build_mask_crop, compose_meteor_sources, refine_auto_trail_support,
    normalized_auto_profile, strokes_for_composite_crop, transformed_mask_crop,
)


class AutomaticMaskProfileTests(unittest.TestCase):
    def test_profile_tracks_ridge_and_keeps_manual_group_corridor_unchanged(self):
        """Variable automatic support follows a curved bright ridge after warp."""
        height, width = 360, 640
        base = np.full((height, width, 3), 20, np.uint8)
        source = base.copy()
        for x in range(70, 570):
            y = int(115 + (x - 70) * .18)
            cv2.circle(source, (x, y), 1 if x < 285 else 3, (190, 205, 215), -1, cv2.LINE_AA)
        profile, mask_width, feather = refine_auto_trail_support(
            source, base, (28, 108), (612, 220), 1.0,
        )
        automatic = Stroke(
            [(28 / (width - 1), 108 / (height - 1)), (612 / (width - 1), 220 / (height - 1))],
            mask_width, feather, auto_score=90, auto_profile=profile,
        )
        rendered = build_mask_crop([automatic], width, height)
        self.assertIsNotNone(rendered)
        alpha, _box = rendered
        self.assertGreater(sum(bool(item[4]) for item in profile), 20)
        self.assertGreater(float(alpha.max()), .95)
        # A human grouped stroke deliberately ignores a stray profile and uses
        # exactly its legacy fixed-width mask.
        manual = Stroke(
            automatic.points, 22, 4, auto_score=None, feather_manual=True,
            group_id="human-group", auto_profile=profile,
        )
        legacy = Stroke(manual.points, 22, 4, auto_score=None, feather_manual=True,
                        group_id="human-group")
        manual_mask = build_mask_crop([manual], width, height)
        legacy_mask = build_mask_crop([legacy], width, height)
        self.assertIsNotNone(manual_mask)
        self.assertIsNotNone(legacy_mask)
        self.assertTrue(np.array_equal(manual_mask[0], legacy_mask[0]))
        automatic.offset_x, automatic.rotation, automatic.width_scale = 9.0, 6.0, 1.3
        self.assertIsNotNone(transformed_mask_crop(source, [automatic]))

    def test_profile_keeps_full_resolution_width_inside_composite_roi(self):
        """ROI compositing must not reinterpret full-frame profile units."""
        width, height = 960, 640
        stroke = Stroke(
            [(180 / (width - 1), 250 / (height - 1)),
             (770 / (width - 1), 330 / (height - 1))],
            12, 3, auto_score=93,
            # cross and half are normalized to min(960, 640), as persisted
            # by refine_auto_trail_support().
            auto_profile=[
                (step / 8, (-.0015 if step == 4 else .0010), .0065, .9, True)
                for step in range(9)
            ],
        )
        full = build_mask_crop([stroke], width, height)
        self.assertIsNotNone(full)
        full_alpha, _ = full
        cropped = strokes_for_composite_crop([stroke], width, height, True)
        self.assertIsNotNone(cropped)
        crop_strokes, (x0, y0, x1, y1) = cropped
        roi = build_mask_crop(crop_strokes, x1 - x0, y1 - y0)
        self.assertIsNotNone(roi)
        roi_alpha, _ = roi
        # A correct ROI conversion retains substantially the same measured
        # support.  Before the conversion it shrank by the ROI/full-frame
        # ratio and this assertion was below .2.
        full_coverage = float(np.count_nonzero(full_alpha > .05))
        roi_coverage = float(np.count_nonzero(roi_alpha > .05))
        self.assertGreater(roi_coverage / full_coverage, .72)

    def test_insufficient_profile_falls_back_to_complete_automatic_corridor(self):
        """A sparse saved profile must never reduce a meteor to a tiny dot."""
        stroke = Stroke(
            [(.1, .4), (.9, .4)], 14, 3, auto_score=88,
            auto_profile=[(.49, 0.0, .004, .8, True), (.51, 0.0, .004, .8, True)],
        )
        self.assertEqual(normalized_auto_profile(stroke), [])
        fallback = build_mask_crop([stroke], 600, 400)
        legacy = build_mask_crop([Stroke(stroke.points, 14, 3, auto_score=88)], 600, 400)
        self.assertIsNotNone(fallback)
        self.assertIsNotNone(legacy)
        self.assertEqual(fallback[1], legacy[1])
        self.assertTrue(np.array_equal(fallback[0], legacy[0]))

    def test_tiny_rendered_profile_rebuilds_unclipped_legacy_mask(self):
        """Area fallback must not be cropped to the profile's tiny bounds."""
        profile = [(step / 8, 0.0, .0002, .9, True) for step in range(9)]
        stroke = Stroke([(.1, .5), (.9, .5)], 18, 8, auto_score=92, auto_profile=profile)
        fallback = build_mask_crop([stroke], 800, 300)
        legacy = build_mask_crop([replace(stroke, auto_profile=None)], 800, 300)
        self.assertIsNotNone(fallback)
        self.assertIsNotNone(legacy)
        self.assertEqual(fallback[1], legacy[1])
        self.assertTrue(np.array_equal(fallback[0], legacy[0]))

    def test_profile_roi_preview_and_uint16_export_match_full_composite(self):
        """The measured profile has identical pixels in the ROI/export path."""
        height, width = 180, 420
        base = np.full((height, width, 3), 5000, np.uint16)
        source = base.copy()
        cv2.line(source, (55, 110), (364, 70), (32000, 36000, 41000), 3, cv2.LINE_AA)
        stroke = Stroke(
            [(55 / (width - 1), 110 / (height - 1)), (364 / (width - 1), 70 / (height - 1))],
            10, 2, auto_score=94,
            auto_profile=[(step / 8, 0.0, .011, .9, True) for step in range(9)],
        )
        settings = (False, False, 0, 0, "自然融合", True, 100, 0, True)
        full, full_mask = compose_meteor_sources(source, source, base, [stroke], *settings)
        cropped, (x0, y0, x1, y1) = strokes_for_composite_crop([stroke], width, height, True)
        local, local_mask = compose_meteor_sources(
            source[y0:y1, x0:x1], source[y0:y1, x0:x1], base[y0:y1, x0:x1], cropped, *settings,
        )
        rebuilt = base.copy()
        rebuilt[y0:y1, x0:x1] = local
        rebuilt_mask = np.zeros_like(full_mask)
        rebuilt_mask[y0:y1, x0:x1] = local_mask
        self.assertEqual(rebuilt.dtype, np.uint16)
        np.testing.assert_array_equal(rebuilt, full)
        np.testing.assert_allclose(rebuilt_mask, full_mask, atol=2e-3)


if __name__ == "__main__":
    unittest.main()
