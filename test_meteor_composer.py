import unittest
import tempfile
import json
from pathlib import Path

import numpy as np
import cv2
import tifffile

from meteor_composer_core import (
    Stroke, content_distance_map, line_inside_valid_content,
    normalize_lsd_lines, compose_meteor_objects,
    compose_meteor_sources,
    remove_local_background_cast, annotate_meteor_sources, meteor_mask_boxes,
    meteor_source_annotations, stroke_is_transformed, reset_stroke_geometry,
    adjust_composite_base_exposure,
    analyze_meteor_blend_parameters,
    active_stroke_keys,
    calibrate_secondary_candidate_scores, merge_collinear_candidates,
    transformed_mask_crop, transformed_stroke_points, stroke_for_image_crop,
    strokes_for_composite_crop,
    estimate_trail_mask_geometry,
    auto_optimized_stroke, build_mask_crop,
    to_uint16, place_source_on_canvas,
    alignment_tracks_to_strokes, export_composite_layers, select_candidate_strokes,
)


class AlignmentTrackImportTests(unittest.TestCase):
    def test_confirmed_alignment_track_becomes_locked_stroke(self):
        strokes = alignment_tracks_to_strokes([{
            "aligned_start_normalized": [0.2, 0.3],
            "aligned_end_normalized": [0.7, 0.6],
            "score": 93,
        }], 7952, 5304)
        self.assertEqual(len(strokes), 1)
        self.assertTrue(strokes[0].locked)
        self.assertEqual(strokes[0].auto_score, 93)
        self.assertEqual(strokes[0].source_mode, "aligned")
        self.assertGreater(strokes[0].width, 12)
        self.assertEqual(strokes[0].star_removal, 40)


class SourceCanvasPlacementTests(unittest.TestCase):
    def test_larger_panorama_centers_original_without_stretching(self):
        source = np.arange(4 * 6 * 3, dtype=np.uint16).reshape(4, 6, 3)
        placed = place_source_on_canvas(source, 8, 12)
        self.assertEqual(placed.shape, (8, 12, 3))
        np.testing.assert_array_equal(placed[2:6, 3:9], source)
        self.assertFalse(np.any(placed[:2]))

    def test_smaller_canvas_scales_source_to_fit(self):
        source = np.full((8, 16, 3), 4000, dtype=np.uint16)
        placed = place_source_on_canvas(source, 6, 6)
        self.assertEqual(placed.shape, (6, 6, 3))
        self.assertTrue(np.any(placed))

class FloatTiffDisplayTests(unittest.TestCase):
    def test_normalized_float_uses_linear_to_srgb_transfer(self):
        image = np.full((2, 2, 3), 0.05, dtype=np.float32)
        converted = to_uint16(image)
        self.assertGreater(int(converted[0, 0, 0]), 15000)
        self.assertLess(int(converted[0, 0, 0]), 17000)

    def test_integer_tiff_values_are_not_regamma_encoded(self):
        image = np.full((2, 2, 3), 12345, dtype=np.uint16)
        np.testing.assert_array_equal(to_uint16(image), image)


class FullResolutionPreviewTests(unittest.TestCase):
    def test_real_project_8k_stroke_keeps_a_small_export_roi(self):
        width, height = 7952, 5304
        stroke = Stroke(
            [(3950 / (width - 1), 2630 / (height - 1)),
             (4000 / (width - 1), 2660 / (height - 1))],
            18, 10,
        )
        cropped_strokes, (x0, y0, x1, y1) = strokes_for_composite_crop(
            [stroke], width, height, True
        )
        self.assertEqual(len(cropped_strokes), 1)
        self.assertLessEqual(x1 - x0, 320)
        self.assertLessEqual(y1 - y0, 260)
        self.assertLess((x1 - x0) * (y1 - y0), width * height // 500)

    def test_transformed_mask_is_limited_to_affected_crop(self):
        source = np.zeros((600, 900, 3), dtype=np.uint8)
        stroke = Stroke([(0.3, 0.4), (0.55, 0.5)], 20, 8, rotation=12, offset_x=30)
        built = transformed_mask_crop(source, [stroke])
        self.assertIsNotNone(built)
        mask, box = built
        self.assertLess(mask.size, source.shape[0] * source.shape[1] // 3)
        self.assertGreater(float(mask.max()), 0.5)
        self.assertGreater(box[2], box[0])

    def test_crop_geometry_keeps_pixel_position(self):
        stroke = Stroke([(0.25, 0.4), (0.75, 0.6)], 18, 6, offset_x=12, rotation=7)
        cropped = stroke_for_image_crop(stroke, 1001, 801, 100, 80, 701, 601)
        full_points = np.asarray(transformed_stroke_points(stroke, 1001, 801))
        crop_points = np.asarray(transformed_stroke_points(cropped, 701, 601))
        full_pixels = full_points * np.asarray((1000, 800))
        crop_pixels = crop_points * np.asarray((700, 600)) + np.asarray((100, 80))
        np.testing.assert_allclose(full_pixels, crop_pixels, atol=1e-3)

    def test_roi_composite_matches_full_frame_for_transformed_meteor(self):
        base = np.full((160, 240, 3), 18, dtype=np.uint8)
        source = base.copy()
        cv2.line(source, (50, 90), (125, 60), (220, 235, 250), 5, cv2.LINE_AA)
        stroke = Stroke(
            [(50 / 239, 90 / 159), (125 / 239, 60 / 159)],
            18, 7, offset_x=34, offset_y=-12, rotation=9, length_scale=1.12,
        )
        full, full_mask = compose_meteor_sources(
            source, source, base, [stroke], False, False, 0, 0,
            "自然融合", True, 100, 70, True,
        )
        cropped_strokes, (x0, y0, x1, y1) = strokes_for_composite_crop(
            [stroke], 240, 160, True
        )
        crop_result, crop_mask = compose_meteor_sources(
            source[y0:y1, x0:x1], source[y0:y1, x0:x1],
            base[y0:y1, x0:x1], cropped_strokes,
            False, False, 0, 0, "自然融合", True, 100, 70, True,
        )
        rebuilt = base.copy()
        rebuilt[y0:y1, x0:x1] = crop_result
        rebuilt_mask = np.zeros_like(full_mask)
        rebuilt_mask[y0:y1, x0:x1] = crop_mask
        np.testing.assert_array_equal(rebuilt, full)
        np.testing.assert_allclose(rebuilt_mask, full_mask, atol=2e-3)


class NormalizeLsdLinesTests(unittest.TestCase):
    def test_accepts_opencv_nested_shape(self):
        lines = np.array([[[1, 2, 3, 4]], [[5, 6, 7, 8]]], dtype=np.float32)
        result = normalize_lsd_lines(lines)
        self.assertEqual(result.shape, (2, 4))
        np.testing.assert_array_equal(result[1], [5, 6, 7, 8])

    def test_accepts_flat_line_shape(self):
        lines = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.float32)
        result = normalize_lsd_lines(lines)
        self.assertEqual(result.shape, (2, 4))

    def test_accepts_single_flat_line(self):
        result = normalize_lsd_lines(np.array([1, 2, 3, 4], dtype=np.float32))
        self.assertEqual(result.shape, (1, 4))

    def test_none_is_empty(self):
        self.assertEqual(normalize_lsd_lines(None).shape, (0, 4))


class ProjectionBoundaryTests(unittest.TestCase):
    def test_rejects_line_on_black_projection_edge(self):
        image = np.zeros((200, 300, 3), dtype=np.uint8)
        image[20:180, 60:260] = 35
        distance = content_distance_map(image)
        self.assertFalse(line_inside_valid_content(distance, (61, 35), (61, 150)))

    def test_keeps_line_inside_real_image_content(self):
        image = np.zeros((200, 300, 3), dtype=np.uint8)
        image[20:180, 60:260] = 35
        distance = content_distance_map(image)
        self.assertTrue(line_inside_valid_content(distance, (120, 70), (210, 110)))


class MeteorFragmentMergeTests(unittest.TestCase):
    @staticmethod
    def candidate(start, end, score=100):
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = float(np.hypot(dx, dy))
        angle = float(np.arctan2(dy, dx))
        midpoint = ((start[0] + end[0]) * 0.5, (start[1] + end[1]) * 0.5)
        return score, length, angle, midpoint, start, end

    def test_three_fragments_of_one_meteor_become_one_candidate(self):
        candidates = [
            self.candidate((100, 100), (160, 130), 90),
            self.candidate((168, 134), (225, 162), 82),
            self.candidate((234, 167), (292, 196), 75),
        ]
        merged = merge_collinear_candidates(candidates)
        self.assertEqual(len(merged), 1)
        self.assertGreater(merged[0][1], 205)

    def test_parallel_separate_meteors_remain_independent(self):
        candidates = [
            self.candidate((100, 100), (190, 145)),
            self.candidate((105, 135), (195, 180)),
        ]
        self.assertEqual(len(merge_collinear_candidates(candidates)), 2)

    def test_dsc08083_weak_gaps_become_one_candidate(self):
        # Real detector output saved for DSC08083 before the regression fix.
        candidates = [
            self.candidate((1158, 192), (1167, 165), 66),
            self.candidate((1134, 260), (1146, 223), 100),
            self.candidate((1177, 136), (1186, 112), 60),
        ]
        merged = merge_collinear_candidates(candidates)
        self.assertEqual(len(merged), 1)
        self.assertGreater(merged[0][1], 150)

    def test_distant_collinear_meteors_remain_independent(self):
        candidates = [
            self.candidate((100, 100), (130, 100)),
            self.candidate((230, 100), (260, 100)),
        ]
        self.assertEqual(len(merge_collinear_candidates(candidates)), 2)

    def test_short_weak_residual_does_not_outrank_obvious_meteor(self):
        calibrated = calibrate_secondary_candidate_scores([
            (64, (1135, 261), (1184, 108), 100.0),
            (76, (1053, 224), (1055, 183), 47.0),
        ])
        self.assertEqual(calibrated[0][0], 64)
        self.assertEqual(calibrated[1][0], 49)


class ActiveCompositeSourceTests(unittest.TestCase):
    def test_inactive_sources_do_not_enter_current_export_batch(self):
        current = "C:/new_batch/DSC06569.tif"
        stale = "C:/old_batch/DSC04890.tif"
        strokes = {
            current: [Stroke([(0.1, 0.2), (0.8, 0.7)], 20, 8)],
            stale: [Stroke([(0.2, 0.3), (0.7, 0.6)], 20, 8)],
        }
        pairs = {current: Path("C:/bases/current.tif")}
        self.assertEqual(active_stroke_keys(strokes, pairs), [current])

class MeteorBrightnessTests(unittest.TestCase):
    def test_intelligent_mask_width_measures_cross_section_not_trail_length(self):
        base = np.full((220, 420, 3), 24, dtype=np.uint8)
        thin = base.copy()
        thick = base.copy()
        cv2.line(thin, (40, 112), (380, 98), (220, 230, 245), 3, cv2.LINE_AA)
        cv2.line(thick, (40, 112), (380, 98), (220, 230, 245), 13, cv2.LINE_AA)
        thin_width, thin_feather = estimate_trail_mask_geometry(
            thin, base, (45, 112), (375, 98), 1.0
        )
        thick_width, thick_feather = estimate_trail_mask_geometry(
            thick, base, (45, 112), (375, 98), 1.0
        )
        self.assertGreater(thick_width, thin_width + 4)
        self.assertGreaterEqual(thick_feather, thin_feather)
        self.assertLessEqual(thin_width, 16)

    def test_long_thin_trail_does_not_get_length_proportional_width(self):
        base = np.full((220, 520, 3), 20, dtype=np.uint8)
        source = base.copy()
        cv2.line(source, (20, 110), (500, 103), (230, 235, 245), 3, cv2.LINE_AA)
        width, feather = estimate_trail_mask_geometry(
            source, base, (25, 110), (495, 103), 1.0
        )
        self.assertLessEqual(width, 16)
        self.assertLessEqual(feather, 9)

    def test_detected_mask_visible_width_tracks_measured_fwhm_without_reexpansion(self):
        base = np.full((220, 420, 3), 20, dtype=np.uint8)
        source = base.copy()
        cv2.line(source, (35, 112), (385, 100), (225, 235, 245), 13, cv2.LINE_AA)
        width, feather = estimate_trail_mask_geometry(
            source, base, (40, 112), (380, 100), 1.0
        )
        detected = Stroke(
            [(40 / 419, 112 / 219), (380 / 419, 100 / 219)], width, feather,
            auto_score=90, auto_feather=feather,
        )
        effective = auto_optimized_stroke(detected)
        self.assertLessEqual(effective.feather, round(effective.width * .23))
        built = build_mask_crop([effective], 420, 220)
        self.assertIsNotNone(built)
        alpha, (x0, y0, _x1, _y1) = built
        # At the central cross section, alpha>5% should cover the measured
        # signal plus a restrained smooth edge, not the old broad band.
        direction = np.asarray((380 - 40, 100 - 112), dtype=np.float32)
        direction /= np.linalg.norm(direction)
        normal = np.asarray((-direction[1], direction[0]))
        center = np.asarray((210, 106), dtype=np.float32)
        transverse = []
        for offset in range(-40, 41):
            x, y = np.rint(center + normal * offset).astype(int)
            if x0 <= x < x0 + alpha.shape[1] and y0 <= y < y0 + alpha.shape[0]:
                transverse.append(alpha[y - y0, x - x0])
        visible_width = int((np.asarray(transverse) > .05).sum())
        # OpenCV AA width=13 has a source FWHM around 13px here.
        self.assertGreaterEqual(visible_width, 18)
        self.assertLessEqual(visible_width, 33)

    def test_per_meteor_analyzer_derives_full_resolution_parameters(self):
        base = np.full((180, 320, 3), (7000, 8200, 9800), dtype=np.uint16)
        source = base.copy()
        source[55:125, 35:285] = np.clip(
            source[55:125, 35:285].astype(np.int32) + np.asarray((900, 180, 1100)),
            0, 65535,
        ).astype(np.uint16)
        cv2.line(source, (55, 105), (265, 75), (51000, 55000, 61000), 7, cv2.LINE_AA)
        stroke = Stroke([(45 / 319, 108 / 179), (275 / 319, 72 / 179)], 24, 0)
        conservative = analyze_meteor_blend_parameters(source, base, stroke, "保守")
        strong = analyze_meteor_blend_parameters(source, base, stroke, "强力")
        self.assertEqual(conservative["strength"], "保守")
        self.assertEqual(strong["strength"], "强力")
        self.assertGreaterEqual(strong["feather"], conservative["feather"])
        self.assertGreaterEqual(strong["cleanup"], conservative["cleanup"])
        self.assertGreater(strong["black_point"], 0)
        self.assertGreater(strong["snr"], 3)

    def test_manual_black_point_changes_16_bit_composite_without_auto_optimization(self):
        from dataclasses import replace
        base = np.full((96, 180, 3), 5000, dtype=np.uint16)
        source = np.clip(base.astype(np.int32) + 900, 0, 65535).astype(np.uint16)
        cv2.line(source, (25, 51), (150, 43), (40000, 43000, 47000), 5, cv2.LINE_AA)
        stroke = Stroke([(25 / 179, 51 / 95), (150 / 179, 43 / 95)], 22, 5)
        low, _ = compose_meteor_objects(
            source, base, [replace(stroke, black_point_override=0.0)],
            False, False, 0, 0, "滤色", True, 100, 0, False,
        )
        high, _ = compose_meteor_objects(
            source, base, [replace(stroke, black_point_override=8.0)],
            False, False, 0, 0, "滤色", True, 100, 0, False,
        )
        self.assertEqual(low.dtype, np.uint16)
        self.assertGreater(np.count_nonzero(low != high), 100)
        self.assertGreater(np.sum(low.astype(np.int64)), np.sum(high.astype(np.int64)))

    def test_automatic_object_blend_reduces_hard_edge_residual(self):
        base = np.full((110, 200, 3), (32, 38, 48), dtype=np.uint8)
        source = base.copy()
        source[35:76, 22:178] = np.clip(
            source[35:76, 22:178].astype(np.int16) + np.asarray((8, 2, 10)), 0, 255
        ).astype(np.uint8)
        cv2.line(source, (38, 57), (162, 53), (205, 220, 238), 4, cv2.LINE_AA)
        stroke = Stroke([(30 / 199, 58 / 109), (170 / 199, 52 / 109)], 28, 0)
        plain, _ = compose_meteor_objects(
            source, base, [stroke], False, False, 15, 25,
            "自然融合", True, 100, 0, False,
        )
        optimized, _ = compose_meteor_objects(
            source, base, [stroke], False, False, 15, 25,
            "自然融合", True, 100, 0, True,
        )
        sky = np.s_[39:46, 75:125]
        plain_error = np.abs(plain[sky].astype(np.int16) - base[sky].astype(np.int16)).max()
        optimized_error = np.abs(optimized[sky].astype(np.int16) - base[sky].astype(np.int16)).max()
        self.assertLess(optimized_error, plain_error)
        self.assertGreater(int(optimized[51:61, 85:115].max()), 170)

    def test_base_exposure_preserves_meteor_signal(self):
        base = np.full((40, 60, 3), 20, dtype=np.uint8)
        composite = base.copy()
        composite[18:22, 20:40] = 100
        adjusted = adjust_composite_base_exposure(composite, base, 1.0)
        self.assertEqual(int(adjusted[0, 0, 0]), 40)
        self.assertEqual(int(adjusted[20, 30, 0] - adjusted[0, 0, 0]), 80)

    def test_highlight_preservation_compensates_feather_loss(self):
        base = np.full((120, 180, 3), 20, dtype=np.uint8)
        source = base.copy()
        cv2.line(source, (35, 70), (145, 45), (190, 205, 220), 3, cv2.LINE_AA)
        stroke = Stroke([(35 / 179, 70 / 119), (145 / 179, 45 / 119)], 4, 22)
        plain, _ = compose_meteor_objects(
            source, base, [stroke], False, False, 15, 25, "自然融合", False, 100
        )
        preserved, _ = compose_meteor_objects(
            source, base, [stroke], False, False, 15, 25, "自然融合", True, 100
        )
        plain_signal = int(np.maximum(plain.astype(np.int16) - base, 0).sum())
        preserved_signal = int(np.maximum(preserved.astype(np.int16) - base, 0).sum())
        self.assertGreater(preserved_signal, plain_signal)

    def test_brightness_gain_changes_only_positive_signal(self):
        base = np.full((80, 120, 3), 40, dtype=np.uint8)
        source = base.copy()
        source[35:42, 25:95] = 140
        stroke = Stroke([(25 / 119, 38 / 79), (95 / 119, 38 / 79)], 10, 4)
        normal, _ = compose_meteor_objects(
            source, base, [stroke], False, False, 15, 25, "自然融合", True, 100
        )
        boosted, _ = compose_meteor_objects(
            source, base, [stroke], False, False, 15, 25, "自然融合", True, 150
        )
        self.assertGreater(int(boosted.max()), int(normal.max()))
        self.assertTrue(np.array_equal(boosted[0, 0], base[0, 0]))

    def test_background_cleanup_removes_colored_halo(self):
        base = np.full((100, 180, 3), (35, 40, 50), dtype=np.uint8)
        source = np.clip(base.astype(np.int16) + np.asarray((28, 4, 18)), 0, 255).astype(np.uint8)
        cv2.line(source, (35, 52), (145, 52), (210, 220, 235), 4, cv2.LINE_AA)
        stroke = Stroke([(35 / 179, 52 / 99), (145 / 179, 52 / 99)], 7, 22)
        alpha = np.zeros(base.shape[:2], dtype=np.float32)
        cv2.line(alpha, (35, 52), (145, 52), 1.0, 7, cv2.LINE_AA)
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=8, sigmaY=8)
        cleaned = remove_local_background_cast(source, base, alpha, 100)
        sky = (alpha > 0.01) & (alpha < 0.15) & (np.abs(np.indices(alpha.shape)[0] - 52) > 8)
        plain_error = np.abs(source.astype(np.int16) - base.astype(np.int16))[sky].mean()
        cleaned_error = np.abs(cleaned - base.astype(np.float32))[sky].mean()
        self.assertLess(cleaned_error, plain_error * 0.45)

    def test_auto_optimize_falls_back_before_erasing_moved_meteor(self):
        height, width = 400, 600
        yy, xx = np.mgrid[:height, :width]
        base = np.empty((height, width, 3), dtype=np.uint16)
        for channel, level in enumerate((2600, 3000, 3800)):
            base[..., channel] = np.clip(level + xx * 3 + yy * 2, 0, 65535)
        source = np.clip(
            base.astype(np.int32)
            + np.stack((xx * 5 + 900, yy * 3 + 500, xx * 2 + yy * 2 + 700), axis=2),
            0, 65535,
        ).astype(np.uint16)
        cv2.line(source, (390, 38), (430, 2), (42000, 47000, 55000), 4, cv2.LINE_AA)
        stroke = Stroke(
            [(390 / (width - 1), 38 / (height - 1)),
             (430 / (width - 1), 2 / (height - 1))],
            22, 18, offset_x=55, offset_y=100, rotation=-12,
            auto_cleanup=80, auto_black_point=1.252,
            auto_brightness=100.7, auto_feather=20,
        )
        result, mask = compose_meteor_objects(
            source, base, [stroke], True, True, 15, 100,
            "自然融合", True, 100, 88, True,
        )
        positive = np.maximum(result.astype(np.float32) - base, 0.0).mean(axis=2)
        active = (positive > 64.0) & (mask > 0.001)
        self.assertGreater(int(active.sum()), 100)
        self.assertGreater(float(positive.max()), 10000.0)

    def test_levels_style_cleanup_rejects_weak_colored_blocks(self):
        base = np.full((110, 200, 3), (32, 38, 48), dtype=np.uint8)
        source = base.copy()
        # Simulate the faint coloured rectangle left by an aligned source layer.
        source[38:73, 25:176] = np.clip(
            source[38:73, 25:176].astype(np.int16) + np.asarray((7, 1, 9)),
            0, 255,
        ).astype(np.uint8)
        cv2.line(source, (40, 56), (160, 56), (205, 220, 238), 4, cv2.LINE_AA)
        stroke = Stroke([(30 / 199, 56 / 109), (170 / 199, 56 / 109)], 28, 12)
        result, _mask = compose_meteor_objects(
            source, base, [stroke], False, False, 15, 25,
            "自然融合", True, 100, 85,
        )
        weak_block_error = np.abs(
            result[42:48, 70:130].astype(np.int16)
            - base[42:48, 70:130].astype(np.int16)
        )
        self.assertLessEqual(int(weak_block_error.max()), 1)
        self.assertGreater(int(result[54:59, 90:110].max()), 170)

    def test_default_cleanup_hides_dark_sky_block(self):
        base = np.full((110, 200, 3), (32, 38, 48), dtype=np.uint8)
        source = base.copy()
        source[38:73, 25:176] = np.clip(
            source[38:73, 25:176].astype(np.int16) + np.asarray((7, 1, 9)), 0, 255
        ).astype(np.uint8)
        cv2.line(source, (40, 56), (160, 56), (205, 220, 238), 4, cv2.LINE_AA)
        stroke = Stroke([(30 / 199, 56 / 109), (170 / 199, 56 / 109)], 28, 12)
        result, _mask = compose_meteor_objects(
            source, base, [stroke], False, False, 15, 25,
            "自然融合", True, 100, 70,
        )
        weak_block_error = np.abs(
            result[42:48, 70:130].astype(np.int16) - base[42:48, 70:130].astype(np.int16)
        )
        self.assertLessEqual(int(weak_block_error.max()), 1)
        self.assertGreater(int(result[54:59, 90:110].max()), 170)

    def test_cleanup_preserves_continuous_faint_tail_beyond_bright_core(self):
        base = np.full((120, 260, 3), (28, 34, 43), dtype=np.uint8)
        source = base.copy()
        # A broad manual mask surrounds one meteor whose two faint tapered ends
        # sit well below the seed threshold used to find its bright core.
        cv2.line(source, (28, 61), (88, 59), (39, 47, 57), 3, cv2.LINE_AA)
        cv2.line(source, (86, 59), (174, 56), (205, 220, 238), 4, cv2.LINE_AA)
        cv2.line(source, (172, 56), (232, 54), (39, 47, 57), 3, cv2.LINE_AA)
        # This similarly faint residual is inside the painted area but is not
        # continuous with the meteor direction, so it must still be rejected.
        source[77:84, 104:156] = np.clip(
            source[77:84, 104:156].astype(np.int16) + np.asarray((8, 2, 10)),
            0, 255,
        ).astype(np.uint8)
        stroke = Stroke([(22 / 259, 62 / 119), (238 / 259, 53 / 119)], 34, 12)
        result, _mask = compose_meteor_objects(
            source, base, [stroke], False, False, 15, 25,
            "自然融合", True, 100, 88, True,
        )
        residual = np.maximum(result.astype(np.int16) - base.astype(np.int16), 0)
        self.assertGreater(int(residual[57:64, 36:72].max()), 2)
        self.assertGreater(int(residual[51:59, 192:224].max()), 2)
        self.assertLessEqual(int(residual[78:83, 112:148].max()), 1)

    def test_two_meteors_can_use_different_brightness(self):
        base = np.full((100, 180, 3), 20, dtype=np.uint8)
        source = base.copy()
        cv2.line(source, (25, 28), (75, 28), (150, 150, 150), 5, cv2.LINE_AA)
        cv2.line(source, (105, 70), (155, 70), (150, 150, 150), 5, cv2.LINE_AA)
        dim = Stroke([(25 / 179, 28 / 99), (75 / 179, 28 / 99)], 10, 4, brightness_override=60)
        bright = Stroke([(105 / 179, 70 / 99), (155 / 179, 70 / 99)], 10, 4, brightness_override=160)
        result, _ = compose_meteor_objects(
            source, base, [dim, bright], False, False, 15, 25,
            "自然融合", True, 100, 0,
        )
        self.assertGreater(int(result[65:76, 100:160].max()), int(result[23:34, 20:80].max()))

    def test_overlapping_meteors_are_independent_of_object_order(self):
        base = np.full((64, 96, 3), 10000, dtype=np.uint16)
        source = base.copy()
        cv2.line(source, (12, 32), (84, 32), (19000, 19000, 19000), 9, cv2.LINE_AA)
        first = Stroke(
            [(12 / 95, 32 / 63), (84 / 95, 32 / 63)], 16, 3,
            brightness_override=200, auto_blend_enabled=False,
        )
        second = Stroke(
            [(12 / 95, 32 / 63), (84 / 95, 32 / 63)], 16, 3,
            brightness_override=60, auto_blend_enabled=False,
        )
        settings = (False, False, 0, 0, "自然融合", True, 100, 0, False)
        forward, forward_mask = compose_meteor_objects(source, base, [first, second], *settings)
        reverse, reverse_mask = compose_meteor_objects(source, base, [second, first], *settings)
        np.testing.assert_array_equal(forward, reverse)
        np.testing.assert_array_equal(forward_mask, reverse_mask)
        self.assertGreater(int(forward[32, 48, 0]), int(base[32, 48, 0]))

    def test_unrelated_star_inside_feather_is_not_pasted(self):
        base = np.full((100, 190, 3), 25, dtype=np.uint8)
        source = base.copy()
        cv2.line(source, (30, 48), (155, 48), (175, 185, 205), 5, cv2.LINE_AA)
        cv2.circle(source, (92, 65), 4, (250, 250, 250), -1, cv2.LINE_AA)
        stroke = Stroke([(30 / 189, 48 / 99), (155 / 189, 48 / 99)], 8, 26)
        result, mask = compose_meteor_objects(
            source, base, [stroke], False, False, 15, 25,
            "自然融合", True, 100, 0,
        )
        self.assertGreater(float(mask[65, 92]), 0.01)
        self.assertGreater(int(result[48, 92].max()), 150)
        self.assertLess(int(result[65, 92].max()), 35)

    def test_paint_after_eraser_restores_mask_in_stroke_order(self):
        base = np.zeros((90, 160, 3), dtype=np.uint8)
        source = base.copy()
        cv2.line(source, (20, 45), (140, 45), (220, 220, 220), 7, cv2.LINE_AA)
        first = Stroke([(20 / 159, 45 / 89), (140 / 159, 45 / 89)], 14, 4)
        erased = Stroke([(70 / 159, 45 / 89), (100 / 159, 45 / 89)], 24, 3, erase=True)
        supplement = Stroke([(78 / 159, 45 / 89), (92 / 159, 45 / 89)], 10, 2)
        _erased_result, erased_mask = compose_meteor_objects(
            source, base, [first, erased], False, False, 15, 25,
            "自然融合", True, 100, 0,
        )
        _result, mask = compose_meteor_objects(
            source, base, [first, erased, supplement], False, False, 15, 25,
            "自然融合", True, 100, 0,
        )
        self.assertLess(float(erased_mask[45, 85]), 0.10)
        self.assertGreater(float(mask[45, 85]), 0.45)
        self.assertGreater(float(mask[45, 35]), 0.45)


class CandidateThresholdOrderingTests(unittest.TestCase):
    def test_threshold_refresh_preserves_manual_paint_erase_paint_order(self):
        first = Stroke([(0.1, 0.5), (0.8, 0.5)], 20, 3)
        erased = Stroke([(0.4, 0.5), (0.6, 0.5)], 24, 2, erase=True)
        restored = Stroke([(0.48, 0.5), (0.52, 0.5)], 12, 1)
        selected = select_candidate_strokes([first, erased, restored], [], 55)
        self.assertEqual(selected, [first, erased, restored])

    def test_threshold_keeps_candidates_from_both_pixel_sources(self):
        aligned = Stroke([(0.1, 0.2), (0.4, 0.2)], 14, 3, auto_score=80)
        original = Stroke(
            [(0.6, 0.7), (0.9, 0.7)], 14, 3, auto_score=75,
            source_mode="original",
        )
        selected = select_candidate_strokes([], [aligned, original], 55)
        self.assertEqual(selected, [aligned, original])


class SourceAnnotationTests(unittest.TestCase):
    def test_large_float16_export_mask_can_be_resized_for_boxes(self):
        mask = np.zeros((180, 2400), dtype=np.float16)
        mask[60:120, 350:2100] = np.float16(0.8)
        boxes = meteor_mask_boxes(mask, preview_limit=2000)
        self.assertTrue(boxes)
        x0, y0, x1, y1 = boxes[0]
        self.assertLessEqual(x0, 355)
        self.assertGreaterEqual(x1, 2095)
        self.assertLessEqual(y0, 65)
        self.assertGreaterEqual(y1, 115)

    def test_original_state_uses_explicit_warning_label(self):
        image = np.zeros((180, 320, 3), dtype=np.uint16)
        annotated, records = annotate_meteor_sources(image, [{
            "source": "DSC01234", "boxes": [(80, 70, 180, 100)],
            "original_state": True,
        }])
        self.assertTrue(records[0]["original_state"])
        self.assertIn("ORIGINAL / UNALIGNED", records[0]["label"])
        self.assertIsNotNone(records[0]["warning"])
        self.assertGreater(int(annotated.max()), 0)

    def test_transformed_meteor_records_original_position_and_geometry(self):
        image = np.zeros((180, 320, 3), dtype=np.uint16)
        stroke = Stroke(
            [(0.20, 0.55), (0.45, 0.45)], 16, 4,
            offset_x=45, offset_y=-12, rotation=18, length_scale=1.35,
        )
        annotations = meteor_source_annotations("DSC04567", [stroke], 320, 180)
        annotated, records = annotate_meteor_sources(image, annotations)
        self.assertTrue(records[0]["transformed"])
        self.assertIn("TRANSFORMED", records[0]["label"])
        self.assertIsNotNone(records[0]["original_box"])
        self.assertNotEqual(records[0]["box"], records[0]["original_box"])
        self.assertGreater(int(annotated.max()), 0)

    def test_geometry_reset_keeps_mask_opacity_and_adjustments(self):
        stroke = Stroke(
            [(0.1, 0.2), (0.5, 0.4)], 22, 7,
            offset_x=40, offset_y=10, rotation=25,
            length_scale=1.7, width_scale=0.8, opacity=0.6,
            brightness_override=135,
        )
        self.assertTrue(stroke_is_transformed(stroke))
        reset_stroke_geometry(stroke)
        self.assertFalse(stroke_is_transformed(stroke))
        self.assertEqual((stroke.width, stroke.feather), (22, 7))
        self.assertEqual(stroke.opacity, 0.6)
        self.assertEqual(stroke.brightness_override, 135)


class ExportModeTests(unittest.TestCase):
    @staticmethod
    def write_tiff(path: Path, image: np.ndarray):
        tifffile.imwrite(path, image, photometric="rgb")

    def test_one_frame_can_mix_aligned_and_original_meteors(self):
        base = np.zeros((80, 140, 3), dtype=np.uint16)
        aligned = base.copy()
        original = base.copy()
        aligned[18:24, 12:55] = 52000
        original[54:60, 82:128] = 50000
        strokes = [
            Stroke([(12 / 139, 21 / 79), (55 / 139, 21 / 79)], 10, 0),
            Stroke(
                [(82 / 139, 57 / 79), (128 / 139, 57 / 79)], 10, 0,
                source_mode="original",
            ),
        ]
        result, mask = compose_meteor_sources(
            aligned, original, base, strokes,
            False, False, 0, 0, "普通粘贴", True, 100, 0, False,
        )
        self.assertGreater(int(result[21, 30].max()), 20000)
        self.assertGreater(int(result[57, 105].max()), 20000)
        self.assertGreater(float(mask[21, 30]), 0.5)
        self.assertGreater(float(mask[57, 105]), 0.5)

    def test_combined_mode_accumulates_sources_into_one_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            base = root / "base.tif"
            first = root / "first.tif"
            second = root / "second.tif"
            image = np.zeros((80, 120, 3), dtype=np.uint16)
            self.write_tiff(base, image)
            source1 = image.copy(); source1[15:25, 10:50] = 50000
            source2 = image.copy(); source2[50:60, 70:110] = 50000
            self.write_tiff(first, source1); self.write_tiff(second, source2)
            original_first = root / "first_original.tif"
            self.write_tiff(original_first, source1)
            marked = {
                first: [Stroke(
                    [(0.08, 0.25), (0.42, 0.25)], 14, 0,
                    source_mode="original",
                )],
                second: [Stroke([(0.58, 0.70), (0.92, 0.70)], 14, 0)],
            }
            result = export_composite_layers(
                root / "out", marked, {str(first): base, str(second): base}, {},
                {"match_exposure": False, "curve_enabled": False,
                 "curve_shadows": 15, "curve_highlights": 25},
                False, False, "普通粘贴",
                {str(first): original_first, str(second): second}, "combined",
            )
            run_dir = Path(result[1])
            outputs = list((run_dir / "final_jpg").glob("*.jpg"))
            self.assertEqual(len(outputs), 2)
            clean_output = next(path for path in outputs if "来源标注" not in path.name)
            labeled_output = next(path for path in outputs if "来源标注" in path.name)
            final = cv2.imdecode(np.fromfile(clean_output, dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertGreater(int(final[20, 25].max()), 20)
            self.assertGreater(int(final[55, 90].max()), 20)
            labeled = cv2.imdecode(np.fromfile(labeled_output, dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertFalse(np.array_equal(final, labeled))
            report = json.loads((run_dir / "processing_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["output_mode"], "combined")
            self.assertEqual(len(report["items"]), 2)
            self.assertGreaterEqual(len(report["source_labels"]), 2)
            self.assertEqual({item["source"] for item in report["source_labels"]}, {"first", "second"})
            first_labels = [item for item in report["source_labels"] if item["source"] == "first"]
            self.assertTrue(first_labels and all(item["original_state"] for item in first_labels))
            self.assertTrue(report["items"][0]["original_state"])
            self.assertFalse(report["items"][1]["original_state"])
            self.assertEqual(report["items"][0]["outputs"], report["items"][1]["outputs"])

    def test_combined_mode_accepts_a_larger_different_aspect_base(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            base = root / "wide_base.tif"
            source = root / "small_source.tif"
            self.write_tiff(base, np.zeros((80, 140, 3), dtype=np.uint16))
            material = np.zeros((40, 60, 3), dtype=np.uint16)
            material[17:23, 10:50] = 52000
            self.write_tiff(source, material)
            # The 60x40 source is placed without stretching at x=40, y=20 on
            # the 140x80 output canvas. Strokes therefore remain canvas based.
            stroke = Stroke([(50 / 139, 40 / 79), (90 / 139, 40 / 79)], 10, 0)
            result = export_composite_layers(
                root / "out", {source: [stroke]}, {str(source): base}, {},
                {"match_exposure": False, "curve_enabled": False,
                 "curve_shadows": 15, "curve_highlights": 25},
                True, False, "普通粘贴", {str(source): source}, "combined",
            )
            run_dir = Path(result[1])
            clean = next(
                path for path in (run_dir / "final_tiff").glob("*.tif")
                if "来源标注" not in path.name
            )
            exported = tifffile.imread(clean)
            self.assertEqual(exported.shape[:2], (80, 140))
            self.assertGreater(int(exported[40, 70].max()), 20000)

    def test_separate_mode_writes_unique_source_names(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = np.full((40, 60, 3), 20000, dtype=np.uint16)
            sources, bases, marked, pairs = [], [], {}, {}
            for name in ("a", "b"):
                source, base = root / f"{name}.tif", root / f"{name}.png"
                self.write_tiff(source, image)
                cv2.imwrite(str(base), np.zeros((40, 60, 3), dtype=np.uint16))
                sources.append(source); bases.append(base)
                marked[source] = [Stroke([(0.1, 0.5), (0.9, 0.5)], 10, 0)]
                pairs[str(source)] = base
            result = export_composite_layers(
                root / "out", marked, pairs, {},
                {"match_exposure": False, "curve_enabled": False,
                 "curve_shadows": 15, "curve_highlights": 25},
                False, False, "普通粘贴", {str(path): path for path in sources}, "separate",
            )
            names = sorted(path.name for path in (Path(result[1]) / "final_jpg").glob("*.jpg"))
            self.assertEqual(names, ["a.jpg", "a_来源标注.jpg", "b.jpg", "b_来源标注.jpg"])

if __name__ == "__main__":
    unittest.main()
