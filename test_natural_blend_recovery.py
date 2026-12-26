"""Targeted regressions for raw alignment results and natural auto blending."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from meteor_blending import remove_mask_stars
from meteor_composer import (
    MeteorComposer, Stroke, alignment_status_requires_original,
    analyze_meteor_blend_parameters, auto_optimized_stroke, compose_meteor_sources,
    source_local_meteor_signal,
)


class NaturalBlendRecoveryTests(unittest.TestCase):
    def _app(self, folder: str) -> MeteorComposer:
        with patch.object(MeteorComposer, "_restore_autosave"), patch.object(MeteorComposer, "_setup_autosave"):
            app = MeteorComposer()
        app.autosave_path = Path(folder) / "isolated-autosave.json"
        return app

    def test_raw_alignment_status_migrates_old_modes_only_in_memory(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"APPDATA": folder}):
            original = Path(folder) / "original.png"
            copied_raw = Path(folder) / "exported-copy.png"
            pixels = np.full((24, 32, 3), 31, np.uint8)
            cv2.imwrite(str(original), pixels)
            cv2.imwrite(str(copied_raw), pixels)
            before = copied_raw.read_bytes()
            legacy_project = Path(folder) / "legacy-project.json"
            legacy_project.write_text('{"legacy":"aligned-analysis"}', encoding="utf-8")
            project_before = legacy_project.read_bytes()
            app = self._app(folder)
            try:
                key = str(copied_raw)
                app.original_sources = {key: original}
                app.alignment_statuses = {key: "已输出（原始状态）"}
                app.strokes = {key: [Stroke(
                    [(0.2, 0.5), (0.8, 0.5)], 8, 2, auto_score=91,
                    source_mode="aligned", auto_cleanup=80, auto_black_point=5,
                    auto_brightness=115, auto_feather=3, star_removal=40,
                    brightness_override=123, background_cleanup_override=67,
                )]}
                app.candidates = {key: [Stroke(
                    [(0.3, 0.5), (0.7, 0.5)], 8, 2, auto_score=88,
                    source_mode="aligned", auto_cleanup=80, star_removal=40,
                )]}
                app._normalize_unaligned_source_modes()
                self.assertTrue(alignment_status_requires_original("已输出（原始状态）"))
                self.assertEqual(app._current_source_mode(copied_raw), "original")
                self.assertEqual(app._effective_source_path(copied_raw), original)
                self.assertEqual(app.strokes[key][0].source_mode, "original")
                self.assertEqual(app.candidates[key][0].source_mode, "original")
                self.assertEqual(
                    (app.strokes[key][0].auto_cleanup, app.strokes[key][0].auto_black_point,
                     app.strokes[key][0].auto_brightness, app.strokes[key][0].star_removal),
                    (45.0, 0.75, 100.0, 0.0),
                )
                self.assertEqual(app.strokes[key][0].brightness_override, 123)
                self.assertEqual(app.strokes[key][0].background_cleanup_override, 67)
                self.assertEqual(copied_raw.read_bytes(), before)
                self.assertEqual(legacy_project.read_bytes(), project_before)
                # One raw-status meteor and one genuinely aligned meteor keep
                # their individual source pixels in the same composite.
                base = np.full((48, 80, 3), 20, np.uint8)
                original_layer, aligned_layer = base.copy(), base.copy()
                cv2.line(original_layer, (8, 33), (36, 33), (190, 210, 230), 3)
                cv2.line(aligned_layer, (43, 14), (72, 14), (210, 230, 240), 3)
                raw = app.strokes[key][0]
                raw.points = [(8 / 79, 33 / 47), (36 / 79, 33 / 47)]
                aligned = Stroke([(43 / 79, 14 / 47), (72 / 79, 14 / 47)], 10, 3)
                composite, _mask = compose_meteor_sources(
                    aligned_layer, original_layer, base, [raw, aligned],
                    False, False, 0, 0, "滤色", True, 100, 0, False,
                )
                self.assertGreater(int(composite[33, 20].max()), int(base[33, 20].max()))
                self.assertGreater(int(composite[14, 58].max()), int(base[14, 58].max()))
            finally:
                app.destroy()

    def test_raw_migration_does_not_reset_existing_raw_manual_or_eraser(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"APPDATA": folder}):
            app = self._app(folder)
            try:
                key = "raw-status"
                already_raw = Stroke(
                    [(0.2, 0.5), (0.8, 0.5)], 12, 1, auto_score=90,
                    source_mode="original", auto_cleanup=57, auto_black_point=2,
                    auto_brightness=109, auto_feather=2, star_removal=17,
                    brightness_override=123, feather_manual=True, offset_x=8,
                )
                eraser = Stroke([(0.4, 0.5)], 8, 0, erase=True, source_mode="aligned")
                app.alignment_statuses = {key: "已输出（原始状态）"}
                app.strokes = {key: [already_raw, eraser]}
                app.candidates = {}
                app._normalize_unaligned_source_modes()
                self.assertEqual(already_raw.auto_cleanup, 57)
                self.assertEqual(already_raw.star_removal, 17)
                self.assertEqual(already_raw.brightness_override, 123)
                self.assertTrue(already_raw.feather_manual)
                self.assertEqual(already_raw.offset_x, 8)
                self.assertEqual(eraser.source_mode, "aligned")
            finally:
                app.destroy()

    def test_detected_temporary_profile_and_idle_analysis_queue(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"APPDATA": folder}):
            app = self._app(folder)
            try:
                key = "new"
                app.strokes = {key: [Stroke([(0.1, 0.5), (0.9, 0.5)], 12, 1, auto_score=90)]}
                app._initialize_detected_auto_parameters(app.strokes[key])
                stroke = app.strokes[key][0]
                self.assertEqual((stroke.auto_cleanup, stroke.auto_brightness, stroke.auto_black_point), (45.0, 100.0, 0.75))
                self.assertEqual(stroke.star_removal, 0.0)
                # Detector proposals carry a measured transverse support. Do
                # not re-expand their 12px hard mask to the old 5px+ feather.
                self.assertGreaterEqual(stroke.auto_feather, 1)
                self.assertLessEqual(stroke.auto_feather, 3)
                queued = []
                app._auto_optimize_references = lambda references: queued.extend(references)
                app._queue_detected_auto_optimization([(key, 0)])
                deadline = time.monotonic() + 1.0
                while not queued and time.monotonic() < deadline:
                    app.update()
                    time.sleep(0.01)
                self.assertEqual(queued, [(key, 0)])
            finally:
                app.destroy()

    def test_auto_cleanup_profile_and_feather_floor_preserve_manual_choice(self):
        base = np.full((90, 180, 3), 36, np.uint8)
        source = base.copy()
        cv2.line(source, (24, 48), (152, 42), (215, 225, 238), 3, cv2.LINE_AA)
        stroke = Stroke([(24 / 179, 48 / 89), (152 / 179, 42 / 89)], 14, 1)
        result = analyze_meteor_blend_parameters(source, base, stroke)
        self.assertGreaterEqual(result["cleanup"], 28)
        self.assertLessEqual(result["cleanup"], 60)
        # The profile no longer grows a 12px hard support into a 5px feather;
        # manual feather remains untouched below.
        self.assertGreaterEqual(result["feather"], 1)
        self.assertLessEqual(result["feather"], 3)
        automatic = auto_optimized_stroke(Stroke(stroke.points, 12, 3, auto_feather=3))
        manual = auto_optimized_stroke(Stroke(stroke.points, 12, 3, auto_feather=3, feather_manual=True))
        self.assertGreaterEqual(automatic.feather, 5)
        self.assertEqual(manual.feather, 3)

    def test_star_removal_accepts_grayscale_patch(self):
        patch = np.full((48, 90), 25, np.uint8)
        cv2.circle(patch, (60, 32), 2, 255, -1)
        result = remove_mask_stars(patch, np.ones(patch.shape, np.float32), [(10, 22), (48, 22)], 16, 100)
        self.assertEqual(result.shape, patch.shape)
        self.assertEqual(result.dtype, patch.dtype)

    def test_source_local_extraction_prevents_single_green_channel_artifact(self):
        # The source has a green sky cast while the selected clean base has a
        # different colour balance.  RGB subtraction against that base would
        # leave only green at the meteor core.  The source-local extractor
        # must keep the near-neutral trail and its faint tail instead.
        source = np.empty((45, 90, 3), np.float32)
        source[:] = (40, 80, 40)
        cv2.line(source, (12, 22), (77, 22), (120, 190, 120), 3, cv2.LINE_AA)
        cv2.line(source, (12, 26), (77, 26), (52, 96, 52), 1, cv2.LINE_AA)
        alpha = np.zeros(source.shape[:2], np.float32)
        cv2.line(alpha, (8, 24), (81, 24), 1.0, 11, cv2.LINE_AA)
        signal = source_local_meteor_signal(source, alpha)
        old_destination_difference = np.maximum(source[22, 45] - np.array((135, 95, 135)), 0.0)
        self.assertEqual(int(np.count_nonzero(old_destination_difference)), 1)
        core = signal[22, 45]
        self.assertGreater(float(core[0]), 1.0)
        self.assertGreater(float(core[2]), 1.0)
        self.assertLess(float(core[1] / min(core[0], core[2])), 1.20)
        tail = signal[26, 45]
        self.assertGreater(float(tail.mean()), 1.0)
        self.assertLess(float(tail[1] / min(tail[0], tail[2])), 1.20)

    def test_source_local_extraction_scales_to_16_bit_without_clipping_hue(self):
        source8 = np.empty((37, 72, 3), np.float32)
        source8[:] = (35, 74, 35)
        cv2.line(source8, (9, 18), (62, 18), (118, 185, 118), 3, cv2.LINE_AA)
        alpha = np.zeros(source8.shape[:2], np.float32)
        cv2.line(alpha, (5, 18), (66, 18), 1.0, 10, cv2.LINE_AA)
        low = source_local_meteor_signal(source8, alpha)
        high = source_local_meteor_signal(source8 * 257.0, alpha)
        np.testing.assert_allclose(high / 257.0, low, rtol=1e-4, atol=1e-3)
        self.assertGreater(float(high[18, 35, 0]), 0.0)
        self.assertLess(float(high[18, 35, 1] / min(high[18, 35, 0], high[18, 35, 2])), 1.20)


if __name__ == "__main__":
    unittest.main()
