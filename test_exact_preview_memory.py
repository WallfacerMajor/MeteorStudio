"""Focused memory and interaction checks for exact composite previews."""

from __future__ import annotations

import os
import queue
import tempfile
import threading
import time
import unittest
import weakref
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from background_tasks import CancellationToken
from meteor_composer import (
    MeteorComposer, Stroke, adjust_composite_base_exposure,
    annotate_meteor_sources, available_preview_memory, compose_meteor_sources,
    copy_exact_work_frame, meteor_source_annotations, preview_memory_budgets,
    strokes_for_composite_crop,
)


class ExactPreviewMemoryTests(unittest.TestCase):
    def test_unmarked_exact_preview_uses_clean_base_without_work_canvas(self):
        base = np.arange(27 * 39 * 3, dtype=np.uint16).reshape(27, 39, 3)
        source = Path("source.tif")
        display = np.right_shift(base, 8).astype(np.uint8)
        fake = SimpleNamespace(
            exact_preview_generation=1,
            _cached_full_image=lambda path, precision: base if precision else display,
        )
        with patch("meteor_composer.copy_exact_work_frame", side_effect=AssertionError("copied")):
            result = MeteorComposer._exact_preview_worker(
                fake, CancellationToken("exact", 1), "state", {},
                {str(source): Path("base.tif")}, {}, {}, "natural", {},
                "combined", source, 0.0, (14, 20), 1,
            )
        self.assertEqual(result[0], "exact_preview")
        self.assertEqual(result[6], 0)
        self.assertIs(result[4], display)
        self.assertEqual(result[4].shape, base.shape)

    def test_low_commit_uses_mapped_frame_and_preserves_pixels_with_exposure(self):
        h, w = 112, 180
        base = np.full((h, w, 3), 4800, np.uint16)
        source = base.copy()
        cv2.line(source, (22, 60), (143, 65), (49000, 43000, 52000), 3)
        path = Path("meteor.tif")
        stroke = Stroke([(22 / (w - 1), 60 / (h - 1)),
                         (143 / (w - 1), 65 / (h - 1))], 14, 3)
        defaults = {"match_exposure": False, "curve_enabled": False,
                    "curve_shadows": 15, "curve_highlights": 25,
                    "auto_optimize": False}
        fake = SimpleNamespace(
            exact_preview_generation=1, work_queue=queue.Queue(),
            _cached_full_image=lambda target, precision: source if target == path else base,
        )
        crop = strokes_for_composite_crop([stroke], w, h, False)
        cropped, (x0, y0, x1, y1) = crop
        expected = base.copy()
        patch_pixels, mask = compose_meteor_sources(
            source[y0:y1, x0:x1], source[y0:y1, x0:x1],
            expected[y0:y1, x0:x1], cropped,
            False, False, 15, 25, "natural", True, 100, 70, False,
            background=base[y0:y1, x0:x1],
        )
        self.assertTrue(np.any(mask > 0.001))
        expected[y0:y1, x0:x1] = patch_pixels
        expected = adjust_composite_base_exposure(expected, base, 0.7)
        expected_rgb = np.right_shift(expected, 8).astype(np.uint8)
        annotations = meteor_source_annotations(path.stem, [stroke], w, h, False, None)
        expected_labeled, _ = annotate_meteor_sources(expected_rgb, annotations)
        with patch("meteor_composer.available_preview_memory", return_value=1):
            result = MeteorComposer._exact_preview_worker(
                fake, CancellationToken("exact", 1), "state", {path: [stroke]},
                {str(path): Path("base.tif")}, {}, defaults, "natural",
                {str(path): path}, "combined", path, 0.7, (56, 90), 1,
            )
        self.assertEqual(result[0], "exact_preview")
        np.testing.assert_array_equal(result[4], expected_rgb)
        np.testing.assert_array_equal(result[5], expected_labeled)
        np.testing.assert_array_equal(source[60, 22], np.array([49000, 43000, 52000]))

    def test_mapped_canvas_cleans_up_after_exception_and_budget_is_bounded(self):
        base = np.arange(20 * 30 * 3, dtype=np.uint16).reshape(20, 30, 3)
        with tempfile.TemporaryDirectory() as folder:
            with patch("meteor_composer.available_preview_memory", return_value=1):
                mapped = copy_exact_work_frame(base, Path(folder))
                self.assertIsInstance(mapped, np.memmap)
                np.testing.assert_array_equal(mapped, base)
            del mapped
            self.assertTrue((Path(folder) / "exact-canvas.dat").is_file())
        with patch("meteor_composer.available_preview_memory", return_value=512 << 20):
            budgets = preview_memory_budgets()
        self.assertLessEqual(budgets[0], 96 << 20)
        self.assertLessEqual(budgets[1], 96 << 20)

    def test_mapped_canvas_disk_error_is_actionable(self):
        base = np.zeros((20, 30, 3), np.uint16)
        with tempfile.TemporaryDirectory() as folder, \
             patch("meteor_composer.available_preview_memory", return_value=1), \
             patch("meteor_composer.np.memmap", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "临时工作文件"):
                copy_exact_work_frame(base, Path(folder))

    def test_mapped_worker_removes_scratch_on_cancel_and_failure(self):
        base = np.zeros((60, 90, 3), np.uint16)
        source = base.copy()
        path = Path("meteor.tif")
        stroke = Stroke([(0.2, 0.5), (0.8, 0.5)], 8, 2)
        defaults = {"match_exposure": False, "curve_enabled": False,
                    "curve_shadows": 15, "curve_highlights": 25,
                    "auto_optimize": False}
        fake = SimpleNamespace(
            exact_preview_generation=1, work_queue=queue.Queue(),
            _cached_full_image=lambda target, precision: source if target == path else base,
        )
        temp_ctor = tempfile.TemporaryDirectory
        with temp_ctor() as root, patch("meteor_composer.available_preview_memory", return_value=1), \
             patch("meteor_composer.tempfile.TemporaryDirectory",
                   side_effect=lambda **kwargs: temp_ctor(dir=root, **kwargs)):
            token = CancellationToken("exact", 1)

            def cancel_during_compose(*args, **kwargs):
                token.cancel()
                return args[2].copy(), np.ones(args[2].shape[:2], np.float32)

            with patch("meteor_composer.compose_meteor_sources", side_effect=cancel_during_compose):
                result = MeteorComposer._exact_preview_worker(
                    fake, token, "state", {path: [stroke]},
                    {str(path): Path("base.tif")}, {}, defaults, "natural",
                    {str(path): path}, "combined", path, 0, (30, 45), 1,
                )
            self.assertEqual(result[0], "exact_preview_cancelled")
            self.assertEqual(list(Path(root).iterdir()), [])
            with patch("meteor_composer.compose_meteor_sources", side_effect=RuntimeError("blend failed")):
                with self.assertRaisesRegex(RuntimeError, "blend failed"):
                    MeteorComposer._exact_preview_worker(
                        fake, CancellationToken("exact", 2), "state", {path: [stroke]},
                        {str(path): Path("base.tif")}, {}, defaults, "natural",
                        {str(path): path}, "combined", path, 0, (30, 45), 1,
                    )
            self.assertEqual(list(Path(root).iterdir()), [])

    def test_low_commit_limits_batch_detection_to_one_worker(self):
        files = [Path("one.tif"), Path("two.tif")]
        fake = SimpleNamespace(work_queue=queue.Queue())
        with patch("meteor_composer.available_preview_memory", return_value=1), \
             patch("meteor_composer.ordered_prefetch", return_value=iter(())) as prefetch:
            result = MeteorComposer._auto_detect_worker(
                fake, CancellationToken("candidate_batch", 1), files,
                {str(path): Path("base.tif") for path in files}, {}, {},
            )
        self.assertEqual(result[0], "autodetected")
        self.assertEqual(prefetch.call_args.args[2], 1)


class DetectAllTkMemoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.environment = patch.dict(os.environ, {"APPDATA": self.temp.name})
        self.environment.start()
        with patch.object(MeteorComposer, "_restore_autosave"), patch.object(MeteorComposer, "_setup_autosave"):
            self.app = MeteorComposer()
        self.app.autosave_path = Path(self.temp.name) / "isolated-autosave.json"
        self.app.geometry("1200x780+20+20")
        self.app.update()
        path = Path(self.temp.name) / "source.tif"
        base = Path(self.temp.name) / "base.tif"
        image = np.full((140, 210, 3), 42, np.uint8)
        cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(base), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        self.app.files = [path]
        self.app.pairs = {str(path): base}
        self.app.current_path = path
        self.app.preview_base = image
        self.app.preview_source = image
        self.app.preview_aligned_source = image
        self.app.preview_original_source = image
        self.app.preview_rgb = image
        self.app.current_dims = (210, 140)
        self.app.control_notebook.select(self.app.mask_tools_tab)
        self.app.auto_detect_button.configure(state="normal")
        self.app.update()

    def tearDown(self):
        self.app.destroy()
        self.environment.stop()
        self.temp.cleanup()

    def _pump_until(self, predicate, timeout=3):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.app.update()
            if predicate():
                return True
            time.sleep(0.02)
        return False

    def test_separate_local_edits_reuse_owned_frame_without_touching_inputs(self):
        app = self.app
        path = app.current_path
        key = str(path)
        base = app.preview_base
        source = base.copy()
        cv2.line(source, (45, 72), (115, 67), (245, 240, 250), 3)
        app.preview_source = app.preview_aligned_source = app.preview_original_source = source
        stroke = Stroke([(45 / 209, 72 / 139), (115 / 209, 67 / 139)], 10, 3)
        app.strokes[key] = [stroke]
        app.output_mode.set("separate")
        app.view_mode.set("blend")
        old_exact = base.copy()
        app.exact_preview_full_rgb = old_exact
        first = app._incremental_recomposed_object_image((key, 0), stroke, True)
        self.assertIsNotNone(first, app.last_incremental_delete_error)
        self.assertIsNot(first, old_exact)
        with patch.object(app, "_render_preview"):
            app._commit_incremental_global_preview(first, dirty_box=app.last_incremental_box)
        np.testing.assert_array_equal(old_exact, base)
        original_source = source.copy()
        before = Stroke(list(stroke.points), stroke.width, stroke.feather)
        stroke.offset_x = 11
        second = app._incremental_recomposed_object_image((key, 0), before, True)
        self.assertIs(second, first, app.last_incremental_delete_error)
        with patch.object(app, "_render_preview"):
            app._commit_incremental_global_preview(second, dirty_box=app.last_incremental_box)
        np.testing.assert_array_equal(source, original_source)
        np.testing.assert_array_equal(old_exact, base)
        self.assertGreater(int(app.global_preview_rgb[:, :, 0].max()), int(base[:, :, 0].max()))
        self.assertEqual(app.exact_preview_signature, app._exact_preview_state_signature())

        # Exercise the normal canvas route after the owned buffer exists.
        app.selected_object = (key, 0)
        app._render_preview()
        app.update()
        geometry = app._object_canvas_geometry((key, 0))
        self.assertIsNotNone(geometry)
        cx, cy = map(int, geometry["center"])
        owned = app.global_preview_rgb
        old_offset = stroke.offset_x
        viewport = (app.canvas_zoom, app.canvas_center_x, app.canvas_center_y,
                    tuple(app.display_box), app.canvas.winfo_width(), app.canvas.winfo_height())
        workers = []
        real_submit = app.background_tasks.submit
        def monitor_submit(channel, *args, **kwargs):
            if channel in {"global_preview_task", "exact_preview_task"}:
                workers.append(channel)
            return real_submit(channel, *args, **kwargs)
        with patch.object(app, "_request_global_preview", side_effect=lambda *_: workers.append("global")), \
             patch.object(app, "_begin_exact_preview", side_effect=lambda *_: workers.append("exact")), \
             patch.object(app.background_tasks, "submit", side_effect=monitor_submit):
            app.canvas.event_generate("<ButtonPress-1>", x=cx, y=cy)
            app.update()
            app.canvas.event_generate("<B1-Motion>", x=cx + 12, y=cy + 5, state=0x0100)
            app.update()
            app.canvas.event_generate("<ButtonRelease-1>", x=cx + 12, y=cy + 5)
            deadline = time.monotonic() + 1.35
            while time.monotonic() < deadline:
                app.update()
                time.sleep(0.01)
        self.assertNotEqual(stroke.offset_x, old_offset)
        self.assertIs(app.global_preview_rgb, owned)
        self.assertEqual(workers, [])

        self.assertEqual(viewport, (app.canvas_zoom, app.canvas_center_x, app.canvas_center_y,
                                    tuple(app.display_box), app.canvas.winfo_width(), app.canvas.winfo_height()))
        np.testing.assert_array_equal(source, original_source)
        np.testing.assert_array_equal(old_exact, base)
        # An exact frame replaced by a source view must fail the ownership test.
        source_view = source[:, :, :]
        app.exact_preview_full_rgb = source_view
        app.separate_owned_preview_ref = weakref.ref(source_view)
        stroke.offset_x += 2
        detached = app._incremental_recomposed_object_image((key, 0), before, True)
        self.assertIsNot(detached, source_view)
        np.testing.assert_array_equal(source, original_source)
        cached = owned.copy()
        cached_view = cached[:, :, :]
        app.full_display_cache[("separate-ownership", 1, 1)] = cached
        app.exact_preview_full_rgb = cached_view
        app.separate_owned_preview_ref = weakref.ref(cached_view)
        stroke.offset_x += 2
        detached_cache = app._incremental_recomposed_object_image((key, 0), before, True)
        self.assertIsNot(detached_cache, cached_view)
        np.testing.assert_array_equal(cached, owned)
        # Exposure mode deliberately keeps the previous copy route.
        app.base_exposure_tenths = SimpleNamespace(get=lambda: 5)
        app.exact_preview_full_rgb = owned
        app.separate_owned_preview_ref = weakref.ref(owned)
        stroke.offset_x += 2
        exposed = app._incremental_recomposed_object_image((key, 0), before, True)
        self.assertIsNot(exposed, owned)

    def test_separate_exposed_multi_photo_drag_history_and_ev(self):
        app = self.app
        path = app.current_path
        key = str(path)
        h, w = app.preview_base.shape[:2]
        base = np.full((h, w, 3), 180, np.uint8)
        cv2.imwrite(str(app.pairs[key]), cv2.cvtColor(base, cv2.COLOR_RGB2BGR))
        source = base.copy()
        cv2.line(source, (45, 72), (115, 67), (255, 250, 252), 3)
        cv2.imwrite(str(path), cv2.cvtColor(source, cv2.COLOR_RGB2BGR))
        second_path = Path(self.temp.name) / "second.tif"
        second_source = base.copy()
        cv2.line(second_source, (155, 110), (195, 105), (255, 240, 245), 3)
        cv2.imwrite(str(second_path), cv2.cvtColor(second_source, cv2.COLOR_RGB2BGR))
        app.files.append(second_path)
        app.pairs[str(second_path)] = app.pairs[key]
        app.strokes[str(second_path)] = [
            Stroke([(155 / (w - 1), 110 / (h - 1)),
                    (195 / (w - 1), 105 / (h - 1))], 8, 3)
        ]
        stroke = Stroke([(45 / (w - 1), 72 / (h - 1)),
                         (115 / (w - 1), 67 / (h - 1))], 10, 3)
        app.strokes[key] = [stroke]
        app.preview_base = base
        app.preview_source = app.preview_aligned_source = app.preview_original_source = source
        app.output_mode.set("separate")
        app.view_mode.set("blend")
        app.loading_adjustments = True
        app.base_exposure_tenths.set(5)
        app.loading_adjustments = False
        app._render_preview()
        self.assertTrue(self._pump_until(
            lambda: app.exact_preview_signature == app._exact_preview_state_signature(), 8
        ))
        initial_exact = app.exact_preview_full_rgb
        self.assertEqual(int(initial_exact[0, 0, 0]), 255)
        app.selected_object = (key, 0)
        app._render_preview()
        app.update()
        workers = []
        def fail_dialog(*_args, **kwargs):
            raise AssertionError(kwargs.get("details"))
        real_submit = app.background_tasks.submit
        def monitor(channel, *args, **kwargs):
            if channel in {"global_preview_task", "exact_preview_task"}:
                workers.append(channel)
            return real_submit(channel, *args, **kwargs)
        def drag(dx):
            geometry = app._object_canvas_geometry((key, 0))
            x, y = map(int, geometry["center"])
            app.canvas.event_generate("<ButtonPress-1>", x=x, y=y)
            app.update()
            app.canvas.event_generate("<B1-Motion>", x=x + dx, y=y + 5, state=0x0100)
            app.update()
            app.canvas.event_generate("<ButtonRelease-1>", x=x + dx, y=y + 5)
            app.update()
        with patch.object(app.background_tasks, "submit", side_effect=monitor), \
             patch.object(app, "_request_global_preview", side_effect=lambda *_: workers.append("request")), \
             patch.object(app, "_begin_exact_preview", side_effect=lambda *_: workers.append("exact")), \
             patch("meteor_composer.show_copyable_error", side_effect=fail_dialog):
            drag(12)
            self.assertIsNone(app.global_preview_rgb)
            self.assertIsNot(app.exact_preview_full_rgb, initial_exact)
            owned = app.exact_preview_full_rgb
            drag(8)
            self.assertIs(app.exact_preview_full_rgb, owned)
            self.assertEqual(int(app.exact_preview_full_rgb[0, 0, 0]), 255)
            app.canvas.focus_set()
            app.canvas.event_generate("<Delete>")
            self.assertTrue(self._pump_until(lambda: not getattr(app, "object_roi_pending_boxes", []), 5))
            app.update()
            self.assertEqual(app.strokes[key], [])
            app.undo_button.event_generate("<ButtonPress-1>", x=5, y=5)
            app.undo_button.event_generate("<ButtonRelease-1>", x=5, y=5)
            self.assertTrue(self._pump_until(lambda: not getattr(app, "object_roi_pending_boxes", []), 5))
            self.assertEqual(len(app.strokes[key]), 1)
            deadline = time.monotonic() + 1.35
            while time.monotonic() < deadline:
                app.update()
                time.sleep(0.01)
        self.assertEqual(workers, [])
        self.assertIsNone(app.global_preview_rgb)
        self.assertEqual(int(app.exact_preview_full_rgb[0, 0, 0]), 255)
        np.testing.assert_array_equal(base, np.full_like(base, 180))
        np.testing.assert_array_equal(source[0, 0], np.array([180, 180, 180]))
        app.base_exposure_tenths.set(-10)
        app._base_exposure_changed()
        self.assertTrue(self._pump_until(
            lambda: app.exact_preview_signature == app._exact_preview_state_signature(), 8
        ))
        self.assertEqual(int(app.exact_preview_full_rgb[0, 0, 0]), 90)

    def test_separate_exposed_real_scale_uses_roi_worker_and_keeps_sky(self):
        app = self.app
        app.show_composite_workspace()
        app.geometry("1800x1150+20+20")
        key = str(app.current_path)
        h, w = app.preview_base.shape[:2]
        base = np.full((h, w, 3), 96, np.uint8)
        source = base.copy()
        cv2.line(source, (35, 65), (165, 80), (245, 210, 250), 5)
        cv2.imwrite(str(app.pairs[key]), cv2.cvtColor(base, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(app.current_path), cv2.cvtColor(source, cv2.COLOR_RGB2BGR))
        app.preview_base = base
        app.preview_source = app.preview_aligned_source = app.preview_original_source = source
        stroke = Stroke([(35 / (w - 1), 65 / (h - 1)),
                         (165 / (w - 1), 80 / (h - 1))], 12, 3)
        app.strokes[key] = [stroke]
        app.output_mode.set("separate")
        app.view_mode.set("blend")
        app.loading_adjustments = True
        app.base_exposure_tenths.set(5)
        app.loading_adjustments = False
        app._render_preview()
        self.assertTrue(self._pump_until(
            lambda: app.exact_preview_signature == app._exact_preview_state_signature(), 8
        ))
        initial = app.exact_preview_full_rgb
        initial_pixels = initial.copy()
        app.selected_object = (key, 0)
        app._load_selected_object_adjustments()
        app.control_notebook.select(app.selected_tools_tab)
        app.update()
        scales = [widget for widget in app.selected_object_controls
                  if isinstance(widget, __import__("tkinter").ttk.Scale)]
        self.assertTrue(scales[0].winfo_ismapped())
        workers = []
        submit = app.background_tasks.submit
        def monitor(channel, *args, **kwargs):
            if channel in {"global_preview_task", "exact_preview_task"}:
                workers.append(channel)
            return submit(channel, *args, **kwargs)
        coarse = []
        actual_paste = app._paste_display_preview_patch
        def capture_coarse(pixels, box):
            coarse.append((pixels.copy(), box))
            return actual_paste(pixels, box)
        gate = threading.Event()
        actual_recompose = MeteorComposer._incremental_recomposed_object_image
        def delayed_recompose(editor, *args, **kwargs):
            if threading.current_thread().name == "meteor-parameter-preview":
                gate.wait(4)
            return actual_recompose(editor, *args, **kwargs)
        with patch.object(app.background_tasks, "submit", side_effect=monitor), \
             patch.object(app, "_request_global_preview", side_effect=lambda *_: workers.append("request")), \
             patch.object(app, "_begin_exact_preview", side_effect=lambda *_: workers.append("exact")), \
             patch.object(app, "_paste_display_preview_patch", side_effect=capture_coarse), \
             patch.object(MeteorComposer, "_incremental_recomposed_object_image", delayed_recompose):
            before = replace(stroke, points=stroke.points.copy())
            scales[0].set(128)
            self.assertTrue(app._parameter_busy)
            self.assertIs(app.exact_preview_full_rgb, initial)
            self.assertTrue(self._pump_until(lambda: bool(coarse), 3))
            self.assertIs(app.exact_preview_full_rgb, initial)
            self.assertLessEqual(abs(int(coarse[-1][0][0, 0, 0]) - 136), 1)
            gate.set()
            self.assertTrue(self._pump_until(lambda: not app._parameter_busy, 8))
            expected = app._incremental_recomposed_object_image(
                (key, 0), before, include_selected=True, roi_only=True
            )
            self.assertIsNotNone(expected)
            patch_pixels, box = expected
            x0, y0, x1, y1 = box
            np.testing.assert_array_equal(app.exact_preview_full_rgb[y0:y1, x0:x1], patch_pixels)
            self.assertEqual(int(app.exact_preview_full_rgb[0, 0, 0]), 136)
            np.testing.assert_array_equal(initial, initial_pixels)
            self.assertIsNone(app.global_preview_rgb)
            owned = app.exact_preview_full_rgb
            for variable, value in ((app.selected_saturation, 150),
                                    (app.selected_feather, 8)):
                control = next(widget for widget in scales
                               if str(widget.cget("variable")) == str(variable))
                before = replace(stroke, points=stroke.points.copy())
                if variable is app.selected_saturation:
                    app.selected_more_button.invoke()
                    app.control_notebook.select(app.selected_tools_tab)
                    app.update()
                    self.assertTrue(control.winfo_ismapped(),
                                    (str(control), str(control.master),
                                     app.control_notebook.select(),
                                     control.winfo_width(), control.winfo_height()))
                    control.event_generate("<ButtonPress-1>", x=125, y=10)
                    control.event_generate("<ButtonRelease-1>", x=125, y=10)
                    app.update()
                    self.assertNotEqual(variable.get(), 100)
                else:
                    control.set(value)
                self.assertTrue(self._pump_until(lambda: not app._parameter_busy, 8))
                self.assertIs(app.exact_preview_full_rgb, owned)
                expected = app._incremental_recomposed_object_image(
                    (key, 0), before, include_selected=True, roi_only=True
                )
                self.assertIsNotNone(expected)
                patch_pixels, box = expected
                x0, y0, x1, y1 = box
                np.testing.assert_array_equal(app.exact_preview_full_rgb[y0:y1, x0:x1], patch_pixels)
                self.assertEqual(int(app.exact_preview_full_rgb[0, 0, 0]), 136)
            deadline = time.monotonic() + 1.35
            while time.monotonic() < deadline:
                app.update()
                time.sleep(0.01)
        self.assertEqual(workers, [])

        # A parameter worker blocked during an EV/selection change retires
        # promptly and cannot write its old exposed patch after global refresh.
        entered = threading.Event()
        release = threading.Event()
        actual_recompose = MeteorComposer._incremental_recomposed_object_image
        def delayed_for_exposure(editor, *args, **kwargs):
            if threading.current_thread().name == "meteor-parameter-preview":
                entered.set()
                release.wait(5)
            return actual_recompose(editor, *args, **kwargs)
        with patch.object(MeteorComposer, "_incremental_recomposed_object_image", delayed_for_exposure):
            scales[0].set(145)
            self.assertTrue(self._pump_until(entered.is_set, 2))
            app.selected_object = None
            app._load_selected_object_adjustments()
            app.base_exposure_tenths.set(-10)
            app._base_exposure_changed()
            try:
                self.assertTrue(self._pump_until(lambda: not app._parameter_busy, 2))
            finally:
                release.set()
        self.assertTrue(self._pump_until(
            lambda: app.exact_preview_signature == app._exact_preview_state_signature(), 8
        ), (app.status.get(), app.exact_preview_signature,
            app.exact_preview_loading_signature, app.global_preview_loading_signature,
            getattr(app, "base_exposure_pending_key", None),
            getattr(app, "_parameter_busy", None), getattr(app, "_parameter_pending", None)))
        new_exact = app.exact_preview_full_rgb.copy()
        self.assertEqual(int(new_exact[0, 0, 0]), 48)
        deadline = time.monotonic() + 1.35
        while time.monotonic() < deadline:
            app.update()
            time.sleep(0.01)
        np.testing.assert_array_equal(app.exact_preview_full_rgb, new_exact)

        # A second slider change while the next genuine EV refresh is owed
        # waits for an exposed frame with matching photo/EV provenance.
        app.selected_object = (key, 0)
        app._load_selected_object_adjustments()
        app.base_exposure_tenths.set(5)
        app._base_exposure_changed()
        scales[0].set(160)
        self.assertIsNotNone(getattr(app, "_parameter_exposure_waiting", None))
        self.assertEqual(int(app.exact_preview_full_rgb[0, 0, 0]), 48)
        self.assertTrue(self._pump_until(
            lambda: app.exact_preview_signature == app._exact_preview_state_signature(), 8
        ), (app.status.get(),
            __import__("incremental_parameters")._exposed_frame_matches_owner(app),
            getattr(app, "_parameter_exposure_waiting", None) is not None,
            bool(app.exact_preview_pending_signature),
            bool(app.exact_preview_request_after_id),
            bool(app.global_preview_pending_signature),
            bool(app.global_preview_request_after_id),
            app.exact_preview_loading_signature is not None,
            app.global_preview_loading_signature is not None,
            app._parameter_busy))
        self.assertEqual(int(app.exact_preview_full_rgb[0, 0, 0]), 136)
        self.assertIsNone(getattr(app, "_parameter_exposure_waiting", None))

    def test_pending_exposure_repairs_two_separate_edits_and_rejects_switched_photo(self):
        app = self.app
        path = app.current_path
        key = str(path)
        h, w = app.preview_base.shape[:2]
        source = app.preview_base.copy()
        cv2.line(source, (45, 72), (115, 67), (245, 240, 250), 3)
        cv2.imwrite(str(path), cv2.cvtColor(source, cv2.COLOR_RGB2BGR))
        app.preview_source = app.preview_aligned_source = app.preview_original_source = source
        stroke = Stroke([(45 / (w - 1), 72 / (h - 1)),
                         (115 / (w - 1), 67 / (h - 1))], 10, 3)
        app.strokes[key] = [stroke]
        app.output_mode.set("separate")
        app.view_mode.set("blend")
        app._render_preview()
        self.assertTrue(self._pump_until(
            lambda: app.exact_preview_signature == app._exact_preview_state_signature(), 8
        ))
        submissions = []
        def capture(*args):
            submissions.append(args)
        with patch("live_preview.submit", side_effect=capture):
            app.base_exposure_tenths.set(5)
            app._base_exposure_changed()
            self.assertEqual(len(submissions), 1)
            app.selected_object = (key, 0)
            app._render_preview()
            app.update()
            for dx in (12, 8):
                geometry = app._object_canvas_geometry((key, 0))
                x, y = map(int, geometry["center"])
                app.canvas.event_generate("<ButtonPress-1>", x=x, y=y)
                app.update()
                app.canvas.event_generate("<B1-Motion>", x=x + dx, y=y + 5, state=0x0100)
                app.update()
                app.canvas.event_generate("<ButtonRelease-1>", x=x + dx, y=y + 5)
                app.update()
            self.assertIsNone(app.exact_preview_signature)
            self.assertIsNone(app.global_preview_rgb)
            self.assertGreaterEqual(app.local_preview_revision, 2)
            interim = app.exact_preview_full_rgb.copy()
            boxes = [box for _revision, box in app.local_preview_commit_log]
            self.assertGreaterEqual(len(boxes), 2)
            owner, _job_key, work, done, _failed = submissions[0]
            self.assertIs(owner, app)
            done(work())
            self.assertEqual(int(app.exact_preview_full_rgb[0, 0, 0]), 59)
            self.assertEqual(app.exact_preview_signature, app._exact_preview_state_signature())
            for x0, y0, x1, y1 in boxes[-2:]:
                np.testing.assert_array_equal(
                    app.exact_preview_full_rgb[y0:y1, x0:x1],
                    interim[y0:y1, x0:x1],
                )
            # An old completion for this photo cannot paint another selected photo.
            second = Path(self.temp.name) / "other.tif"
            app.current_path = second
            before_switch = app.exact_preview_full_rgb
            done(work())
            self.assertIs(app.exact_preview_full_rgb, before_switch)

    def test_real_button_click_waits_for_old_preview_and_keeps_canvas(self):
        app = self.app
        old_started = threading.Event()
        old_release = threading.Event()
        detection_started = threading.Event()

        def old_preview(_token):
            old_started.set()
            old_release.wait(3)
            return None

        def detect(_token, *_args):
            detection_started.set()
            return "autodetected", {}, 0, {}

        app.background_tasks.submit("exact_preview_task", old_preview)
        self.assertTrue(old_started.wait(2))
        before = app.preview_rgb
        with patch.object(app, "_auto_detect_worker", side_effect=detect), \
             patch("meteor_composer.messagebox.showinfo"):
            button = app.auto_detect_button
            button.configure(state="normal")
            self.assertTrue(button.winfo_ismapped())
            self.assertNotIn("disabled", button.state())
            x, y = button.winfo_width() // 2, button.winfo_height() // 2
            button.event_generate("<ButtonPress-1>", x=x, y=y)
            app.update()
            button.event_generate("<ButtonRelease-1>", x=x, y=y)
            app.update()
            self.assertTrue(app.candidate_batch_active)
            self.assertFalse(detection_started.is_set())
            self.assertIs(app.preview_rgb, before)
            old_release.set()
            self.assertTrue(self._pump_until(lambda: detection_started.is_set()))
            self.assertTrue(self._pump_until(lambda: not app.candidate_batch_active))
            self.assertIsNone(app.candidate_batch_start_after_id)
            self.assertTrue(app.autosave_path.parent == Path(self.temp.name))

    def test_first_local_edit_detaches_clean_base_cache(self):
        app = self.app
        base = app.preview_base.copy()
        app.preview_base = base
        app.full_display_cache[("base", 1, 1)] = base
        app.exact_preview_full_rgb = base
        app.global_preview_rgb = base
        app.base_exposure_tenths.set(10)
        app.view_mode.set("blend")
        with patch.object(app, "_cancel_deferred_full_preview_work"), \
             patch.object(app, "_render_preview"), \
             patch.object(app, "_global_preview_state_signature", return_value="global"), \
             patch.object(app, "_exact_preview_state_signature", return_value="exact"):
            app._commit_incremental_global_preview(base, dirty_box=(10, 10, 18, 18))
        self.assertFalse(np.shares_memory(app.global_preview_rgb, base))
        self.assertFalse(np.shares_memory(app.exact_preview_full_rgb, base))
        np.testing.assert_array_equal(base, np.full_like(base, 42))

    def test_failed_preview_clears_busy_and_does_not_retry_same_state(self):
        app = self.app
        before = app.preview_rgb
        app.global_preview_signature = "global"
        app.exact_preview_loading_signature = "exact"

        def fail(_token):
            raise MemoryError("allocation refused")

        with patch("meteor_composer.show_copyable_error"), \
             patch.object(app, "_global_preview_state_signature", return_value="global"), \
             patch.object(app, "_exact_preview_state_signature", return_value="exact"):
            app._run_scheduled_worker("exact_preview_task", fail)
            self.assertTrue(self._pump_until(lambda: app.exact_preview_failed_signature == "exact"))
            self.assertIsNone(app.exact_preview_loading_signature)
            self.assertIsNone(app.exact_preview_pending_signature)
            self.assertIs(app.preview_rgb, before)
            with patch.object(app, "_begin_exact_preview") as begin:
                app._schedule_automatic_exact_preview()
                self.assertIsNone(app.exact_preview_request_after_id)
                begin.assert_not_called()
                app.request_exact_preview()
                begin.assert_called_once_with("exact", False)

            app.global_preview_loading_signature = "global"
            app.global_preview_signature = None
            app._run_scheduled_worker("global_preview_task", fail)
            self.assertTrue(self._pump_until(lambda: app.global_preview_failed_signature == "global"))
            self.assertIsNone(app.global_preview_loading_signature)
            self.assertIsNone(app.global_preview_pending_signature)
            app._request_global_preview("global")
            self.assertIsNone(app.global_preview_request_after_id)
            with patch.object(app, "after", return_value="new-timer"):
                app._request_global_preview("changed")
            self.assertEqual(app.global_preview_request_after_id, "new-timer")

    def test_failed_batch_releases_buttons_and_busy_state(self):
        app = self.app
        app.candidate_batch_active = True
        app.auto_detect_button.configure(state="disabled")
        app.detect_current_button.configure(state="disabled")

        def fail(_token):
            raise MemoryError("batch failed")

        with patch("meteor_composer.show_copyable_error"), patch.object(app, "_render_preview"), \
             patch.object(app.auto_detect_button, "configure",
                          wraps=app.auto_detect_button.configure) as configure_all, \
             patch.object(app.detect_current_button, "configure",
                          wraps=app.detect_current_button.configure) as configure_current:
            app._run_scheduled_worker("candidate_batch", fail)
            self.assertTrue(self._pump_until(lambda: not app.candidate_batch_active))
            self.assertTrue(any(call.kwargs.get("state") == "normal"
                                for call in configure_all.call_args_list))
            self.assertTrue(any(call.kwargs.get("state") == "normal"
                                for call in configure_current.call_args_list))


if __name__ == "__main__":
    unittest.main()
