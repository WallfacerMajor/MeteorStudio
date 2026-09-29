"""Focused Tk checks for the custom preview viewport and hand gesture."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from meteor_composer import MeteorComposer, Stroke, stroke_is_transformed


class CanvasNavigationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.environment = patch.dict(os.environ, {"APPDATA": self.temp.name})
        self.environment.start()
        with patch.object(MeteorComposer, "_restore_autosave"), patch.object(MeteorComposer, "_setup_autosave"):
            self.app = MeteorComposer()
        self.app.autosave_path = Path(self.temp.name) / "autosave.json"
        self.app.geometry("1220x800+20+20")
        self.app.update()
        source = Path(self.temp.name) / "source.tif"
        base = Path(self.temp.name) / "base.tif"
        rgb = np.full((600, 900, 3), 42, dtype=np.uint8)
        cv2.imwrite(str(source), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(base), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        self.app.current_path = source
        self.app.files = [source]
        self.app.pairs = {str(source): base}
        self.app.preview_source = rgb
        self.app.preview_aligned_source = rgb
        self.app.preview_original_source = rgb
        self.app.preview_base = rgb
        self.app.preview_rgb = rgb
        self.app.global_preview_rgb = rgb.copy()
        self.app.current_dims = (900, 600)
        self.app.view_mode.set("source")
        self.app._render_preview()
        self.app.update()

    def tearDown(self):
        self.app.destroy()
        self.environment.stop()
        self.temp.cleanup()

    def _pointer(self, sequence, x, y, **kwargs):
        self.app.canvas.event_generate(
            sequence, x=x, y=y,
            rootx=self.app.canvas.winfo_rootx() + x,
            rooty=self.app.canvas.winfo_rooty() + y,
            **kwargs,
        )
        self.app.update()

    def test_scrollbars_follow_custom_viewport_and_resolution_change(self):
        app = self.app
        self.assertTrue(app.canvas_x_scrollbar.winfo_ismapped())
        self.assertTrue(app.canvas_y_scrollbar.winfo_ismapped())
        app._canvas_fit()
        app.update()
        self.assertEqual(tuple(map(float, app.canvas_x_scrollbar.get())), (0.0, 1.0))
        self.assertEqual(tuple(map(float, app.canvas_y_scrollbar.get())), (0.0, 1.0))
        self.assertIn("disabled", app.canvas_x_scrollbar.state())
        app._canvas_zoom_by(3.0)
        app.update()
        self.assertNotIn("disabled", app.canvas_x_scrollbar.state())
        self.assertNotIn("disabled", app.canvas_y_scrollbar.state())
        app._canvas_scroll("x", "moveto", "0")
        app._canvas_scroll("y", "moveto", "0")
        app.update()
        self.assertAlmostEqual(app.canvas_x_scrollbar.get()[0], 0.0, places=5)
        self.assertAlmostEqual(app.canvas_y_scrollbar.get()[0], 0.0, places=5)
        app._canvas_scroll("x", "moveto", "1")
        app._canvas_scroll("y", "moveto", "1")
        app.update()
        self.assertAlmostEqual(app.canvas_x_scrollbar.get()[1], 1.0, places=5)
        self.assertAlmostEqual(app.canvas_y_scrollbar.get()[1], 1.0, places=5)
        center = (app.canvas_center_x / 900, app.canvas_center_y / 600)
        field = (app.canvas.winfo_width() / (app.canvas_zoom * 900),
                 app.canvas.winfo_height() / (app.canvas_zoom * 600))
        app._present_preview_image(np.full((1200, 1800, 3), 42, np.uint8), False, True)
        app.update()
        self.assertAlmostEqual(app.canvas_center_x / 1800, center[0], places=4)
        self.assertAlmostEqual(app.canvas_center_y / 1200, center[1], places=4)
        self.assertAlmostEqual(app.canvas.winfo_width() / (app.canvas_zoom * 1800), field[0], places=4)
        self.assertAlmostEqual(app.canvas.winfo_height() / (app.canvas_zoom * 1200), field[1], places=4)

    def test_hand_pan_is_view_only_and_tool_shortcuts_return_to_paint(self):
        app = self.app
        self.assertTrue(app.hand_tool_button.cget("image"))
        self.assertEqual(str(app.hand_tool_button.cget("compound")), "none")
        app._canvas_zoom_by(3.0)
        app.update()
        before = (app.canvas_center_x, app.canvas_center_y)
        key = str(app.current_path)
        app.hand_tool_button.invoke()
        self.assertTrue(app.hand_tool.get())
        x = app.canvas.winfo_width() // 2
        y = app.canvas.winfo_height() // 2
        with (patch.object(app, "_invalidate_global_preview") as invalidate,
              patch.object(app, "_start_global_preview_request") as global_request,
              patch.object(app, "_begin_exact_preview") as exact_request):
            self._pointer("<ButtonPress-1>", x, y)
            self._pointer("<B1-Motion>", x + 60, y + 45)
            self.assertIsNotNone(app.canvas_pan_start)
            self._pointer("<ButtonRelease-1>", x + 60, y + 45)
            self.assertIsNone(app.canvas_pan_start)
            self.assertNotEqual((app.canvas_center_x, app.canvas_center_y), before)
            self.assertEqual(len(app.strokes.get(key, [])), 0)
            self.assertEqual(len(app.edit_history.get(key, [])), 0)
            app._set_edit_mode("erase")
            self.assertFalse(app.hand_tool.get())
            app._set_edit_mode("paint")
            app.space_pan_held = True
            self._pointer("<ButtonPress-1>", x, y)
            self.assertTrue(app.canvas_pan_with_left)
            app._space_pan_release()
            self.assertIsNone(app.canvas_pan_start)
            self.assertEqual(len(app.strokes.get(key, [])), 0)
            end = time.monotonic() + 1.45
            while time.monotonic() < end:
                app.update()
                time.sleep(0.025)
            invalidate.assert_not_called()
            global_request.assert_not_called()
            exact_request.assert_not_called()

    def test_size_drag_keeps_ring_at_press_point_and_restores_pointer(self):
        app = self.app
        app.brush_width.set(18)
        app.feather.set(0)
        x, y = app.canvas.winfo_width() // 2, app.canvas.winfo_height() // 2
        self._pointer("<Alt-ButtonPress-3>", x, y)
        self.assertEqual(app.size_drag_origin, (float(x), float(y)))
        ring = next(item for item in app.cursor_items if app.canvas.type(item) == "oval")
        first_box = app.canvas.bbox(ring)
        self._pointer("<Alt-B3-Motion>", x + 50, y + 35)
        ring = next(item for item in app.cursor_items if app.canvas.type(item) == "oval")
        second_box = app.canvas.bbox(ring)
        self.assertAlmostEqual((first_box[0] + first_box[2]) / 2, (second_box[0] + second_box[2]) / 2)
        self.assertAlmostEqual((first_box[1] + first_box[3]) / 2, (second_box[1] + second_box[3]) / 2)
        self.assertGreater(app.brush_width.get(), 18)
        self._pointer("<Alt-ButtonRelease-3>", x + 50, y + 35)
        self.assertIsNone(app.size_drag_origin)
        self.assertIsNone(app.size_drag)

    def test_source_menu_restores_group_geometry_without_full_rebuild(self):
        app = self.app
        key = str(app.current_path)
        app.strokes[key] = [
            Stroke([(0.2, 0.3), (0.28, 0.32)], 11, 3, group_id="g", offset_x=26),
            Stroke([(0.28, 0.32), (0.35, 0.34)], 9, 2, group_id="g", offset_x=26),
            Stroke([(0.7, 0.6), (0.8, 0.62)], 7, 1, offset_x=13),
        ]
        before_other = app.strokes[key][2].offset_x
        app.context_stroke_index = 1
        with (patch.object(app, "_invalidate_global_preview") as invalidate,
              patch.object(app, "_start_global_preview_request") as global_request,
              patch.object(app, "_begin_exact_preview") as exact_request,
              patch.object(app, "_queue_object_roi_refinement") as local_roi):
            app._restore_context_stroke_geometry()
            self.assertEqual([s.offset_x for s in app.strokes[key]], [0, 0, before_other])
            self.assertEqual(app.edit_history[key][-1][0], "group_transform")
            self.assertEqual(len(app.edit_history[key]), 1)
            self.assertTrue(all(not stroke_is_transformed(s) for s in app.strokes[key][:2]))
            local_roi.assert_called_once()
            invalidate.assert_not_called()
            global_request.assert_not_called()
            exact_request.assert_not_called()

    def test_blend_mask_selection_and_h_leave_fusion_pixels_unchanged(self):
        app = self.app
        key_a = str(app.current_path)
        path_b = Path(self.temp.name) / "second.tif"
        app.files.append(path_b)
        app.pairs[str(path_b)] = app.pairs[key_a]
        app.tree.insert("", "end", iid="0", values=("source",))
        app.tree.insert("", "end", iid="1", values=("second",))
        app.strokes[key_a] = [Stroke([(0.2, 0.3), (0.3, 0.3)], 12, 2)]
        app.strokes[str(path_b)] = [Stroke([(0.7, 0.65), (0.8, 0.65)], 12, 2)]
        app.view_mode.set("blend")
        app.tree.selection_set("0")
        original = app.global_preview_rgb.copy()
        app._refresh_blend_mask_overlay()
        box_a = app.preview_mask_overlay[1]
        app.tree.selection_set("1")
        app._refresh_blend_mask_overlay()
        box_b = app.preview_mask_overlay[1]
        self.assertNotEqual(box_a, box_b)
        app.preview_rgb = original
        with (patch.object(app, "_invalidate_global_preview") as invalidate,
              patch.object(app, "_start_global_preview_request") as global_request,
              patch.object(app, "_begin_exact_preview") as exact_request):
            app._mask_hold_press(type("Event", (), {"widget": app.canvas})())
            self.assertFalse(app.show_mask.get())
            app._mask_hold_release()
            self.assertTrue(app.show_mask.get())
            self.assertTrue(np.array_equal(app.global_preview_rgb, original))
            invalidate.assert_not_called()
            global_request.assert_not_called()
            exact_request.assert_not_called()

    def test_finished_exact_preview_rejects_stale_delayed_request(self):
        app = self.app
        signature = app._exact_preview_state_signature()
        app.exact_preview_signature = signature
        app.exact_preview_pending_signature = signature
        with patch.object(app, "_begin_exact_preview") as begin:
            app._start_automatic_exact_preview()
            begin.assert_not_called()
        self.assertIsNone(app.exact_preview_pending_signature)


if __name__ == "__main__":
    unittest.main()
