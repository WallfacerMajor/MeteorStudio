"""Focused real-Tk tests for Alt/right-drag brush and eraser sizing."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from meteor_composer import MeteorComposer


class BrushSizeGestureTests(unittest.TestCase):
    def test_alt_right_drag_targets_selected_tool_and_never_edits_masks(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"APPDATA": folder}):
            with patch.object(MeteorComposer, "_restore_autosave"), patch.object(MeteorComposer, "_setup_autosave"):
                app = MeteorComposer()
            app.autosave_path = Path(folder) / "autosave.json"
            try:
                app.geometry("1180x760+40+40")
                app.update()
                source_path = Path(folder) / "source.tif"
                base_path = Path(folder) / "base.tif"
                rgb = np.full((240, 360, 3), 28, dtype=np.uint8)
                cv2.imwrite(str(source_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(base_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                key = str(source_path)
                app.current_path = source_path
                app.files = [source_path]
                app.pairs = {key: base_path}
                app.preview_source = rgb
                app.preview_aligned_source = rgb
                app.preview_original_source = rgb
                app.preview_base = rgb
                app.preview_rgb = rgb
                app.global_preview_rgb = rgb.copy()
                app.current_dims = (360, 240)
                app.view_mode.set("source")
                app.feather.set(0)
                app._render_preview()
                app.update()
                x0, y0, x1, y1 = app.display_box
                x, y = int((x0 + x1) / 2), int((y0 + y1) / 2)

                def event(sequence, x_offset=0, state=None):
                    options = dict(
                        x=x + x_offset, y=y, rootx=app.canvas.winfo_rootx() + x + x_offset,
                        rooty=app.canvas.winfo_rooty() + y,
                    )
                    if state is not None:
                        options["state"] = state
                    app.canvas.event_generate(sequence, **options)
                    app.update()

                before_viewport = (app.canvas_zoom, app.canvas_center_x, app.canvas_center_y, app.display_box)
                with (patch.object(app, "_invalidate_global_preview") as invalidate,
                      patch.object(app, "_start_global_preview_request") as global_request,
                      patch.object(app, "_begin_exact_preview") as exact_request,
                      patch.object(app.mask_menu, "tk_popup") as menu):
                    app.brush_width.set(18)
                    app.eraser_width.set(40)
                    self.assertEqual(app.alt_state_mask, 0x20000)
                    # Tk/Windows puts NumLock at 0x8. It must remain an
                    # ordinary right-click, never a size gesture.
                    event("<ButtonPress-3>", state=0x0008)
                    self.assertIsNone(app.size_drag)
                    event("<ButtonRelease-3>", state=0x0008)
                    # Alt has temporarily changed the displayed tool to erase.
                    app.alt_previous_mode = "paint"
                    app.edit_mode.set("erase")
                    event("<Alt-ButtonPress-3>")
                    self.assertEqual(app.size_drag[0], "paint")
                    self.assertEqual(app.edit_mode.get(), "paint")
                    event("<Alt-B3-Motion>", 40)
                    self.assertEqual(app.brush_width.get(), 38)
                    self.assertEqual(app.eraser_width.get(), 40)
                    self.assertTrue(any(app.canvas.type(item) == "text" for item in app.cursor_items))
                    app.cursor_position = (float(x1 - 5), float(y))
                    app._update_brush_cursor()
                    label = next(item for item in app.cursor_items if app.canvas.type(item) == "text")
                    self.assertLessEqual(app.canvas.bbox(label)[2], min(app.canvas.winfo_width() - 6, x1 - 6))
                    event("<Alt-ButtonRelease-3>", 40)
                    self.assertIsNone(app.size_drag)
                    self.assertEqual(app.edit_mode.get(), "erase")
                    self.assertEqual(app.brush_width.get(), 38)
                    self.assertEqual(len(app.strokes.get(key, [])), 0)
                    menu.assert_not_called()

                    # Escape cancels the next adjustment without changing history.
                    event("<Alt-ButtonPress-3>")
                    event("<Alt-B3-Motion>", -30)
                    self.assertLess(app.brush_width.get(), 38)
                    app._cancel_active_stroke()
                    self.assertEqual(app.brush_width.get(), 38)
                    self.assertIsNone(app.size_drag)
                    event("<Alt-ButtonRelease-3>", -30)

                    # Switching to the eraser keeps the brush width independent.
                    app._restore_alt_tool()
                    app._set_edit_mode("erase")
                    event("<Alt-ButtonPress-3>")
                    self.assertIsNotNone(app.size_drag)
                    self.assertEqual(app.size_drag[0], "erase")
                    event("<Alt-B3-Motion>", -20)
                    self.assertEqual(app.eraser_width.get(), 30)
                    event("<Alt-ButtonRelease-3>", -20)
                    self.assertEqual(app.eraser_width.get(), 30)
                    self.assertEqual(app.brush_width.get(), 38)
                    self.assertEqual(len(app.edit_history.get(key, [])), 0)

                    # Alt-up before mouse-up ends the gesture and restores the tool.
                    event("<Alt-ButtonPress-3>")
                    event("<Alt-B3-Motion>", 20)
                    app._temporary_alt_release()
                    self.assertIsNone(app.size_drag)
                    self.assertEqual(app.edit_mode.get(), "erase")
                    event("<ButtonRelease-3>", 20, state=0)

                    # Leaving the canvas and losing focus both release the grab.
                    event("<Alt-ButtonPress-3>")
                    event("<Alt-B3-Motion>", 12)
                    app.canvas.event_generate("<Leave>", x=x + 12, y=y, state=app.alt_state_mask | 0x0400)
                    app.update()
                    self.assertIsNone(app.size_drag)
                    self.assertIsNot(app.canvas.grab_current(), app.canvas)
                    event("<Alt-ButtonRelease-3>", 12)
                    event("<Alt-ButtonPress-3>")
                    event("<Alt-B3-Motion>", -12)
                    app._size_drag_focus_out(SimpleNamespace(widget=app))
                    self.assertIsNone(app.size_drag)
                    self.assertIsNot(app.canvas.grab_current(), app.canvas)
                    event("<Alt-ButtonRelease-3>", -12)

                    # A right-button press during an unfinished left stroke
                    # cannot resize or discard that stroke.
                    app._set_edit_mode("paint")
                    event("<ButtonPress-1>", state=0)
                    held_width = app.brush_width.get()
                    self.assertTrue(app.active_points)
                    event("<Alt-ButtonPress-3>")
                    self.assertIsNone(app.size_drag)
                    self.assertEqual(app.brush_width.get(), held_width)
                    event("<Alt-ButtonRelease-3>")
                    event("<ButtonRelease-1>", state=0)
                    self.assertEqual(len(app.strokes[key]), 1)
                    self.assertFalse(app.strokes[key][0].erase)
                    self.assertEqual(app.strokes[key][0].width, held_width)
                    self.assertEqual(
                        (app.canvas_zoom, app.canvas_center_x, app.canvas_center_y, app.display_box),
                        before_viewport,
                    )
                    deadline = time.monotonic() + 1.45
                    while time.monotonic() < deadline:
                        app.update()
                        time.sleep(0.02)
                    invalidate.assert_not_called()
                    global_request.assert_not_called()
                    exact_request.assert_not_called()
            finally:
                app.destroy()


if __name__ == "__main__":
    unittest.main()
