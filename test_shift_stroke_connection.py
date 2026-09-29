"""Focused real-Tk regression for click, Shift-click and local composite history."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from meteor_composer import (
    MeteorComposer, auto_optimized_stroke, compose_meteor_sources,
)


class ShiftStrokeConnectionTests(unittest.TestCase):
    def test_one_object_per_connected_path_and_local_history(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(os.environ, {"APPDATA": folder}):
                with patch.object(MeteorComposer, "_restore_autosave"), patch.object(MeteorComposer, "_setup_autosave"):
                    app = MeteorComposer()
                app.autosave_path = Path(folder) / "autosave.json"
                app.geometry("1180x760+40+40")
                try:
                    app.update()
                    source_path = Path(folder) / "source.tif"
                    base_path = Path(folder) / "base.tif"
                    base = np.full((240, 360, 3), 16, dtype=np.uint8)
                    source = base.copy()
                    cv2.line(source, (45, 95), (285, 95), (220, 220, 220), 5)
                    cv2.imwrite(str(source_path), cv2.cvtColor(source, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(base_path), cv2.cvtColor(base, cv2.COLOR_RGB2BGR))
                    key = str(source_path)
                    app.current_path = source_path
                    app.files = [source_path]
                    app.pairs = {key: base_path}
                    app.preview_source = source
                    app.preview_aligned_source = source
                    app.preview_original_source = source
                    app.preview_base = base
                    app.preview_rgb = source
                    app.global_preview_rgb = base.copy()
                    app.current_dims = (360, 240)
                    app.output_mode.set("combined")
                    app.view_mode.set("source")
                    app.brush_width.set(12)
                    app.feather.set(0)
                    app._render_preview()
                    app.update()
                    app._canvas_fit()
                    app.update()
                    x0, y0, x1, y1 = app.display_box

                    def point(px, py):
                        return (round(x0 + px / 360 * (x1 - x0)), round(y0 + py / 240 * (y1 - y0)))

                    def click(px, py, shift=False):
                        x, y = point(px, py)
                        state = 0x0001 if shift else 0
                        app.canvas.event_generate("<ButtonPress-1>", x=x, y=y, state=state)
                        app.canvas.event_generate("<ButtonRelease-1>", x=x, y=y, state=state)
                        app.update()

                    click(45, 95)
                    self.assertEqual(len(app.strokes[key]), 1)
                    self.assertEqual(len(app.strokes[key][0].points), 1)
                    click(165, 95, shift=True)
                    self.assertEqual(len(app.strokes[key]), 1)
                    self.assertEqual(len(app.strokes[key][0].points), 2)
                    self.assertEqual(app.edit_history[key][-1][0], "extend")
                    prepared = auto_optimized_stroke(
                        app._preview_clone(app.strokes[key][0], 360),
                        bool(app.adjustment_defaults.get("auto_optimize", True)),
                    )
                    expected, _ = compose_meteor_sources(
                        source, source, base.copy(), [prepared], *app._object_composite_settings(key),
                    )
                    np.testing.assert_allclose(app.global_preview_rgb, expected, atol=1)
                    click(285, 95, shift=True)
                    self.assertEqual(len(app.strokes[key]), 1)
                    self.assertEqual(len(app.strokes[key][0].points), 3)
                    self.assertEqual(app._history_action_label(app.edit_history[key][-1]), "续接画笔蒙版")
                    app.undo_stroke()
                    self.assertEqual(len(app.strokes[key][0].points), 2)
                    app.undo_stroke()
                    self.assertEqual(len(app.strokes[key][0].points), 1)
                    app.redo_stroke()
                    app.redo_stroke()
                    self.assertEqual(len(app.strokes[key]), 1)
                    self.assertEqual(len(app.strokes[key][0].points), 3)
                    click(80, 175)
                    self.assertEqual(len(app.strokes[key]), 2)
                    self.assertEqual(len(app.strokes[key][0].points), 3)
                    self.assertEqual(len(app.strokes[key][1].points), 1)
                    # A newly selected source or changed tool cannot extend the old line.
                    app._set_edit_mode("erase")
                    self.assertFalse(app.shift_anchors)
                    app._set_edit_mode("paint")
                    click(120, 175, shift=True)
                    self.assertEqual(len(app.strokes[key]), 3)
                    self.assertEqual(len(app.strokes[key][2].points), 1)
                    image = app.global_preview_rgb.copy()
                    deadline = time.monotonic() + 1.35
                    while time.monotonic() < deadline:
                        app.update()
                        time.sleep(0.02)
                    self.assertEqual(len(app.strokes[key]), 3)
                    np.testing.assert_array_equal(app.global_preview_rgb, image)
                    saved = app._project_data()
                    self.assertEqual([len(item["points"]) for item in saved["strokes"][key]], [3, 1, 1])
                    app._apply_project_data(saved)
                    self.assertEqual([len(item.points) for item in app.strokes[key]], [3, 1, 1])
                    self.assertFalse(app.shift_anchors)
                finally:
                    app.destroy()


if __name__ == "__main__":
    unittest.main()
