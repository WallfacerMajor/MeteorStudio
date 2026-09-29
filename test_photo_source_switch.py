"""Focused real-Tk test for the per-photo source action and atomic history."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from meteor_composer import MeteorComposer, Stroke


class PhotoSourceSwitchTests(unittest.TestCase):
    def test_action_cell_switches_all_strokes_and_restores_mixed_history(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"APPDATA": folder}):
            with patch.object(MeteorComposer, "_restore_autosave"), patch.object(MeteorComposer, "_setup_autosave"):
                app = MeteorComposer()
            app.autosave_path = Path(folder) / "autosave.json"
            app.geometry("1120x730+45+45")
            try:
                aligned = Path(folder) / "aligned.tif"
                original = Path(folder) / "original.tif"
                other = Path(folder) / "other.tif"
                base_path = Path(folder) / "base.tif"
                base = np.full((180, 280, 3), 12, dtype=np.uint8)
                source_a = base.copy()
                source_b = base.copy()
                cv2.line(source_a, (40, 65), (200, 65), (175, 180, 190), 3)
                cv2.line(source_b, (40, 65), (200, 65), (210, 190, 175), 3)
                for path, array in ((aligned, source_a), (original, source_b), (other, source_a), (base_path, base)):
                    cv2.imwrite(str(path), cv2.cvtColor(array, cv2.COLOR_RGB2BGR))
                key, other_key = str(aligned), str(other)
                app.files = [aligned, other]
                app.pairs = {key: base_path, other_key: base_path}
                app.original_sources = {key: original}
                app.strokes = {
                    key: [
                        Stroke([(0.2, 0.36), (0.5, 0.36)], 10, 2, locked=True, source_mode="aligned"),
                        Stroke([(0.55, 0.36), (0.8, 0.36)], 9, 2, source_mode="original", offset_x=3),
                        Stroke([(0.55, 0.36)], 12, 0, erase=True, source_mode="original"),
                    ],
                    other_key: [Stroke([(0.25, 0.4)], 8, 0, source_mode="aligned")],
                }
                app.tree.insert("", "end", iid="0", text=aligned.name)
                app.tree.insert("", "end", iid="1", text=other.name)
                app.current_path = aligned
                app.preview_source = source_a
                app.preview_aligned_source = source_a
                app.preview_original_source = source_b
                app.preview_base = base
                app.preview_rgb = source_a
                app.global_preview_rgb = base.copy()
                app.current_dims = (280, 180)
                app.output_mode.set("combined")
                app.view_mode.set("source")
                app.material_list.refresh()
                app.update()
                self.assertEqual(app.tree.set("0", "switch"), "⇄")
                self.assertEqual(app.tree.set("1", "switch"), "")
                x, y, w, h = app.tree.bbox("0", "switch")
                app.tree.event_generate("<ButtonPress-1>", x=x + w // 2, y=y + h // 2)
                app.tree.event_generate("<ButtonRelease-1>", x=x + w // 2, y=y + h // 2)
                deadline = time.monotonic() + 5
                while app.pending_batch_source is not None and time.monotonic() < deadline:
                    app.update()
                    time.sleep(0.02)
                app.update()
                self.assertIsNone(app.pending_batch_source)
                self.assertIn(key, app.use_original_sources)
                self.assertEqual([item.source_mode for item in app.strokes[key]], ["original"] * 3,
                                 (app.status.get(), app.tree.selection(), app.edit_history.get(key)))
                self.assertTrue(app.strokes[key][0].locked)
                self.assertEqual(app.strokes[key][1].offset_x, 3)
                self.assertEqual(app.strokes[other_key][0].source_mode, "aligned")
                self.assertEqual(len(app.edit_history[key]), 1)
                self.assertEqual(app.edit_history[key][0][0], "batch_source")
                app.undo_stroke()
                self.assertNotIn(key, app.use_original_sources)
                self.assertEqual([item.source_mode for item in app.strokes[key]],
                                 ["aligned", "original", "original"])
                app.redo_stroke()
                self.assertIn(key, app.use_original_sources)
                self.assertEqual([item.source_mode for item in app.strokes[key]], ["original"] * 3)
                saved = app._project_data()
                self.assertIn(key, saved["use_original_sources"])
                self.assertEqual([item["source_mode"] for item in saved["strokes"][key]], ["original"] * 3)
                frame = app.global_preview_rgb.copy()
                deadline = time.monotonic() + 1.35
                while time.monotonic() < deadline:
                    app.update()
                    time.sleep(0.02)
                np.testing.assert_array_equal(app.global_preview_rgb, frame)
            finally:
                app.destroy()


if __name__ == "__main__":
    unittest.main()
