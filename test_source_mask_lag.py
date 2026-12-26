"""Real-Tk regression for source-mask editing on a full-resolution canvas."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from meteor_composer import MeteorComposer, Stroke


class SourceMaskLatencyTests(unittest.TestCase):
    def test_alt_temporary_tool_is_stable_for_both_base_tools_and_focus_loss(self):
        """Real Tk key delivery must never leave the opposite tool stuck."""
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"APPDATA": folder}):
            with patch.object(MeteorComposer, "_restore_autosave"):
                app = MeteorComposer()
            app.geometry("1050x720+2600+2600")
            try:
                app.update()
                # A native keyboard test needs a real Tk focus owner.  After
                # an earlier Tk root is destroyed, Windows may leave an
                # off-screen replacement window with ``focus_get() is None``;
                # force the application focus before emitting the real Tk
                # key sequence.
                app.focus_force()
                app.canvas.focus_set()
                app.update()
                self.assertIs(app.focus_get(), app.canvas)
                for base, temporary in (("paint", "erase"), ("erase", "paint")):
                    # Tk on Windows has no synthetic keycode for Alt_R, so the
                    # real-event repetition uses the actual Alt keycode (18).
                    # The Alt_R state path is checked directly below.
                    for _round in range(10):
                        app._set_edit_mode(base)
                        app.canvas.focus_set()
                        app.canvas.event_generate("<KeyPress-Alt_L>")
                        app.update()
                        self.assertEqual(app.edit_mode.get(), temporary)
                        app.canvas.event_generate("<KeyRelease-Alt_L>")
                        app.update()
                        self.assertEqual(app.edit_mode.get(), base)

                    right = SimpleNamespace(widget=app.canvas, keysym="Alt_R")
                    app._temporary_alt_press(right)
                    self.assertEqual(app.edit_mode.get(), temporary)
                    app._temporary_alt_release(right)
                    self.assertEqual(app.edit_mode.get(), base)

                    app._set_edit_mode(base)
                    app.canvas.focus_set()
                    app.canvas.event_generate("<KeyPress-Alt_L>")
                    app.update()
                    self.assertEqual(app.edit_mode.get(), temporary)
                    app.save_project_button.focus_set()
                    app.update()
                    self.assertEqual(app.edit_mode.get(), base)

                    app.canvas.focus_set()
                    app.canvas.event_generate("<KeyPress-Alt_L>")
                    app.update()
                    self.assertEqual(app.edit_mode.get(), temporary)
                    app.canvas.event_generate("<Leave>")
                    app.update()
                    self.assertEqual(app.edit_mode.get(), base)
            finally:
                app.destroy()

    def test_8k_source_paint_erase_shift_and_alt_are_viewport_local(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"APPDATA": folder}):
            with patch.object(MeteorComposer, "_restore_autosave"):
                app = MeteorComposer()
            app.autosave_path = Path(folder) / "isolated-autosave.json"
            app.geometry("1220x820+2600+2600")
            try:
                app.update()
                width, height = 7952, 5304
                source_path = Path(folder) / "source.tif"
                base_path = Path(folder) / "base.tif"
                # One source buffer is deliberately shared by the source/base
                # fixtures.  The test measures editor allocations, not decoder
                # cache pressure, while still exercising 8K canvas coordinates.
                frame = np.zeros((height, width, 3), dtype=np.uint8)
                key = str(source_path)
                app.current_path = source_path
                app.files = [source_path]
                app.pairs = {key: base_path}
                app.preview_source = frame
                app.preview_aligned_source = frame
                app.preview_original_source = frame
                app.preview_base = frame
                app.preview_rgb = frame
                app.global_preview_rgb = frame.copy()
                app.current_dims = (width, height)
                app.output_mode.set("combined")
                app.view_mode.set("source")
                app.adjustment_defaults["auto_optimize"] = False
                # Existing automatic masks deliberately span the photograph. A
                # full union would allocate a 8K float alpha frame here.
                app.strokes[key] = [
                    Stroke(
                        [(0.02 + (index % 8) * 0.12, 0.04 + (index // 8) * 0.15),
                         (0.10 + (index % 8) * 0.12, 0.08 + (index // 8) * 0.15)],
                        20, 5, auto_score=78, locked=True,
                    )
                    for index in range(40)
                ]
                with patch("meteor_composer.transformed_mask_crop", side_effect=AssertionError("full mask union")):
                    app._render_preview()
                    app.update()
                    app._canvas_fit()
                    app.update()
                    self.assertIsNotNone(app.source_mask_viewport_cache)
                    overlay = app.source_mask_viewport_cache[1]
                    self.assertIsNotNone(overlay)
                    # Fit view alpha is limited to a display-scale virtual mask,
                    # never the 42 MP source canvas.
                    self.assertLess(overlay[0].nbytes, 8 << 20)

                    x0, y0, x1, y1 = app.display_box
                    def canvas_point(nx, ny):
                        return (round(x0 + nx * (x1 - x0)), round(y0 + ny * (y1 - y0)))

                    def drag(start, end, *, state=0, steps=14):
                        sx, sy = canvas_point(*start)
                        ex, ey = canvas_point(*end)
                        app.canvas.event_generate("<ButtonPress-1>", x=sx, y=sy, state=state)
                        timings = []
                        for step in range(1, steps + 1):
                            began = time.perf_counter()
                            app.canvas.event_generate(
                                "<B1-Motion>", x=round(sx + (ex-sx)*step/steps),
                                y=round(sy + (ey-sy)*step/steps), state=state,
                            )
                            app.update()
                            timings.append(time.perf_counter() - began)
                        app.canvas.event_generate("<ButtonRelease-1>", x=ex, y=ey, state=state)
                        app.update()
                        return timings

                    workers = {"global": 0, "exact": 0, "validation": 0}
                    with (patch.object(app, "_start_global_preview_request", side_effect=lambda *_a: workers.__setitem__("global", workers["global"] + 1)),
                          patch.object(app, "_start_automatic_exact_preview", side_effect=lambda *_a: workers.__setitem__("exact", workers["exact"] + 1)),
                          patch.object(app, "_schedule_global_exact_validation", side_effect=lambda *_a: workers.__setitem__("validation", workers["validation"] + 1)),
                          patch("meteor_composer.ImageTk.PhotoImage", wraps=__import__("meteor_composer").ImageTk.PhotoImage) as photo):
                        app.brush_width.set(18)
                        app.feather.set(3)
                        motion_times = drag((0.22, 0.42), (0.36, 0.45))
                        self.assertLess(max(motion_times), 0.12, motion_times)
                        self.assertEqual(photo.call_count, 0, "motion must keep the existing Tk image")
                        self.assertEqual(len(app.strokes[key]), 41)

                        # Shift extends the last compatible paint object.  The
                        # path still commits once and retains previous points.
                        shift_times = drag((0.36, 0.45), (0.43, 0.48), state=0x0001)
                        self.assertLess(max(shift_times), 0.12, shift_times)
                        self.assertEqual(len(app.strokes[key]), 41)
                        self.assertGreaterEqual(len(app.strokes[key][-1].points), 2)

                        app._set_edit_mode("erase")
                        erase_times = drag((0.30, 0.44), (0.33, 0.45))
                        self.assertLess(max(erase_times), 0.12, erase_times)
                        self.assertTrue(app.strokes[key][-1].erase)

                        app._set_edit_mode("paint")
                        app.canvas.focus_set()
                        app.canvas.event_generate("<KeyPress-Alt_L>")
                        app.update()
                        self.assertEqual(app.edit_mode.get(), "erase")
                        alt_times = drag((0.46, 0.48), (0.48, 0.49), state=app.alt_state_mask)
                        self.assertLess(max(alt_times), 0.12, alt_times)
                        app.canvas.event_generate("<KeyRelease-Alt_L>")
                        app.update()
                        self.assertEqual(app.edit_mode.get(), "paint")

                    before_undo = app._clone_strokes(app.strokes[key])
                    app.undo_stroke(); app.redo_stroke()
                    self.assertEqual(app.strokes[key], before_undo)
                    deadline = time.monotonic() + 1.70
                    while time.monotonic() < deadline:
                        app.update()
                        time.sleep(0.02)
                    self.assertEqual(workers, {"global": 0, "exact": 0, "validation": 0})
                    self.assertIsNone(app.global_preview_request_after_id)
                    self.assertIsNone(app.exact_preview_request_after_id)
                    self.assertIsNone(app.global_exact_after_id)
                    self.assertTrue(app.autosave_path.is_file())
            finally:
                app.destroy()


if __name__ == "__main__":
    unittest.main()
