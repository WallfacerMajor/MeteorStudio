"""Real Tk review navigation with a delayed preview and candidate actions."""
from __future__ import annotations

import os
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from meteor_screening import MeteorScreeningWindow, ScreeningCandidate, ScreeningResult


class ScreeningBrowseTests(unittest.TestCase):
    def test_delayed_photo_never_accepts_candidate_actions_on_previous_pixels(self):
        with tempfile.TemporaryDirectory() as folder:
            root_path = Path(folder)
            env = {key: str(root_path / key) for key in ("APPDATA", "LOCALAPPDATA", "TEMP", "TMP")}
            env["METEOR_CACHE_DIR"] = str(root_path / "cache")
            env["METEOR_CACHE_CONFIG"] = str(root_path / "settings.json")
            try:
                with patch.dict(os.environ, env), patch(
                    "meteor_screening.screening_autosave_file_path",
                    return_value=root_path / "autosave.json",
                ):
                    root = tk.Tk()
                    root.withdraw()
                    window = MeteorScreeningWindow(root)
            except tk.TclError as exc:
                self.skipTest(f"Tk display unavailable: {exc}")
            try:
                window._schedule_autosave = lambda *_: None
                window.background_tasks.submit = lambda *args, **kwargs: None
                paths = [str(root_path / f"photo_{i}.jpg") for i in range(3)]
                window.source_dir.set(str(root_path))
                window.results = [ScreeningResult(
                    path, [ScreeningCandidate((5, 5), (55, 25), 90)], 90,
                    analysis_width=80, analysis_height=48,
                ) for path in paths]
                window.files = [Path(path) for path in paths]
                a = np.full((48, 80, 3), 30, np.uint8)
                b = np.full((48, 80, 3), 80, np.uint8)
                window.display_preview_cache[paths[0]] = a
                window._apply_filters(False)
                window.update()
                window.tree.focus_force()
                self.assertEqual(window.preview_render_path, paths[0])

                window.tree.event_generate("<Down>")
                window.update()
                self.assertEqual(window.tree.selection(), ("1",))
                self.assertIs(window.preview_render_rgb, a)
                self.assertEqual(window.canvas.find_withtag("candidate-overlay"), ())
                self.assertTrue(window.canvas.find_withtag("preview-loading"))
                self.assertEqual(window._queue_after_delay, 16)
                self.assertEqual(window.candidate_status.get(), "等待预览")
                self.assertIn("photo_1.jpg", window.status.get())
                self.assertIn("disabled", window.candidate_label_buttons[0].state())
                for button in (window.manual_mark_button, window.select_all_candidates_button,
                               window.remove_selected_candidates_button,
                               window.remove_all_candidates_button):
                    self.assertIn("disabled", button.state())
                window._label_candidate("meteor")
                window._remove_all_candidates()
                window._select_all_candidates()
                window.tree.event_generate("<KeyPress-1>")
                window.tree.event_generate("<KeyRelease-1>")
                window.update()
                self.assertEqual(window.results[1].candidates[0].label, "")
                self.assertEqual(len(window.results[1].candidates), 1)
                self.assertNotIn(paths[1], window.decisions)

                # A late B result is allowed to fill cache, but not to replace C.
                window.tree.event_generate("<Down>")
                window.update()
                self.assertEqual(window.tree.selection(), ("2",))
                window.work_queue.put(("proxy_preview", window.analysis_generation,
                                       str(root_path), paths[1], b))
                window._poll_queue()
                self.assertEqual(window.preview_path, paths[2])
                self.assertIs(window.preview_render_rgb, a)
                self.assertEqual(window.candidate_status.get(), "等待预览")
                self.assertIn("photo_2.jpg", window.status.get())

                window.tree.event_generate("<Up>")
                window.update()
                self.assertEqual(window.preview_render_path, paths[1])
                self.assertIs(window.preview_render_rgb, b)
                self.assertFalse(window.canvas.find_withtag("preview-loading"))
                self.assertEqual(window._queue_after_delay, 120)
                self.assertNotIn("disabled", window.candidate_label_buttons[0].state())
                self.assertNotIn("disabled", window.manual_mark_button.state())
                self.assertNotIn("disabled", window.select_all_candidates_button.state())
                window.tree.event_generate("<KeyPress-1>")
                window.tree.event_generate("<KeyRelease-1>")
                window.update()
                self.assertEqual(window.results[1].candidates[0].label, "meteor")
                window.tree.event_generate("<Down>")
                window.update()
                window.work_queue.put(("proxy_preview_error", window.analysis_generation,
                                       str(root_path), paths[2], "损坏的图片"))
                window._poll_queue()
                self.assertEqual(window.candidate_status.get(), "预览读取失败")
                self.assertIn("预览读取失败", window.status.get())
                self.assertTrue(window.canvas.find_withtag("preview-loading"))
                self.assertEqual(window._queue_after_delay, 120)
                window._label_candidate("meteor")
                self.assertIn("预览读取失败", window.status.get())
            finally:
                window.destroy()
                root.destroy()

    def test_last_exportable_photo_and_filter_refresh_invalidate_cached_state(self):
        with tempfile.TemporaryDirectory() as folder:
            root_path = Path(folder)
            with patch("meteor_screening.screening_autosave_file_path",
                       return_value=root_path / "autosave.json"):
                root = tk.Tk()
                root.withdraw()
                window = MeteorScreeningWindow(root)
            try:
                window._schedule_autosave = lambda *_: None
                window.background_tasks.submit = lambda *args, **kwargs: None
                paths = [str(root_path / f"night_{i}.jpg") for i in range(3)]
                window.results = [ScreeningResult(path, [], 0) for path in paths]
                window.files = [Path(path) for path in paths]
                window._apply_filters(False)
                window.update()
                self.assertIn("disabled", window.export_button.state())

                window.tree.selection_set("1")
                window.update()
                window.accept_selected()
                self.assertNotIn("disabled", window.export_button.state())
                self.assertIn("保留 1", window.summary.get())
                window.filter_status.set("人工保留")
                window._apply_filters()
                window.update()
                self.assertEqual(window.tree.get_children(), ("1",))
                window.reset_selected()
                self.assertIn("disabled", window.export_button.state())
                self.assertIn("保留 0", window.summary.get())
                window._apply_filters()
                self.assertEqual(window.tree.get_children(), ())

                # A new result list cannot inherit the prior cached paths or
                # export decision, even if the filtering snapshot was empty.
                window.filter_status.set("全部状态")
                window.results = [ScreeningResult(str(root_path / "replacement.jpg"), [], 99)]
                window.files = [Path(window.results[0].path)]
                window._apply_filters(False)
                window.update()
                self.assertNotIn("disabled", window.export_button.state())
                self.assertEqual(window._visible_preview_paths(), [window.results[0].path])
            finally:
                window.destroy()
                root.destroy()
