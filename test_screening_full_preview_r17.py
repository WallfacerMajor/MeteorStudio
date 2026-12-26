"""Real Tk navigation and delayed full preview regression."""
from __future__ import annotations

import os
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from meteor_screening import MeteorScreeningWindow, ScreeningResult
from ui_theme import apply_theme


class FullPreviewNavigationTests(unittest.TestCase):
    def test_navigation_cache_priority_mode_and_view(self):
        with tempfile.TemporaryDirectory() as folder:
            temp = Path(folder)
            env = {key: str(temp / key) for key in ("APPDATA", "LOCALAPPDATA", "TMP", "TEMP")}
            env.update(METEOR_RUNTIME_LOG=str(temp / "runtime.log"),
                       METEOR_CACHE_DIR=str(temp / "cache"),
                       METEOR_CACHE_CONFIG=str(temp / "config.json"),
                       OPENBLAS_NUM_THREADS="1")
            with patch.dict(os.environ, env), patch(
                "meteor_screening.screening_autosave_file_path", return_value=temp / "autosave.json"
            ):
                try:
                    root = tk.Tk()
                    root.withdraw()
                    apply_theme(root)
                    window = MeteorScreeningWindow(root)
                except tk.TclError as exc:
                    self.skipTest(str(exc))
                try:
                    window._schedule_autosave = lambda *_: None
                    paths = [str(temp / f"image_{i}.png") for i in range(15)]
                    window.source_dir.set(str(temp))
                    window.results = [ScreeningResult(path, [], 0) for path in paths]
                    window.files = [Path(path) for path in paths]
                    for path in paths:
                        window.display_preview_cache[path] = np.zeros((360, 640, 3), np.uint8)
                    window._ensure_proxy_previews = lambda: None
                    window.full_preview_cache_budget = 6 * 1600 * 900 * 3
                    calls = []
                    fail_once = set()

                    def decode(path, reference):
                        calls.append(str(path))
                        time.sleep(0.035)
                        if str(path) in fail_once:
                            fail_once.remove(str(path))
                            raise OSError("controlled decode failure")
                        return np.full((900, 1600, 3), 50 + len(calls), np.uint8)

                    with patch("meteor_screening.read_screening_display_image", side_effect=decode):
                        window._apply_filters(False)
                        window.update()
                        window.use_original_preview.set(True)
                        window._original_preview_changed()
                        window.preview_zoom = 1.5
                        window.preview_pan_x = 13
                        window.preview_pan_y = -9
                        window._rebuild_preview_overlay()
                        before = (window.preview_zoom, window.preview_pan_x, window.preview_pan_y)
                        self.assertIn("原图载入中", window.status.get())
                        deadline = time.monotonic() + 4
                        while paths[0] not in window.full_preview_cache and time.monotonic() < deadline:
                            window.update()
                            time.sleep(0.01)
                        self.assertIn(paths[0], window.full_preview_cache)
                        self.assertEqual(before, (window.preview_zoom, window.preview_pan_x, window.preview_pan_y))
                        self.assertIn("原图", window.status.get())
                        window.deiconify()
                        window.lift()
                        window.update()
                        window.tree.focus_force()
                        window.tree.event_generate("<Down>")
                        window.update()
                        self.assertEqual(window.tree.selection(), ("1",))
                        window.display_preview_cache.pop(paths[0])
                        window.tree.selection_set("0")
                        window.tree.event_generate("<<TreeviewSelect>>")
                        window.update()
                        self.assertIs(window.preview_render_rgb, window.full_preview_cache[paths[0]])
                        self.assertNotIn("上一张画面", window.status.get())
                        for index in (1, 2, 3, 4, 5, 6, 7, 4, 2):
                            window.tree.selection_set(str(index))
                            window.tree.event_generate("<<TreeviewSelect>>")
                            window.update()
                        deadline = time.monotonic() + 4
                        while paths[2] not in window.full_preview_cache and time.monotonic() < deadline:
                            window.update()
                            time.sleep(0.01)
                        self.assertIn(paths[2], window.full_preview_cache)
                        self.assertLessEqual(len(window.full_preview_cache), 5)
                        self.assertIs(window.preview_render_rgb, window.full_preview_cache[paths[2]])
                        self.assertEqual(window.preview_path, paths[2])
                        self.assertEqual(calls.count(paths[2]), 1)
                        for index in range(3, 13):
                            window.tree.selection_set(str(index))
                            window.tree.event_generate("<<TreeviewSelect>>")
                            deadline = time.monotonic() + 2
                            while paths[index + 1] not in window.full_preview_cache and time.monotonic() < deadline:
                                window.update()
                                time.sleep(0.01)
                            self.assertIn(paths[index + 1], window.full_preview_cache)
                            self.assertLessEqual(len(window.full_preview_cache), 5)
                        self.assertTrue(all(calls.count(path) == 1 for path in paths[3:14]))
                        for index in range(12, 3, -1):
                            window.tree.selection_set(str(index))
                            window.tree.event_generate("<<TreeviewSelect>>")
                            deadline = time.monotonic() + 2
                            while paths[index - 1] not in window.full_preview_cache and time.monotonic() < deadline:
                                window.update()
                                time.sleep(0.01)
                            self.assertIn(paths[index - 1], window.full_preview_cache)
                            self.assertLessEqual(len(window.full_preview_cache), 5)
                        window.tree.selection_set("2")
                        window.tree.event_generate("<<TreeviewSelect>>")
                        window.update()
                        window.use_original_preview.set(False)
                        window._original_preview_changed()
                        window.update()
                        self.assertEqual(window.full_preview_loading, set())
                        self.assertIn("快速预览", window.status.get())
                        self.assertEqual(window._full_preview_pending, [])
                        # A queued result from the previous mode cannot replace the fast frame.
                        window.work_queue.put(("full_preview", window.analysis_generation,
                                               str(temp), paths[2], np.ones((900, 1600, 3), np.uint8),
                                               window._full_preview_epoch - 1))
                        window._poll_queue()
                        self.assertIs(window.preview_render_rgb, window.display_preview_cache[paths[2]])
                        window.full_preview_cache_budget = 100
                        window.use_original_preview.set(True)
                        window._original_preview_changed()
                        deadline = time.monotonic() + 2
                        while paths[2] not in window.full_preview_cache and time.monotonic() < deadline:
                            window.update()
                            time.sleep(0.01)
                        self.assertIn(paths[2], window.full_preview_cache)
                        self.assertEqual(list(window.full_preview_cache), [paths[2]])
                        fail_once.add(paths[1])
                        window.tree.selection_set("1")
                        window.tree.event_generate("<<TreeviewSelect>>")
                        deadline = time.monotonic() + 2
                        while paths[1] not in window._full_preview_failed and time.monotonic() < deadline:
                            window.update()
                            time.sleep(0.01)
                        self.assertIn(paths[1], window._full_preview_failed)
                        self.assertIn("读取失败", window.status.get())
                        self.assertIs(window.preview_render_rgb, window.display_preview_cache[paths[1]])
                        window.use_original_preview.set(False)
                        window._original_preview_changed()
                        window.use_original_preview.set(True)
                        window._original_preview_changed()
                        deadline = time.monotonic() + 2
                        while paths[1] not in window.full_preview_cache and time.monotonic() < deadline:
                            window.update()
                            time.sleep(0.01)
                        self.assertIn(paths[1], window.full_preview_cache)
                        window.source_dir.set(str(temp / "new-source"))
                        window.update()
                        self.assertEqual(window._full_preview_pending, [])
                        self.assertEqual(window.full_preview_cache, {})
                        window.work_queue.put(("full_preview", window.analysis_generation - 1,
                                               str(temp), paths[1], np.ones((900, 1600, 3), np.uint8),
                                               window._full_preview_epoch - 1))
                        window._poll_queue()
                        self.assertEqual(window.full_preview_cache, {})
                finally:
                    window.destroy()
                    root.destroy()
