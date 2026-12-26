"""Real Tk checks for the screening source path field."""
from __future__ import annotations

import os
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path
from tkinter import ttk
from unittest.mock import patch

import numpy as np

from meteor_screening import MeteorScreeningWindow, ScreeningResult
from ui_theme import apply_theme


class ScreeningPathEntryTests(unittest.TestCase):
    def test_full_width_leaf_tooltip_and_native_edit(self):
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
                root = tk.Tk()
                root.withdraw()
                apply_theme(root)
                window = MeteorScreeningWindow(root)
                try:
                    window.autosave_path = temp / "isolated-autosave.json"
                    window._schedule_autosave = lambda *_: None
                    window.geometry("2100x1200+100+100")
                    window.deiconify()
                    window.update()
                    entry = next(child for child in window.screening_settings.winfo_children()
                                 if isinstance(child, ttk.Entry))
                    output = next(child for child in window.handoff_group.winfo_children()[0].winfo_children()
                                  if isinstance(child, ttk.Entry))
                    self.assertEqual(entry.grid_info()["columnspan"], 2)
                    self.assertEqual(output.grid_info()["columnspan"], 1)
                    self.assertTrue(any(isinstance(child, ttk.Button)
                                        for child in output.master.winfo_children()))
                    path = str(temp / ("long_directory_name_" * 8) / "final_shoot_folder")
                    window._restoring_autosave = True
                    window.source_dir.set(path)
                    window._restoring_autosave = False
                    window.results = [ScreeningResult(str(temp / "sample.jpg"), [], 0)]
                    window.files = [Path(window.results[0].path)]
                    window.display_preview_cache[window.results[0].path] = np.zeros((90, 160, 3), np.uint8)
                    window._ensure_proxy_previews = lambda: None
                    window._apply_filters(False)
                    window.update()
                    entry.xview_moveto(0)
                    entry.event_generate("<Configure>")
                    window.update()
                    self.assertEqual(window.source_dir.get(), path)
                    self.assertGreater(entry.xview()[0], 0)
                    self.assertLessEqual(entry.winfo_width(), window.screening_settings.winfo_width())
                    before = (window.analysis_generation, window.preview_zoom,
                              window.preview_pan_x, window.preview_pan_y)
                    entry.event_generate("<Enter>")
                    deadline = time.monotonic() + 1.5
                    while entry._path_tip["popup"] is None and time.monotonic() < deadline:
                        window.update()
                        time.sleep(0.02)
                    popup = entry._path_tip["popup"]
                    self.assertIsNotNone(popup)
                    self.assertEqual(popup.winfo_children()[0].cget("text"), path)
                    self.assertEqual(before, (window.analysis_generation, window.preview_zoom,
                                              window.preview_pan_x, window.preview_pan_y))
                    window.update_idletasks()
                    time.sleep(0.2)
                    window.update()
                    entry.event_generate("<Leave>")
                    entry.focus_force()
                    window.update()
                    entry.icursor(0)
                    entry.insert(0, "X")
                    window.update()
                    self.assertEqual(entry.index("insert"), 1)
                    self.assertEqual(window.source_dir.get(), "X" + path)
                    entry.selection_range(0, "end")
                    self.assertEqual(entry.selection_get(), "X" + path)
                    entry.event_generate("<Control-c>")
                    window.update()
                    self.assertEqual(window.clipboard_get(), "X" + path)
                    entry.delete(0, "end")
                    entry.event_generate("<Control-v>")
                    window.update()
                    self.assertEqual(window.source_dir.get(), "X" + path)
                finally:
                    window.destroy()
                    root.destroy()
