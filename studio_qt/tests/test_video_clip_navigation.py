"""Native Qt review-card navigation without changing screening decisions."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import studio_qt
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from software_registry import SoftwareRegistry
from studio_qt.app import MainWindow


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class VideoClipNavigationTests(unittest.TestCase):
    def test_edited_clip_replays_twice_and_playback_mode_returns_without_rescan(self):
        fixture = Path(os.environ.get("METEOR_LIVE_QT_FIXTURE", "")).expanduser()
        if not fixture.is_file():
            self.skipTest("reviewed small video fixture unavailable")
        project = json.loads(fixture.read_text(encoding="utf-8"))
        video = Path(project["video_path"])
        original = sha(video)
        row = project["candidates"][0]
        row["accepted"] = False
        row["decision"] = "edited"
        project["manual_ranges"] = [[8, 12]]
        decisions = [(item.get("accepted"), item.get("decision")) for item in project["candidates"]]
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory(prefix="qt-clip-nav-") as temporary:
            root = Path(temporary)
            copy = root / "reviewed.json"
            copy.write_text(json.dumps(project, ensure_ascii=False), encoding="utf-8")
            window = MainWindow(autosave_path=root / "autosave.meteorqt",
                                settings=QSettings(str(root / "settings.ini"), QSettings.Format.IniFormat),
                                registry=SoftwareRegistry(root / "software.json"), restore_autosave=False)
            window.resize(1280, 800)
            window.show()
            try:
                window.set_module("live_video")
                module = window.modules["live_video"]
                with patch("video_workflow.scan_review", side_effect=AssertionError("unexpected scan")):
                    module.import_interval_project(copy)
                    for _ in range(100):
                        app.processEvents()
                        if module.source_ready():
                            break
                        QTest.qWait(20)
                    self.assertTrue(module.source_ready())
                    self.assertEqual(module.candidate_filter.checkedId(), 2)
                    self.assertEqual(module._review_state(module._rows()[0]), 2)
                    strip = window.filmstrip
                    self.assertTrue(strip.model.items)
                    self.assertTrue(all(item["kind"] == "video_clip" for item in strip.model.items))
                    clip_key = f"meteor-clip:{module.current}:0"
                    self.assertIn(clip_key, strip.model.rows)
                    self.assertIn(strip.model.items[strip.model.rows[clip_key]]["badge"], ("手调", "已合并"))
                    index = strip.model.index(strip.model.rows[clip_key])
                    point = strip.view.visualRect(index).center()
                    QTest.mouseClick(strip.view.viewport(), Qt.MouseButton.LeftButton, pos=point)
                    self.assertTrue(module._clip_preview_active)
                    self.assertTrue(module._timer.isActive())
                    self.assertEqual(module._filmstrip_focus, clip_key)
                    module._pause_review()
                    QTest.mouseClick(strip.view.viewport(), Qt.MouseButton.LeftButton, pos=point)
                    self.assertTrue(module._timer.isActive())
                    self.assertEqual(module._filmstrip_focus, clip_key)
                    QTest.mouseClick(module.play_mode, Qt.MouseButton.LeftButton)
                    self.assertEqual(module._play_kind, "retime")
                    self.assertEqual(module.play_mode.text(), "切换原片")
                    QTest.mouseClick(module.play_mode, Qt.MouseButton.LeftButton)
                    self.assertEqual(module._play_kind, "source")
                    self.assertFalse(module._clip_preview_active)
                    self.assertEqual(module._filmstrip_focus, clip_key)
                    self.assertFalse(module._timer.isActive())
                    QTest.mouseClick(module.stages.button(1), Qt.MouseButton.LeftButton)
                    module.live_base.setCurrentIndex(module.live_base.findData(0))
                    self.assertEqual(module.stage, 1)
                    self.assertTrue(all(item["kind"] == "video_clip" for item in strip.model.items))
                    before_live = json.dumps(module.data["live"], sort_keys=True)
                    index = strip.model.index(strip.model.rows[clip_key])
                    QTest.mouseClick(strip.view.viewport(), Qt.MouseButton.LeftButton,
                                     pos=strip.view.visualRect(index).center())
                    self.assertTrue(module._clip_preview_active)
                    self.assertEqual(json.dumps(module.data["live"], sort_keys=True), before_live)
                    self.assertEqual([(item.get("accepted"), item.get("decision"))
                                      for item in module._rows()], decisions)
                    self.assertEqual(sha(video), original)
                    saved = module.dump_state()
                    saved.pop("candidate_filter", None)  # Existing Qt projects predate this view setting.
                    module.candidate_filter.button(0).setChecked(True)
                    module.load_state(saved)
                    for _ in range(100):
                        app.processEvents()
                        if module.source_ready():
                            break
                        QTest.qWait(20)
                    self.assertEqual(module.candidate_filter.checkedId(), 2)
                    self.assertEqual(module._review_state(module._rows()[0]), 2)
                    self.assertIn(clip_key, window.filmstrip.model.rows)
                    for width, height in ((1280, 800), (1050, 670)):
                        window.resize(width, height)
                        app.processEvents()
                        self.assertGreaterEqual(module.canvas.viewport_rect().height() / window.height(), .55)
            finally:
                window._autosave.stop()
                app.removeEventFilter(window)
                for module in window.modules.values():
                    module.shutdown()
                window.dirty = False
                window.close()
                app.processEvents()


if __name__ == "__main__":
    unittest.main()
