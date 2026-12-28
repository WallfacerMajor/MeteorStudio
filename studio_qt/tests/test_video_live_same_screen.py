"""Focused native Qt path for imported, reviewed real-video same-screen."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
import unittest

import studio_qt  # Preload Windows ICU before importing PySide6 in Conda.
from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from software_registry import SoftwareRegistry
from studio_qt.app import MainWindow
from studio_qt.tests.acceptance_fixtures import isolate_environment


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class LiveVideoQtTests(unittest.TestCase):
    def test_import_review_then_open_same_screen_without_rescan(self):
        fixture = Path(os.environ.get("METEOR_LIVE_QT_FIXTURE", "")).expanduser()
        if not fixture.is_file():
            self.skipTest("small reviewed video fixture is unavailable")
        import json
        from unittest.mock import patch

        project = json.loads(fixture.read_text(encoding="utf-8"))
        video = Path(project["video_path"])
        before = (_sha(FIXTURE), _sha(video))
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory(prefix="qt-live-test-") as temporary:
            root = Path(temporary)
            project["before_seconds"] = project["after_seconds"] = "0.5"
            imported_copy = root / "reviewed_copy.json"
            imported_copy.write_text(json.dumps(project, ensure_ascii=False), encoding="utf-8")
            with patch.dict(os.environ):
                isolate_environment(root)
                self._test_import_and_export(app, imported_copy, project, root)
            self.assertEqual((_sha(FIXTURE), _sha(video)), before)

    def _test_import_and_export(self, app, imported_copy, project, root):
        from unittest.mock import patch

        registry = SoftwareRegistry()
        bundle = Path("dist/MeteorStudio/_internal/ffmpeg.exe").resolve()
        if bundle.is_file():
            registry.save("ffmpeg", str(bundle))
        window = MainWindow(autosave_path=root / "autosave.meteorqt",
                            settings=QSettings(str(root / "settings.ini"), QSettings.Format.IniFormat),
                            registry=registry,
                            restore_autosave=False, start_on_home=False)
        window.resize(1280, 800)
        window.show()
        try:
            window.set_module("live_video")
            module = window.modules["live_video"]
            with patch("video_workflow.scan_review", side_effect=AssertionError("unexpected scan")):
                module.import_interval_project(imported_copy)
                for _ in range(100):
                    app.processEvents()
                    if module.info is not None:
                        break
                    QTest.qWait(20)
                self.assertIsNotNone(module.info)
                self.assertEqual(module.data["scan"]["candidates"], project["candidates"])
                self.assertEqual(module.before.value(), .5)
                self.assertEqual(module.after.value(), .5)
                QTest.mouseClick(module.stages.button(1), Qt.MouseButton.LeftButton)
                self.assertEqual(module.stage, 1)
                self.assertGreater(module.live_base.count(), 2)
                module.live_base.setCurrentIndex(module.live_base.findData(0))
                item = next(module.live_overlays.item(index) for index in range(module.live_overlays.count())
                            if module.live_overlays.item(index).data(Qt.ItemDataRole.UserRole) == 1)
                QTest.mouseClick(module.live_overlays.viewport(), Qt.MouseButton.LeftButton,
                                 pos=module.live_overlays.visualItemRect(item).center())
                for wanted in (8, 12):
                    item = next(module.live_overlays.item(index) for index in range(module.live_overlays.count())
                                if module.live_overlays.item(index).data(Qt.ItemDataRole.UserRole) == wanted)
                    QTest.mouseClick(module.live_overlays.viewport(), Qt.MouseButton.LeftButton,
                                     pos=module.live_overlays.visualItemRect(item).center())
                self.assertEqual(len(module.data["live"]["overlay_indices"]), 3)
                cursor = module.timeline.value()
                module.live_density_editor.setFocus()
                QTest.keyClick(module.live_density_editor, Qt.Key.Key_Right)
                self.assertEqual(module.live_density_editor._active, 1)
                self.assertEqual(module.timeline.value(), cursor)
                module.live_density_preset.setCurrentIndex(module.live_density_preset.findData("early"))
                early = module._live_request()[-1]["overlay_offsets"]
                module.live_density_preset.setCurrentIndex(module.live_density_preset.findData("late"))
                late = module._live_request()[-1]["overlay_offsets"]
                self.assertLess(sum(early.values()), sum(late.values()))
                timeline = module.live_timeline
                before_end = timeline.bounds[1]
                QTest.mousePress(timeline, Qt.MouseButton.LeftButton,
                                 pos=QPoint(timeline._x(before_end), 25))
                QTest.mouseMove(timeline, QPoint(timeline._x(40), 25))
                QTest.mouseRelease(timeline, Qt.MouseButton.LeftButton,
                                   pos=QPoint(timeline._x(40), 25))
                self.assertGreater(module.data["live"]["source_bounds"][1], before_end)
                self.assertTrue(module.live_preview.isEnabled())
                self.assertEqual(module._live_request()[-1]["base_index"], 0)
                self.assertGreaterEqual(module.canvas.viewport_rect().height() / window.height(), .55)
                module.inspector.ensureWidgetVisible(module.live_density_editor)
                app.processEvents()
                self.assertEqual(module.live_density_editor.visibleRegion().boundingRect().height(),
                                 module.live_density_editor.height())
                self.assertEqual(module.live_preview.visibleRegion().boundingRect().height(),
                                 module.live_preview.height())
                QTest.mouseClick(module.live_preview, Qt.MouseButton.LeftButton)
                for _ in range(500):
                    app.processEvents()
                    if module._same_preview is not None:
                        break
                    QTest.qWait(20)
                self.assertIsNotNone(module._same_preview)
                self.assertEqual(module._play_kind, "same")
                module._return_to_source()
                warmed_key = module._live_cache_key
                self.assertTrue(module._live_layer_cache)
                with patch("video_live_same_screen._layer", side_effect=AssertionError("re-extracted layer")):
                    module.live_first_onset.setValue(.1)
                    module.live_last_onset.setValue(.8)
                    QTest.mouseClick(module.live_preview, Qt.MouseButton.LeftButton)
                    for _ in range(500):
                        app.processEvents()
                        if module._same_preview is not None:
                            break
                        QTest.qWait(20)
                    self.assertIsNotNone(module._same_preview)
                    self.assertEqual(module._live_cache_key, warmed_key)
                module._return_to_source()
                snapshot = module.export_snapshot()
                exported = module.export(snapshot, root / "outputs", {"live_same": True})
                import cv2
                output = next(Path(exported).glob("*_实拍同屏.mp4"))
                capture = cv2.VideoCapture(str(output))
                self.assertTrue(capture.isOpened())
                self.assertGreater(capture.get(cv2.CAP_PROP_FRAME_COUNT), 0)
                capture.release()
                QTest.mouseClick(window.tabs["timelapse_video"], Qt.MouseButton.LeftButton)
                self.assertFalse(module.live_panel.isVisible())
                self.assertEqual(window.modules["timelapse_video"].preview.text(), "预览延时同屏")
                QTest.mouseClick(window.tabs["live_video"], Qt.MouseButton.LeftButton)
                QTest.mouseClick(module.stages.button(0), Qt.MouseButton.LeftButton)
                self.assertEqual(module.stage, 0)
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
