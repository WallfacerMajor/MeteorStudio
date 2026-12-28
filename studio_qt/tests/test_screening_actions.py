"""Exercise Qt screening analysis control, project restore and copy export."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from studio_qt.tests.acceptance_fixtures import isolate_environment, snapshots, synthetic_fixture


class ScreeningActions(unittest.TestCase):
    def test_proxy_uses_original_coordinates_and_export_snapshot(self):
        with tempfile.TemporaryDirectory(prefix="meteor-qt-preview-") as directory, patch.dict(os.environ):
            root = Path(directory)
            isolate_environment(root / "profile")
            os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
            from PIL import Image
            from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
            from PySide6.QtGui import QDragEnterEvent, QDropEvent
            from PySide6.QtTest import QTest
            from PySide6.QtWidgets import QApplication
            from studio_qt.app import MainWindow
            from studio_qt.modules import screening_module
            from studio_qt.tests.acceptance_driver import click, wait_for

            app = QApplication.instance() or QApplication([])
            folder = root / "photos"
            folder.mkdir()
            original = folder / "original.jpg"
            Image.new("RGB", (3200, 2000), "#244066").save(original)
            baseline = snapshots([original])
            full_allowed = threading.Event()
            read_preview = screening_module._read_preview

            def delay_quality_upgrade(path, proxy, full, reference, proxy_cache):
                if full and not full_allowed.wait(10):
                    raise RuntimeError("Full preview test did not release its worker")
                return read_preview(path, proxy, full, reference, proxy_cache)

            window = MainWindow(restore_autosave=False)
            window.set_module("screening")
            window.show()
            screening = window.screening
            with patch.object(screening_module, "_read_preview", delay_quality_upgrade):
                try:
                    mime = QMimeData()
                    mime.setUrls([QUrl.fromLocalFile(str(folder))])
                    target = screening.rect().center()
                    drag = QDragEnterEvent(QPoint(target), Qt.DropAction.CopyAction, mime,
                                           Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
                    QApplication.sendEvent(screening, drag)
                    self.assertTrue(drag.isAccepted())
                    drop = QDropEvent(QPointF(target), Qt.DropAction.CopyAction, mime,
                                      Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
                    QApplication.sendEvent(screening, drop)
                    self.assertTrue(drop.isAccepted())
                    wait_for(lambda: str(original) in screening._preview_cache
                             and screening.canvas.image_size == (3200, 2000), "draft JPEG on the canvas")
                    self.assertFalse(screening._preview_cache[str(original)].full)
                    self.assertEqual(screening.canvas.image_size, (3200, 2000))
                    QTest.keyClick(screening.canvas, Qt.Key.Key_1, Qt.KeyboardModifier.ControlModifier)
                    viewport = screening.canvas.display_rect()
                    full_allowed.set()
                    wait_for(lambda: screening._preview_cache[str(original)].full, "full JPEG replacement")
                    self.assertEqual(screening.canvas.display_rect(), viewport)
                    self.assertIn("100%", window._metadata.text())

                    QTest.keyClick(screening.canvas, Qt.Key.Key_P)
                    dialog = window.open_export()
                    self.assertIsNotNone(dialog)
                    dialog.destination.setText(str(root / "exports"))
                    QTest.keyClick(screening.canvas, Qt.Key.Key_X)
                    click(dialog.start_button)
                    self.assertIsNone(window._export_dialog)
                    self.assertFalse((root / "exports").exists())

                    QTest.keyClick(screening.canvas, Qt.Key.Key_P)
                    dialog = window.open_export()
                    dialog.destination.setText(str(root / "exports"))
                    release_export = threading.Event()
                    export = screening.export

                    def delayed_export(*args):
                        if not release_export.wait(5):
                            raise RuntimeError("Test did not release the export")
                        return export(*args)

                    with patch.object(screening, "export", delayed_export):
                        try:
                            click(dialog.start_button)
                            self.assertTrue(dialog.running)
                            QTest.keyClick(screening.canvas, Qt.Key.Key_X)
                            click(window.tabs["alignment"])
                            self.assertEqual(window.current_module, "alignment")
                            self.assertFalse(dialog.isVisible())
                            alignment_status = window._status_text.text()
                            self.assertIn("对齐", alignment_status)
                            self.assertIn("筛片导出进度", window.export_button.toolTip())
                            self.assertFalse(window.load_project(root / "other.meteorqt"))
                            window.show_status(alignment_status)
                        finally:
                            release_export.set()
                        wait_for(lambda: not dialog.running, "copy export from started snapshot")
                    self.assertEqual((dialog.result_path / original.name).read_bytes(), original.read_bytes())
                    self.assertEqual(window._status_text.text(), alignment_status)
                    click(window.tabs["screening"])
                    self.assertIn("导出完成", window._status_text.text())
                    self.assertEqual(snapshots([original]), baseline)
                finally:
                    full_allowed.set()
                    window.save_project(root / "review.meteorqt")
                    window.close()
                    app.processEvents()

    def test_pause_resume_cancel_save_and_copy(self):
        with tempfile.TemporaryDirectory(prefix="meteor-qt-screening-") as directory, patch.dict(os.environ):
            root = Path(directory)
            isolate_environment(root / "profile")
            os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
            from PySide6.QtCore import Qt
            from PySide6.QtTest import QTest
            from PySide6.QtWidgets import QApplication
            from pretrained_detection import ModelEvidence, PretrainedTrails
            from studio_qt.app import MainWindow
            from studio_qt.tests.acceptance_driver import click, wait_for

            app = QApplication.instance() or QApplication([])
            fixture = synthetic_fixture(root / "images")
            baseline = snapshots(fixture.sources)
            detector_started = threading.Event()
            release_detection = threading.Event()

            def fixture_detection(_pool, image, _region):
                # The test exercises application review even when an installed
                # sky model masks the synthetic saturated trail.
                detector_started.set()
                if not release_detection.wait(20):
                    raise RuntimeError("The test did not release the screening worker")
                height, width = image.shape[:2]
                start, end = [(round(x * width), round(y * height)) for x, y in fixture.meteor_normalized]
                x = (start[0] + end[0]) // 2
                y = (start[1] + end[1]) // 2
                if image[y, x].max() < 100:
                    return PretrainedTrails()
                box = (start[0], start[1], end[0] + 1, end[1] + 1)
                return PretrainedTrails([(start, end, 90)], {(start, end): ModelEvidence("METEOR", .90, box)})

            stub = patch("meteor_screening_core.ScreeningInferencePool.detect", new=fixture_detection)
            stub.start()
            self.addCleanup(stub.stop)
            window = MainWindow(restore_autosave=False)
            window.set_module("screening")
            window.show()
            screening = window.screening
            screening.directml.setChecked(False)
            screening.import_folder(fixture.sources[0].parent)
            wait_for(lambda: len(screening.results) == 3 and screening.canvas.image_size[0] > 0,
                     "first displayed photo")
            project = root / "review.meteorqt"
            try:
                click(screening.start_button)
                self.assertTrue(screening.analysis_running)
                wait_for(detector_started.is_set, "analysis reached candidate inference", 75)
                self.assertTrue(screening.analysis_running, screening.progress_label.text())
                click(screening.pause_button)
                release_detection.set()
                wait_for(lambda: not screening.analysis_running, "cooperative pause", 55)
                self.assertTrue(screening._paused)
                self.assertEqual(screening.start_button.text(), "继续分析")
                click(screening.start_button)
                wait_for(lambda: not screening.analysis_running and screening.analyzed, "resumed analysis", 150)
                self.assertGreater(len(screening.results[1].candidates), 0)

                screening.select_photo(1)
                wait_for(lambda: screening.canvas.isVisible(), "selected meteor photograph")
                QTest.keyClick(screening.canvas, Qt.Key.Key_P)
                QTest.keyClick(screening.canvas, Qt.Key.Key_1)
                photo = screening.by_path[screening.current_path]
                self.assertEqual(photo.candidates[0].label, "meteor")
                self.assertEqual(screening.decisions[photo.path], "accept")
                self.assertTrue(window.save_project(project))
                click(screening.start_button)
                click(screening.cancel_button)
                wait_for(lambda: not screening.analysis_running, "cancelled reanalysis", 55)
                self.assertFalse(screening._paused)
                self.assertEqual(screening.by_path[photo.path].candidates[0].label, "meteor")
                self.assertTrue(window.load_project(project))
                wait_for(lambda: screening.canvas.isVisible(), "reopened project canvas")
                self.assertEqual(screening.current_path, photo.path)
                self.assertEqual(screening.by_path[photo.path].candidates[0].label, "meteor")

                dialog = window.open_export()
                self.assertIsNotNone(dialog)
                dialog.destination.setText(str(root / "exports"))
                click(dialog.start_button)
                wait_for(lambda: not dialog.running, "copy export", 40)
                self.assertTrue(dialog.result_path.is_dir())
                for selected in screening.export_snapshot()["inputs"]:
                    copy = dialog.result_path / selected.name
                    self.assertEqual(copy.read_bytes(), selected.read_bytes())
                with (dialog.result_path / "screening_report.json").open(encoding="utf-8") as handle:
                    report = json.load(handle)
                self.assertEqual(report["confirmed_meteor_track_count"], 1)
                self.assertEqual(snapshots(fixture.sources), baseline)
            finally:
                release_detection.set()
                if screening.analysis_running:
                    screening.cancel_analysis()
                    wait_for(lambda: not screening.analysis_running, "test cleanup", 55)
                if window.dirty:
                    window.save_project(project)
                window.close()
                app.processEvents()


if __name__ == "__main__":
    unittest.main()
