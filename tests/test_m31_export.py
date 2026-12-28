"""Native Qt export-center regression with isolated destinations and source files."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
import os
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import tifffile
import studio_qt  # Preload Windows ICU before Qt in Conda.
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from software_registry import SoftwareRegistry
from studio_qt.app import MainWindow
from studio_qt.tests.acceptance_driver import drag, image_position
from studio_qt.tests.acceptance_fixtures import isolate_environment, snapshots


class ExportCenterTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.environment = patch.dict(os.environ)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        workspace = TemporaryDirectory(prefix="m31-export-", ignore_cleanup_errors=True)
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        isolate_environment(self.root)
        self.source_dir = self.root / "source"
        self.source_dir.mkdir()
        self.source = self.source_dir / "night.tif"
        self.second = self.source_dir / "night_2.tif"
        pixels = np.full((56, 80, 3), (3500, 4000, 4300), dtype=np.uint16)
        tifffile.imwrite(self.source, pixels, photometric="rgb")
        tifffile.imwrite(self.second, pixels * 2, photometric="rgb")
        self.originals = snapshots([self.source, self.second])
        self.registry = SoftwareRegistry()
        bundle = Path("dist/MeteorStudio/_internal/ffmpeg.exe").resolve()
        if bundle.is_file():
            self.registry.save("ffmpeg", str(bundle))
        self.window = MainWindow(restore_autosave=False, start_on_home=False, registry=self.registry)
        self.addCleanup(self._close)
        self.window.resize(1050, 670)
        self.window.show()
        self.output = self.root / "output"
        self.window.settings.setValue("exportDirectory", str(self.output))

    def _close(self):
        active = self.window._export_dialog
        if active is not None:
            if active.running:
                active.cancel_export()
                self.wait(lambda: not active.running)
            active.close()
        self.window._autosave.stop()
        self.window.dirty = False
        self.window.close()
        self.app.processEvents()
        self.assertEqual(snapshots([self.source, self.second]), self.originals)

    def click(self, control):
        QTest.mouseClick(control, Qt.MouseButton.LeftButton)
        self.app.processEvents()

    def wait(self, predicate):
        deadline = monotonic() + 10
        while not predicate():
            self.assertLess(monotonic(), deadline)
            QTest.qWait(20)

    def open_darkroom(self, *, two=False):
        self.window.set_module("darkroom")
        self.window.darkroom.import_paths([str(self.source), *([str(self.second)] if two else [])])
        self.wait(lambda: self.window.darkroom.canvas.image_size[0] > 0)
        self.click(self.window.export_button)
        dialog = self.window._export_dialog
        self.assertIsNotNone(dialog)
        return dialog

    def test_conflict_exact_directory_repeat_and_darkroom_handoff(self):
        dialog = self.open_darkroom()
        dialog.destination.setText(str(self.source_dir))
        self.assertFalse(dialog.start_button.isEnabled())
        self.assertTrue(dialog.path_error.isVisible())
        self.assertIn("不能与源照片", dialog.path_error.text())
        dialog.destination.setText(str(self.output))
        self.click(dialog.append_timestamp)
        dialog.prefix.setText("项目成片")
        self.assertIn(str(self.output / "项目成片"), dialog.path_preview.text())
        self.assertFalse(self.output.exists())
        self.assertTrue(dialog.start_button.isEnabled())
        self.click(dialog.start_button)
        self.wait(lambda: not dialog.running)
        self.assertEqual(dialog.result_path, self.output / "项目成片", dialog.status_text.text())
        target = dialog.result_path / "result.tif"
        self.assertEqual(tifffile.imread(target).dtype, np.uint16)
        self.assertEqual(dialog.files.count(), 1)
        self.assertIn("result.tif · ", dialog.files.item(0).text())
        first = snapshots([target])
        self.click(dialog.repeat_button)
        self.assertIn("项目成片_2", dialog.path_preview.text())
        self.click(dialog.start_button)
        self.wait(lambda: not dialog.running)
        self.assertEqual(dialog.result_path, self.output / "项目成片_2")
        self.assertEqual(snapshots([target]), first)
        self.assertEqual(self.window.export_preferences["subfolder_prefix"], "项目成片")
        self.assertFalse(self.window.export_preferences["append_timestamp"])
        self.assertIn(str(self.output), self.window.recent_export_dirs())
        self.click(dialog.send_composite)
        self.assertEqual(self.window.current_module, "composite")
        self.assertEqual(self.window.composite.base_paths, [str(dialog.result_path / "result.tif")])

    def test_darkroom_batch_scope_is_exclusive(self):
        dialog = self.open_darkroom(two=True)
        self.assertTrue(dialog.output_checks["tiff"].isChecked())
        self.click(dialog.output_checks["batch"])
        self.assertFalse(dialog.output_checks["tiff"].isChecked())
        self.assertIn("2 张照片", dialog.summary.text())
        self.click(dialog.start_button)
        self.wait(lambda: not dialog.running)
        self.assertIsNotNone(dialog.result_path, dialog.status_text.text())
        self.assertEqual(len(list(dialog.result_path.glob("*.tif"))), 2)
        self.assertFalse(dialog.send_composite.isVisible())

    def test_cancellation_removes_only_this_job_and_background_reopens(self):
        dialog = self.open_darkroom()
        self.click(dialog.append_timestamp)
        dialog.prefix.setText("cancel")
        previous = self.output / "cancel"
        previous.mkdir(parents=True)
        unrelated = previous / "keep.txt"
        unrelated.write_text("之前的结果", encoding="utf-8")
        original = snapshots([unrelated])
        started = Event()

        def export(snapshot, directory, options, progress, cancel_event):
            self.assertTrue(options["exact_directory"])
            (directory / "partial.tif").write_bytes(b"unfinished")
            progress(1, 3, "正在写入")
            started.set()
            self.assertTrue(cancel_event.wait(8))
            return directory

        with patch.object(self.window.darkroom, "export", export):
            self.click(dialog.start_button)
            self.wait(started.is_set)
            self.click(dialog.close_button)
            self.assertTrue(dialog.running)
            self.assertFalse(dialog.isVisible())
            self.click(self.window.export_button)
            self.assertTrue(dialog.isVisible())
            self.click(dialog.cancel_button)
            self.wait(lambda: not dialog.running)
        self.assertEqual(dialog.status_text.text(), "已取消导出")
        self.assertFalse((self.output / "cancel_2").exists())
        self.assertEqual(snapshots([unrelated]), original)
        self.assertIsNone(dialog.result_path)

    def test_composite_jpg_quality_result_and_handoff(self):
        self.window.set_module("composite")
        module = self.window.composite
        summary = {"mode": "normal", "count": 2, "inputs": [self.source]}
        sent = []

        def export(snapshot, directory, options, progress, cancel_event):
            self.assertEqual(options["jpg_quality"], 88)
            target = directory / "preview.jpg"
            ok, jpg = cv2.imencode(".jpg", np.zeros((56, 80, 3), dtype=np.uint8))
            self.assertTrue(ok)
            jpg.tofile(target)
            return {"directory": directory, "jpg": [target]}

        with (patch.object(module, "can_export", return_value=True),
              patch.object(module, "export_snapshot", return_value=summary),
              patch.object(module, "export", export),
              patch.object(self.window, "import_darkroom", side_effect=sent.append)):
            dialog = self.window.open_export()
            self.assertIn("2 颗流星", dialog.summary.text())
            self.assertEqual(dialog.jpg_quality.value(), 95)
            self.assertEqual((dialog.jpg_quality.minimum(), dialog.jpg_quality.maximum()), (80, 100))
            dialog.jpg_slider.setValue(88)
            self.assertEqual(dialog.jpg_quality.value(), 88)
            self.click(dialog.start_button)
            self.wait(lambda: not dialog.running)
            self.assertIsNotNone(dialog.result_path, dialog.status_text.text())
            self.click(dialog.send_darkroom)
        self.assertEqual(sent, [(dialog.result_path / "preview.jpg",)])

    def test_panorama_disallows_nested_source_folder_only_in_panorama(self):
        self.window.set_module("composite")
        module = self.window.composite
        summary = {"mode": "panorama", "count": 1, "inputs": [self.source], "base_paths": [self.source],
                   "panorama_shape": [56, 80, 3], "panorama_tracks": {"a": {"source_raw": self.source, "enabled": True}},
                   "originals": {}, "layers": [{"id": "a", "source": self.source, "visible": True}]}
        nested = self.source_dir / "成片"
        with (patch.object(module, "can_export", return_value=True),
              patch.object(module, "export_snapshot", return_value=summary),
              patch.object(module, "export_outputs", return_value=(("tiff", "16 位 TIFF", True, True),)),
              patch.object(module, "export_description", return_value="保留原图 ICC")):
            dialog = self.window.open_export()
            dialog.destination.setText(str(nested))
            self.assertFalse(dialog.start_button.isEnabled())
            self.assertIn("银拱合成", dialog.path_error.text())
            self.assertFalse(nested.exists())
        dialog.close()
        dialog = self.open_darkroom()
        dialog.destination.setText(str(nested))
        self.assertTrue(dialog.start_button.isEnabled())

    def test_video_quality_syncs_both_directions_in_open_dialog(self):
        from video_meteor_core import ffmpeg_executable

        if ffmpeg_executable() is None:
            self.skipTest("FFmpeg is not available")
        sample = self.source_dir / "short.mp4"
        writer = cv2.VideoWriter(str(sample), cv2.VideoWriter_fourcc(*"mp4v"), 24, (96, 64))
        self.assertTrue(writer.isOpened())
        try:
            for _ in range(10):
                writer.write(np.zeros((64, 96, 3), dtype=np.uint8))
        finally:
            writer.release()
        for key in ("live_video", "timelapse_video"):
            with self.subTest(module=key):
                self.window.set_module(key)
                module = self.window.modules[key]
                module.import_paths([str(sample)])
                self.wait(lambda: module.info is not None and module.canvas.image_size[0] > 0)
                if key == "live_video":
                    self.click(module.add_meteor)
                else:
                    self.click(module.manual)
                    canvas = module.canvas
                    drag(canvas, image_position(canvas, (.2, .3)), image_position(canvas, (.8, .6)))
                self.wait(module.can_export)
                dialog = self.window.open_export()
                self.assertIn("96 × 64", dialog.summary.text())
                QTest.keyClick(dialog.encoding_quality, Qt.Key.Key_Down)
                self.assertEqual(module.export_quality(), 1)
                self.assertEqual(module.quality.currentIndex(), 1)
                QTest.keyClick(module.quality, Qt.Key.Key_Down)
                self.assertEqual(dialog.encoding_quality.currentData(), 2)
                dialog.close()


if __name__ == "__main__":
    unittest.main()
