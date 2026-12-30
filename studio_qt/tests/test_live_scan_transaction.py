"""The live scan commits its findings only when automatic refinement succeeds."""
import os
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from studio_qt.app import MainWindow
from studio_qt.tests.acceptance_driver import wait_for
from studio_qt.tests.acceptance_fixtures import isolate_environment


class LiveScanTransactionTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory(prefix="live-scan-transaction-", ignore_cleanup_errors=True))
        self.enterContext(patch.dict(os.environ))
        root = Path(directory)
        isolate_environment(root / "profile")
        self.app = QApplication.instance() or QApplication([])
        self.window = MainWindow(autosave_path=root / "isolated.meteorqt", restore_autosave=False)
        self.addCleanup(self.window.deleteLater)
        self.addCleanup(self.window.shutdown_project)
        self.addCleanup(self.window.hide)
        self.window.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.window.show()
        self.window.set_module("live_video")
        self.module = self.window.live_video
        source = root / "camera.avi"
        writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 25, (96, 64))
        self.assertTrue(writer.isOpened())
        for _ in range(120):
            writer.write(np.zeros((64, 96, 3), np.uint8))
        writer.release()
        self.module.import_paths([str(source)])
        wait_for(self.module.source_ready, "video open")
        from studio_qt.packaged_dynamic_scan_smoke import choose_ground_mask
        choose_ground_mask(lambda widget: QTest.mouseClick(widget, Qt.MouseButton.LeftButton), wait_for)
        self.original = {"manual_ranges": [[70, 78]], "candidates": [
            {"frame": 15, "last_frame": 21, "score": 80, "accepted": False, "decision": "exclude", "lines": []},
        ]}
        self.module.data["scan"] = deepcopy(self.original)
        self.module._after_review_edit()
        self.history = self.window.history.cursor

    def scan(self, _source, _ignore, _decode, progress, _cancel, *, ground_progress, ground_exclusion):
        progress(100, "扫描候选")
        ground_progress(100, "复核地景")
        event = SimpleNamespace(frame=43, last_frame=49, score=96, lines=[[.2, .1, .4, .3]])
        self.module.info._scan_complete = True
        return self.module.info, [event], [], {}

    def exercise(self, completion):
        refining = Event()
        release = Event()
        errors = []
        self.addCleanup(release.set)

        def refine(project, _source, progress, _cancel):
            progress(25, "精修候选首尾")
            refining.set()
            release.wait(5)
            if completion == "error":
                raise RuntimeError("测试精修故障")
            for row in project["candidates"]:
                if row["frame"] == 43:
                    row["last_frame"] = 50
            return project, {}

        with (patch("video_workflow.scan_review", self.scan),
              patch("video_timing_refine.refine_project_video_timing", refine),
              patch.object(self.window, "show_error", side_effect=lambda message, *_args, **_kwargs: errors.append(message))):
            try:
                QTest.mouseClick(self.module.scan_button, Qt.MouseButton.LeftButton)
                self.assertTrue(self.module.has_modal_scan())
                dialog = self.module._scan_dialog
                wait_for(refining.is_set, "automatic refinement began")
                self.assertIs(dialog, self.module._scan_dialog)
                self.assertTrue(dialog.isVisible())
                self.assertEqual(self.module.data["scan"], self.original)
                self.assertEqual(self.window.history.cursor, self.history)
                if completion == "cancel":
                    QTest.mouseClick(dialog.cancel, Qt.MouseButton.LeftButton)
                    QTest.qWait(80)
                    self.assertTrue(dialog.isVisible())
                    self.assertFalse(dialog.cancel.isEnabled())
                    self.assertEqual(self.module.data["scan"], self.original)
            finally:
                release.set()
            wait_for(lambda: not self.module.has_modal_scan(), "scan released")
        return errors

    def test_success_publishes_old_decisions_and_refined_results_together(self):
        self.assertEqual(self.exercise("success"), [])
        scan = self.module.data["scan"]
        self.assertEqual(scan["manual_ranges"], self.original["manual_ranges"])
        rows = {row["frame"]: row for row in scan["candidates"]}
        self.assertEqual(rows[15], self.original["candidates"][0])
        self.assertEqual(rows[43]["last_frame"], 50)
        self.assertTrue(scan["qt_scan_detection"]["refined"])
        self.assertEqual(self.window.history.cursor, self.history + 1)

    def test_cancelled_refinement_discards_worker_results(self):
        self.assertEqual(self.exercise("cancel"), [])
        self.assertEqual(self.module.data["scan"], self.original)
        self.assertEqual(self.window.history.cursor, self.history)

    def test_failed_refinement_retains_scan_and_reports_the_error(self):
        errors = self.exercise("error")
        self.assertTrue(any("测试精修故障" in message for message in errors))
        self.assertEqual(self.module.data["scan"], self.original)
        self.assertEqual(self.window.history.cursor, self.history)

    def test_repeated_scan_reuses_after_threshold_and_manual_edits(self):
        self.assertEqual(self.exercise("success"), [])
        self.module._set_value("sensitivity", 49)
        self.module.data["scan"]["manual_ranges"].append([85, 97])
        expected = deepcopy(self.module.data["scan"])
        history = self.window.history.cursor
        with patch("video_workflow.scan_review") as scan:
            QTest.mouseClick(self.module.scan_button, Qt.MouseButton.LeftButton)
            wait_for(lambda: not self.module.has_modal_scan(), "reuse released")
        scan.assert_not_called()
        self.assertEqual(self.module.data["scan"], expected)
        self.assertEqual(self.window.history.cursor, history)

    def test_source_identity_detects_same_path_even_with_matching_size_and_mtime(self):
        from studio_qt.live_scan_cache import scan_key

        path = Path(self.module.current).with_name("identity.mp4")
        path.write_bytes(b"x" * (48 * 1024))
        first = scan_key(path, self.module.info, 0, "cpu", None)
        self.assertIsNotNone(first)
        self.assertEqual(first, scan_key(path, self.module.info, 0, "cpu", None))

        old = path.stat()
        # Write outside the distributed samples and restore the apparent mtime.
        with path.open("r+b") as changed:
            changed.seek(6 * 1024)
            changed.write(b"y")
        os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
        second = scan_key(path, self.module.info, 0, "cpu", None)
        self.assertIsNotNone(second)
        self.assertNotEqual(first, second)

        replacement = path.with_name("replacement.mp4")
        replacement.write_bytes(path.read_bytes())
        os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns))
        replacement.replace(path)
        third = scan_key(path, self.module.info, 0, "cpu", None)
        self.assertIsNotNone(third)
        self.assertNotEqual(second, third)


if __name__ == "__main__":
    unittest.main()
