"""Native Qt checks for the camera-video review workflow."""
from copy import deepcopy
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import studio_qt
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from studio_qt.app import MainWindow
from studio_qt.live_video_review import base_intervals, intervals_for_export
from studio_qt.tests.acceptance_fixtures import isolate_environment, old_autosave_files, snapshots
from video_meteor_core import probe_video


class CameraVideoParity(unittest.TestCase):
    def setUp(self):
        self.sources_before = snapshots(old_autosave_files())
        self.app = QApplication.instance() or QApplication([])
        folder = TemporaryDirectory(prefix="live-video-parity-", ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        isolate_environment(self.root)
        self.source = self.root / "stars.mp4"
        writer = cv2.VideoWriter(str(self.source), cv2.VideoWriter_fourcc(*"mp4v"), 20, (320, 240))
        self.assertTrue(writer.isOpened())
        for frame in range(120):
            image = np.full((240, 320, 3), 12, dtype=np.uint8)
            cv2.circle(image, (frame + 20, 80), 1, (190, 190, 190), -1)
            writer.write(image)
        writer.release()
        self.info = probe_video(self.source)
        self.legacy = self.root / "legacy.json"
        candidates = []
        for frame, score, priority, accepted in ((15, 68, 18, True), (25, 95, 28, True),
                                                 (65, 80, 90, True), (95, 35, 40, False)):
            candidates.append({"frame": frame, "last_frame": frame + 1, "score": score,
                               "review_priority": priority, "decision": "auto", "accepted": accepted,
                               "auto_eligible": True, "category": "suspected", "lines": [[.2, .2, .4, .3]]})
        candidates[-1]["interference_risk"] = "recurrent_light"
        project = {"workflow": "meteor_intervals", "video_path": str(self.source), "info": asdict(self.info),
                   "version": 3, "merge_gap_seconds": ".5", "refine_after_scan": False,
                   "candidate_sort_key": "priority", "candidate_sort_desc": False,
                   "same_screen_sort_key": "recommend", "same_screen_sort_desc": False,
                   "candidates": candidates, "manual_ranges": []}
        self.legacy.write_text(json.dumps(project), encoding="utf-8")
        self.input_before = snapshots([self.source, self.legacy])
        self.win = MainWindow(restore_autosave=False)
        self.win.resize(1050, 670)
        self.win.show()
        self.win.set_module("live_video")
        self.live = self.win.modules["live_video"]
        self.live.import_interval_project(self.legacy)
        self.wait(lambda: self.live.info is not None and not self.live._frame_pending)

    def tearDown(self):
        self.win._autosave.stop()
        self.app.removeEventFilter(self.win)
        for module in self.win.modules.values():
            module.shutdown()
        self.win.hide()
        self.win.deleteLater()
        self.assertEqual(self.input_before, snapshots([self.source, self.legacy]))
        self.assertEqual(self.sources_before, snapshots(map(Path, self.sources_before)))

    def wait(self, condition, duration=4000):
        for _ in range(duration // 20):
            if condition():
                return
            QTest.qWait(20)
        self.assertTrue(condition())

    def click(self, widget):
        QTest.mouseClick(widget, Qt.MouseButton.LeftButton)

    def test_delete_shortcut_preserves_ranges_with_modifiers_and_in_composition(self):
        canvas = self.live.canvas
        interval = next(item for item in base_intervals(self.live.data, self.info) if item.kind == "meteor")
        with patch.object(self.live, "_selected_interval", return_value=interval), \
                patch.object(self.live, "_delete_meteor_range") as remove:
            self.click(self.live.stages.button(1))
            self.assertEqual(self.live.stage, 1)
            canvas.setFocus()
            QTest.keyClick(canvas, Qt.Key.Key_Delete)
            with patch.object(sys, "platform", "darwin"):
                QTest.keyClick(canvas, Qt.Key.Key_Backspace)
            remove.assert_not_called()

            self.click(self.live.stages.button(0))
            self.assertEqual(self.live.stage, 0)
            canvas.setFocus()
            with patch.object(sys, "platform", "darwin"):
                for modifier in (Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.MetaModifier,
                                 Qt.KeyboardModifier.AltModifier, Qt.KeyboardModifier.ShiftModifier):
                    QTest.keyClick(canvas, Qt.Key.Key_Backspace, modifier)
                remove.assert_not_called()
                QTest.keyClick(canvas, Qt.Key.Key_Backspace)
            remove.assert_called_once_with()

    def assert_orders(self, expected):
        role = Qt.ItemDataRole.UserRole
        self.assertEqual([self.live.candidates.item(i).data(role) for i in range(self.live.candidates.count())],
                         expected)
        self.assertEqual([mark[3] for mark in self.live.timeline.marks], expected)
        self.assertEqual([int(item["path"].rsplit(":", 1)[-1]) for item in self.win.filmstrip.model.items
                          if item.get("kind") == "video_clip"], expected)

    def test_sort_filter_group_decision_and_local_speed(self):
        self.assert_orders([0, 2])
        self.assertEqual(self.live.candidate_sort.currentData(), "score")
        self.assertEqual(self.live.data["same_screen_sort"], "visual")
        self.assertTrue(self.live.data["candidate_descending"])
        self.assertTrue(self.live.data["same_screen_descending"])
        self.assertIn("3 条候选", self.live.candidate_count.text())
        for control in (self.live.keep, self.live.reject):
            self.assertEqual(control.visibleRegion().boundingRect(), control.rect())
        self.click(self.live.sort_order)
        self.assert_orders([2, 0])
        self.click(self.live.candidate_filter.button(3))
        self.assert_orders([3])
        self.click(self.live.candidate_filter.button(4))
        self.assert_orders([2, 0])
        meteor_group = self.live.candidates.item(1)
        QTest.mouseClick(self.live.candidates.viewport(), Qt.MouseButton.LeftButton,
                         pos=self.live.candidates.visualItemRect(meteor_group).center())
        self.assertEqual(self.live.group_member.count(), 2)
        self.live.inspector.ensureWidgetVisible(self.live.exclude_one)
        self.click(self.live.exclude_one)
        self.assertEqual([row["accepted"] for row in self.live._rows()[:2]], [False, True])
        self.click(self.live.exclude_one)
        self.assertEqual([row["accepted"] for row in self.live._rows()[:2]], [True, True])
        self.assertIn((15, 27, "meteor"), [(item.start, item.end, item.kind)
                                           for item in intervals_for_export(self.live.data, self.info)])
        exact_gap = {**self.live.data, "merge_gap": .4}
        self.assertIn((17, 25, "nonmeteor"), [(item.start, item.end, item.kind)
                                              for item in intervals_for_export(exact_gap, self.info)])
        self.live._pause_review()
        timeline = self.live.timeline
        QTest.mouseClick(timeline, Qt.MouseButton.LeftButton, pos=QPoint(timeline._x(48), 18))
        self.assertEqual(self.live._selected_interval().kind, "nonmeteor")
        before = base_intervals(self.live.data, self.info)
        self.live.inspector.ensureWidgetVisible(self.live.gap_speed)
        self.live.gap_speed.setFocus()
        QTest.keyClick(self.live.gap_speed, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        QTest.keyClicks(self.live.gap_speed, "3")
        QTest.keyClick(self.live.gap_speed, Qt.Key.Key_Return)
        after = base_intervals(self.live.data, self.info)
        self.assertEqual([(item.start, item.peak) for old, item in zip(before, after) if old != item],
                         [(27, 3.)])
        saved = self.root / "saved-intervals.json"
        self.live.save_interval_project(saved)
        saved_project = json.loads(saved.read_text(encoding="utf-8"))
        self.assertEqual([asdict(item) for item in after], saved_project["intervals"])
        self.assertEqual((saved_project["candidate_sort_key"], saved_project["candidate_sort_desc"]),
                         ("score", False))
        self.assertEqual((saved_project["same_screen_sort_key"], saved_project["same_screen_sort_desc"]),
                         ("visual", True))
        self.live.import_interval_project(saved)
        self.wait(lambda: self.live.info is not None)
        self.assertEqual(base_intervals(self.live.data, self.info), after)
        self.assertGreaterEqual(self.live.canvas.viewport_rect().height() / self.win.height(), .58)

    def test_cancel_scan_preserves_review_and_progress_through_page_switch(self):
        selected = self.live.candidates.item(0)
        QTest.mouseClick(self.live.candidates.viewport(), Qt.MouseButton.LeftButton,
                         pos=self.live.candidates.visualItemRect(selected).center())
        self.assertTrue(self.live.apply_times.isEnabled())
        before = deepcopy(self.live.data["scan"])

        def scanner(path, ignore, decode, progress, cancel, *, ground_progress):
            progress(40, "正在读取视频帧")
            if not cancel.wait(5):
                raise AssertionError("取消按钮未传递给扫描任务")
            progress(50, "此进度不应覆盖取消状态")

        with patch("video_workflow.scan_review", scanner):
            self.click(self.live.scan_button)
            self.wait(lambda: self.win._progress.value() == 32)
            self.assertIn("32%", self.win._progress_time.text())
            for control in (self.live.keep, self.live.reject, self.live.manual, self.live.add_meteor,
                            self.live.apply_times, self.live.start_seconds, self.live.meteor_speed):
                self.assertFalse(control.isEnabled(), control.objectName())
            self.win.set_module("screening")
            self.win.set_module("live_video")
            self.assertIn("32%", self.win._progress_time.text())
            self.click(self.win._progress_cancel)
            self.wait(lambda: self.live._operation is None)
        self.assertEqual(self.live.data["scan"], before)
        self.assertTrue(self.win._progress.isHidden())
        self.assertIn("保留已有结果", self.win._status_text.text())


if __name__ == "__main__":
    unittest.main()
