"""M3.1 video separation, native Qt editing and legacy video project recovery."""
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import studio_qt  # Preload Windows ICU before Qt in Conda.
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from software_registry import SoftwareRegistry
from studio_qt.app import MainWindow
from studio_qt.project_state import PROJECT_FORMAT
from studio_qt.tests.acceptance_fixtures import isolate_environment, snapshots
from studio_qt.video_project import migrate_video_project


LEFT = Qt.MouseButton.LeftButton


def candidate(frame, accepted=True):
    return {"frame": frame, "last_frame": frame + 1, "thumbnail_frame": frame,
            "score": 96, "accepted": accepted,
            "decision": "meteor" if accepted else "auto",
            "lines": [[.25, .40, .72, .61]]}


def legacy(path, mode=1):
    return {"format": PROJECT_FORMAT, "module": "video", "screening": {}, "composite": {},
            "project_meta": {"active_module": "video", "name": "旧视频"},
            "video": {"mode": mode, "paths": [path], "current": path, "live_open": mode == 0,
                      "states": {path: {
                          "frame": 2, "active": [0, 0], "ignore": 13, "quality": 1,
                          "scans": [{"candidates": [candidate(6), candidate(22, False)],
                                     "manual_ranges": [[2, 4]]},
                                    {"candidates": [candidate(7)]}],
                          "result": ["live-result", "timelapse-result"],
                          "background_speed": 15, "meteor_speed": 80, "transition": 7,
                          "before": 1.5, "after": 1.9,
                          "live": {"base_index": 0, "overlay_indices": [], "onset_min": .3},
                          "base_frame": 7, "retain": True, "background": "clip", "clean": "",
                      }}}}


class VideoMigrationTests(unittest.TestCase):
    def test_old_slots_and_active_module_migrate_independently(self):
        for mode, module in ((0, "live_video"), (1, "timelapse_video")):
            with self.subTest(mode=mode):
                payload = legacy("sample.mp4", mode)
                before = deepcopy(payload)
                migrated = migrate_video_project(payload)
                self.assertEqual(migrated["module"], module)
                self.assertEqual(migrated["project_meta"]["active_module"], module)
                self.assertNotIn("video", migrated)
                live = migrated["live_video"]["states"]["sample.mp4"]
                clip = migrated["timelapse_video"]["states"]["sample.mp4"]
                old = before["video"]["states"]["sample.mp4"]
                self.assertEqual(live["scan"], old["scans"][0])
                self.assertEqual(clip["scan"], old["scans"][1])
                self.assertEqual(live["live"], old["live"])
                self.assertEqual(migrated["live_video"]["stage"], int(mode == 0))
                self.assertEqual(live["result"], old["result"][0])
                self.assertEqual(clip["result"], old["result"][1])
                self.assertEqual(clip["base_frame"], 7)
                self.assertTrue(clip["retain"])
                self.assertNotIn("retain", live)
                self.assertNotIn("transition", clip)
                live["scan"]["manual_ranges"].append([10, 12])
                self.assertEqual(payload, before)
                self.assertEqual(migrate_video_project(migrated), migrated)


class NativeVideoTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.environment = patch.dict(os.environ)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        folder = TemporaryDirectory(prefix="m31-video-", ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        isolate_environment(self.root)
        sample = self.root / "sample.mp4"
        writer = cv2.VideoWriter(str(sample), cv2.VideoWriter_fourcc(*"mp4v"), 24, (320, 240))
        self.assertTrue(writer.isOpened())
        rng = np.random.default_rng(2)
        frame = rng.integers(5, 20, (240, 320, 3), dtype=np.uint8)
        try:
            for index in range(32):
                pixels = frame.copy()
                if index in (6, 7):
                    cv2.line(pixels, (80, 96), (230, 146), (235, 241, 250), 2)
                writer.write(pixels)
        finally:
            writer.release()
        self.sample = sample
        self.project = self.root / "old.meteorqt"
        self.project.write_text(json.dumps(legacy(str(sample)), ensure_ascii=False), encoding="utf-8")
        self.source_before = snapshots([self.sample, self.project])
        self.window = MainWindow(restore_autosave=False, start_on_home=False,
                                 registry=SoftwareRegistry(self.root / "software.json"))
        self.addCleanup(self._close_window)
        self.window.resize(1280, 800)
        self.window.show()
        self.window.load_project(self.project)
        self.live = self.window.modules["live_video"]
        self.timelapse = self.window.modules["timelapse_video"]
        self.wait(lambda: all(module.info and module._canvas_path for module in (self.live, self.timelapse)))

    def _close_window(self):
        self.window._autosave.stop()
        self.app.removeEventFilter(self.window)
        for module in self.window.modules.values():
            module.shutdown()
        self.window.dirty = False
        self.window.close()
        self.app.processEvents()
        self.assertEqual(snapshots([self.sample, self.project]), self.source_before)

    def wait(self, ready):
        deadline = monotonic() + 6
        while not ready():
            self.assertLess(monotonic(), deadline)
            QTest.qWait(20)

    def click(self, widget):
        QTest.mouseClick(widget, LEFT)
        self.app.processEvents()

    def test_legacy_project_tabs_and_layout(self):
        self.assertEqual(self.window.current_module, "timelapse_video")
        self.assertEqual(self.timelapse.data["active"], 0)
        self.assertEqual(self.timelapse.data["base_frame"], 7)
        self.assertTrue(self.timelapse.retain.isChecked())
        self.assertEqual(self.live.background_speed.value(), 15)
        self.assertEqual(self.live.data["scan"]["manual_ranges"], [[2, 4]])
        self.assertFalse(hasattr(self.live, "retain"))
        self.assertFalse(hasattr(self.timelapse, "background_speed"))
        self.assertFalse(hasattr(self.timelapse, "live_density_editor"))
        for width, height in ((1280, 800), (1050, 670)):
            self.window.resize(width, height)
            for key, module in (("live_video", self.live), ("timelapse_video", self.timelapse)):
                self.click(self.window.tabs[key])
                self.assertEqual(self.window.size().toTuple(), (width, height))
                self.assertGreaterEqual(module.canvas.viewport_rect().height() / height, .55)
                toolbar = module.toolbar.parentWidget()
                for control in toolbar.findChildren(QPushButton):
                    self.assertTrue(toolbar.rect().contains(control.geometry()), control.text())
                self.assertTrue(module.export_button.isVisible())
                self.assertEqual(module.export_button.visibleRegion().boundingRect().size(),
                                 module.export_button.size())
        saved = self.root / "migrated.meteorqt"
        self.window.save_project(saved)
        data = json.loads(saved.read_text(encoding="utf-8"))
        self.assertNotIn("video", data)
        self.assertEqual(data["live_video"]["states"][str(self.sample)]["background_speed"], 15)
        self.assertTrue(data["timelapse_video"]["states"][str(self.sample)]["retain"])

    def test_live_same_screen_blocks_review_keys(self):
        self.click(self.window.tabs["live_video"])
        QTest.keyClick(self.live.canvas, Qt.Key.Key_X)
        self.assertEqual(self.live._rows()[0]["decision"], "exclude")
        QTest.keyClick(self.live.canvas, Qt.Key.Key_P)
        self.assertEqual(self.live._rows()[0]["decision"], "meteor")
        self.click(self.live.stages.button(1))
        self.assertEqual(self.live.stage, 1)
        self.assertTrue(self.live.live_panel.isVisible())
        self.assertFalse(self.live.manual.isVisible())
        self.assertEqual(self.live.live_export.text(), "导出实拍同屏")
        before = deepcopy(self.live.data)
        position = self.live.timeline.value()
        for key in (Qt.Key.Key_1, Qt.Key.Key_2, Qt.Key.Key_P, Qt.Key.Key_X, Qt.Key.Key_N):
            QTest.keyClick(self.live.canvas, key)
        QTest.qWait(380)
        self.assertEqual(self.live.data, before)
        self.assertEqual(self.live.timeline.value(), position)
        self.assertFalse(self.live._timer.isActive())

    def test_timeline_marks_and_canvas_trails_are_separate(self):
        self.click(self.window.tabs["live_video"])
        self.live.timeline.setValue(8)
        self.click(self.live.manual)
        self.assertEqual(self.live.manual.text(), "标记流星片段终点")
        self.assertIn("流星片段的终点", self.window._status_text.text())
        self.live.timeline.setValue(10)
        self.click(self.live.manual)
        self.assertEqual(self.live.manual.text(), "标记流星片段起点")
        self.assertEqual(self.window._status_text.text(), "已标记流星片段并入选")
        self.assertEqual((self.live._rows()[-1]["frame"], self.live._rows()[-1]["last_frame"]), (8, 10))
        self.assertFalse(self.live._rows()[-1]["lines"])
        self.click(self.window.tabs["timelapse_video"])
        start, end = (self.timelapse.canvas.widget_point(point).toPoint() for point in ((80, 96), (230, 146)))
        self.click(self.timelapse.manual)
        self.assertIn("沿流星从一端拖到另一端", self.window._status_text.text())
        QTest.mousePress(self.timelapse.canvas, LEFT, pos=start)
        QTest.mouseMove(self.timelapse.canvas, end)
        QTest.mouseRelease(self.timelapse.canvas, LEFT, pos=end)
        self.assertEqual(len(self.timelapse._rows()), 2)
        self.assertEqual(len(self.timelapse._rows()[-1]["lines"]), 1)
        self.assertEqual(self.timelapse.manual.text(), "在画面描画流星轨迹")
        self.assertEqual(self.window._status_text.text(), "已添加流星轨迹并入选")
        self.assertEqual(len(self.live._rows()), 3)


if __name__ == "__main__":
    unittest.main()
