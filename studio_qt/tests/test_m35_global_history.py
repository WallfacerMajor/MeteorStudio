"""Global history regression through the Qt workbench and its native controls."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

if sys.platform == "win32":
    import ctypes

    ctypes.WinDLL("icuuc.dll", winmode=0x800)
    ctypes.WinDLL("icuin.dll", winmode=0x800)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from studio_qt.app import MainWindow
from studio_qt.history import History
from studio_qt.tests.acceptance_driver import CTRL, SHIFT, click, shortcut, wait_for
from studio_qt.tests.acceptance_fixtures import isolate_environment, snapshots


class GlobalHistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from PIL import Image, ImageDraw

        self.enterContext(patch.dict(os.environ))
        self.root = Path(self.enterContext(TemporaryDirectory(prefix="m35-history-", ignore_cleanup_errors=True)))
        isolate_environment(self.root / "profile")
        self.photos = [str(self.root / f"DSC{i:05}.jpg") for i in range(3)]
        for index, path in enumerate(self.photos):
            image = Image.new("RGB", (320, 216), (16, 21, 25))
            draw = ImageDraw.Draw(image)
            for x, y in ((34, 72), (118, 48), (163, 129), (280, 83), (200, 190)):
                draw.point((x, y), fill=(185, 181, 198))
            if index == 1:
                draw.line((78, 140, 230, 68), fill=(220, 210, 180), width=3)
            image.save(path, quality=95)
        self.originals = snapshots(map(Path, self.photos))
        self.window = MainWindow(restore_autosave=False, start_on_home=False)
        self.window.show()
        self.window.activateWindow()
        self.history = self.window.history
        QTest.qWait(40)
        self.addCleanup(self.close_window)

    def close_window(self):
        self.window.dirty = False
        self.assertTrue(self.window.close())
        self.window.deleteLater()
        QTest.qWait(25)
        self.assertEqual(snapshots(map(Path, self.photos)), self.originals)

    def activate(self, module):
        click(self.window.tabs[module])
        return self.window.modules[module]

    def undo(self):
        shortcut(self.window.modules[self.window.current_module].canvas, Qt.Key.Key_Z, CTRL)

    def redo(self, *, alternate=False):
        shortcut(self.window.modules[self.window.current_module].canvas,
                 Qt.Key.Key_Y if alternate else Qt.Key.Key_Z, CTRL if alternate else CTRL | SHIFT)

    def step(self, module, label):
        entry = self.history.entries[self.history.cursor - 1]
        self.assertEqual(entry.module, module)
        self.assertIn(label, entry.label)
        self.assertRegex(entry.timestamp, r"^\d\d:\d\d:\d\d$")
        self.assertIn(entry.label, self.window.undo_button.toolTip())

    def test_alignment_materials_parameters_projects_and_pending_decisions(self):
        align = self.activate("alignment")
        align.import_paths(self.photos)
        self.step("alignment", "导入")
        self.undo()
        self.assertEqual(align.sources, [])
        self.redo()
        self.assertEqual(align.sources, self.photos)

        click(align.mid_reference)
        self.step("alignment", "参考图")
        self.assertEqual(align.reference, self.photos[1])
        self.undo()
        self.assertEqual(align.reference, "")
        self.redo()
        self.assertEqual(align.reference, self.photos[1])

        for control, get, update, value, label in (
            (align.reference_focal, "value", "setValue", 31.5, "参考图焦距"),
            (align.focal, "value", "setValue", 24., "补充焦距"),
            (align.sensor, "value", "setValue", 38., "传感器对角线"),
            (align.lab_enabled, "isChecked", "setChecked", True, "实验投影"),
            (align.lab_projection, "currentIndex", "setCurrentIndex", 2, "实验投影"),
            (align.lab_canvas, "currentIndex", "setCurrentIndex", 2, "公共画布"),
        ):
            with self.subTest(label=label):
                before = getattr(control, get)()
                getattr(control, update)(value)
                self.step("alignment", label)
                self.undo()
                self.assertEqual(getattr(control, get)(), before)
                self.redo(alternate=True)
                self.assertEqual(getattr(control, get)(), value)

        path = self.photos[0]
        align._install_result(self.root, 0, {"items": [{"source": path, "status": "待复查"}],
                                             "base_layer": self.photos[1]})
        align._refresh()
        with patch.object(align, "_pending_review", lambda name: name == path and
                          align.results[name]["status"] == "待复查"), patch.object(align, "_selected_paths", return_value=[path]):
            align._decide_alignment("创意放置")
            self.step("alignment", "创意放置")
            self.assertEqual(align.results[path]["output_layer"], path)
            self.undo()
            self.assertEqual(align.results[path]["status"], "待复查")
            align._decide_alignment("已丢弃")
            self.step("alignment", "丢弃")
            self.assertFalse(self.window.redo_button.isEnabled())
        align._remove_paths(0, [path])
        self.step("alignment", "移除选中")
        self.undo()
        self.assertEqual(align.sources, self.photos)
        align._remove_paths(0, align.sources)
        self.step("alignment", "清空")
        self.undo()
        self.assertEqual(align.sources, self.photos)

        pts = self.root / "group.pts"
        pts.write_text(json.dumps({"project": {"imagegroups": [
            {"size": [320, 216], "images": [{"filename": path}]} for path in self.photos
        ], "controlpoints": []}}), encoding="utf-8")
        original = pts.read_bytes()
        align.import_paths([str(pts)])
        self.step("alignment", "PTGui 工程")
        self.assertEqual((align.mode, align.project), (1, str(pts)))
        align.remove_old.setChecked(True)
        self.step("alignment", "移除原有控制点")
        align.match_mode.setCurrentIndex(2)
        self.step("alignment", "匹配顺序")
        align._clear_project()
        self.step("alignment", "移除 PTGui 工程")
        self.undo()
        self.assertEqual(align.project, str(pts))
        self.assertTrue(align.remove_old.isChecked())
        self.assertEqual(align.match_mode.currentIndex(), 2)
        self.assertEqual(pts.read_bytes(), original)

    def test_cross_workspace_history_clicks_and_coalesced_brightness(self):
        screen = self.window.screening
        screen.import_paths(self.photos)
        wait_for(lambda: len(screen.results) == 3, "导入筛片素材")
        self.step("screening", "导入")
        keep, base = self.photos[1], self.photos[0]
        screen._decide("accept", path=keep, advance=False)
        screen._toggle_clean_base(base)
        start = self.history.cursor
        self.step("screening", "设为干净底图")
        screen.handoff("alignment")
        wait_for(lambda: self.window.current_module == "alignment", "带入对齐")
        self.step("alignment", "从筛片带入对齐")
        align = self.window.alignment
        self.assertEqual((align.sources, align.reference), ([keep], base))
        align.reference_focal.setValue(24)
        self.step("alignment", "参考图焦距")
        # Install deterministic solver metadata. The handoff itself uses the actual worker.
        align.tracks[keep] = [[78, 140, 230, 68]]
        align._install_result(self.root, 0, {"items": [{"source": keep, "output_layer": keep}],
                                             "base_layer": base, "base_size": (320, 216)})
        align._refresh()
        click(align.handoff_button)
        wait_for(lambda: self.window.current_module == "composite", "带入合成")
        self.step("composite", "从对齐带入合成")
        composite = self.window.composite
        self.assertEqual(len(composite.layers), 1)
        wait_for(lambda: composite.canvas.image_size == (320, 216), "合成画布载入")
        slider = composite.fields["brightness_override"][0]
        brightness = composite.layers[0].primary.brightness_override
        before_drag = self.history.cursor
        slider.editStarted.emit()
        for value in (111, 123, 136, 147):
            slider.setValue(value)
        slider.editFinished.emit()
        self.assertEqual(self.history.cursor, before_drag + 1)
        self.step("composite", "调整亮度")
        self.assertEqual(composite.layers[0].primary.brightness_override, 147)
        step = self.history.cursor
        with (patch.object(composite, "_reset_preview", wraps=composite._reset_preview) as rebuild,
              patch.object(composite, "_schedule_initial_preview", wraps=composite._schedule_initial_preview) as worker,
              patch.object(composite, "_write_roi", wraps=composite._write_roi) as roi):
            self.undo()
            self.assertEqual(composite.layers[0].primary.brightness_override, brightness)
            self.redo()
            self.assertEqual(composite.layers[0].primary.brightness_override, 147)
            QTest.qWait(1250)
            rebuild.assert_not_called()
            worker.assert_not_called()
            self.assertGreaterEqual(roi.call_count, 2)
            self.assertTrue(all((r - l) * (b - t) < 320 * 216 for l, t, r, b in
                                (call.args[1] for call in roi.call_args_list)))

        shortcut(composite.canvas, Qt.Key.Key_H, CTRL | Qt.KeyboardModifier.AltModifier)
        panel = self.window.history_panel
        self.assertTrue(panel.isVisible())
        self.assertGreaterEqual(step - 1, 6)

        def select(index, *, label=None):
            item = next(panel.topLevelItem(row) for row in range(panel.topLevelItemCount())
                        if panel.topLevelItem(row).data(0, Qt.ItemDataRole.UserRole) == index and
                        (label is None or panel.topLevelItem(row).text(1) == label))
            panel.scrollToItem(item)
            click(panel.viewport(), point=panel.visualItemRect(item).center())

        visible_steps = {panel.topLevelItem(row).data(0, Qt.ItemDataRole.UserRole)
                         for row in range(panel.topLevelItemCount())}
        self.assertEqual(visible_steps, {before_drag, step})
        self.assertFalse(panel.can_activate(start))
        self.window.jump_from_history_panel(start)
        select(before_drag, label="从对齐带入合成")
        self.assertEqual(self.history.cursor, step)
        self.assertEqual(self.window.current_module, "composite")
        select(before_drag, label="本段操作前")
        self.assertEqual(self.history.cursor, before_drag)
        self.assertEqual(self.window.current_module, "composite")
        self.assertEqual(composite.layers[0].primary.brightness_override, brightness)
        self.assertEqual(screen.clean_base, base)
        self.assertTrue(screen._keep(screen.by_path[keep]))
        select(step)
        self.assertEqual(self.window.current_module, "composite")
        wait_for(lambda: composite.canvas.image_size == (320, 216), "跨步重做后的合成画布")
        self.assertEqual((align.reference_focal.value(), composite.layers[0].primary.brightness_override), (24., 147))

        undo_before = self.history.cursor
        self.undo()
        self.assertEqual(self.history.cursor, undo_before - 1)
        slider.setValue(154)
        self.assertEqual(self.history.cursor, undo_before)
        self.assertFalse(self.window.redo_button.isEnabled())
        self.assertEqual(len(self.history.entries), undo_before)
        self.assertIsNone(panel.controls.findChild(QWidget, "clearOperationHistory"))
        self.assertIsNone(panel.controls.findChild(QWidget, "operationHistoryScope"))
        self.assertEqual(composite.layers[0].primary.brightness_override, 154)

    def test_darkroom_video_and_filmstrip_share_one_cursor(self):
        dark = self.activate("darkroom")
        dark.import_paths(self.photos[:2])
        self.step("darkroom", "导入暗房照片")
        warmth = dark._sliders["warmth"][0]
        default = warmth.value()
        warmth.editStarted.emit()
        for value in (9, 12, 15):
            warmth.setValue(value)
        warmth.editFinished.emit()
        self.step("darkroom", "冷暖")
        self.undo()
        self.assertEqual(warmth.value(), default)
        self.redo()
        self.assertEqual(warmth.value(), 15)

        key = self.window.filmstrip.annotation_key(self.photos[0])
        self.window._set_filmstrip_annotation(key, {"rating": 4})
        self.step("darkroom", "星级")
        self.window._set_filmstrip_annotation(key, {"flag": "flagged"})
        self.step("darkroom", "旗标")
        self.undo()
        self.assertEqual(self.window.asset_annotations[key]["rating"], 4)
        self.undo()
        self.assertNotIn(key, self.window.asset_annotations)
        self.redo()
        self.redo()
        self.assertEqual(self.window.asset_annotations[key]["flag"], "flagged")

        import cv2
        import numpy as np

        video = str(self.root / "night.avi")
        writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 12, (160, 96))
        self.assertTrue(writer.isOpened())
        for _ in range(12):
            writer.write(np.full((96, 160, 3), 25, dtype=np.uint8))
        writer.release()

        live = self.activate("live_video")
        live.import_paths([video])
        wait_for(live.source_ready, "读取实拍视频")
        self.step("live_video", "导入视频")
        live._add_timeline_range(2, 5)
        live.inspector.ensureWidgetVisible(live.segment_speed)
        click(live.segment_speed)
        live.segment_speed.selectAll()
        QTest.keyClicks(live.segment_speed, "0.6")
        QTest.keyClick(live.segment_speed, Qt.Key.Key_Return)
        self.step("live_video", "调整区间速度")
        timelapse = self.activate("timelapse_video")
        self.undo()
        self.assertEqual(self.window.current_module, "live_video")
        self.assertEqual(next(item.peak for item in live._timeline_intervals if item.kind == "meteor"), 1.)
        self.redo()
        self.assertEqual(next(item.peak for item in live._timeline_intervals if item.kind == "meteor"), .6)

        self.activate("timelapse_video")
        timelapse.import_paths([video])
        wait_for(lambda: timelapse.info is not None, "读取延时视频")
        click(timelapse.add_frame)
        self.step("timelapse_video", "添加当前流星帧")
        self.assertEqual(len(timelapse._rows()), 1)
        self.undo()
        self.assertEqual(timelapse._rows(), [])
        self.redo()
        self.assertEqual(len(timelapse._rows()), 1)
        timelapse._judge(False)
        self.step("timelapse_video", "排除延时流星")
        timelapse._judge(True)
        self.step("timelapse_video", "确认延时流星")
        timelapse._toggle_lock()
        self.step("timelapse_video", "锁定延时流星")
        timelapse._toggle_lock()
        self.step("timelapse_video", "解锁延时流星")

        project = self.root / "晚间照片.meteorqt"
        self.assertTrue(self.window.save_project(project))
        self.assertGreater(self.history.cursor, 0)
        self.assertTrue(self.window.load_project(project))
        self.assertEqual(self.history.entries, [])
        self.assertEqual(self.history.baseline, "打开项目 · 晚间照片")
        self.assertEqual(len(timelapse._rows()), 1)

    def test_bounded_timeline_and_invalid_step(self):
        history = History(limit=3)
        value = [0]
        for i in range(1, 6):
            value[0] = i
            history.record("alignment", "修改参考图焦距", "alignment", "alignment",
                           lambda n=i: value.__setitem__(0, n - 1), lambda n=i: value.__setitem__(0, n))
        self.assertEqual(history.cursor, 3)
        history.jump(-1)
        history.jump(4)
        self.assertEqual(value, [5])
        history.jump(0)
        self.assertEqual(value, [2])
        history.jump(3)
        self.assertEqual(value, [5])
        history.clear()
        self.assertEqual((history.cursor, history.entries, value), (0, [], [5]))


if __name__ == "__main__":
    unittest.main()
