"""Qt events for the home, project lifecycle, and project metadata."""
from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if sys.platform == "win32":
    import ctypes

    ctypes.WinDLL("icuuc.dll", winmode=0x800)
    ctypes.WinDLL("icuin.dll", winmode=0x800)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QMimeData, QPointF, QTimer, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QApplication, QFileDialog, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QWidget)

from studio_qt.app import MainWindow, ProjectWorkbench
from studio_qt.modules.home_module import TOOLS
from studio_qt.project_state import project_summary, read_project, recovery_paths, write_project
from studio_qt.tests.acceptance_driver import button, click, shortcut, wait_for
from studio_qt.tests.acceptance_fixtures import isolate_environment


class HomeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True)))
        isolate_environment(self.root / "profile")
        self.photo = self.root / "星野.jpg"
        image = QImage(640, 400, QImage.Format.Format_RGB888)
        image.fill(Qt.GlobalColor.darkBlue)
        self.assertTrue(image.save(str(self.photo)))

    def window(self):
        window = MainWindow()
        window.show()
        self.app.processEvents()
        self.addCleanup(self.close_window, window)
        return window

    def close_window(self, window):
        window.dirty = False
        window._autosave.stop()
        window.close()
        window.deleteLater()
        self.app.processEvents()

    def test_navigation_and_missing_media(self):
        window = self.window()
        self.assertEqual(window.current_module, "home")
        self.assertFalse(window.filmstrip.isVisible())
        for size in ((1280, 800), (700, 446)):
            window.resize(*size)
            self.app.processEvents()
            for name in ("startPhotoWorkflow", "homeOpenProject", *(f"workflow_{key}" for _, tools in TOOLS
                                                                      for key, _, _ in tools)):
                item = button(window, name)
                self.assertTrue(window.rect().contains(item.rect().translated(item.mapTo(window, item.rect().topLeft()))))
            self.assertIsNone(window.findChild(QWidget, "homeNewProject"))
            self.assertIsNone(window.findChild(QWidget, "homeImportMedia"))
            self.assertIsNone(window.findChild(QWidget, "homeRail"))
        project = self.root / "缺失素材.meteorqt"
        missing = str(self.root / "移走了.jpg")
        write_project(project, {"module": "darkroom", "screening": {}, "composite": {},
                                "darkroom": {"paths": [missing, str(self.photo)], "current": missing}})
        self.assertTrue(window.load_project(project))
        self.assertEqual(window.darkroom.current, str(self.photo))
        self.assertIn(missing, window.darkroom.paths)
        self.assertIn("1 个", window._missing_status.text())

    def test_open_existing_camera_intervals_as_new_workbench_project(self):
        from dataclasses import asdict

        import cv2
        import numpy as np

        from video_meteor_core import probe_video

        source = self.root / "camera.mp4"
        writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 15, (160, 96))
        self.assertTrue(writer.isOpened())
        for frame in range(30):
            pixels = np.zeros((96, 160, 3), dtype=np.uint8)
            cv2.circle(pixels, (40 + frame, 40), 1, (200, 210, 220), -1)
            writer.write(pixels)
        writer.release()
        project = self.root / "camera-review.json"
        before = json.dumps({"workflow": "meteor_intervals", "video_path": str(source),
                             "info": asdict(probe_video(source)),
                             "candidates": [{"frame": 9, "last_frame": 11, "score": 86,
                                             "accepted": True, "decision": "meteor", "lines": [[.2, .2, .4, .3]]}]})
        project.write_text(before, encoding="utf-8")
        invalid = self.root / "invalid.json"
        invalid.write_text('{"workflow":"other"}', encoding="utf-8")
        source_before = source.read_bytes()
        window = self.window()
        widget_dialogs = Qt.ApplicationAttribute.AA_DontUseNativeDialogs
        self.app.setAttribute(widget_dialogs, True)
        self.addCleanup(self.app.setAttribute, widget_dialogs, False)
        opened = []
        guarded = []

        def choose(path, trigger, *, cancel_replace=False):
            def fill_dialog():
                dialog = self.app.activeModalWidget()
                if not isinstance(dialog, QFileDialog):
                    dialog = window.findChild(QFileDialog)
                if dialog is None:
                    return
                opened.append(dialog.nameFilters())
                name = dialog.findChild(QLineEdit, "fileNameEdit")
                name.setText(str(path))
                QTest.keyClick(name, Qt.Key.Key_Return)

            def dismiss_unexpected_dialog():
                dialog = self.app.activeModalWidget()
                if isinstance(dialog, (QFileDialog, QMessageBox)):
                    dialog.reject()

            def keep_editing():
                box = self.app.activeModalWidget()
                if isinstance(box, QMessageBox):
                    guarded.append(True)
                    click(button(box, "继续编辑"))

            QTimer.singleShot(50, fill_dialog)
            if cancel_replace:
                QTimer.singleShot(200, keep_editing)
            deadline = QTimer()
            deadline.setSingleShot(True)
            deadline.timeout.connect(dismiss_unexpected_dialog)
            deadline.start(1500)
            trigger()

        choose(project, lambda: click(button(window, "homeOpenProject")))
        wait_for(lambda: window.current_module == "live_video" and window.live_video.info, "加载区间项目原视频")
        wait_for(lambda: window.live_video.canvas.image_size == (160, 96), "显示区间项目的第一帧")
        self.assertIn("*.json", opened[0][0])
        self.assertEqual(window.project_name, project.stem)
        self.assertIsNone(window.project_path)
        self.assertTrue(window.dirty)
        self.assertEqual(window.live_video.data["scan"]["candidates"][0]["decision"], "meteor")
        self.assertFalse(window.live_video._scan_pending)

        def open_menu_shortcut():
            shortcut(window.live_video.canvas, Qt.Key.Key_O, Qt.KeyboardModifier.ControlModifier)

        choose(invalid, open_menu_shortcut)
        self.assertIn("打开区间项目失败", window._status_text.text())
        self.assertTrue(window.dirty)
        self.assertEqual(window.project_name, project.stem)
        choose(project, open_menu_shortcut, cancel_replace=True)
        self.assertEqual(guarded, [True])
        self.assertTrue(window.dirty)
        self.assertFalse(window.live_video._scan_pending)
        saved = self.root / "saved-as.meteorqt"
        self.assertTrue(window.save_project(saved))
        self.assertEqual(read_project(saved)["module"], "live_video")
        self.assertEqual(project.read_text(encoding="utf-8"), before)
        self.assertEqual(source.read_bytes(), source_before)

    def test_video_workspaces_only_show_center_import_until_decode(self):
        import cv2
        import numpy as np

        window = self.window()
        video = self.root / "valid.mp4"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 15, (160, 96))
        self.assertTrue(writer.isOpened())
        for _ in range(12):
            writer.write(np.zeros((96, 160, 3), dtype=np.uint8))
        writer.release()
        unreadable = self.root / "invalid.mp4"
        unreadable.write_bytes(b"bad video")
        for key in ("live_video", "timelapse_video"):
            click(button(window, f"workflow_{key}"))
            module = window.modules[key]
            import_button = button(module, "导入视频")
            self.assertTrue(module.canvas.isAncestorOf(import_button))
            self.assertFalse(module.inspector_shell.isVisible())
            self.assertFalse(window.filmstrip.isVisible())
            self.assertFalse(window.export_button.isEnabled())
            with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(unreadable)], "")):
                click(import_button)
            wait_for(lambda: "视频处理未完成" in window._status_text.text(), "坏视频给出可读错误")
            self.assertFalse(module.source_ready())
            self.assertTrue(import_button.isVisible())
            self.assertFalse(window.export_button.isEnabled())
            with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(video)], "")):
                click(import_button)
            wait_for(lambda: module.source_ready() and module.inspector_shell.isVisible(), "首帧后开放编辑")
            self.assertFalse(import_button.isVisible())
            self.assertTrue(window.filmstrip.isVisible())
            click(window.home_button)

    def test_recover_and_discard_legacy_draft(self):
        draft = Path(os.environ["METEOR_QT_AUTOSAVE"])
        original = {"dirty": True, "module": "video", "screening": {}, "composite": {},
                    "video": {"mode": 1, "paths": [str(self.root / "missing.mp4")], "states": {}}}
        write_project(draft, original)
        contents = draft.read_bytes()
        window = self.window()
        self.assertEqual(window.current_module, "home")
        self.assertTrue(window.home.recovery.isVisible())
        self.assertIn("延时视频", window.home.recovery_details.full_text)
        click(button(window, "workflow_screening"))
        window.changed()
        QTest.qWait(880)
        self.assertEqual(draft.read_bytes(), contents)
        window.dirty = False
        click(window.home_button)
        click(button(window, "restoreDraft"))
        self.assertEqual(window.current_module, "timelapse_video")
        self.assertTrue(window.dirty)
        self.assertEqual(draft.read_bytes(), contents)
        window.dirty = False
        other = self.window()
        click(button(other, "discardDraft"))
        self.assertEqual(other.current_module, "home")
        self.assertFalse(other.home.recovery.isVisible())
        self.assertFalse(draft.exists())

    def test_new_edits_autosave_alongside_an_older_unresolved_draft(self):
        draft = Path(os.environ["METEOR_QT_AUTOSAVE"])
        old = {"dirty": True, "module": "darkroom", "screening": {}, "composite": {},
               "darkroom": {"paths": [str(self.photo)], "current": str(self.photo)}}
        write_project(draft, old)
        old_bytes = draft.read_bytes()

        window = self.window()
        click(button(window, "workflow_screening"))
        window.screening.import_paths([str(self.photo)])
        new_path = wait_for(lambda: window._current_recovery_path, "the newer draft was autosaved")
        self.assertNotEqual(new_path, draft)
        self.assertEqual(recovery_paths(draft), [new_path, draft])
        self.assertEqual(draft.read_bytes(), old_bytes)
        self.assertEqual(read_project(new_path)["module"], "screening")
        window.hide()

        restarted = self.window()
        self.assertIn("筛片", restarted.home.recovery_details.full_text)
        click(button(restarted, "restoreDraft"))
        self.assertEqual(restarted.current_module, "screening")
        click(restarted.home_button)
        self.assertIn("暗房", restarted.home.recovery_details.full_text)
        saved = self.root / "已保存项目.meteorqt"
        self.assertTrue(restarted.save_project(saved))
        self.assertFalse(new_path.exists())
        self.assertEqual(draft.read_bytes(), old_bytes)

        click(button(restarted, "workflow_screening"))
        shortcut(restarted.screening.canvas, Qt.Key.Key_P)
        wait_for(lambda: not restarted.dirty, "formal project was autosaved")
        self.assertEqual(read_project(saved)["screening"]["reviews"][str(self.photo)]["decision"], "accept")
        self.assertIsNone(restarted._current_recovery_path)
        self.assertEqual(draft.read_bytes(), old_bytes)
        click(restarted.home_button)
        click(button(restarted, "discardDraft"))
        self.assertFalse(draft.exists())
        self.assertFalse(restarted.home.recovery.isVisible())
        shortcut(restarted.home_button, Qt.Key.Key_W, Qt.KeyboardModifier.ControlModifier)
        self.assertFalse(new_path.exists())
        self.assertEqual(recovery_paths(draft), [])

    def test_tool_first_save_recent_and_preferences(self):
        window = self.window()
        click(button(window, "workflow_darkroom"))
        project = self.root / "双子座作品.meteorqt"
        self.assertFalse(project.exists())
        self.assertEqual(window.current_module, "darkroom")
        window.darkroom.import_paths([str(self.photo)])
        wait_for(lambda: window.darkroom.canvas.image_size[0], "preview from initial import")
        window.remember_export_preferences({"export_dir": str(self.root / "成品"), "append_timestamp": False})
        self.assertTrue(window.windowTitle().endswith(" *"))
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(project), "")):
            shortcut(window.darkroom.canvas, Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)
        meta = read_project(project)["project_meta"]
        self.assertEqual(meta["name"], project.stem)
        self.assertEqual(meta["active_module"], "darkroom")
        self.assertEqual(meta["summary"], "1 张照片 · 白平衡")
        self.assertIn("已保存 ·", window._save_status.text())
        cover = QImage.fromData(base64.b64decode(meta["thumbnail_jpg_b64"]))
        self.assertFalse(cover.isNull())
        self.assertLessEqual(cover.width(), 320)
        self.assertLessEqual(cover.height(), 200)
        self.assertLess(len(meta["thumbnail_jpg_b64"]), 25_000)
        self.assertEqual(meta["export_preferences"]["append_timestamp"], False)

        missing = self.root / "临时项目.meteorqt"
        write_project(missing, {"module": "screening", "screening": {}, "composite": {}})
        window._push_recent(missing, read_project(missing)["project_meta"])
        missing.unlink()
        click(window.home_button)
        self.assertEqual(len(window.home.cards), 2)
        self.assertIn("文件不存在", window.home.cards[0].findChild(QLabel, "recentProjectSummary").text())
        window.home.search.setText("双子")
        self.assertEqual(len(window.home.cards), 1)
        self.assertFalse(window.home.cards[0].findChild(QPushButton, "pinProject").isChecked())
        QTest.qWait(20)
        click(window.home.cards[0].findChild(QPushButton, "pinProject"))
        window.home.search.clear()
        self.assertEqual(window.recent_projects()[0][0], str(project))
        click(button(window, "recentList"))
        self.assertTrue(window.home.compact)
        click(window.home.clean)
        self.assertEqual(len(window.home.cards), 1)
        click(window.home.cards[0].findChild(QPushButton, "recentOpenProject"))
        self.assertEqual(window.project_path, project)
        self.assertEqual(window.export_parent(), str(self.root / "成品"))

    def test_home_opens_independent_tools_and_photo_workflow(self):
        window = self.window()
        for step, target in (("screening", "screening"), ("alignment", "alignment"),
                             ("control_points", "alignment"),
                             ("composite", "composite"), ("darkroom", "darkroom"),
                             ("live_video", "live_video"), ("timelapse_video", "timelapse_video")):
            with self.subTest(step=step):
                click(button(window, f"workflow_{step}"))
                self.assertEqual(window.current_module, target)
                if step in ("alignment", "control_points"):
                    self.assertEqual(window.alignment.mode, int(step == "control_points"))
                click(window.home_button)
        window = self.window()
        click(button(window, "startPhotoWorkflow"))
        self.assertEqual(window.current_module, "darkroom")
        self.assertTrue(window.photo_workflow_bar.isVisible())
        self.assertIsNotNone(button(window, "workflowStepBase"))
        self.assertIsNotNone(button(window, "workflowStepCompose", enabled=False))

    def test_top_level_home_opens_clean_tool_without_assigning_save_path(self):
        workbench = ProjectWorkbench(restore_autosave=False)
        self.addCleanup(workbench.deleteLater)
        self.addCleanup(workbench.home_page.shutdown_project)
        self.addCleanup(workbench.hide)
        workbench.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        workbench.resize(700, 446)
        workbench.show()
        self.app.processEvents()
        self.assertIsNone(workbench.current_project)
        self.assertEqual(workbench.project_tabs.count(), 0)
        self.assertFalse(list(self.root.glob("*.meteorqt")))
        click(button(workbench, "workflow_screening"))
        project = workbench.current_project
        self.addCleanup(project.shutdown_project)
        self.assertEqual(project.current_module, "screening")
        self.assertEqual(project.project_name, "流星筛选")
        self.assertIsNone(project.project_path)
        self.assertFalse(project.dirty)
        self.assertEqual(workbench.project_tabs.count(), 1)

    def test_summaries_follow_real_record_shapes(self):
        state = {"module": "screening", "screening": {
            "results": [{"path": "one", "score": 90}, {"path": "two", "score": 50},
                        {"path": "three", "score": 90}], "sensitivity": 45,
            "reviews": {"two": {"decision": "accept"}, "three": {"decision": "reject"}}}}
        self.assertEqual(project_summary(state), "3 张照片 · 已保留 2 张")
        state = {"module": "composite", "composite": {"mode": "panorama", "panorama_placements": {"one": {}},
                 "layers": [{"source": "one", "visible": True}, {"source": "one", "visible": True},
                            {"source": "one", "visible": False}, {"source": "two", "visible": True}]}}
        self.assertEqual(project_summary(state), "银拱全景 · 2 颗已定位")
        for key in ("live_video", "timelapse_video"):
            state = {"module": key, key: {"paths": ["one"], "states": {
                "one": {"scan": {"candidates": [{"accepted": True}, {"accepted": False}, {"accepted": True}]}}}}}
            self.assertEqual(project_summary(state), "1 段视频 · 2 条入选")
        self.assertEqual(project_summary({"module": "darkroom", "darkroom": {"mode": 4}}), "0 张照片 · 画质体检")

    def test_arrows_with_layer_list_focus_leave_filmstrip_in_place(self):
        window = self.window()
        second = self.photo.with_stem("第二张星野")
        second.write_bytes(self.photo.read_bytes())
        click(button(window, "workflow_composite"))
        module = window.composite
        module.import_paths([str(self.photo), str(second)])
        self.assertEqual(module.current_path, str(self.photo))
        shortcut(module.layer_list, Qt.Key.Key_Right)
        self.assertEqual(module.current_path, str(self.photo))
        shortcut(window.filmstrip.view, Qt.Key.Key_Right)
        self.assertEqual(module.current_path, str(second))

    def test_home_accepts_project_drops_and_leaves_media_to_tools(self):
        window = self.window()

        def drop(path, accepted=True):
            target = window.home
            mime = QMimeData()
            mime.setUrls([QUrl.fromLocalFile(str(path))])
            pos = target.rect().center()
            drag = QDragEnterEvent(pos, Qt.DropAction.CopyAction, mime,
                                   Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            self.app.sendEvent(target, drag)
            self.assertEqual(drag.isAccepted(), accepted)
            event = QDropEvent(QPointF(pos), Qt.DropAction.CopyAction, mime,
                               Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            self.app.sendEvent(target, event)
            self.assertEqual(event.isAccepted(), accepted)

        drop(self.root, False)
        drop(self.photo, False)
        self.assertEqual(window.current_module, "home")
        path = self.root / "拖放工程.meteorqt"
        write_project(path, {"module": "screening", "screening": {}, "composite": {}})
        drop(path)
        wait_for(lambda: window.project_path == path, "opening the dragged project")
        self.assertEqual(window.project_path, path)
        self.assertEqual(window.current_module, "screening")


if __name__ == "__main__":
    unittest.main()
