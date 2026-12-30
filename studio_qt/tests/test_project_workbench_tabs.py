"""Project tabs through real Qt click, drag, close, and keyboard events."""
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import studio_qt  # Preload Windows ICU before importing PySide6 in Conda.

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QMimeData, QPoint, QPointF, QThread, QTimer, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QLabel, QMessageBox, QWidget

from studio_qt.app import ProjectWorkbench
from studio_qt.project_state import read_project, read_project_with_revision, write_project
from studio_qt.tests.acceptance_driver import CTRL, SHIFT, button, click, shortcut, wait_for
from studio_qt.tests.acceptance_fixtures import isolate_environment


class ProjectWorkbenchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        self.root = Path(self.enterContext(TemporaryDirectory(prefix="meteor-project-tabs-", ignore_cleanup_errors=True)))
        isolate_environment(self.root / "profile")
        self.window = ProjectWorkbench(restore_autosave=False)
        self.window.show()
        self.window.activateWindow()
        QTest.qWait(45)
        self.addCleanup(self.close_window)

    def close_window(self):
        for project in self.window.projects.values():
            project.dirty = False
        self.window.close()
        self.window.deleteLater()
        QTest.qWait(35)

    def session(self, folder, name="同名项目"):
        directory = self.root / folder
        directory.mkdir()
        image_path = directory / "素材.jpg"
        img = QImage(240, 150, QImage.Format.Format_RGB888)
        img.fill(Qt.GlobalColor.darkBlue)
        self.assertTrue(img.save(str(image_path)))
        path = directory / f"{name}.meteorqt"
        write_project(path, {"module": "screening", "screening": {
            "folder": str(directory), "results": [{"path": str(image_path), "score": 50, "candidates": []}], "reviews": {}},
            "composite": {}})
        return path, str(image_path)

    def test_independent_projects_focus_same_file_and_close_only_current(self):
        shell = self.window
        first_path, first_photo = self.session("照片甲")
        second_path, second_photo = self.session("照片乙")
        self.assertIsNone(shell.current_project)
        self.assertTrue(shell.open_project(first_path))
        first = shell.current_project
        self.assertTrue(shell.open_project(second_path))
        second = shell.current_project
        self.assertFalse(first.isWindow())
        self.assertFalse(second.isWindow())
        self.assertTrue(all(not tab.isVisible() for tab in second.tabs.values()))
        self.assertEqual(len(shell.projects), 2)
        tab_labels = [shell.project_tabs.tabText(index) for index in range(2)]
        self.assertIn("照片甲", tab_labels[0])
        self.assertIn("照片乙", tab_labels[1])
        with patch("studio_qt.app.read_project_with_revision", side_effect=AssertionError("switch reread a project")):
            shortcut(second.screening.canvas, Qt.Key.Key_Tab, CTRL)
            self.assertIs(first, shell.current_project)
            wait_for(lambda: first.screening.current_path == first_photo, "first photo selection")
            shortcut(first.screening.canvas, Qt.Key.Key_P)
            self.assertTrue(first.dirty)
            self.assertFalse(second.dirty)
            self.assertEqual(len(first.history.entries), 1)
            self.assertEqual(len(second.history.entries), 0)
            shortcut(first.screening.canvas, Qt.Key.Key_Tab, CTRL | SHIFT)
            self.assertIs(second, shell.current_project)
            self.assertEqual(second.screening.current_path, second_photo)
            self.assertTrue(shell.open_project(first_path))
            self.assertIs(first, shell.current_project)

        first_bytes = first_path.read_bytes()
        second_bytes = second_path.read_bytes()
        self.assertFalse(first.save_project(second_path))
        self.assertEqual(second_path.read_bytes(), second_bytes)
        click(first.home_button)
        self.assertIsNone(shell.current_project)
        self.assertIs(shell.current_page, shell.home_page)
        self.assertEqual(first.current_module, "screening")
        click(shell.project_tabs, point=shell.project_tabs.tabRect(0).center())
        self.assertEqual(first.current_module, "screening")
        shortcut(first.screening.canvas, Qt.Key.Key_W, CTRL)
        self.assertIs(second, shell.current_project)
        self.assertEqual(len(shell.projects), 1)
        self.assertNotEqual(first_path.read_bytes(), first_bytes)
        self.assertEqual(read_project(first_path)["screening"]["reviews"][first_photo]["decision"], "accept")
        self.assertEqual(second_path.read_bytes(), second_bytes)

    def test_drop_opens_new_tab_and_middle_click_closes_nonactive_neighbor(self):
        shell = self.window
        first_path, _ = self.session("第一夜", "猎户座")
        second_path, _ = self.session("第二夜", "猎户座")
        self.assertTrue(shell.open_project(first_path))
        first = shell.current_project
        canvas = first.screening.canvas
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(second_path))])
        point = canvas.rect().center()
        QApplication.sendEvent(canvas, QDragEnterEvent(point, Qt.DropAction.CopyAction, mime,
                                                        Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
        QApplication.sendEvent(canvas, QDropEvent(QPointF(point), Qt.DropAction.CopyAction, mime,
                                                   Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
        wait_for(lambda: shell.current_project is not first, "dropped project opened")
        second = shell.current_project
        self.assertIsNot(first, second)
        self.assertEqual(second.project_path, second_path)
        QTest.mouseClick(shell.project_tabs, Qt.MouseButton.MiddleButton, pos=shell.project_tabs.tabRect(0).center())
        self.assertIs(second, shell.current_project)
        self.assertEqual(len(shell.projects), 1)

    def test_recent_open_rotates_and_cancellation_or_parse_failure_preserve_other_tab(self):
        shell = self.window
        old_path, _ = self.session("原项目")
        next_path, _ = self.session("工作记录", "打开这份照片项目")
        bad = self.root / "读取失败.meteorqt"
        bad.write_text("{invalid", encoding="utf-8")
        self.assertTrue(shell.open_project(old_path))
        old = shell.current_project
        old._push_recent(next_path, read_project(next_path)["project_meta"])
        click(old.home_button)
        home = shell.home_page
        started, release, finished = Event(), Event(), Event()
        calls = []

        def read(path):
            calls.append(QThread.currentThread() == self.app.thread())
            started.set()
            try:
                if not release.wait(4):
                    raise RuntimeError("测试没有释放模拟慢盘")
                return read_project_with_revision(path)
            finally:
                finished.set()

        with patch("studio_qt.app.read_project_with_revision", side_effect=read):
            click(button(home.home.cards[0], "recentOpenProject"))
            wait_for(started.is_set, "reading started off the GUI thread")
            progress = self.app.activeModalWidget()
            self.assertEqual(progress.objectName(), "projectOpenProgress")
            self.assertEqual(progress.findChild(QLabel, "projectOpenName").text(), next_path.stem)
            spinner = progress.findChild(QWidget, "projectOpenSpinner")
            pixels = spinner.grab().toImage().constBits().tobytes()
            wait_for(lambda: spinner.grab().toImage().constBits().tobytes() != pixels, "animation advances")
            self.assertFalse(shell.request_open_project(next_path, source=home))
            click(button(progress, "cancelProjectOpen"))
            self.assertIsNone(self.app.activeModalWidget())
            release.set()
            wait_for(finished.is_set, "cancelled work can finish without activating")
            self.assertIsNone(shell.current_project)
            self.assertIs(shell.current_page, home)
            self.assertEqual(len(shell.projects), 1)
            self.assertEqual(calls, [False])

        self.assertTrue(shell.request_open_project(bad, source=home))
        wait_for(lambda: shell._pending_open is None, "invalid project cleared its spinner")
        self.assertIn("打开项目失败", home._status_text.text())
        self.assertIsNone(shell.current_project)
        self.assertTrue(shell.request_open_project(next_path, source=home))
        wait_for(lambda: shell._pending_open is None, "valid project loaded")
        self.assertEqual(shell.current_project.project_path, next_path)
        with patch("studio_qt.app.read_project_with_revision", side_effect=AssertionError("project reopened")):
            self.assertTrue(shell.request_open_project(old_path))
        self.assertIs(shell.current_project, old)
        self.assertIsNone(self.app.activeModalWidget())

    def test_home_is_not_a_project_and_first_save_uses_the_chosen_name(self):
        shell = self.window
        home = shell.home_page
        self.assertIs(shell.current_page, home)
        self.assertIsNone(shell.current_project)
        self.assertFalse(shell.projects)
        self.assertEqual(shell.project_tabs.count(), 0)
        self.assertFalse(shell.project_tabs.isVisible())
        self.assertFalse(home._save_status.isVisible())
        for button_ in (home.workflow_button, home.save_button, home.export_button, home.history_button):
            self.assertFalse(button_.isVisible())
        home._populate_project_menu()
        self.assertFalse(any(word in action.text() for action in home.project_menu.actions()
                             for word in ("新建", "导入", "保存", "关闭当前项目")))
        with patch.object(QFileDialog, "getSaveFileName", side_effect=AssertionError("homepage saved")), \
                patch.object(QFileDialog, "getOpenFileNames", side_effect=AssertionError("homepage imported")):
            for key in (Qt.Key.Key_N, Qt.Key.Key_I, Qt.Key.Key_S, Qt.Key.Key_W):
                shortcut(home, key, CTRL)
            mime = QMimeData()
            mime.setUrls([QUrl.fromLocalFile(str(self.root / "照片.jpg"))])
            drag = QDragEnterEvent(QPoint(10, 10), Qt.DropAction.CopyAction, mime,
                                   Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            QApplication.sendEvent(home, drag)
            self.assertFalse(drag.isAccepted())
            self.assertFalse(home.save_project(self.root / "首页误保存.meteorqt"))
        self.assertFalse(shell.projects)
        self.assertFalse(list(self.root.glob("*.meteorqt")))

        click(button(home.home, "workflow_screening"))
        project = shell.current_project
        self.assertEqual(project.project_name, "流星筛选")
        self.assertEqual(project.current_module, "screening")
        self.assertFalse(project.dirty)
        self.assertEqual(shell.project_tabs.tabText(0), "流星筛选")
        click(project.home_button)
        self.assertIsNone(shell.current_project)
        shortcut(home, Qt.Key.Key_W, CTRL)
        self.assertEqual(len(shell.projects), 1)
        shortcut(home, Qt.Key.Key_Tab, CTRL)
        self.assertIs(shell.current_project, project)
        destination = self.root / "双子座回顾.meteorqt"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(destination), "")) as picker:
            shortcut(project.screening.canvas, Qt.Key.Key_S, CTRL)
        self.assertEqual(picker.call_count, 1)
        self.assertEqual(project.project_name, destination.stem)
        self.assertEqual(shell.project_tabs.tabText(0), destination.stem)
        self.assertEqual(read_project(destination)["project_meta"]["name"], destination.stem)
        self.assertIn(destination.stem, shell.windowTitle())
        shortcut(project.screening.canvas, Qt.Key.Key_W, CTRL)
        self.assertIs(shell.current_page, home)
        self.assertFalse(shell.projects)
        self.assertFalse(shell.project_tabs.isVisible())
        self.assertEqual(home.recent_projects()[0][1]["name"], destination.stem)

    def test_home_recovery_opens_the_draft_as_the_only_project(self):
        shell = self.window
        home = shell.home_page
        draft = home.autosave_path
        write_project(draft, {"dirty": True, "module": "screening", "screening": {}, "composite": {},
                              "project_meta": {"name": "冬季星空草稿",
                                               "export_preferences": {"export_dir": str(self.root / "成品")}}})
        shell.show_home()
        self.assertFalse(shell.projects)
        click(button(home.home, "restoreDraft"))
        project = shell.current_project
        self.assertEqual(project.project_name, "冬季星空草稿")
        self.assertEqual(project.current_module, "screening")
        self.assertEqual(project.export_parent(), str(self.root / "成品"))
        self.assertTrue(project.dirty)
        self.assertEqual(project._current_recovery_path, draft)
        self.assertEqual(shell.project_tabs.count(), 1)
        click(project.home_button)
        self.assertIsNone(shell.current_project)
        self.assertFalse(home.home.recovery.isVisible())
        click(shell.project_tabs, point=shell.project_tabs.tabRect(0).center())
        self.assertIs(shell.current_project, project)
        self.assertTrue(draft.is_file())

    def test_active_video_scan_locks_all_project_navigation(self):
        shell = self.window
        home = shell.home_page
        click(button(home.home, "workflow_screening"))
        other = shell.current_project
        click(other.home_button)
        click(button(home.home, "workflow_live_video"))
        video = shell.current_project
        existing, _ = self.session("扫描时打开项目")
        with patch.object(video.live_video, "has_modal_scan", return_value=True, create=True):
            shell.show_home()
            shell.select_project(shell.project_id(other))
            self.assertFalse(shell.close_project_tab(shell.project_id(other)))
            self.assertFalse(shell.request_open_project(existing))
            self.assertFalse(shell.close())
            self.assertIs(shell.current_project, video)
            self.assertEqual(len(shell.projects), 2)
        click(video.home_button)
        self.assertIsNone(shell.current_project)
        self.assertTrue(shell.request_open_project(existing))
        wait_for(lambda: shell._pending_open is None, "open a project after scanning ends")
        self.assertEqual(shell.current_project.project_path, existing)

    def test_cancel_application_exit_keeps_every_tab_and_draft(self):
        shell = self.window
        click(button(shell.home_page.home, "workflow_screening"))
        first = shell.current_project
        first.remember_export_preferences({"export_dir": "一级"})
        click(first.home_button)
        click(button(shell.home_page.home, "workflow_darkroom"))
        second = shell.current_project
        second.remember_export_preferences({"export_dir": "二级"})
        responses = []

        def cancel_second():
            dialog = self.app.activeModalWidget()
            if isinstance(dialog, QMessageBox) and not dialog.property("answered"):
                dialog.setProperty("answered", True)
                caption = "放弃更改" if not responses else "继续编辑"
                responses.append(caption)
                click(button(dialog, caption))

        timer = QTimer(shell)
        timer.timeout.connect(cancel_second)
        timer.start(40)
        self.assertFalse(shell.close())
        timer.stop()
        self.assertEqual(responses, ["放弃更改", "继续编辑"])
        self.assertEqual(len(shell.projects), 2)
        self.assertTrue(first.dirty and second.dirty)
        self.assertEqual(first.export_preferences["export_dir"], "一级")
        self.assertEqual(second.export_preferences["export_dir"], "二级")
        wait_for(lambda: len(shell.active_drafts() - {None}) == 2, "both independent drafts remain recoverable")
