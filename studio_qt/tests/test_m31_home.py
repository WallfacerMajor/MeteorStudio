"""Qt events for the home, project lifecycle, and project metadata."""
from __future__ import annotations

import base64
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
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QFrame, QLabel, QMessageBox, QPushButton, QWidget

from studio_qt.app import MainWindow
from studio_qt.modules.home_module import NewProjectDialog
from studio_qt.project_state import MODULES, project_summary, read_project, recovery_paths, write_project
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
        self.assertTrue(window.home_button.isChecked())
        self.assertIsNone(window.module_buttons.checkedButton())
        self.assertFalse(window.filmstrip.isVisible())
        top = window.findChild(QFrame, "workbenchTop")
        for size in ((1280, 800), (1050, 670)):
            window.resize(*size)
            for key, tab in window.tabs.items():
                click(tab)
                self.assertEqual(window.current_module, key)
                self.assertIn(key, MODULES)
                self.assertTrue(window.filmstrip.isVisible())
                self.assertTrue(top.rect().contains(tab.geometry().translated(tab.parentWidget().pos())))
                self.assertGreaterEqual(tab.width() - 16, tab.fontMetrics().horizontalAdvance(tab.text()))
                self.assertGreaterEqual(window.modules[key].canvas.viewport_rect().height() / size[1], .55)
            shortcut(window.timelapse_video.canvas, Qt.Key.Key_H, Qt.KeyboardModifier.ControlModifier)
            self.assertEqual(window.current_module, "home")
        project = self.root / "缺失素材.meteorqt"
        missing = str(self.root / "移走了.jpg")
        write_project(project, {"module": "darkroom", "screening": {}, "composite": {},
                                "darkroom": {"paths": [missing, str(self.photo)], "current": missing}})
        self.assertTrue(window.load_project(project))
        self.assertEqual(window.darkroom.current, str(self.photo))
        self.assertIn(missing, window.darkroom.paths)
        self.assertIn("1 个", window._missing_status.text())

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
        click(window.tabs["screening"])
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
        click(window.tabs["screening"])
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

        click(restarted.tabs["screening"])
        shortcut(restarted.screening.canvas, Qt.Key.Key_P)
        new_path = wait_for(lambda: restarted._current_recovery_path, "another draft was autosaved")
        self.assertEqual(draft.read_bytes(), old_bytes)
        new_bytes = new_path.read_bytes()
        click(restarted.home_button)
        click(button(restarted, "discardDraft"))
        self.assertFalse(draft.exists())
        self.assertEqual(new_path.read_bytes(), new_bytes)
        self.assertFalse(restarted.home.recovery.isVisible())

        def confirm_discard():
            dialog = QApplication.activeModalWidget()
            if isinstance(dialog, QMessageBox):
                click(button(dialog, "放弃更改"))

        QTimer.singleShot(35, confirm_discard)
        shortcut(restarted.home_button, Qt.Key.Key_W, Qt.KeyboardModifier.ControlModifier)
        self.assertFalse(new_path.exists())
        self.assertEqual(recovery_paths(draft), [])

    def test_new_project_save_recent_and_preferences(self):
        window = self.window()
        issues = []
        self.addCleanup(lambda: self.assertFalse(issues, issues))

        def fill_when_open():
            dialog = QApplication.activeModalWidget()
            if not isinstance(dialog, NewProjectDialog):
                issues.append("New Project did not open")
                return
            dialog.name.setText("双子座作品")
            dialog.folder.setText(str(self.root))
            with patch.object(QFileDialog, "getExistingDirectory", return_value=str(self.root)):
                click(button(dialog, "newProjectChooseMediaFolder"))
            click(button(dialog, "createProject"))

        QTimer.singleShot(30, fill_when_open)
        shortcut(window.home_button, Qt.Key.Key_N, Qt.KeyboardModifier.ControlModifier)
        project = self.root / "双子座作品.meteorqt"
        self.assertTrue(project.is_file())
        self.assertEqual(window.current_module, "darkroom")
        wait_for(lambda: window.darkroom.canvas.image_size[0], "preview from initial import")
        window.remember_export_preferences({"export_dir": str(self.root / "成品"), "append_timestamp": False})
        self.assertTrue(window.windowTitle().endswith(" *"))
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
        shortcut(window.home_button, Qt.Key.Key_W, Qt.KeyboardModifier.ControlModifier)
        self.assertIsNone(window.project_path)
        self.assertEqual(window.current_module, "home")
        click(window.home.cards[0].findChild(QPushButton, "recentOpenProject"))
        self.assertEqual(window.project_path, project)
        self.assertEqual(window.export_parent(), str(self.root / "成品"))

    def test_new_project_routes_combined_media_and_uses_recent_save_folder(self):
        window = self.window()
        self.assertTrue(window.save_project(self.root / "上次保存.meteorqt"))
        sequence = self.root / "双子座连拍"
        sequence.mkdir()
        photos = [sequence / f"DSC{index:03}.jpg" for index in range(3)]
        for path in photos:
            path.write_bytes(self.photo.read_bytes())
        mixed = self.root / "同晚视频"
        mixed.mkdir()
        mixed_photo = mixed / "星野.jpg"
        mixed_photo.write_bytes(self.photo.read_bytes())
        mixed_video = mixed / "星野.mp4"
        mixed_video.touch()
        project = self.root / "全景.pts"
        project.touch()

        for files, folder, option, expected_name, target, imported in (
            ([], "", None, "未命名项目", "screening", []),
            ([self.photo], "", None, self.photo.stem, "darkroom", [self.photo]),
            (photos[:2], "", None, photos[0].stem, "darkroom", photos[:2]),
            (photos, "", None, photos[0].stem, "screening", photos),
            ([], str(sequence), None, sequence.name, "screening", [sequence]),
            ([project], "", None, project.stem, "alignment", [project]),
            ([mixed_video], "", "live_video", mixed_video.stem, "live_video", [mixed_video]),
            ([mixed_video], "", "timelapse_video", mixed_video.stem, "timelapse_video", [mixed_video]),
            ([], str(mixed), "photos", mixed.name, "darkroom", [mixed_photo]),
        ):
            with self.subTest(files=files, folder=folder, option=option):
                dialog = NewProjectDialog(window)
                dialog.show()
                self.app.processEvents()
                self.assertIsNone(dialog.findChild(QWidget, "newProjectWorkflow"))
                self.assertEqual(dialog.folder.text(), "")
                self.assertEqual(dialog.folder.placeholderText(), str(self.root))
                with patch.object(QFileDialog, "getExistingDirectory", return_value="") as choose_save:
                    click(button(dialog, "newProjectChooseSaveFolder"))
                    self.assertEqual(choose_save.call_args.args[2], str(self.root))
                self.assertFalse(dialog.video_options.isVisible())
                if files:
                    with patch.object(QFileDialog, "getOpenFileNames", return_value=(list(map(str, files)), "")):
                        click(button(dialog, "newProjectChooseMediaFiles"))
                elif folder:
                    with patch.object(QFileDialog, "getExistingDirectory", return_value=folder):
                        click(button(dialog, "newProjectChooseMediaFolder"))
                self.assertEqual(dialog.name.text(), expected_name)
                self.assertEqual(dialog.video_options.isVisible(), option is not None)
                if option:
                    self.assertEqual(dialog.findChild(QPushButton, "newProjectMedia_photos").isVisible(), bool(folder))
                    click(button(dialog, f"newProjectMedia_{option}"))
                click(button(dialog, "createProject"))
                self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
                self.assertEqual(dialog.values, (expected_name, target, "", list(map(str, imported))))
                dialog.deleteLater()

    def test_home_photo_steps_and_separate_video_cards(self):
        window = self.window()
        for step, target in (("screening", "screening"), ("alignment", "alignment"),
                             ("composite", "composite"), ("panorama", "composite"), ("darkroom", "darkroom"),
                             ("live_video", "live_video"), ("timelapse_video", "timelapse_video")):
            with self.subTest(step=step):
                click(button(window, f"workflow_{step}"))
                self.assertEqual(window.current_module, target)
                if step == "panorama":
                    self.assertEqual(window.composite.mode, "panorama")
                click(window.home_button)

        def select_folder():
            box = QApplication.activeModalWidget()
            if isinstance(box, QMessageBox):
                click(button(box, "选择文件夹…"))

        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(self.root)):
            QTimer.singleShot(30, select_folder)
            click(button(window, "homeImportSequence"))
        self.assertEqual(window.current_module, "screening")
        wait_for(lambda: len(window.screening.results) == 1, "preview from sequence shortcut")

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
        click(window.tabs["composite"])
        module = window.composite
        module.import_paths([str(self.photo), str(second)])
        self.assertEqual(module.current_path, str(self.photo))
        shortcut(module.layer_list, Qt.Key.Key_Right)
        self.assertEqual(module.current_path, str(self.photo))
        shortcut(window.filmstrip.view, Qt.Key.Key_Right)
        self.assertEqual(module.current_path, str(second))

    def test_home_accepts_photo_folder_and_saved_project_drops(self):
        window = self.window()

        def drop(path):
            target = window.home
            mime = QMimeData()
            mime.setUrls([QUrl.fromLocalFile(str(path))])
            pos = target.rect().center()
            drag = QDragEnterEvent(pos, Qt.DropAction.CopyAction, mime,
                                   Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            self.app.sendEvent(target, drag)
            self.assertTrue(drag.isAccepted())
            event = QDropEvent(QPointF(pos), Qt.DropAction.CopyAction, mime,
                               Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            self.app.sendEvent(target, event)
            self.assertTrue(event.isAccepted())

        drop(self.root)
        self.assertEqual(window.current_module, "screening")
        wait_for(lambda: len(window.screening.results) == 1, "dropped photo's preview")
        path = self.root / "拖放工程.meteorqt"
        self.assertTrue(window.save_project(path))
        click(window.home_button)
        drop(path)
        self.assertEqual(window.project_path, path)
        self.assertEqual(window.current_module, "screening")


if __name__ == "__main__":
    unittest.main()
