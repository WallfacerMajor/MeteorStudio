"""Project lifecycle, immutable deltas, and the background recovery writer."""
import json
import os
import stat
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

if sys.platform == "win32":
    import ctypes

    ctypes.WinDLL("icuuc.dll", winmode=0x800)
    ctypes.WinDLL("icuin.dll", winmode=0x800)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QThreadPool, QTimer, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QLineEdit, QMessageBox

from studio_qt.app import MainWindow
from studio_qt.project_state import PROJECT_FORMAT, prepare_project, read_project, recovery_paths, write_project
from studio_qt.tests.acceptance_driver import click, shortcut, wait_for
from studio_qt.tests.acceptance_fixtures import isolate_environment


class M40ProjectTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        self.root = Path(self.enterContext(TemporaryDirectory(prefix="meteor-m40-state-", ignore_cleanup_errors=True)))
        isolate_environment(self.root / "profile")
        self.base = Path(os.environ["METEOR_QT_AUTOSAVE"])
        self.photo = self.root / "流星夜.jpg"
        image = QImage(160, 100, QImage.Format.Format_RGB888)
        image.fill(Qt.GlobalColor.darkBlue)
        self.assertTrue(image.save(str(self.photo)))
        self.original = self.photo.read_bytes()

    def window(self, **options):
        window = MainWindow(**options)
        window.show()
        self.app.processEvents()
        self.addCleanup(self.close_window, window)
        return window

    def close_window(self, window):
        window.dirty = False
        window.close()
        pools = window.findChildren(QThreadPool)
        wait_for(lambda: all(pool.activeThreadCount() == 0 for pool in pools), "preview workers shut down")
        window.deleteLater()
        QTest.qWait(10)
        self.assertEqual(self.photo.read_bytes(), self.original)

    def fixture(self, path):
        record = {"module": "screening", "dirty": True, "composite": {},
                  "screening": {"results": [{"path": str(self.photo), "score": 50, "candidates": []}], "reviews": {}},
                  "darkroom": {"paths": [str(self.photo)], "current": str(self.photo),
                               "photo_settings": {str(self.photo): {"white": {"warmth": 4}, "pollution": {
                                   "direction": "bottom", "start": .1, "falloff": 1.25, "strength": .75,
                                   "protected": []}}}},
                  "alignment": {"sources": [str(self.root / "missing.tiff")]}}
        write_project(path, record)

    def test_launch_draft_header_and_unopened_state_round_trip(self):
        self.fixture(self.base)
        with patch("studio_qt.app.read_project", side_effect=AssertionError("startup parsed the project body")):
            window = self.window()
            window._populate_project_menu()
            self.assertEqual(window.pages.count(), 1)
            self.assertEqual(set(window.modules), set())
            self.assertIn("1 张照片", window.home.recovery_details.full_text)
        click(window.home.findChild(type(window.save_button), "restoreDraft"))
        self.assertEqual(set(window.modules), {"screening"})
        self.assertIn("1 个", window._missing_status.text())
        click(window.home_button)
        window.save_project(self.root / "composition.meteorqt")
        self.assertEqual(set(window.modules), {"screening"})
        self.assertEqual(read_project(window.project_path)["darkroom"]["photo_settings"][str(self.photo)]["white"],
                         {"warmth": 4})
        self.assertEqual(window.darkroom.white, {"warmth": 4})
        self.assertEqual(set(window.modules), {"screening", "darkroom"})

    def test_legacy_header_skips_nested_keys_and_escaped_strings(self):
        state = {"format": PROJECT_FORMAT, "screening": {"results": [
            {"note": '跨行\"\\brace]}', "project_meta": {"name": "內部"}}] * 3000},
                 "composite": {}, "dirty": True, "module": "screening",
                 "project_meta": {"name": "流星", "summary": "3,000 张照片"}}
        self.base.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        with patch("studio_qt.app.read_project", side_effect=AssertionError("legacy startup unpacked photos")):
            window = self.window()
        self.assertEqual(window.recovery_state["project_meta"]["name"], "流星")
        self.assertEqual(window.pages.count(), 1)

    def test_rating_review_and_darkroom_history_use_small_values(self):
        self.fixture(self.base)
        window = self.window()
        window.restore_draft()
        page = window.screening
        initial, _ = window._snapshot()
        with patch.object(page, "dump_state", side_effect=AssertionError("review copied the whole session")):
            shortcut(page.canvas, Qt.Key.Key_P)
            latest, _ = window._snapshot()
            self.assertIs(initial["screening"]["results"], latest["screening"]["results"])
            self.assertEqual(dict(initial["screening"]["reviews"]), {})
            self.assertEqual(latest["screening"]["reviews"][str(self.photo)]["decision"], "accept")
            entry = window.history.entries[-1]
            self.assertEqual(set(entry.undo.__self__.before), {str(self.photo)})
            with self.assertRaises(TypeError):
                entry.undo.__self__.before[str(self.photo)] = None
        click(window.tabs["darkroom"])
        darkroom = window.darkroom
        with patch.object(darkroom, "_settings_state", side_effect=AssertionError("copied every photo's settings")):
            darkroom._set_option(darkroom.white, "warmth", 17)
            self.assertEqual(darkroom.white["warmth"], 17)
        window._step_history(False)
        self.assertEqual(darkroom.white["warmth"], 4)
        window._step_history(True)
        self.assertEqual(darkroom.white["warmth"], 17)

    def test_formal_autosave_replaces_only_current_revision_and_does_not_block_keys(self):
        project = self.root / "load.meteorqt"
        self.fixture(project)
        window = self.window(restore_autosave=False)
        window.load_project(project)
        page = window.screening
        started, release = Event(), Event()
        self.addCleanup(release.set)

        def pause_first(path, state):
            if state["screening"]["reviews"][str(self.photo)]["decision"] == "accept":
                started.set()
                if not release.wait(8):
                    raise OSError("test did not release worker")
            return prepare_project(path, state)

        with patch("studio_qt.recovery_writer.prepare_project", side_effect=pause_first):
            shortcut(page.canvas, Qt.Key.Key_P)
            wait_for(started.is_set, "debounced recovery started")
            shortcut(page.canvas, Qt.Key.Key_X)
            self.assertTrue(window.dirty)
            self.assertIsNone(window._current_recovery_path)
            release.set()
            wait_for(lambda: not window.dirty, "only newest revision lands")
            self.assertEqual(read_project(project)["screening"]["reviews"][str(self.photo)]["decision"], "reject")
            self.assertIn("已自动写入项目", window._save_status.text())
            self.assertEqual(recovery_paths(self.base), [])

    def test_manual_save_fences_late_async_write_and_releases_slot(self):
        project = self.root / "load.meteorqt"
        self.fixture(project)
        window = self.window(restore_autosave=False)
        window.load_project(project)
        started, release, finished = Event(), Event(), Event()
        self.addCleanup(release.set)

        def slow_prepare(path, state):
            started.set()
            if not release.wait(8):
                raise OSError("test did not release worker")
            temporary = prepare_project(path, state)
            finished.set()
            return temporary

        with patch("studio_qt.recovery_writer.prepare_project", side_effect=slow_prepare):
            shortcut(window.screening.canvas, Qt.Key.Key_P)
            window._write_recovery()
            self.assertTrue(started.wait(2))
            formal = self.root / "renamed.meteorqt"
            self.assertTrue(window.save_project(formal))
            self.assertEqual(read_project(formal)["screening"]["reviews"][str(self.photo)]["decision"], "accept")
            release.set()
            self.assertTrue(finished.wait(2))
            wait_for(lambda: not recovery_paths(self.base), "obsolete recovery slot removed")
            QTest.qWait(850)
            self.assertIsNone(window._current_recovery_path)
            self.assertTrue(window._save_status.text().startswith("已保存"))

    def test_disk_error_and_two_instance_slots(self):
        self.fixture(self.base)
        original = self.base.read_bytes()
        first = self.window(restore_autosave=False, start_on_home=False)
        second = self.window(restore_autosave=False, start_on_home=False)
        for window in (first, second):
            window.screening.load_state(read_project(self.base)["screening"])
            window.changed()
        with patch("studio_qt.recovery_writer.prepare_project", side_effect=OSError("test disk failure")):
            first._write_recovery()
            wait_for(lambda: first._save_status.text() == "自动保存失败", "disk error is reported")
        first._write_recovery()
        second._write_recovery()
        left = wait_for(lambda: first._current_recovery_path, "first slot is ready")
        right = wait_for(lambda: second._current_recovery_path, "second slot is ready")
        self.assertNotEqual(left, right)
        self.assertEqual(self.base.read_bytes(), original)
        self.assertEqual(set(recovery_paths(self.base)), {left, right, self.base})

    def test_project_switch_invalidates_prepared_generation(self):
        initial = self.root / "initial.meteorqt"
        second = self.root / "second.meteorqt"
        self.fixture(initial)
        write_project(second, {"module": "alignment", "screening": {}, "composite": {}, "alignment": {}})
        window = self.window(restore_autosave=False)
        self.assertTrue(window.load_project(initial))
        started, release = Event(), Event()
        self.addCleanup(release.set)

        def pause(path, state):
            temporary = prepare_project(path, state)
            started.set()
            if not release.wait(8):
                temporary.unlink(missing_ok=True)
                raise OSError("test did not release worker")
            return temporary

        with patch("studio_qt.recovery_writer.prepare_project", side_effect=pause):
            shortcut(window.screening.canvas, Qt.Key.Key_P)
            window._write_recovery()
            self.assertTrue(started.wait(2))
            self.assertTrue(window.load_project(second))
            release.set()
            wait_for(lambda: not recovery_paths(self.base), "switched project's writer discards prepared bytes")
        self.assertEqual(window.project_path, second)
        self.assertEqual(window.current_module, "alignment")
        self.assertFalse(window.dirty)
        self.assertEqual(read_project(initial)["screening"]["reviews"][str(self.photo)]["decision"], "accept")
        self.assertEqual(read_project(second)["screening"], {})

    def test_quick_close_commits_edits_without_a_dialog(self):
        project = self.root / "quick-close.meteorqt"
        self.fixture(project)
        window = self.window(restore_autosave=False)
        self.assertTrue(window.load_project(project))
        shortcut(window.screening.canvas, Qt.Key.Key_P)
        self.assertTrue(window.dirty and window._autosave.isActive())
        self.assertNotIn(str(self.photo), read_project(project)["screening"]["reviews"])
        self.assertTrue(window.close())
        reopened = self.window(restore_autosave=False)
        self.assertTrue(reopened.load_project(project))
        self.assertFalse(reopened.dirty)
        self.assertEqual(reopened.screening.decisions[str(self.photo)], "accept")
        self.assertFalse(recovery_paths(self.base))

    def test_conflicting_instances_keep_the_formal_file_and_detach_recovered_draft(self):
        project = self.root / "concurrent.meteorqt"
        self.fixture(project)
        first = self.window(restore_autosave=False)
        second = self.window(restore_autosave=False)
        self.assertTrue(first.load_project(project))
        self.assertTrue(second.load_project(project))
        shortcut(first.screening.canvas, Qt.Key.Key_P)
        wait_for(lambda: not first.dirty, "first instance writes the formal file")
        original = project.read_bytes()
        shortcut(second.screening.canvas, Qt.Key.Key_X)
        draft = wait_for(lambda: second._current_recovery_path, "stale instance writes a separate draft")
        self.assertTrue(second.dirty)
        self.assertEqual(project.read_bytes(), original)
        self.assertEqual(read_project(draft)["screening"]["reviews"][str(self.photo)]["decision"], "reject")
        self.assertIn("请另存为", second._save_status.text())
        third = self.window()
        third.restore_draft()
        self.assertIsNone(third.project_path)
        self.assertIn("另存为", third._status_text.text())
        saved = self.root / "recovered-copy.meteorqt"
        self.assertTrue(third.save_project(saved))
        self.assertEqual(project.read_bytes(), original)
        self.assertEqual(read_project(saved)["screening"]["reviews"][str(self.photo)]["decision"], "reject")

    def test_read_only_target_falls_back_to_draft_and_can_save_as(self):
        project = self.root / "read-only.meteorqt"
        self.fixture(project)
        original = project.read_bytes()
        project.chmod(stat.S_IREAD)
        self.addCleanup(project.chmod, stat.S_IREAD | stat.S_IWRITE)
        window = self.window(restore_autosave=False)
        self.assertTrue(window.load_project(project))
        shortcut(window.screening.canvas, Qt.Key.Key_P)
        draft = wait_for(lambda: window._current_recovery_path, "read-only file retained recovery draft")
        self.assertEqual(project.read_bytes(), original)
        self.assertTrue(window.dirty)
        self.assertIn("只读", window._status_text.text())
        self.assertIn("请另存为", window._save_status.text())
        self.assertTrue(window.save_project(self.root / "writeable.meteorqt"))
        self.assertEqual(read_project(window.project_path)["screening"]["reviews"][str(self.photo)]["decision"], "accept")
        self.assertFalse(draft.exists())
        self.assertEqual(project.read_bytes(), original)

    def test_unnamed_close_chooses_formal_path_once(self):
        window = self.window(restore_autosave=False, start_on_home=False)
        window.screening.load_state({"results": [{"path": str(self.photo), "score": 50, "candidates": []}]})
        shortcut(window.screening.canvas, Qt.Key.Key_P)
        draft = wait_for(lambda: window._current_recovery_path, "unnamed draft saved independently")
        self.assertIn("首次请保存项目", window._save_status.text())
        path = self.root / "首次保存.meteorqt"
        selections = []
        dialogs = Qt.ApplicationAttribute.AA_DontUseNativeDialogs
        self.app.setAttribute(dialogs, True)
        self.addCleanup(self.app.setAttribute, dialogs, False)

        def choose_path():
            active = self.app.activeModalWidget()
            if isinstance(active, QMessageBox):
                save = next((button for button in active.buttons() if button.text() == "保存项目…"), None)
                if save is not None and not active.property("answered"):
                    active.setProperty("answered", True)
                    click(save)
            if isinstance(active, QFileDialog) and not active.property("answered"):
                active.setProperty("answered", True)
                selections.append(True)
                edit = active.findChild(QLineEdit, "fileNameEdit")
                edit.setText(str(path))
                QTest.keyClick(edit, Qt.Key.Key_Return)

        timer = QTimer()
        timer.timeout.connect(choose_path)
        timer.start(45)
        try:
            self.assertTrue(window.close())
        finally:
            timer.stop()
        self.assertEqual(selections, [True])
        self.assertEqual(read_project(path)["screening"]["reviews"][str(self.photo)]["decision"], "accept")
        self.assertFalse(draft.exists())
