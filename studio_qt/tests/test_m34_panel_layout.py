"""Exercise workspace layout through mouse and keyboard events on a Qt window."""
from __future__ import annotations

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

from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPlainTextEdit, QTabBar, QToolButton, QWidget

from studio_qt.app import MainWindow
from studio_qt.tests.acceptance_driver import ALT, CTRL, LEFT, SHIFT, click, shortcut, wait_for, wheel
from studio_qt.tests.acceptance_fixtures import isolate_environment
from studio_qt.widgets.workspace_panels import FILMSTRIP_TAB, HISTORY_TAB, LOG_TAB


BUTTON_NAMES = tuple(f"toggle{side}PanelButton" for side in ("Left", "Right", "Bottom"))
MENU_LABELS = ("左侧功能区", "右侧参数栏", "底部胶片带", "底部运行日志", "操作历史")


class WorkspacePanelLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        self.root = Path(self.enterContext(TemporaryDirectory(prefix="m34-layout-", ignore_cleanup_errors=True)))
        isolate_environment(self.root / "profile")
        self.autosave = Path(os.environ["METEOR_QT_AUTOSAVE"])
        self.open_windows = set()

    def open_window(self):
        settings = QSettings(os.environ["METEOR_QT_SETTINGS"], QSettings.Format.IniFormat)
        self.window = MainWindow(autosave_path=self.autosave, settings=settings, restore_autosave=False)
        self.window.show()
        QTest.qWait(40)
        self.open_windows.add(self.window)
        self.addCleanup(self.close_window, self.window)

    def close_window(self, window):
        if window in self.open_windows:
            self.assertFalse(window.dirty)
            self.assertTrue(window.close())
            self.open_windows.remove(window)
            window.deleteLater()
            QTest.qWait(20)

    def widget(self, name, parent=None, kind=QWidget):
        widget = (self.window if parent is None else parent).findChild(kind, name)
        self.assertIsNotNone(widget, name)
        return widget

    def open_workspace(self, key):
        click(self.window.tabs[key])
        self.assertEqual(self.window.current_module, key)
        return self.window.modules[key]

    def toggles(self):
        return tuple(self.widget(name, kind=QToolButton) for name in BUTTON_NAMES)

    def menu(self):
        button = self.widget("viewMenuButton", kind=QToolButton)
        self.assertEqual(button.text(), "视图")
        self.assertIsNotNone(button.menu())
        return button, button.menu()

    def menu_action(self, menu, label):
        matches = [action for action in menu.actions() if action.text().split("\t")[0].replace("&", "") == label]
        self.assertEqual(len(matches), 1, label)
        return matches[0]

    def choose_view_action(self, label):
        button, menu = self.menu()
        action = self.menu_action(menu, label)
        self.assertTrue(action.isEnabled(), label)
        QTest.mousePress(button, LEFT, pos=button.rect().center())
        wait_for(menu.isVisible, "打开视图菜单", 2)
        point = menu.actionGeometry(action).center()
        QTest.mouseMove(menu, point)
        QTest.mouseRelease(menu, LEFT, pos=point)
        # Qt's offscreen platform may not pass the button press to the popup.
        if menu.isVisible():
            click(menu, point=point)
        wait_for(lambda: not menu.isVisible(), "选择视图菜单项", 2)

    def assert_panels(self, left, right, bottom, *, log=False, history=False):
        self.assertEqual(tuple(button.isChecked() for button in self.toggles()), (left, right, bottom))
        _, menu = self.menu()
        filmstrip = bottom and not log and not history
        for label, checked in zip(MENU_LABELS, (left, right, filmstrip, bottom and log, bottom and history)):
            action = self.menu_action(menu, label)
            self.assertTrue(action.isCheckable(), label)
            self.assertEqual(action.isChecked(), checked, label)
        self.assertEqual(self.widget("bottomPanel").isVisible(), bottom)
        self.assertEqual(self.widget("bottomPanelCollapsedBar").isVisible(), not bottom)
        self.assertEqual(self.window.filmstrip.isVisible(), filmstrip)
        self.assertEqual(self.window.history_button.isChecked(), bottom and history)
        self.assertEqual(self.window.history_panel.isVisible(), bottom and history)

    def drag_by(self, widget, distance):
        start = widget.rect().center()
        origin = widget.mapToGlobal(start)
        QTest.mousePress(widget, LEFT, pos=start)
        for step in range(1, 7):
            target = origin + distance * (step / 6)
            QTest.mouseMove(widget, widget.mapFromGlobal(target), delay=15)
        QTest.mouseRelease(widget, LEFT, pos=widget.mapFromGlobal(origin + distance))
        QTest.qWait(40)

    def test_all_workspaces_share_synchronized_controls_and_docked_bottom(self):
        self.open_window()
        window = self.window
        left_toggle, right_toggle, bottom_toggle = self.toggles()
        self.assertFalse(left_toggle.isEnabled())
        self.assertIn("当前工作区无左侧功能区", left_toggle.toolTip())
        for button in (left_toggle, right_toggle, bottom_toggle):
            self.assertTrue(button.accessibleName())
            self.assertFalse(button.visibleRegion().isEmpty())
        window.resize(1050, 670)
        tabs = self.widget("bottomPanelTabs", kind=QTabBar)
        self.assertEqual([tabs.tabText(index) for index in range(tabs.count())], ["胶片带", "操作历史", "运行日志"])
        for key in window.tabs:
            with self.subTest(workspace=key):
                module = self.open_workspace(key)
                has_left = key in ("screening", "composite")
                self.assertEqual(left_toggle.isEnabled(), has_left)
                self.assertEqual(self.menu_action(self.menu()[1], MENU_LABELS[0]).isEnabled(), has_left)
                self.assert_panels(has_left, True, True)
                self.assertGreaterEqual(module.canvas.viewport_rect().height() / window.height(), .55)
                self.assertGreaterEqual(module.canvas.width(), 420)
                gutter = self.widget("rightPanelGutter", module, QToolButton)
                self.assertEqual(gutter.text(), "▸")
                self.assertIn("收起", gutter.toolTip())
                width = module.canvas.width()
                click(right_toggle)
                self.assert_panels(has_left, False, True)
                self.assertEqual(gutter.text(), "◂")
                self.assertIn("展开", gutter.toolTip())
                self.assertTrue(gutter.isVisible())
                self.assertGreater(module.canvas.width(), width)
                click(gutter)
                self.assert_panels(has_left, True, True)
                self.assertEqual(module.canvas.width(), width)

                if has_left:
                    left_gutter = self.widget("leftPanelGutter", module, QToolButton)
                    self.assertEqual(left_gutter.text(), "◂")
                    click(left_gutter)
                    self.assert_panels(False, True, True)
                    self.assertEqual(left_gutter.text(), "▸")
                    self.assertIn("展开", left_gutter.toolTip())
                    self.choose_view_action(MENU_LABELS[0])
                    self.assert_panels(True, True, True)

                click(tabs, point=tabs.tabRect(LOG_TAB).center())
                self.assert_panels(has_left, True, True, log=True)
                panel = self.widget("bottomPanel")
                canvas_bottom = module.canvas.mapTo(window, QPoint(0, module.canvas.height())).y()
                self.assertGreaterEqual(panel.mapTo(window, QPoint()).y(), canvas_bottom)
                self.assertTrue(self.widget("copyRuntimeLogButton", panel).isVisible())
                collapse = self.widget("bottomPanelCollapseButton", kind=QToolButton)
                self.assertEqual(collapse.text(), "▾")
                click(collapse)
                self.assert_panels(has_left, True, False)
                click(self.widget("bottomPanelLogButton"))
                self.assert_panels(has_left, True, True, log=True)
                click(tabs, point=tabs.tabRect(FILMSTRIP_TAB).center())
                click(bottom_toggle)
                self.assert_panels(has_left, True, False)
                expand = self.widget("bottomPanelExpandButton", kind=QToolButton)
                self.assertTrue(expand.text().startswith("▴"))
                click(expand)
                self.assert_panels(has_left, True, True)
                for button in self.toggles():
                    self.assertEqual(button.visibleRegion().boundingRect(), button.rect())

    def test_shortcuts_and_view_menu_have_the_same_effect(self):
        self.open_window()
        canvas = self.open_workspace("screening").canvas
        for label, canonical, alternate, expected in (
            ("左侧功能区", (Qt.Key.Key_B, CTRL), Qt.Key.Key_F7, (False, True, True)),
            ("右侧参数栏", (Qt.Key.Key_B, CTRL | ALT), Qt.Key.Key_F8, (True, False, True)),
            ("底部胶片带", (Qt.Key.Key_J, CTRL), Qt.Key.Key_F6, (True, True, False)),
        ):
            with self.subTest(action=label):
                shortcut(canvas, *canonical)
                self.assert_panels(*expected)
                shortcut(canvas, alternate)
                self.assert_panels(True, True, True)
                self.choose_view_action(label)
                self.assert_panels(*expected)
                self.choose_view_action(label)
                self.assert_panels(True, True, True)
        click(self.toggles()[2])
        shortcut(canvas, Qt.Key.Key_L, CTRL)
        self.assert_panels(True, True, True, log=True)
        self.choose_view_action("底部胶片带")
        self.assert_panels(True, True, True)
        self.choose_view_action("底部运行日志")
        self.assert_panels(True, True, True, log=True)

    def test_history_dock_toggles_and_survives_zen_and_edge_restore(self):
        self.open_window()
        self.window.resize(700, 447)
        QTest.qWait(30)
        tabs = self.widget("bottomPanelTabs", kind=QTabBar)
        for key in self.window.tabs:
            with self.subTest(workspace=key):
                module = self.open_workspace(key)
                has_left = key in ("screening", "composite")
                click(tabs, point=tabs.tabRect(HISTORY_TAB).center())
                self.assert_panels(has_left, True, True, history=True)
                self.assertGreaterEqual(module.canvas.viewport_rect().height() / self.window.height(), .55)
                for control in (*self.window.tabs.values(), self.window.history_button, self.window.export_button):
                    self.assertEqual(control.visibleRegion().boundingRect(), control.rect())
                    self.assertGreaterEqual(control.width(), control.fontMetrics().horizontalAdvance(control.text()) + 8)
                shortcut(module.canvas, Qt.Key.Key_Tab, SHIFT)
                self.assert_panels(False, False, False)
                shortcut(module.canvas, Qt.Key.Key_Tab, SHIFT)
                self.assert_panels(has_left, True, True, history=True)
                self.choose_view_action("操作历史")
                self.assert_panels(has_left, True, False)
                click(self.widget("bottomPanelExpandButton"))
                self.assert_panels(has_left, True, True, history=True)
                click(self.window.history_button)
                self.assert_panels(has_left, True, False)
                shortcut(module.canvas, Qt.Key.Key_H, CTRL | ALT)
                self.assert_panels(has_left, True, True, history=True)
                click(tabs, point=tabs.tabRect(LOG_TAB).center())
                self.assert_panels(has_left, True, True, log=True)

    def test_tab_and_zen_restore_mixed_states_and_respect_text_focus(self):
        self.open_window()
        screen = self.open_workspace("screening")
        canvas = screen.canvas
        click(self.toggles()[0])
        shortcut(canvas, Qt.Key.Key_Tab)
        self.assert_panels(False, False, True)
        shortcut(canvas, Qt.Key.Key_Tab)
        self.assert_panels(False, True, True)

        shortcut(canvas, Qt.Key.Key_Tab)
        self.assert_panels(False, False, True)
        shortcut(canvas, Qt.Key.Key_Tab, SHIFT)
        self.assert_panels(False, False, False)
        shortcut(canvas, Qt.Key.Key_Tab, SHIFT)
        self.assert_panels(False, False, True)
        shortcut(canvas, Qt.Key.Key_Tab)
        self.assert_panels(False, True, True)

        shortcut(canvas, Qt.Key.Key_Tab)
        click(self.widget("leftPanelGutter", screen))
        self.assert_panels(True, False, True)
        shortcut(canvas, Qt.Key.Key_Tab)
        self.assert_panels(False, False, True)
        shortcut(canvas, Qt.Key.Key_Tab)
        self.assert_panels(True, False, True)

        click(self.toggles()[2])
        shortcut(canvas, Qt.Key.Key_Tab, SHIFT)
        self.assert_panels(False, False, False)
        shortcut(canvas, Qt.Key.Key_Tab, SHIFT)
        self.assert_panels(True, False, False)
        shortcut(canvas, Qt.Key.Key_L, CTRL)
        self.choose_view_action("沉浸全画布模式")
        self.assert_panels(False, False, False)
        click(self.widget("rightPanelGutter", screen))
        self.assert_panels(False, True, False)
        shortcut(canvas, Qt.Key.Key_Tab, SHIFT)
        self.assert_panels(False, False, False)
        shortcut(canvas, Qt.Key.Key_Tab, SHIFT)
        self.assert_panels(False, True, False)

        click(self.toggles()[0])
        shortcut(screen.search, Qt.Key.Key_Tab)
        self.assert_panels(True, True, False)
        self.assertFalse(screen.search.hasFocus())
        shortcut(screen.search, Qt.Key.Key_Tab, SHIFT)
        self.assert_panels(True, True, False)
        self.assertFalse(screen.search.hasFocus())

    def test_sash_drag_snap_and_double_click_reset(self):
        self.open_window()
        screen = self.open_workspace("screening")
        for side, panel, sign, default, minimum, maximum in (
            ("left", screen.left_panel, 1, 274, 220, 420),
            ("right", screen.right_panel, -1, 280, 250, 440),
        ):
            with self.subTest(side=side):
                sash = self.widget(f"{side}PanelSash", screen)
                gutter = self.widget(f"{side}PanelGutter", screen)
                self.assertEqual(panel.width(), default)
                self.assertEqual(sash.cursor().shape(), Qt.CursorShape.SplitHCursor)
                self.assertIn(sash.width(), (4, 5))
                QTest.mouseMove(sash, sash.rect().center())
                QTest.qWait(145)
                self.drag_by(sash, QPoint(sign * 55, 0))
                expanded = panel.width()
                self.assertGreater(expanded, default)
                self.assertLessEqual(expanded, maximum)
                self.drag_by(sash, QPoint(sign * (minimum - expanded - 20), 0))
                self.assertTrue(panel.isVisible())
                self.assertEqual(panel.width(), minimum)
                self.drag_by(sash, QPoint(-sign * 95, 0))
                self.assertFalse(panel.isVisible())
                self.assertTrue(gutter.isVisible())
                self.assertLessEqual(gutter.width(), 12)
                self.drag_by(gutter, QPoint(sign * 80, 0))
                self.assertTrue(panel.isVisible())
                self.assertEqual(panel.width(), minimum)
                self.drag_by(sash, QPoint(sign * 60, 0))
                self.assertNotEqual(panel.width(), default)
                QTest.mouseDClick(sash, LEFT, pos=sash.rect().center())
                QTest.qWait(30)
                self.assertEqual(panel.width(), default)

    def test_layout_persists_by_workspace_and_reset_is_scoped(self):
        self.open_window()
        screen = self.open_workspace("screening")
        self.drag_by(self.widget("leftPanelSash", screen), QPoint(50, 0))
        self.drag_by(self.widget("rightPanelSash", screen), QPoint(-50, 0))
        widths = (screen.left_panel.width(), screen.right_panel.width())
        self.assertGreater(widths[0], 274)
        self.assertGreater(widths[1], 280)
        click(self.toggles()[0])
        shortcut(screen.canvas, Qt.Key.Key_L, CTRL)
        bottom = self.widget("bottomPanel")
        sash = self.widget("bottomPanelSash")
        before = bottom.height()
        self.drag_by(sash, QPoint(0, -52))
        after = bottom.height()
        self.assertGreater(after, before)
        click(self.toggles()[2])

        self.open_workspace("composite")
        self.assert_panels(True, True, True)
        click(self.toggles()[1])
        self.assert_panels(True, False, True)
        self.close_window(self.window)
        self.open_window()

        self.open_workspace("composite")
        self.assert_panels(True, False, True)
        screen = self.open_workspace("screening")
        self.assert_panels(False, True, False)
        click(self.widget("leftPanelGutter", screen))
        self.assertEqual((screen.left_panel.width(), screen.right_panel.width()), widths)
        shortcut(screen.canvas, Qt.Key.Key_L, CTRL)
        self.assertEqual(self.widget("bottomPanel").height(), after)
        self.choose_view_action("重置当前工作区布局")
        self.assert_panels(True, True, True)
        self.assertEqual((screen.left_panel.width(), screen.right_panel.width()), (274, 280))
        shortcut(screen.canvas, Qt.Key.Key_L, CTRL)
        self.assertEqual(self.widget("bottomPanel").height(), before)
        self.open_workspace("composite")
        self.assert_panels(True, False, True)
        QTest.qWait(800)
        self.assertFalse(self.autosave.exists())

    def test_canvas_fits_new_space_and_retains_manual_view_center(self):
        self.open_window()
        screen = self.open_workspace("screening")
        canvas = screen.canvas
        image = QImage(2400, 720, QImage.Format.Format_RGB888)
        image.fill(Qt.GlobalColor.darkBlue)
        canvas.set_image(image)
        closed_size = canvas.viewport_rect().size()
        closed_rect = canvas.display_rect()
        fit_zoom = canvas.zoom
        self.assertTrue(canvas._fit)
        click(self.widget("rightPanelGutter", screen))
        self.assertTrue(canvas._fit)
        self.assertGreater(canvas.viewport_rect().width(), closed_size.width())
        self.assertGreater(canvas.display_rect().width(), closed_rect.width())
        self.assertGreater(canvas.zoom, fit_zoom)
        self.assertAlmostEqual(canvas.display_rect().width(), canvas.viewport_rect().width() - 16, delta=2)

        position = (canvas.viewport_rect().center() + QPoint(80, 15)).toPoint()
        wheel(canvas, position, 240)
        self.assertFalse(canvas._fit)
        zoom = canvas.zoom
        center = canvas.image_point(canvas.viewport_rect().center())
        self.assertGreater(center.x(), image.width() / 2)
        click(self.widget("rightPanelGutter", screen))
        self.assertEqual(canvas.viewport_rect().size(), closed_size)
        click(self.toggles()[2])
        QTest.qWait(350)
        self.assertGreater(canvas.viewport_rect().height(), closed_size.height())
        self.assertFalse(canvas._fit)
        self.assertAlmostEqual(canvas.zoom, zoom)
        actual_center = canvas.image_point(canvas.viewport_rect().center())
        self.assertAlmostEqual(actual_center.x(), center.x(), places=6)
        self.assertAlmostEqual(actual_center.y(), center.y(), places=6)

    def test_f1_describes_layout_controls(self):
        from studio_qt.shortcuts import shortcut_text

        self.open_window()
        canvas = self.open_workspace("screening").canvas
        shortcut(canvas, Qt.Key.Key_F1)
        help_dialog = self.widget("workspaceHelpDialog")
        self.assertTrue(help_dialog.isVisible())
        guide = help_dialog.findChild(QPlainTextEdit).toPlainText()
        for entry in ("Ctrl+B", "F7", "Ctrl+Alt+B", "F8", "Ctrl+J", "F6", "Ctrl+L", "Shift+Tab", "拖", "双击",
                      "Ctrl+Alt+H", "操作历史", "点击任意一步", "Ctrl+Shift+Z"):
            self.assertIn(shortcut_text(entry), guide)
        help_dialog.close()

    def test_mac_shortcut_leaves_command_h_for_the_system(self):
        with patch.object(sys, "platform", "darwin"):
            self.open_window()
            canvas = self.open_workspace("screening").canvas
            self.assertIn("Command+Shift+H", self.window.home_button.toolTip())
            shortcut(canvas, Qt.Key.Key_H, CTRL)
            self.assertEqual(self.window.current_module, "screening")
            shortcut(canvas, Qt.Key.Key_H, CTRL | SHIFT)
            self.assertEqual(self.window.current_module, "home")
