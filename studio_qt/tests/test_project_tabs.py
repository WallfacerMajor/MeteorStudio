"""Qt pointer interaction checks for project tabs."""
from __future__ import annotations

import unittest

import studio_qt
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QTabBar, QToolButton

from studio_qt.widgets.project_tabs import ProjectTab, ProjectTabBar


class ProjectTabBarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _bar(self, width=900):
        bar = ProjectTabBar()
        bar.resize(width, 31)
        self.addCleanup(bar.close)
        return bar

    def test_same_name_dirty_state_and_close_create_precise_requests(self):
        bar = self._bar()
        entries = [ProjectTab("one", "星野", r"F:\2025\双子\星野.meteorqt", True),
                   ProjectTab("two", "星野", r"F:\2026\双子\星野.meteorqt"),
                   ProjectTab("three", "未命名项目")]
        bar.set_projects(entries, "one")
        self.app.processEvents()
        self.assertEqual(bar.tabData(bar.currentIndex()), "one")
        self.assertIn("2025/双子", bar.tabText(0))
        self.assertIn("2026/双子", bar.tabText(1))
        self.assertIn("•", bar.tabText(0))
        self.assertNotIn("•", bar.tabText(1))
        self.assertIn(entries[0].path, bar.tabToolTip(0))
        self.assertIn("未保存", bar.accessibleTabName(0))

        activated, closed = [], []
        bar.projectActivated.connect(activated.append)
        bar.projectCloseRequested.connect(closed.append)
        QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=bar.tabRect(1).center())
        self.assertEqual(activated, ["two"])
        self.assertEqual(bar.tabData(bar.currentIndex()), "two")
        close = bar.tabButton(0, QTabBar.ButtonPosition.RightSide)
        if close is None:
            close = bar.tabButton(0, QTabBar.ButtonPosition.LeftSide)
        self.assertIsNotNone(close)
        self.assertIn("关闭项目", close.accessibleName())
        QTest.mouseClick(close, Qt.MouseButton.LeftButton, pos=close.rect().center())
        QTest.mouseClick(bar, Qt.MouseButton.MiddleButton, pos=bar.tabRect(2).center())
        self.assertEqual(closed, ["one", "three"])
        self.assertEqual(bar.count(), 3)
        self.assertEqual(activated, ["two"])

        bar.set_projects(entries, None)
        self.assertTrue(bar.property("homeActive"))
        QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=bar.tabRect(1).center())
        self.assertEqual(activated, ["two", "two"])
        self.assertFalse(bar.property("homeActive"))

    def test_narrow_bar_scrolls_without_selecting_another_project(self):
        bar = self._bar(290)
        projects = [ProjectTab(str(index), f"第 {index + 1} 个待处理项目") for index in range(12)]
        bar.set_projects(projects, "0")
        self.app.processEvents()
        right = bar.findChild(QToolButton, "ScrollRightButton")
        left = bar.findChild(QToolButton, "ScrollLeftButton")
        self.assertTrue(right.isVisible() and right.isEnabled())
        self.assertTrue(left.isVisible())
        initial_x = bar.tabRect(0).x()
        QTest.mouseClick(right, Qt.MouseButton.LeftButton, pos=right.rect().center())
        self.app.processEvents()
        self.assertLess(bar.tabRect(0).x(), initial_x)
        self.assertEqual(bar.tabData(bar.currentIndex()), "0")
        self.assertTrue(left.isEnabled())

    def test_drag_reordering_keeps_stable_ids_after_model_refresh(self):
        bar = self._bar()
        entries = [ProjectTab("a", "初稿"), ProjectTab("b", "修改"), ProjectTab("c", "交付")]
        bar.set_projects(entries, "a")
        self.app.processEvents()
        moved = []
        bar.projectOrderChanged.connect(moved.append)
        start = bar.tabRect(0).center()
        end = QPoint(bar.tabRect(2).right() - 2, start.y())
        QTest.mousePress(bar, Qt.MouseButton.LeftButton, pos=start)
        for step in range(1, 9):
            QTest.mouseMove(bar, start + (end - start) * (step / 8), delay=12)
        QTest.mouseRelease(bar, Qt.MouseButton.LeftButton, pos=end)
        self.assertTrue(moved)
        self.assertEqual(moved[-1], ("b", "c", "a"))
        bar.set_projects([entries[1], entries[2], ProjectTab("a", "初稿", dirty=True)], "a")
        self.assertEqual(tuple(bar.tabData(i) for i in range(bar.count())), moved[-1])
        self.assertIn("•", bar.tabText(2))
        self.assertEqual(bar.tabData(bar.currentIndex()), "a")


if __name__ == "__main__":
    unittest.main()
