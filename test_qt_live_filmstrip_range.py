"""Live-video range selection with actual filmstrip mouse and key events."""
import unittest

import studio_qt
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractItemView, QApplication

from studio_qt.widgets.filmstrip import Filmstrip


class LiveFilmstripRangeTest(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.strip = Filmstrip()
        self.addCleanup(self.strip.close)
        self.strip.resize(1000, 150)
        self.strip.set_workspace("live_video")
        self.strip.set_edge_centering(True)
        self.items = [{"path": self.key(index), "kind": "video_clip", "video_clip_source": "offline.mp4",
                       "selection_blocked": index in (3, 8)} for index in range(24)]
        self.strip.set_items(self.items, selection_keys=())
        self.strip.show()
        self.app.processEvents()

    @staticmethod
    def key(index):
        return f"offline.mp4:{index}"

    def center(self, index, *, scroll=True):
        view = self.strip.view
        item = self.strip.model.index(self.strip.model.rows[self.key(index)])
        if scroll:
            view.scrollTo(item, QAbstractItemView.ScrollHint.PositionAtCenter)
            self.app.processEvents()
        position = view.visualRect(item).center()
        self.assertTrue(view.viewport().rect().contains(position))
        return position

    def click(self, index, modifiers=Qt.KeyboardModifier.NoModifier):
        QTest.mouseClick(self.strip.view.viewport(), Qt.MouseButton.LeftButton, modifiers, self.center(index))

    def selection(self, *indices):
        self.assertEqual(self.strip.selected_paths(), tuple(self.key(index) for index in indices))

    def test_cross_screen_reverse_and_blocked_endpoint_after_refresh(self):
        shift = Qt.KeyboardModifier.ShiftModifier
        self.click(0)
        self.click(8, shift)
        self.selection(0, 1, 2, 4, 5, 6, 7)
        keys = self.strip.selected_paths()
        self.strip.set_items(self.items[::-1], self.key(4), preserve_scroll=True, selection_keys=keys)
        self.click(15, shift)
        self.selection(15, 14, 13, 12, 11, 10, 9, 7, 6, 5, 4, 2, 1, 0)
        self.click(20)
        self.click(8, shift)
        self.selection(*range(20, 8, -1))

    def test_drag_and_keyboard_pass_through_excluded_card_without_reordering(self):
        view = self.strip.view
        self.center(3)
        initial = tuple(self.strip.model.rows)
        a, b = self.center(2, scroll=False), self.center(5, scroll=False)
        QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=a)
        QTest.mouseMove(view.viewport(), b)
        QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=b)
        self.selection(2, 4, 5)
        self.assertEqual(tuple(self.strip.model.rows), initial)

        self.click(2)
        QTest.keyClick(view, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
        self.selection(2)
        QTest.keyClick(view, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
        self.selection(2, 4)
        QTest.keyClick(view, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
        self.selection(2, 4, 5)

        self.click(12)
        self.click(1, Qt.KeyboardModifier.ControlModifier)
        self.click(8, Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
        self.selection(1, 2, 4, 5, 6, 7, 12)
