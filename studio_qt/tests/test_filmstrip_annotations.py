"""Native Qt regression for shared filmstrip metadata and view-only filters."""
from __future__ import annotations

import unittest

import studio_qt
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from studio_qt.asset_annotations import asset_path_key, normalize_annotation, project_annotations
from studio_qt.widgets.filmstrip import Filmstrip


class FilmstripAnnotationsTests(unittest.TestCase):
    def test_search_flag_and_unrated_filter_keep_current_material(self):
        app = QApplication.instance() or QApplication([])
        strip = Filmstrip()
        strip.resize(1050, 112)
        paths = [f"C:/fixture/asset-{index}.jpg" for index in range(4)]
        items = [{"path": path} for path in paths]
        values = {asset_path_key(paths[1]): {"name": "Bright Arc", "note": "Aurora fringe", "flag": "flagged", "rating": 4},
                  asset_path_key(paths[2]): {"name": "Other", "note": "Aurora tail", "flag": "rejected", "rating": 5}}
        chosen = []
        strip.pathSelected.connect(chosen.append)
        try:
            strip.set_workspace("screening")
            strip.set_items(items, paths[0])
            strip.set_annotations(project_annotations(values))
            strip.show()
            app.processEvents()
            QTest.mouseClick(strip.search, Qt.MouseButton.LeftButton)
            QTest.keyClicks(strip.search, "AURORA")
            self.assertEqual(list(strip.model.rows), paths[1:3])
            QTest.mouseClick(strip.filter_button, Qt.MouseButton.LeftButton)
            self.assertTrue(strip.filter_menu.isVisible())
            QTest.keyClick(strip.flag_filter, Qt.Key.Key_End)
            QTest.keyClick(strip.flag_filter, Qt.Key.Key_Up)
            QTest.keyClick(strip.rating_match, Qt.Key.Key_Down)
            QTest.keyClick(strip.rating_filter, Qt.Key.Key_End)
            QTest.keyClick(strip.rating_filter, Qt.Key.Key_Up)
            strip.filter_menu.hide()
            self.assertEqual(list(strip.model.rows), paths[1:2])
            self.assertEqual(strip.model.index(0).data(), "Bright Arc · Aurora fringe")
            self.assertFalse(strip.view.currentIndex().isValid())
            strip.set_workspace("composite")
            strip.set_items(items, paths[2])
            self.assertEqual(list(strip.model.rows), paths)
            self.assertEqual(strip.search.text(), "")
            strip.set_workspace("screening")
            strip.set_items(items, paths[0])
            self.assertEqual(list(strip.model.rows), paths[1:2])
            QTest.mouseClick(strip.clear_filter_button, Qt.MouseButton.LeftButton)
            self.assertEqual(list(strip.model.rows), paths)
            self.assertEqual(strip.view.currentIndex().row(), 0)
            QTest.mouseClick(strip.filter_button, Qt.MouseButton.LeftButton)
            QTest.keyClick(strip.rating_match, Qt.Key.Key_Down)
            QTest.keyClick(strip.rating_match, Qt.Key.Key_Down)
            strip.filter_menu.hide()
            self.assertEqual(list(strip.model.rows), [paths[0], paths[3]])
            self.assertEqual(chosen, [])
        finally:
            strip.hide()
            strip._pool.waitForDone(1000)

    def test_inline_label_and_metadata_shortcuts_follow_filmstrip_focus(self):
        app = QApplication.instance() or QApplication([])
        strip = Filmstrip()
        strip.resize(920, 138)
        paths = [f"C:/fixture/asset-{index}.jpg" for index in range(3)]
        annotations, updates, selected = {}, [], []

        def annotate(keys, values):
            updates.append((keys, values))
            for key in keys:
                annotations[key] = normalize_annotation({**annotations.get(key, {}), **values})
            strip.set_annotations(annotations)

        strip.annotationRequested.connect(annotate)
        strip.pathSelected.connect(selected.append)
        strip.set_workspace("live_video")
        strip.set_items([{"path": path} for path in paths], paths[0])
        strip.show()
        app.processEvents()
        viewport = strip.view.viewport()

        def click(row, modifiers=Qt.KeyboardModifier.NoModifier):
            QTest.mouseClick(viewport, Qt.MouseButton.LeftButton, modifiers,
                             strip.view.visualRect(strip.model.index(row)).center())

        def click_label(row):
            bounds = strip.view.visualRect(strip.model.index(row))
            rect = strip.view.itemDelegate().label_rect(bounds, strip.view.fontMetrics())
            QTest.mouseClick(viewport, Qt.MouseButton.LeftButton, pos=QPoint(round(rect.left()) + 4, round(rect.center().y())))

        try:
            click(0)
            self.assertEqual(strip.model.index(1).data(), "未命名")
            click_label(1)
            self.assertEqual(strip.selected_paths(), (paths[0],))
            self.assertEqual(selected, [paths[0]])
            editor = strip._label_editor
            self.assertTrue(editor.hasFocus())
            QTest.keyClicks(editor, "PXEU123")
            self.assertEqual(updates, [])
            QTest.keyClick(editor, Qt.Key.Key_Return)
            self.assertEqual(updates[-1], ((asset_path_key(paths[1]),), {"label": "PXEU123"}))
            click_label(1)
            editor = strip._label_editor
            QTest.keyClicks(editor, "cancelled")
            QTest.keyClick(editor, Qt.Key.Key_Escape)
            self.assertEqual(strip.model.index(1).data(), "PXEU123")
            self.assertEqual(len(updates), 1)

            click(0)
            QTest.keyClick(strip.view, Qt.Key.Key_P)
            QTest.keyClick(strip.view, Qt.Key.Key_3)
            QTest.keyClick(strip.view, Qt.Key.Key_9, Qt.KeyboardModifier.ShiftModifier)
            a = annotations[asset_path_key(paths[0])]
            self.assertEqual((a["flag"], a["rating"], a["color"]), ("flagged", 3, "blue"))
            self.assertEqual(strip.selected_paths(), (paths[1],))
            click(2, Qt.KeyboardModifier.ControlModifier)
            QTest.keyClick(strip.view, Qt.Key.Key_6)
            self.assertEqual(updates[-1], (tuple(asset_path_key(path) for path in paths[1:]), {"color": "red"}))
            QTest.keyClick(strip.view, Qt.Key.Key_6)
            self.assertEqual(updates[-1][1], {"color": "none"})

            click_label(1)
            editor = strip._label_editor
            QTest.keyClick(editor, Qt.Key.Key_Backspace)
            QTest.mouseClick(strip.search, Qt.MouseButton.LeftButton)
            self.assertEqual(strip.model.index(1).data(), "未命名")
            QTest.keyClicks(strip.search, "asset-0")
            self.assertEqual(list(strip.model.rows), paths[:1])
            strip.clear_filters()
            QTest.mouseClick(strip.filter_button, Qt.MouseButton.LeftButton)
            for _ in range(2):
                QTest.keyClick(strip.color_filter, Qt.Key.Key_End)
            QTest.keyClick(strip.color_filter, Qt.Key.Key_Up)
            strip.filter_menu.hide()
            self.assertEqual(list(strip.model.rows), paths[:1])
        finally:
            strip.hide()
            strip._pool.waitForDone(1000)


if __name__ == "__main__":
    unittest.main()
