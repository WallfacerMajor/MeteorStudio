"""Native Qt regression for shared filmstrip metadata and view-only filters."""
from __future__ import annotations

import unittest

import studio_qt
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from studio_qt.asset_annotations import asset_path_key, project_annotations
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
            self.assertEqual(strip.model.index(0).data(), "Bright Arc")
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


if __name__ == "__main__":
    unittest.main()
