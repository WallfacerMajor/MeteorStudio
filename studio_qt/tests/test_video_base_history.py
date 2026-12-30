"""Native Qt base-card selection and per-base source-range persistence."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import studio_qt
from PySide6.QtCore import QSettings, QTimer, Qt
from PySide6.QtGui import QContextMenuEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu

from software_registry import SoftwareRegistry
from studio_qt.app import MainWindow


def wait_for(app, condition, limit=100):
    for _ in range(limit):
        app.processEvents()
        if condition():
            return
        time.sleep(.02)
    raise AssertionError("Qt state did not become ready")


def choose_card_menu(app, strip, key, caption):
    index = strip.model.index(strip.model.rows[key])
    strip.view.scrollTo(index)
    app.processEvents()
    point = strip.view.visualRect(index).center()
    found = []

    def choose():
        menu = app.activePopupWidget()
        if not isinstance(menu, QMenu):
            return
        found.extend(action.text() for action in menu.actions())
        action = next(action for action in menu.actions() if action.text() == caption)
        action.trigger()
        menu.close()

    QTimer.singleShot(50, choose)
    event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, point,
                              strip.view.mapToGlobal(point))
    QApplication.sendEvent(strip.view.viewport(), event)
    assert caption in found, found


def add_overlay_cards(app, module, indexes):
    strip = module.window_api.filmstrip
    for position, index in enumerate(indexes):
        key = f"meteor-clip:{module.current}:{index}"
        row = strip.model.index(strip.model.rows[key])
        strip.view.scrollTo(row)
        app.processEvents()
        modifier = Qt.KeyboardModifier.ControlModifier if position else Qt.KeyboardModifier.NoModifier
        QTest.mouseClick(strip.view.viewport(), Qt.MouseButton.LeftButton, modifier,
                         pos=strip.view.visualRect(row).center())
    module.inspector.ensureWidgetVisible(module.overlay_add)

    def confirm():
        dialog = app.activeModalWidget()
        action = next(button for button in dialog.buttons() if button.text() == "应用修改")
        QTest.mouseClick(action, Qt.MouseButton.LeftButton)

    if len(indexes) > 1:
        QTimer.singleShot(80, confirm)
    QTest.mouseClick(module.overlay_add, Qt.MouseButton.LeftButton)


class VideoBaseHistoryTests(unittest.TestCase):
    def test_card_right_click_base_switch_keeps_global_onsets_and_overlay_group(self):
        fixture = Path(os.environ.get("METEOR_LIVE_QT_FIXTURE", "")).expanduser()
        if not fixture.is_file():
            self.skipTest("reviewed small video fixture unavailable")
        project = json.loads(fixture.read_text(encoding="utf-8"))
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory(prefix="qt-base-history-") as temporary:
            root = Path(temporary)
            source = root / "reviewed.json"
            source.write_text(json.dumps(project, ensure_ascii=False), encoding="utf-8")
            window = MainWindow(autosave_path=root / "autosave.meteorqt",
                                settings=QSettings(str(root / "settings.ini"), QSettings.Format.IniFormat),
                                registry=SoftwareRegistry(root / "software.json"), restore_autosave=False)
            window.resize(1280, 800)
            window.show()
            try:
                window.set_module("live_video")
                module = window.modules["live_video"]
                with patch("video_workflow.scan_review", side_effect=AssertionError("unexpected rescan")):
                    module.import_interval_project(source)
                    wait_for(app, module.source_ready)
                    strip = window.filmstrip
                    key_a = f"meteor-clip:{module.current}:0"
                    key_b = f"meteor-clip:{module.current}:8"
                    choose_card_menu(app, strip, key_a, "设为底片")
                    self.assertEqual(module.stage, 1)
                    self.assertEqual(module.data["live"]["base_index"], 0)
                    self.assertEqual(module.live_base.itemText(1), "用过的底片")
                    add_overlay_cards(app, module, (1, 8, 12))
                    self.assertEqual(set(module.data["live"]["overlay_group"]), {1, 8, 12})
                    module._live_bounds_changed((0, 40))
                    self.assertEqual(module.data["live"]["source_bounds"], [0, 40])
                    choose_card_menu(app, strip, key_b, "设为底片")
                    live = module.data["live"]
                    self.assertEqual(live["base_index"], 8)
                    self.assertIsNone(live["source_bounds"])
                    self.assertEqual(set(live["overlay_indices"]), {1, 12})
                    self.assertEqual(set(live["overlay_group"]), {1, 8, 12})
                    module._live_bounds_changed((0, 45))
                    module.live_first_onset.setValue(.2)
                    module.live_last_onset.setValue(.8)
                    module.live_density_preset.setCurrentIndex(module.live_density_preset.findData("waves"))
                    live = module.data["live"]
                    global_timing = (live["onset_min"], live["onset_max"],
                                     deepcopy(live["density"]), live["density_preset"])
                    module.live_base.setCurrentIndex(module.live_base.findData(0))
                    live = module.data["live"]
                    self.assertEqual(live["source_bounds"], [0, 40])
                    self.assertEqual(set(live["overlay_indices"]), {1, 8, 12})
                    self.assertEqual((live["onset_min"], live["onset_max"], live["density"],
                                      live["density_preset"]), global_timing)
                    module.undo()
                    self.assertEqual(module.data["live"]["base_index"], 8)
                    self.assertEqual(module.data["live"]["source_bounds"], [0, 45])
                    module.redo()
                    self.assertEqual(module.data["live"]["base_index"], 0)
                    saved = root / "history.meteorqt"
                    self.assertTrue(window.save_project(saved))
                    self.assertTrue(window.load_project(saved))
                    module = window.modules["live_video"]
                    wait_for(app, module.source_ready)
                    self.assertEqual(module.data["live"]["source_bounds"], [0, 40])
                    module.live_base.setCurrentIndex(module.live_base.findData(8))
                    self.assertEqual(module.data["live"]["source_bounds"], [0, 45])
                    self.assertEqual(set(module.data["live"]["overlay_indices"]), {1, 12})
            finally:
                window._autosave.stop()
                app.removeEventFilter(window)
                for module in window.modules.values():
                    module.shutdown()
                window.dirty = False
                window.close()
                app.processEvents()


if __name__ == "__main__":
    unittest.main()
