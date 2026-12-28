"""Mouse regression for the effective glow value in an imported R10 recipe."""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import studio_qt  # Preload compatible system ICU before importing PySide6.
from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QStyle, QStyleOptionSlider

from studio_qt.app import MainWindow
from studio_qt.modules.darkroom_winter import _settings
from studio_qt.tests.acceptance_driver import click, drag, wait_for
from studio_qt.tests.acceptance_fixtures import isolate_environment


class WinterGlowSliderTest(unittest.TestCase):
    def test_double_click_resets_emission_color_to_neutral(self):
        root = Path(self.enterContext(TemporaryDirectory(prefix="winter-emission-")))
        self.enterContext(patch.dict(os.environ))
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        isolate_environment(root / "profile")
        app = QApplication.instance() or QApplication([])
        window = MainWindow(restore_autosave=False)
        self.addCleanup(window.deleteLater)
        window.resize(1280, 800)
        window.show()
        darkroom = window.darkroom
        panel = darkroom.winter
        click(window.tabs["darkroom"])
        darkroom.inspector.ensureWidgetVisible(darkroom._headers[-1])
        click(darkroom._headers[-1])
        darkroom.inspector.ensureWidgetVisible(panel.advanced)
        click(panel.advanced)
        try:
            for field in ("emission_hue", "emission_saturation"):
                with self.subTest(field=field):
                    slider = panel.sliders[field]
                    darkroom.inspector.ensureWidgetVisible(slider)
                    app.processEvents()
                    option = QStyleOptionSlider()
                    slider.initStyleOption(option)
                    handle = slider.style().subControlRect(QStyle.ComplexControl.CC_Slider, option,
                                                           QStyle.SubControl.SC_SliderHandle, slider).center()
                    self.assertIs(window.childAt(slider.mapTo(window, handle)), slider)
                    drag(slider, handle, QPoint(slider.width() * 3 // 4, handle.y()))
                    self.assertGreater(slider.value(), 65)
                    QTest.mouseDClick(slider, Qt.MouseButton.LeftButton, pos=slider.rect().center())
                    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=slider.rect().center())
                    self.assertEqual(slider.value(), 50)
                    self.assertEqual(slider.readout.text(), "50%")
                    self.assertEqual(_settings(panel.state)[field], 50)
        finally:
            window.dirty = False
            window.close()
            QTest.qWait(20)

    def test_legacy_glow_reads_zero_until_a_photographer_enables_it(self):
        root = Path(self.enterContext(TemporaryDirectory(prefix="winter-glow-")))
        self.enterContext(patch.dict(os.environ))
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        isolate_environment(root / "profile")
        app = QApplication.instance() or QApplication([])
        autosave = Path(os.environ["METEOR_QT_AUTOSAVE"])
        settings = QSettings(os.environ["METEOR_QT_SETTINGS"], QSettings.Format.IniFormat)
        recipe = root / "R10.json"
        recipe.write_text(json.dumps({"strength": 70, "glow_enabled": False, "glow": 20}), encoding="utf-8")
        original_recipe = recipe.read_bytes()

        window = MainWindow(autosave_path=autosave, settings=settings, restore_autosave=False)
        window.resize(1280, 800)
        window.show()
        try:
            app.processEvents()
            click(window.tabs["darkroom"])
            darkroom = window.modules["darkroom"]
            darkroom.inspector.ensureWidgetVisible(darkroom._headers[-1])
            click(darkroom._headers[-1])
            panel = darkroom.winter
            self.assertTrue(panel.active)
            darkroom.inspector.ensureWidgetVisible(panel.advanced)
            click(panel.advanced)
            darkroom.inspector.ensureWidgetVisible(panel.load_parameters)
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(recipe), "")) as picker:
                click(panel.load_parameters)
                picker.assert_called_once()
            original_state = panel.dump_state()
            self.assertEqual(original_state["settings"]["glow"], 20)
            self.assertFalse(original_state["settings"]["glow_enabled"])
            self.assertEqual(original_state["overrides"], {})
            slider = panel.sliders["glow"]
            panel.refresh()
            self.assertEqual(slider.value(), 0)
            self.assertEqual(slider.readout.text(), "0%")
            self.assertEqual(panel.dump_state(), original_state)

            darkroom.inspector.ensureWidgetVisible(slider)
            app.processEvents()
            option = QStyleOptionSlider()
            slider.initStyleOption(option)
            handle = slider.style().subControlRect(QStyle.ComplexControl.CC_Slider, option,
                                                   QStyle.SubControl.SC_SliderHandle, slider).center()
            self.assertIs(window.childAt(slider.mapTo(window, handle)), slider)
            drag(slider, handle, QPoint(slider.width() // 2, handle.y()))
            wait_for(lambda: window._current_recovery_path == autosave and autosave.is_file(),
                     "write the glow edit to the isolated recovery file", seconds=5)
            glow = slider.value()
            self.assertGreater(glow, 0)
            self.assertEqual(slider.readout.text(), f"{glow}%")
            effective = _settings(panel.state)
            self.assertEqual(effective["glow"], glow)
            self.assertTrue(effective["glow_enabled"])
            self.assertEqual(panel.state["settings"], original_state["settings"])

            click(window.undo_button)
            self.assertEqual(slider.readout.text(), "0%")
            self.assertEqual(panel.dump_state(), original_state)
            click(window.redo_button)
            self.assertEqual(slider.value(), glow)
            self.assertTrue(_settings(panel.state)["glow_enabled"])
            self.assertEqual(recipe.read_bytes(), original_recipe)
        finally:
            with patch.object(window, "_confirm_replace", return_value=True):
                window.close()
            window.deleteLater()
            QTest.qWait(20)
