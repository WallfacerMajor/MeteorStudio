"""Exercise the winter exposure slider through a real Qt widget and canvas."""

import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionSlider

from studio_qt.tests.acceptance_driver import click, wait_for
from studio_qt.tests.acceptance_fixtures import isolate_environment, snapshots


class WinterSkyExposureQtTests(unittest.TestCase):
    def test_slider_changes_preview_and_preserves_view(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ):
            root = Path(tmp)
            isolate_environment(root)
            from studio_qt.app import MainWindow

            app = QApplication.instance() or QApplication([])
            app.setQuitOnLastWindowClosed(False)
            window = MainWindow(autosave_path=root/"qt-recovery.meteorqt", restore_autosave=False)
            window.resize(1280, 800)
            window.show()
            darkroom = window.darkroom
            panel = darkroom.winter
            image = np.full((256, 384, 3), 32768, np.uint16)
            image[216:] = 4200
            source = root/"exposure-preview.tif"
            tifffile.imwrite(source, image, photometric="rgb")
            before = snapshots((source,))
            sky = np.zeros(image.shape[:2], np.uint8)
            sky[:216] = 255
            try:
                with patch("pretrained_detection.sky_mask", return_value=sky):
                    click(window.tabs["darkroom"])
                    click(darkroom._headers[5])
                    darkroom.import_paths([source])
                    wait_for(lambda: darkroom._shown_path == str(source), "winter preview", 40)
                    click(panel.advanced)
                    slider = panel.sliders["sky_exposure"]
                    darkroom.inspector.ensureWidgetVisible(slider)
                    self.assertTrue(slider.isVisible())
                    self.assertEqual(slider.value(), 80)
                    match = re.search(r"([+-][\d.]+) EV", panel.exposure_status.text())
                    self.assertIsNotNone(match)
                    self.assertAlmostEqual(float(match.group(1)), -1.19, delta=.02)

                    canvas = darkroom.canvas
                    view = canvas.display_rect()
                    color = canvas._image.pixelColor(150, 70).red()
                    self.assertGreaterEqual(color, 80)
                    self.assertLessEqual(color, 92)
                    option = QStyleOptionSlider()
                    slider.initStyleOption(option)
                    start = slider.style().subControlRect(QStyle.ComplexControl.CC_Slider, option,
                                                          QStyle.SubControl.SC_SliderHandle, slider).center()
                    finish = QPoint(2, start.y())
                    QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=start)
                    QTest.mouseMove(slider, finish)
                    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=finish)
                    self.assertEqual(slider.value(), 0)
                    wait_for(lambda: canvas._image.pixelColor(150, 70).red() > color+18,
                             "night-sky exposure slider preview")
                    QTest.qWait(300)
                    self.assertEqual(canvas.display_rect(), view)
                    self.assertEqual(panel.dump_state()["overrides"]["sky_exposure"], 0)
                    self.assertIn("+0.00 EV", panel.exposure_status.text())
                    self.assertEqual(snapshots((source,)), before)
            finally:
                window.dirty = False
                window.close()
                app.processEvents()


if __name__ == "__main__":
    unittest.main()
