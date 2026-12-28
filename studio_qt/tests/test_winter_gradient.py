"""Exercise the winter gradient with real Qt input and a synthetic 16-bit photo."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog

from studio_qt.modules.darkroom_winter import _settings
from studio_qt.tests.acceptance_driver import click, drag, image_position, wait_for, wheel
from studio_qt.tests.acceptance_fixtures import isolate_environment, snapshots
import winter_one_click as winter


class WinterGradientTest(unittest.TestCase):
    def test_headless_presets_and_gradient_recipe(self):
        with TemporaryDirectory() as directory:
            recipe = Path(directory) / "gradient.json"
            recipe.write_text(json.dumps({"lp_gradient": {"enabled": True, "auto": False, "temp": 13},
                                          "ground_blend": 60}), encoding="utf-8")
            settings = winter.load_settings(recipe)
            edited = winter.render_settings(settings, {"lp_gradient.exposure": -.37, "ground_blend": 42})
            self.assertTrue(edited["lp_gradient"]["enabled"])
            self.assertEqual(edited["lp_gradient"]["temp"], 13)
            self.assertEqual(edited["lp_gradient"]["exposure"], -.37)
            self.assertEqual(edited["ground_blend"], 42)
            self.assertEqual(settings["lp_gradient"]["exposure"], -.60)
            with self.assertRaises(ValueError):
                winter.render_settings(settings, {"lp_gradient.exposure": -2.1})
            for style in ("winter", "natural"):
                preset = winter.preset_settings(style)
                self.assertTrue(preset["lp_gradient"]["enabled"])
                self.assertTrue(preset["lp_gradient"]["auto"])
                self.assertEqual(preset["ground_blend"], 55)
            legacy = winter.render_settings({"strength": 65})
            self.assertFalse(legacy["lp_gradient"]["enabled"])
            self.assertEqual(legacy["ground_blend"], 0)

    def test_gradient_auto_drag_history_recovery_export_and_layout(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ):
            root = Path(directory)
            isolate_environment(root)
            from studio_qt.app import MainWindow

            app = QApplication.instance() or QApplication([])
            app.setQuitOnLastWindowClosed(False)
            y, x = np.mgrid[:320, :480]
            glow = np.exp(-((x - 440) / 170) ** 2 - ((y - 232) / 116) ** 2)
            pixels = np.stack([4100 + glow * amount for amount in (24500, 16500, 9500)], axis=2).astype(np.uint16)
            pixels[y >= 253] = (2300, 3000, 2100)
            photo_dir = root / "photos"
            photo_dir.mkdir()
            photo = photo_dir / "horizon.tif"
            pair = photo_dir / "starless.tif"
            ground = photo_dir / "ground.tif"
            for path in (photo, pair):
                tifffile.imwrite(path, pixels, photometric="rgb")
            protection = np.where(y >= 253, 65535, 0).astype(np.uint16)
            tifffile.imwrite(ground, protection, photometric="minisblack")
            source_hashes = snapshots((photo, pair, ground))
            sky = np.where(y < 253, 255, 0).astype(np.uint8)
            output = root / "export"
            output.mkdir()
            autosave = root / "recovery.meteorqt"
            window = MainWindow(autosave_path=autosave, restore_autosave=False)
            window.resize(1280, 800)
            window.show()
            try:
                with patch("pretrained_detection.sky_mask", return_value=sky):
                    click(window.tabs["darkroom"])
                    darkroom = window.darkroom
                    darkroom.inspector.ensureWidgetVisible(darkroom._headers[5])
                    click(darkroom._headers[5])
                    panel, canvas = darkroom.winter, darkroom.canvas
                    darkroom.import_paths([photo])
                    panel._set_pair(pair)
                    darkroom.inspector.ensureWidgetVisible(panel.advanced)
                    click(panel.advanced)
                    darkroom.inspector.ensureWidgetVisible(panel.choose_ground)
                    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(ground), "")):
                        click(panel.choose_ground)
                    self.assertEqual(panel.state["ground_mask"], str(ground))
                    click(window.undo_button)
                    self.assertEqual(panel.state["ground_mask"], "")
                    click(window.redo_button)
                    self.assertEqual(panel.state["ground_mask"], str(ground))
                    click(panel.advanced)
                    wait_for(lambda: darkroom._shown_path == str(photo) and panel._gradient_analysis is not None,
                             "gradient preview")
                    self.assertFalse(panel.gradient_header.isChecked())
                    darkroom.inspector.ensureWidgetVisible(panel.gradient_header)
                    click(panel.gradient_header)
                    darkroom.inspector.ensureWidgetVisible(panel.gradient_auto)
                    click(panel.gradient_auto)
                    self.assertIsNotNone(panel._gradient_analysis[1])
                    automatic = _settings(panel.state)["lp_gradient"]
                    self.assertTrue(automatic["auto"])
                    self.assertEqual(tuple(automatic["start_xy"]), tuple(panel._gradient_analysis[1][0]))
                    self.assertTrue(panel.gradient_drag.isChecked())

                    endpoint_at_fit = image_position(canvas, automatic["end_xy"])
                    wheel(canvas, endpoint_at_fit, 240)
                    center = canvas.viewport_rect().center().toPoint()
                    inward = lambda point, length: QPoint(length if point.x() < center.x() else -length,
                                                          length if point.y() < center.y() else -length)
                    drag(canvas, center, center + inward(endpoint_at_fit, 25), mouse_button=Qt.MouseButton.MiddleButton)
                    captured_view = canvas.display_rect()
                    end = image_position(canvas, automatic["end_xy"])
                    moved_to = end + inward(end, 30)
                    self.assertTrue(canvas.viewport_rect().contains(moved_to.toPointF()))
                    expected = canvas.image_point(moved_to.toPointF())
                    width, height = canvas.image_size
                    expected = (expected.x() / width, expected.y() / height)

                    # Esc cancels an in-progress guide drag without an edit or viewport change.
                    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=end)
                    QTest.mouseMove(canvas, moved_to, 20)
                    QTest.keyClick(canvas, Qt.Key.Key_Escape)
                    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=moved_to)
                    self.assertEqual(_settings(panel.state)["lp_gradient"], automatic)

                    drag(canvas, end, moved_to)
                    manual = _settings(panel.state)["lp_gradient"]
                    self.assertFalse(manual["auto"])
                    self.assertEqual(manual["start_xy"], automatic["start_xy"])
                    np.testing.assert_allclose(manual["end_xy"], expected, atol=.004, rtol=0)
                    click(window.undo_button)
                    self.assertEqual(_settings(panel.state)["lp_gradient"], automatic)
                    click(window.redo_button)
                    self.assertEqual(_settings(panel.state)["lp_gradient"], manual)
                    QTest.qWait(400)
                    self.assertEqual(canvas.display_rect(), captured_view)

                    darkroom.inspector.ensureWidgetVisible(panel.gradient_enabled)
                    click(panel.gradient_enabled, point=QPoint(8, panel.gradient_enabled.height() // 2))
                    self.assertFalse(_settings(panel.state)["lp_gradient"]["enabled"])
                    self.assertIsNone(canvas._gradient_handles)
                    click(window.undo_button)
                    self.assertEqual(_settings(panel.state)["lp_gradient"], manual)
                    exposure = panel.sliders["lp_gradient.exposure"]
                    darkroom.inspector.ensureWidgetVisible(exposure)
                    exposure.setFocus()
                    QTest.keyClick(exposure, Qt.Key.Key_Home)
                    QTest.qWait(320)
                    self.assertEqual(_settings(panel.state)["lp_gradient"]["exposure"], -2)
                    click(window.undo_button)
                    self.assertEqual(_settings(panel.state)["lp_gradient"], manual)

                    panel.set_output(output)
                    click(panel.run)
                    wait_for(lambda: panel.result.get("image") and panel.token is None, "16-bit gradient export", 40)
                    result = Path(panel.result["image"])
                    record = json.loads(result.with_name("winter_milky_way.json").read_text(encoding="utf-8"))
                    self.assertEqual(record["settings"]["lp_gradient"], manual)
                    self.assertEqual(record["settings"]["ground_blend"], 55)
                    self.assertEqual(Path(record["quick_develop"]["ground_mask"]), ground)
                    np.testing.assert_array_equal(panel.prepared.ground_mask, protection)
                    rendered = tifffile.imread(result)
                    self.assertEqual(rendered.dtype, np.uint16)
                    self.assertEqual(rendered.shape, pixels.shape)
                    disabled = winter.render_settings(record["settings"], {"lp_gradient": {"enabled": False}})
                    no_gradient = panel.session.preview(panel.prepared, disabled)
                    self.assertLess(int(rendered[214, 427, 0]) >> 8, int(no_gradient[214, 427, 0]))
                    self.assertEqual(snapshots((photo, pair, ground)), source_hashes)
                    wait_for(autosave.is_file, "isolated recovery file")
                    self.assertIn('"lp_gradient"', autosave.read_text(encoding="utf-8"))

                    canvas.fit()
                    for size in ((1280, 800), (window.minimumWidth(), window.minimumHeight())):
                        window.resize(*size)
                        app.processEvents()
                        self.assertGreaterEqual(canvas.viewport_rect().height() / window.height(), .55)
                        for control in (panel.gradient_enabled, panel.gradient_auto, panel.gradient_drag,
                                        *(panel.sliders[f"lp_gradient.{key}"] for key in ("exposure", "temp", "feather"))):
                            darkroom.inspector.ensureWidgetVisible(control)
                            app.processEvents()
                            self.assertEqual(control.rect(), control.visibleRegion().boundingRect())
                        darkroom.inspector.ensureWidgetVisible(panel.gradient_auto)
                        if folder := os.environ.get("METEOR_WINTER_GRADIENT_SCREENSHOTS"):
                            evidence = Path(folder)
                            evidence.mkdir(parents=True, exist_ok=True)
                            self.assertTrue(window.grab().save(str(evidence / f"gradient-{size[0]}x{size[1]}.png")))
            finally:
                wait_for(lambda: not any(module._jobs.activeThreadCount() for module in window.modules.values()),
                         "drain Qt preview jobs before closing", 15)
                with patch.object(window, "_confirm_replace", return_value=True):
                    window.close()
                window.deleteLater()
                QTest.qWait(20)
