"""Native Qt and full-depth imaging regressions for M3.1."""
from pathlib import Path
import json
import os
import tempfile
import threading
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import tifffile
from PIL import Image

from background_tasks import TaskCancelledError
from panorama_composite import _tiff_info
from studio_qt.tests.acceptance_fixtures import isolate_environment, snapshots


def setUpModule():
    global QApplication, QColorSpace, QTest, Qt, MainWindow
    global area_preview, color_info, is_non_srgb, neutral_sample
    global click, image_position, shortcut, wait_for, wheel

    saved_environment = os.environ.copy()
    temporary = tempfile.TemporaryDirectory(prefix="m31-qt-bootstrap-")
    unittest.addModuleCleanup(temporary.cleanup)
    unittest.addModuleCleanup(TestImaging.restore_environment, saved_environment)
    isolate_environment(Path(temporary.name))
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColorSpace
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from studio_qt.app import MainWindow
    from studio_qt.modules.darkroom_color import area_preview, color_info, is_non_srgb, neutral_sample
    from studio_qt.tests.acceptance_driver import click, image_position, shortcut, wait_for, wheel


class TestImaging(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="m31-image-tests-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        saved_environment = os.environ.copy()
        self.addCleanup(self.restore_environment, saved_environment)
        isolate_environment(self.root)
        self.app = QApplication.instance() or QApplication([])
        self.app.setQuitOnLastWindowClosed(False)
        self.window = MainWindow(autosave_path=self.root / "recovery.meteorqt", restore_autosave=False)
        self.addCleanup(self.stop_window)
        self.window.resize(1280, 800)
        self.window.show()
        self.darkroom = self.window.darkroom
        self.composite = self.window.composite
        self.sources = self.root / "originals"
        self.sources.mkdir()
        y, x = np.indices((211, 321), dtype=np.uint16)
        self.rgba = np.stack([9000 + 51 * y + x, 10000 + 79 * y + x, 9500 + 15 * y + x,
                              np.where(x < 32, 0, 20001 + 127 * x).astype(np.uint16)], axis=2)
        self.rgba[:, :32, :3] = (49000, 12000, 30000)

    @staticmethod
    def restore_environment(environment):
        os.environ.clear()
        os.environ.update(environment)

    def stop_window(self):
        self.window.dirty = False
        self.window.close()
        QApplication.processEvents()

    def make_tiff(self, name, *, profile=None, tile=None):
        source = self.sources / name
        tifffile.imwrite(source, self.rgba, photometric="rgb", extrasamples=["unassalpha"],
                         rowsperstrip=None if tile else 19, tile=tile, iccprofile=profile,
                         compression=8, resolution=(240, 300), resolutionunit="INCH")
        return source

    def open_darkroom(self, source):
        click(self.window.tabs["darkroom"])
        self.darkroom.import_paths([source])
        wait_for(lambda: self.darkroom._shown_path == str(source), "darkroom showed source")

    def test_rgba_local_sample_streaming_roundtrip_and_light_pollution(self):
        source = self.make_tiff("strip.tif")
        tiled = self.make_tiff("tile.tif", tile=(32, 32))
        baseline = snapshots([source, tiled])
        with patch("studio_qt.modules.darkroom_color.read_color", side_effect=AssertionError("full decode")):
            np.testing.assert_allclose(neutral_sample(source, (31, 100), "camera"),
                                       neutral_sample(tiled, (31, 100), "camera"))
            for path in (source, tiled):
                proxy = area_preview(path, color_info(path), 160)
                self.assertTrue(np.all(proxy[:, :12, 3] == 0))
                self.assertTrue(np.all(proxy[:, :12, :3] == 0))
        self.open_darkroom(source)
        darkroom = self.darkroom
        darkroom.inspector.ensureWidgetVisible(darkroom.sample)
        click(darkroom.sample)
        click(darkroom.canvas, point=image_position(darkroom.canvas, (.1, .5)))
        wait_for(lambda: bool(darkroom.white.get("neutral")), "canvas sampled RGB excluding invisible pixels")
        self.composite.set_mode("panorama")
        click(darkroom.handoff_button)
        wait_for(lambda: self.window.current_module == "composite", "RGBA set as panorama clean base")
        result = Path(self.composite.base_paths[0])
        info = _tiff_info(result)
        self.assertEqual(info["shape"], list(self.rgba.shape))
        self.assertEqual(info["resolution"], (240., 300.))
        with tifffile.TiffFile(result) as tif:
            self.assertEqual(int(tif.pages[0].compression), 8)
            self.assertEqual(tuple(tif.pages[0].extrasamples), (2,))
        edited = tifffile.imread(result)
        np.testing.assert_array_equal(edited[..., 3], self.rgba[..., 3])
        self.assertTrue(np.any(edited[..., :3] != self.rgba[..., :3]))

        click(self.window.tabs["darkroom"])
        darkroom.import_paths([tiled])
        darkroom.select_photo(str(tiled))
        with patch("pretrained_detection.sky_mask", side_effect=lambda rgb: np.ones(rgb.shape[:2], np.uint8)):
            click(darkroom._headers[1])
            wait_for(lambda: darkroom._live is not None and darkroom._live.key == darkroom._live_key(),
                     "tiled RGBA light pollution preview")
            folder = darkroom.export(darkroom.export_snapshot(), self.root / "calibrated",
                                     {"tiff": True, "exact_directory": True})
        corrected = tifffile.imread(folder / "result.tif")
        np.testing.assert_array_equal(corrected[..., 3], self.rgba[..., 3])
        self.assertTrue(np.any(corrected[:, 32:, :3] < self.rgba[:, 32:, :3]))
        self.assertEqual(baseline, snapshots([source, tiled]))

    def test_rgb_streaming_preview_preserves_sample_levels(self):
        source = self.sources / "rgb.tif"
        rgb = np.broadcast_to(np.array([13001, 14000, 16200], np.uint16), (211, 321, 3)).copy()
        tifffile.imwrite(source, rgb, photometric="rgb", compression=8, rowsperstrip=19)
        proxy = area_preview(source, color_info(source), 160)
        np.testing.assert_array_equal(proxy, np.broadcast_to(rgb[0, 0], proxy.shape))

    def test_icc_conversion_and_undo(self):
        profile = bytes(QColorSpace(QColorSpace.NamedColorSpace.DisplayP3).iccProfile())
        source = self.make_tiff("wide_gamut.tif", profile=profile, tile=(32, 32))
        png = self.sources / "wide_gamut.png"
        jpg = self.sources / "wide_gamut.jpg"
        display = Image.fromarray((self.rgba >> 8).astype(np.uint8))
        display.save(png, icc_profile=profile)
        display.convert("RGB").save(jpg, icc_profile=profile)
        self.assertTrue(all(is_non_srgb(color_info(path).profile) for path in (source, png, jpg)))
        before = snapshots([source, png, jpg])
        self.open_darkroom(source)
        darkroom = self.darkroom
        for control in (darkroom.sample, darkroom.protect_button, darkroom._sliders["warmth"][0],
                        darkroom.handoff_button, darkroom.export_button, self.window.export_button):
            self.assertFalse(control.isEnabled())
        self.assertTrue(darkroom.icc_warning.isVisible())
        click(darkroom.convert_srgb)
        wait_for(lambda: darkroom.current.endswith(".tif") and darkroom.current != str(source), "loaded sRGB copy")
        converted = Path(darkroom.current)
        self.assertFalse(is_non_srgb(color_info(converted).profile))
        self.assertTrue(darkroom._sliders["warmth"][0].isEnabled())
        pixels = tifffile.imread(converted)
        self.assertEqual(pixels.dtype, np.uint16)
        np.testing.assert_array_equal(pixels[..., 3], self.rgba[..., 3])
        self.assertTrue(np.any(pixels[..., :3] != self.rgba[..., :3]))
        click(self.window.undo_button)
        self.assertEqual(darkroom.current, str(source))
        self.assertFalse(darkroom.export_button.isEnabled())
        click(self.window.redo_button)
        self.assertEqual(darkroom.current, str(converted))
        self.assertEqual(before, snapshots([source, png, jpg]))

    def test_batch_uses_photo_settings_and_cancels_between_strips(self):
        first = self.make_tiff("first.tif")
        second = self.make_tiff("second.tif", tile=(32, 32))
        self.open_darkroom(first)
        self.darkroom.import_paths([second])
        self.darkroom.photo_settings[str(second)] = {"white": {"warmth": 25}, "pollution": {}}
        snapshot = self.darkroom.export_snapshot()
        folder = self.root / "batch"
        result = self.darkroom.export(snapshot, folder, {"batch": True, "exact_directory": True})
        self.assertEqual(result["directory"], folder)
        np.testing.assert_array_equal(tifffile.imread(folder / "001_first.tif"), self.rgba)
        self.assertTrue(np.any(tifffile.imread(folder / "002_second.tif")[..., :3] != self.rgba[..., :3]))
        cancel = threading.Event()
        folder = self.root / "cancelled"
        with self.assertRaises(TaskCancelledError):
            self.darkroom.export(snapshot, folder, {"batch": True, "exact_directory": True},
                                 lambda done, *_: cancel.set() if done > 100 else None, cancel)
        self.assertTrue((folder / "001_first.tif").is_file())
        self.assertFalse((folder / "002_second.tif").exists())
        self.assertEqual(list(folder.rglob("*.partial.tif")), [])

    def make_composite(self, *, panorama=False):
        source = self.make_tiff("first.tif")
        base = self.make_tiff("base.tif")
        click(self.window.tabs["composite"])
        self.composite.import_screening([{"path": str(source), "tracks": [(80, 60, 180, 120)]}])
        if panorama:
            self.composite.set_mode("panorama")
        self.composite.set_base_paths([base])
        return source, base

    def test_slider_reset_wheel_and_keyboard_produce_closed_history(self):
        self.make_composite()
        module = self.composite
        slider = module.exposure_slider
        if not module.output.header.isChecked():
            click(module.output.header)
        slider.window().activateWindow()
        slider.setFocus()
        started, finished = [], []
        slider.editStarted.connect(lambda: started.append(slider.value()))
        slider.editFinished.connect(lambda: finished.append(slider.value()))
        history = len(module._history)
        for _ in range(3):
            QTest.keyClick(slider, Qt.Key.Key_Right)
        self.assertEqual(len(module._history), history)
        QTest.qWait(350)
        self.assertEqual(len(module._history), history + 1)
        self.assertEqual(slider.value(), 3)
        for _ in range(2):
            wheel(slider, slider.rect().center())
        QTest.qWait(350)
        self.assertEqual(len(module._history), history + 2)
        old = slider.value()
        self.assertGreater(old, 3)
        QTest.mouseDClick(slider, Qt.MouseButton.LeftButton, pos=slider.rect().center())
        QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=slider.rect().center())
        self.assertEqual(slider.value(), slider.default)
        self.assertIsNone(module._slider_before)
        self.assertEqual(len(started), len(finished))
        click(self.window.undo_button)
        self.assertEqual(slider.value(), old)
        click(self.window.redo_button)
        self.assertEqual(slider.value(), slider.default)
        field = module.fields["brightness_override"][0]
        layer = module.layers[0]
        module._select({layer.id})
        if not module.basic.header.isChecked():
            click(module.basic.header)
        field.setFocus()
        initial = field.value()
        QTest.keyClick(field, Qt.Key.Key_Right)
        QTest.qWait(350)
        self.assertEqual(field.value(), initial + 1)
        QTest.mouseDClick(field, Qt.MouseButton.LeftButton, pos=field.rect().center())
        QTest.mouseRelease(field, Qt.MouseButton.LeftButton, pos=field.rect().center())
        self.assertEqual(field.value(), field.default)
        click(self.window.undo_button)
        self.assertEqual(field.value(), initial + 1)
        self.assertIsNone(module._slider_before)
        from studio_qt.project_state import read_project

        recovered_path = wait_for(
            lambda: self.window._current_recovery_path
            if self.window._save_status.text() == "已自动保存" else None,
            "the slider undo was written to the isolated recovery file",
        )
        self.assertEqual(recovered_path.parent, self.root)
        recovered = read_project(recovered_path)
        self.assertTrue(recovered["dirty"])
        rendered_layers = json.loads(json.dumps(module.dump_state()["layers"]))
        self.assertEqual(recovered["composite"]["layers"], rendered_layers)

    def test_panorama_arrow_keys_preserve_pending_pair(self):
        source, _ = self.make_composite(panorama=True)
        second = self.make_tiff("second.tif")
        self.composite.import_paths([second])
        self.composite.select_photo(str(source))
        click(self.composite.anchor_tool)
        canvas = self.composite.anchor_canvases["source"]
        wait_for(lambda: canvas.isVisible() and canvas.image_size[0], "visible source anchor canvas")
        click(canvas, point=image_position(canvas, (.4, .5)))
        pending = self.composite._pending_star
        self.assertIsNotNone(pending)
        shortcut(canvas, Qt.Key.Key_Right)
        self.assertEqual(self.composite.current_path, str(source))
        self.assertEqual(self.composite._pending_star, pending)

    def test_panorama_legacy_blend_falls_back_and_cancel_clears_partial(self):
        source, base = self.make_composite(panorama=True)
        module = self.composite
        layer = module.layers[0]
        module.layers[0] = replace(layer, strokes=(replace(layer.primary, blend_mode_override="legacy"),))
        module.panorama_placements[str(source)] = {"source": str(source), "source_size": [321, 211],
                                                  "matrix": np.eye(3).tolist()}
        snapshot = module.export_snapshot()
        self.assertEqual(snapshot["panorama_tracks"][layer.id]["blend_mode"], "screen")
        options = {"exact_directory": True, "meteor_layer": True}
        directory = self.root / "panorama-export"
        result = module.export(snapshot, directory, options)
        self.assertEqual(result["directory"], directory)
        pixels = tifffile.imread(result["tiff"][0])
        np.testing.assert_array_equal(pixels[..., 3], tifffile.imread(base)[..., 3])
        cancel = threading.Event()
        directory = self.root / "panorama-cancelled"
        with self.assertRaises(TaskCancelledError):
            module.export(snapshot, directory, options, lambda *_: cancel.set(), cancel)
        self.assertEqual(list(directory.iterdir()), [])

    def test_jpg_export_quality_and_format_selection(self):
        self.make_composite()
        module = self.composite
        snapshot = module.export_snapshot()
        tables = []
        for quality in (80, 100):
            directory = self.root / f"jpeg-{quality}"
            result = module.export(snapshot, directory, {"jpg": True, "annotated": False,
                                                          "tiff": False, "jpg_quality": quality,
                                                          "exact_directory": True})
            self.assertEqual(result["directory"], directory)
            self.assertEqual(len(list(directory.rglob("*.jpg"))), 1)
            self.assertEqual(result["tiff"], [])
            with Image.open(result["jpg"][0]) as image:
                tables.append(image.quantization)
        self.assertNotEqual(tables[0], tables[1])
        cancel = threading.Event()
        directory = self.root / "composite-cancelled"
        with self.assertRaises(TaskCancelledError):
            module.export(snapshot, directory, {"exact_directory": True}, lambda *_: cancel.set(), cancel)
        self.assertEqual(list(directory.rglob("*.writing.*")), [])


if __name__ == "__main__":
    unittest.main()
