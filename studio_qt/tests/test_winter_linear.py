"""Regress the linear winter controls, CLI parameter binding and project isolation."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QStyle, QStyleOptionSlider

from experiments.winter_milky_way import linear_winter
from studio_qt.modules.darkroom_winter import _settings
from studio_qt.tests.acceptance_driver import CTRL, click, drag, shortcut, wait_for
from studio_qt.tests.acceptance_fixtures import isolate_environment, old_autosave_files, snapshots
from studio_qt.project_state import default_autosave_path, recovery_paths
import winter_one_click as winter


class WinterLinearTests(unittest.TestCase):
    def test_presets_and_cli_adjustments(self):
        self.assertEqual(winter.render_settings({"strength": 65})["lp_reblend"], 0)
        self.assertEqual(winter.preset_settings("natural")["lp_reblend"], 0)
        defaults = {"lp_reblend": 25, "nebula_strength": 65, "star_reduction": 45}
        self.assertEqual(winter.preset_settings(winter.LINEAR_STYLE), defaults)
        folder = Path("results").resolve()
        result = winter.WinterResult(folder, folder / "result.tif", folder / "settings.json", None, (), None)
        flags = ["--stack-project", "sample/winter-stack.json", "--output", str(folder)]
        with patch.object(winter, "validate_output_parent", return_value=folder), \
                patch.object(winter.WinterSession, "prepare_linear") as prepare, \
                patch.object(winter.WinterSession, "export_linear", return_value=result) as export, \
                redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            for args, expected in (
                ([], defaults),
                (["--lp-reblend", "0", "--nebula-strength", "100", "--set", "star_reduction=24"],
                 {"lp_reblend": 0, "nebula_strength": 100, "star_reduction": 24}),
                (["--set", "lp_reblend=100", "--set", "nebula_strength=0", "--star-reduction", "100"],
                 {"lp_reblend": 100, "nebula_strength": 0, "star_reduction": 100}),
            ):
                self.assertEqual(winter.main([*flags, *args]), 0)
                self.assertEqual({key: export.call_args.kwargs[key] for key in defaults}, expected)
            for option in ("lp-reblend", "nebula-strength", "star-reduction"):
                for amount in ("-1", "101", "nan"):
                    self.assertEqual(winter.main([*flags, f"--{option}={amount}"]), 1)
                self.assertEqual(winter.main(["photo.tif", "--output", str(folder), f"--{option}=20"]), 1)
            self.assertEqual(winter.main([*flags, "--set", "galaxy=40"]), 1)
            self.assertEqual(prepare.call_count, 3)
            self.assertEqual(export.call_count, 3)

    def test_recipe_is_bound_to_the_stack_geometry(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "input" / "winter-stack.json"
            project.parent.mkdir()
            document = {"source_shape": [80, 120], "crop_xywh": [4, 2, 116, 76]}
            project.write_text(json.dumps(document), encoding="utf-8")
            recipe_path = root / "recipe.json"
            recipe = {**document, "stack_project_name": project.parent.name, "lens_model": "Fixture optical lens",
                      "background_exclusions": [[.2, .4, .1, .2]], "emission_regions": [[.5, .5, .15, .1]]}
            recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
            self.assertEqual(winter.load_linear_recipe(recipe_path, project)["emission_regions"],
                             recipe["emission_regions"])
            session = winter.WinterSession()
            with patch.object(session, "_resolve_method", return_value=("starnet", SimpleNamespace(executable="local"))), \
                    patch.object(linear_winter, "load_project"), \
                    patch.object(linear_winter, "prepare_linear_winter") as prepare:
                session.prepare_linear(project=project, work_root=root / "work", recipe=recipe_path)
                self.assertEqual(prepare.call_args.kwargs["lens_model"], recipe["lens_model"])
                self.assertEqual(prepare.call_args.kwargs["background_exclusions"], ())
                self.assertEqual(prepare.call_args.kwargs["emission_regions"], ())
            document["crop_xywh"][0] += 1
            project.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(ValueError):
                winter.load_linear_recipe(recipe_path, project)

    def test_linear_drag_undo_export_and_project_restore(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ):
            root = Path(directory)
            user_recoveries = (*old_autosave_files(), *recovery_paths(default_autosave_path()))
            recovery_before = snapshots(user_recoveries)
            isolate_environment(root / "profile")
            from studio_qt.app import MainWindow

            pixels = np.full((72, 96, 3), 3100, np.uint16)
            assets = []
            for name in ("initial", "next"):
                parent = root / name
                parent.mkdir()
                photo = parent / "preview.tif"
                project = parent / "winter-stack.json"
                tifffile.imwrite(photo, pixels, photometric="rgb")
                project.write_text(json.dumps({"kind": "winter_siril_stack", "base_image": photo.name}),
                                   encoding="utf-8")
                assets.extend((project, photo))
            first, photo, second, _ = assets
            before = snapshots(assets)
            app = QApplication.instance() or QApplication([])
            autosave = root / "profile" / "test-autosave.meteorqt"
            window = MainWindow(autosave_path=autosave, restore_autosave=False)
            window.resize(1280, 800)
            window.show()
            try:
                window.start_workflow("winter")
                panel = window.darkroom.winter

                def select(path):
                    window.darkroom.inspector.ensureWidgetVisible(panel.choose_sources)
                    with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(path)], "")):
                        click(panel.choose_sources)

                select(first)
                keys = tuple(winter.LINEAR_ADJUSTMENTS)
                defaults = winter.preset_settings(winter.LINEAR_STYLE)
                sliders = {key: panel.sliders[key] for key in keys}
                for key, slider in sliders.items():
                    self.assertTrue(slider.isVisible())
                    self.assertEqual(slider.value(), defaults[key])
                    self.assertFalse(slider.isEnabled())

                prepared = SimpleNamespace(shape=pixels.shape[:2], source=photo, diagnostics={})
                canvas = window.darkroom.canvas
                mouse = Qt.MouseButton.LeftButton

                def values():
                    return {key: slider.value() for key, slider in sliders.items()}

                def color(settings):
                    return [30 + int(settings[key]) for key in keys]

                def render(prepared, lp_reblend, *, nebula_strength, star_reduction, max_width):
                    rgb = color(dict(lp_reblend=lp_reblend, nebula_strength=nebula_strength,
                                     star_reduction=star_reduction))
                    return np.broadcast_to(np.asarray(rgb, np.uint8), (*prepared.shape, 3))

                def export(prepared, path, lp_reblend, *, nebula_strength, star_reduction, report, cancel):
                    rgb = render(prepared, lp_reblend, nebula_strength=nebula_strength,
                                 star_reduction=star_reduction, max_width=prepared.shape[1])
                    tifffile.imwrite(path, rgb.astype(np.uint16) * 257, photometric="rgb")

                def displayed(expected):
                    return (canvas._image is not None
                            and list(canvas._image.pixelColor(42, 30).getRgb()[:3]) == color(expected))

                with patch.object(window, "require_component_paths", return_value=(photo,)), \
                        patch.object(panel, "_preflight", return_value=True), \
                        patch.object(winter.WinterSession, "prepare_linear", return_value=prepared) as prepare, \
                        patch.object(linear_winter, "render_preview", side_effect=render), \
                        patch.object(linear_winter, "export_linear_winter", side_effect=export):
                    click(panel.run)
                    wait_for(lambda: panel.prepared_current and displayed(defaults), "default stack preview")
                    for size in ((window.minimumWidth(), window.minimumHeight()), (1280, 800)):
                        window.resize(*size)
                        app.processEvents()
                        self.assertGreaterEqual(canvas.viewport_rect().height() / window.height(), .55)
                        for slider in sliders.values():
                            window.darkroom.inspector.ensureWidgetVisible(slider)
                            self.assertFalse(slider.visibleRegion().isEmpty())
                    view = canvas.display_rect()
                    for slider in sliders.values():
                        previous = values()
                        window.darkroom.inspector.ensureWidgetVisible(slider)
                        option = QStyleOptionSlider()
                        slider.initStyleOption(option)
                        start = slider.style().subControlRect(
                            QStyle.ComplexControl.CC_Slider, option, QStyle.SubControl.SC_SliderHandle, slider).center()
                        QTest.mousePress(slider, mouse, pos=start)
                        changed_while_moving = False
                        distance = slider.width() - start.x()
                        for step in range(1, 9):
                            target = QPoint(start.x() + distance * step // 12, start.y())
                            QTest.mouseMove(slider, target)
                            sleep(.012)
                            app.processEvents()
                            changed_while_moving |= not displayed(previous)
                        self.assertTrue(changed_while_moving, (slider.objectName(), previous, values(),
                                                              canvas._image.pixelColor(42, 30).getRgb()))
                        wait_for(lambda: values() != previous and displayed(values()), "live preview during drag")
                        finish = QPoint(slider.width() - 2, start.y())
                        QTest.mouseMove(slider, finish)
                        QTest.mouseRelease(slider, mouse, pos=finish)
                        current = values()
                        wait_for(lambda: displayed(current), "final slider preview")
                        click(window.undo_button)
                        wait_for(lambda: values() == previous and displayed(previous), "undo slider preview")
                        click(window.redo_button)
                        wait_for(lambda: values() == current and displayed(current), "redo slider preview")
                    self.assertEqual(values(), dict.fromkeys(keys, 100))
                    self.assertEqual(canvas.display_rect(), view)
                    self.assertEqual(prepare.call_count, 1)
                    with patch.object(QFileDialog, "getExistingDirectory", return_value=str(root / "exports")):
                        click(panel.choose_output)
                    click(panel.run)
                    wait_for(lambda: panel.result and panel.token is None, "linear TIFF export")
                    tiff = tifffile.imread(panel.result["image"])
                    self.assertEqual(tiff.dtype, np.uint16)
                    self.assertEqual((tiff[30, 42] // 257).tolist(), color(values()))
                    record = Path(panel.result["directory"]) / "winter_milky_way.json"
                    self.assertEqual(winter.load_linear_settings(record), values())
                    self.assertEqual(prepare.call_count, 1)
                    saved = root / "workbench.meteorqt"
                    with patch.object(QFileDialog, "getSaveFileName", return_value=(str(saved), "")):
                        click(window.save_button)
                    self.assertTrue(saved.is_file())

                    select(second)
                    self.assertEqual(panel.state["stack_project"], str(second))
                    self.assertFalse(panel.prepared_current)
                    self.assertEqual(values(), defaults)
                    self.assertTrue(all(not slider.isEnabled() for slider in sliders.values()))
                    select(photo)
                    self.assertFalse(panel.linear)
                    self.assertTrue(all(not slider.isVisible() for slider in sliders.values()))
                    self.assertEqual(_settings(panel.state)["lp_reblend"], 0)
                    self.assertTrue(window.load_project(saved))
                    self.assertEqual(values(), dict.fromkeys(keys, 100))
                    self.assertFalse(panel.prepared_current)
                    self.assertTrue(panel._matches_result())
                    wait_for(lambda: displayed(values()), "saved result preview")
                    self.assertEqual(prepare.call_count, 1)
                    click(panel.run)
                    wait_for(lambda: panel.prepared_current and displayed(values()), "restored editable stack")
                    self.assertEqual(prepare.call_count, 2)
                self.assertEqual(snapshots(assets), before)
                self.assertEqual(snapshots(user_recoveries), recovery_before)
            finally:
                window.darkroom._jobs.waitForDone()
                window.dirty = False
                window._autosave.stop()
                window.close()
                window.deleteLater()
                app.processEvents()

    def test_linear_actual_size_paints_native_tiff_pixels_after_pan_and_edit(self):
        with TemporaryDirectory(ignore_cleanup_errors=True) as directory, patch.dict(os.environ):
            root = Path(directory)
            isolate_environment(root / "profile")
            from studio_qt.app import MainWindow

            height, width = 820, 1800
            project = root / "source" / "winter-stack.json"
            project.parent.mkdir()
            photo = project.with_name("preview.tif")
            tifffile.imwrite(photo, np.full((height, width, 3), 3100, np.uint16), photometric="rgb")
            project.write_text(json.dumps({"kind": "winter_siril_stack", "base_image": photo.name}),
                               encoding="utf-8")
            before = snapshots((photo, project))
            prepared = SimpleNamespace(shape=(height, width), source=photo, diagnostics={}, b_source=None,
                                       starless=None, b_starless=None, matte=None, _preview={},
                                       inputs=SimpleNamespace(root=project.parent, settings=project))
            layers = np.empty((height, width, 5, 3), np.uint16)
            layers[:] = np.array([12000, 6000, 8000, 13000, 6000], dtype=np.uint16)[:, None]
            layers[:, 1::2, 0] += 16000
            app = QApplication.instance() or QApplication([])
            window = MainWindow(autosave_path=root / "profile" / "test-autosave.meteorqt",
                                restore_autosave=False)
            window.resize(1280, 800)
            window.show()
            try:
                window.start_workflow("winter")
                panel = window.darkroom.winter
                canvas = window.darkroom.canvas
                with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(project)], "")):
                    click(panel.choose_sources)
                with patch.object(window, "require_component_paths", return_value=(photo,)), \
                        patch.object(panel, "_preflight", return_value=True), \
                        patch.object(winter.WinterSession, "prepare_linear", return_value=prepared) as prepare, \
                        patch.object(linear_winter, "_read_layers", return_value=layers), \
                        patch.object(linear_winter, "render_preview", wraps=linear_winter.render_preview) as render:
                    click(panel.run)
                    wait_for(lambda: panel.prepared_current and canvas._image is not None
                             and canvas._image.width() == winter.LINEAR_PREVIEW_SIDE, "fit proxy")
                    self.assertIsNone(canvas.native_detail_rect)
                    self.assertTrue(all("roi" not in call.kwargs for call in render.call_args_list))
                    shortcut(canvas, Qt.Key.Key_1, CTRL)
                    dpr = canvas.devicePixelRatioF()
                    self.assertAlmostEqual(canvas.zoom * dpr, 1)
                    actual_size_view = canvas.display_rect()
                    original_region = wait_for(lambda: canvas.native_detail_rect, "100% detail")
                    self.assertLess(original_region[2], width)
                    self.assertEqual(canvas.display_rect(), actual_size_view)

                    center = canvas.viewport_rect().center().toPoint()
                    drag(canvas, center, center + QPoint(260, 0), mouse_button=Qt.MouseButton.MiddleButton)
                    panned_view = canvas.display_rect()
                    self.assertNotEqual(panned_view, actual_size_view)
                    wait_for(lambda: canvas.native_detail_rect != original_region, "new native detail after pan")
                    self.assertEqual(canvas.display_rect(), panned_view)

                    slider = panel.sliders["lp_reblend"]
                    window.darkroom.inspector.ensureWidgetVisible(slider)
                    shortcut(slider, Qt.Key.Key_End)
                    wait_for(lambda: any(call.kwargs.get("roi") and call.kwargs.get("lp_reblend") == 100
                                         for call in render.call_args_list), "native render after slider edit")
                    self.assertEqual(canvas.display_rect(), panned_view)
                    window.darkroom.inspector.ensureWidgetVisible(panel.choose_output)
                    with patch.object(QFileDialog, "getExistingDirectory", return_value=str(root / "exports")):
                        click(panel.choose_output)
                    click(panel.run)
                    wait_for(lambda: panel.result and panel.token is None, "real 16-bit TIFF export")
                    wait_for(lambda: panel._matches_result() and canvas.native_detail_rect, "final native tile")
                    tiff = tifffile.memmap(panel.result["image"])
                    self.assertEqual(tiff.dtype, np.uint16)
                    self.assertEqual(prepare.call_count, 1)

                    def assert_native_pixels():
                        point = canvas.image_point(canvas.viewport_rect().center())
                        x, y = int(point.x()), int(point.y())
                        expected = ((tiff[y, x:x + 2].astype(np.uint32) + 128) // 257).tolist()
                        self.assertNotEqual(expected[0], expected[1])
                        drawn = canvas.grab().toImage()
                        origin = canvas.display_rect().topLeft()
                        left, top = round(origin.x() * dpr), round(origin.y() * dpr)
                        for index, rgb in enumerate(expected):
                            pixel = drawn.pixelColor(left + x + index, top + y)
                            self.assertEqual(list(pixel.getRgb()[:3]), rgb)

                    assert_native_pixels()
                    saved = root / "detail.meteorqt"
                    with patch.object(QFileDialog, "getSaveFileName", return_value=(str(saved), "")):
                        click(window.save_button)
                    window.darkroom.inspector.ensureWidgetVisible(panel.choose_sources)
                    with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(photo)], "")):
                        click(panel.choose_sources)
                    self.assertTrue(window.load_project(saved))
                    self.assertFalse(panel.prepared_current)
                    wait_for(lambda: window.darkroom._shown_path == str(photo)
                             and canvas.image_size == (width, height), "saved TIFF proxy")
                    shortcut(canvas, Qt.Key.Key_1, CTRL)
                    wait_for(lambda: canvas.native_detail_rect, "saved TIFF native ROI")
                    assert_native_pixels()
                    self.assertEqual(prepare.call_count, 1)
                    del tiff
                    self.assertEqual(snapshots((photo, project)), before)
            finally:
                window.darkroom._jobs.waitForDone()
                window.dirty = False
                window._autosave.stop()
                window.close()
                window.deleteLater()
                app.processEvents()


if __name__ == "__main__":
    unittest.main()
