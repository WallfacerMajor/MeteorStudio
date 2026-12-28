"""Qt interactions for dependency recovery and optional-input routes."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from PySide6.QtCore import QThreadPool, Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QFileDialog, QPushButton

from software_registry import SoftwareRegistry
from studio_qt.app import MainWindow
from studio_qt.tests.acceptance_driver import click, wait_for
from studio_qt.tests.acceptance_fixtures import isolate_environment


class _ComponentFixture(SoftwareRegistry):
    def program_path(self, key, directory=None):
        name = self.specs[key].executables[0]
        suffix = ".exe" if os.name == "nt" else ""
        return (directory or self.path.parent / "install") / (name + suffix)

    def _candidates(self, spec):
        return ((self.program_path(spec.key), "common"),)


def _write_program_fixture(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        path.write_bytes(b"MZ" + bytes(58) + (64).to_bytes(4, "little") + b"PE\0\0")
    else:
        path.write_bytes(b"#!/bin/sh\nexit 0\n")
        path.chmod(0o700)


class ComponentsDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True)))
        isolate_environment(self.root / "profile")
        os.environ["STARNET2_CLI"] = str(self.root / "missing" / "starnet2")
        self.registry = _ComponentFixture()
        self.window = MainWindow(registry=self.registry, restore_autosave=False)
        self.window.show()
        self.addCleanup(self._close)

    def _close(self):
        if self.window._settings_dialog:
            self.window._settings_dialog.close()
        self.window.dirty = False
        self.window.close()
        pools = self.window.findChildren(QThreadPool)
        wait_for(lambda: all(pool.activeThreadCount() == 0 for pool in pools),
                 "finish this window's background previews and component discovery", 30)
        self.window.deleteLater()
        self.app.processEvents()

    def _components(self):
        click(self.window.home.findChild(QPushButton, "homeComponents"))
        dialog = self.window._settings_dialog
        wait_for(dialog.check.isEnabled, "component discovery")
        return dialog

    def test_install_and_manual_path_recovery(self):
        dialog = self._components()
        _, badge, _ = dialog.rows["siril"]
        self.assertEqual(badge.text(), "需安装")
        self.assertTrue(dialog.download_buttons["siril"].isVisible())
        self.assertFalse(dialog.fields["siril"].isVisible())
        executable = self.registry.program_path("siril")
        _write_program_fixture(executable)
        self.app.applicationStateChanged.emit(Qt.ApplicationState.ApplicationActive)
        wait_for(lambda: badge.text() == "已找到", "new installation discovered")
        self.assertFalse(dialog.download_buttons["siril"].isVisible())

        dialog.scroll.ensureWidgetVisible(dialog.advanced)
        click(dialog.advanced)
        custom_path = self.registry.program_path("siril", self.root / "程序")
        _write_program_fixture(custom_path)
        dialog.fields["siril"].setText(str(custom_path))
        save = dialog.findChild(QPushButton, "componentSavePaths")
        dialog.scroll.ensureWidgetVisible(save)
        click(save)
        wait_for(dialog.check.isEnabled, "manual path refresh")
        self.assertEqual(SoftwareRegistry(self.registry.path).resolve("siril"), custom_path)
        custom_path.unlink()
        click(dialog.redetect)
        wait_for(lambda: badge.text() == "需检查", "missing manual path visible")
        self.assertTrue(dialog.download_buttons["siril"].isVisible())
        automatic = dialog.findChild(QPushButton, "componentAuto_siril")
        dialog.scroll.ensureWidgetVisible(automatic)
        click(automatic)
        self.assertEqual(dialog.fields["siril"].text(), "")
        dialog.scroll.ensureWidgetVisible(save)
        click(save)
        wait_for(lambda: badge.text() == "已找到", "automatic detection restored")
        self.assertEqual(self.registry.resolve("siril"), executable)

    def test_diagnostic_feedback_survives_file_picker_activation(self):
        from PySide6.QtTest import QTest

        dialog = self._components()

        def activate():
            self.app.applicationStateChanged.emit(Qt.ApplicationState.ApplicationActive)

        def choose(path):
            def picker(*_args):
                activate()
                self.assertTrue(dialog.check.isEnabled())
                return path, ""

            with patch.object(QFileDialog, "getSaveFileName", side_effect=picker):
                click(dialog.report)
            activate()
            wait_for(dialog.check.isEnabled, "return to component dialog")
            QTest.qWait(350)

        path = self.root / "diagnostic.json"
        choose(str(path))
        self.assertEqual(dialog.status.text(), "已保存组件诊断。")
        self.assertTrue(path.is_file())
        choose("")
        self.assertEqual(dialog.status.text(), "已保存组件诊断。")
        choose(str(self.root / "不存在的目录" / "diagnostic.json"))
        self.assertTrue(dialog.status.text().startswith("无法保存诊断"))

    def _fixture_photos(self):
        images = []
        for index in range(2):
            photo = self.root / f"照片{index}.png"
            image = QImage(96, 72, QImage.Format.Format_RGB888)
            image.fill(Qt.GlobalColor.darkBlue)
            self.assertTrue(image.save(str(photo)))
            images.append(photo)
        return images

    def test_existing_pts_only_requires_siril(self):
        images = self._fixture_photos()
        groups = [{"size": [96, 72], "images": [{"filename": str(path)}]} for path in images]
        payload = {"project": {"imagegroups": groups, "controlpoints": []}}
        project = self.root / "已有.pts"
        project.write_text(json.dumps(payload), encoding="utf-8")
        initial = project.read_bytes()
        click(self.window.tabs["alignment"])
        alignment = self.window.alignment
        click(alignment._modes.button(1))
        alignment.import_paths([str(path) for path in images])
        click(alignment.group_button)
        dialog = self.window._settings_dialog
        self.assertTrue(dialog.isVisible())
        self.assertIn("Siril", dialog.context.text())
        self.assertIn("PTGui", dialog.context.text())
        self.assertIn("已有", dialog.context.text())
        self.assertEqual(alignment._group_images(), [str(path) for path in images])
        dialog.close()
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(project), "")):
            alignment.inspector.ensureWidgetVisible(alignment.choose_project)
            click(alignment.choose_project)
        self.assertEqual(alignment.project, str(project), self.window._module_status)
        self.assertTrue(alignment.group_button.isEnabled(), self.window._module_status)
        click(alignment.group_button)
        self.assertTrue(dialog.isVisible())
        self.assertEqual(dialog.context.text(), "为已有工程补配控制点需要 Siril。")
        self.assertEqual(project.read_bytes(), initial)

    def _star_pair(self):
        source = self.root / "带星.tif"
        starless = self.root / "无星.tif"
        base = np.full((72, 96, 3), 5400, dtype=np.uint16)
        y, x = np.ogrid[:72, :96]
        star = np.rint(36000 * np.exp(-((x - 40) ** 2 + (y - 32) ** 2) / 4)).astype(np.uint16)
        tifffile.imwrite(source, base + star[..., None], photometric="rgb")
        tifffile.imwrite(starless, base, photometric="rgb")
        return source, starless

    def test_darkroom_keeps_existing_starless_image_route(self):
        source, starless = self._star_pair()
        source_before = source.read_bytes()
        click(self.window.tabs["darkroom"])
        module = self.window.darkroom
        module.import_paths([str(source)])
        module.inspector.ensureWidgetVisible(module._headers[2])
        click(module._headers[2])
        module.inspector.ensureWidgetVisible(module.auto_starless)
        click(module.auto_starless)
        wait_for(lambda: module.starless.get(str(source)), "built-in automatic star separation")
        generated = tifffile.imread(module.starless[str(source)])
        self.assertEqual(generated.dtype, np.uint16)
        self.assertEqual(generated.shape, (72, 96, 3))
        self.assertLess(generated[32, 40, 0], tifffile.imread(source)[32, 40, 0])
        self.assertEqual(source.read_bytes(), source_before)
        self.assertIsNone(self.window._settings_dialog)
        self.assertEqual(module.current, str(source))
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(starless), "")):
            module.inspector.ensureWidgetVisible(module.starless_button)
            click(module.starless_button)
        self.assertEqual(module.starless[str(source)], str(starless))
        self.assertTrue(module.can_export())
        self.assertIsNone(self.window._settings_dialog)

    def test_winter_export_and_existing_result_without_components(self):
        source, starless = self._star_pair()
        click(self.window.home.findChild(QPushButton, "workflow_winter"))
        module = self.window.darkroom
        winter = module.winter
        winter.import_paths([str(source)])
        inputs = [path.read_bytes() for path in (source, starless)]
        click(self.window.export_button)
        automatic = self.window._export_dialog
        self.assertTrue(automatic.isVisible())
        self.assertFalse(automatic.snapshot["state"]["starless"])
        self.assertIsNone(automatic.snapshot["starnet"])
        self.assertEqual(winter.sources, [str(source)])
        self.assertIsNone(self.window._settings_dialog)
        automatic.destination.setText(str(self.root / "自动数学去星"))
        automatic.open_after_export.setChecked(False)
        click(automatic.start_button)
        wait_for(lambda: not automatic.running, "winter automatic math TIFF export", 30)
        self.assertIsNotNone(automatic.result_path, automatic.status_text.text())
        math_output = automatic.result_path
        math_record = json.loads((math_output / "winter_milky_way.json").read_text(encoding="utf-8"))
        self.assertEqual(math_record["quick_develop"]["starless_method"], "math")
        math_pixels = tifffile.imread(math_record["quick_develop"]["starless"])
        self.assertEqual(math_pixels.dtype, np.uint16)
        self.assertLess(math_pixels[32, 40, 0], tifffile.imread(source)[32, 40, 0])
        self.assertEqual(tifffile.imread(math_output / "result.tif").dtype, np.uint16)
        automatic.close()

        chooser = winter.findChild(QPushButton, "winterChooseStarless")
        module.inspector.ensureWidgetVisible(chooser)
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(starless), "")):
            click(chooser)
        click(self.window.export_button)
        export = self.window._export_dialog
        self.assertTrue(export.isVisible())
        self.assertEqual(export.snapshot["state"]["starless"], str(starless))
        self.assertIsNone(export.snapshot["siril"])
        self.assertIsNone(export.snapshot["starnet"])
        self.assertIsNone(self.window._settings_dialog)
        export.destination.setText(str(self.root / "已保存的结果"))
        export.open_after_export.setChecked(False)
        click(export.start_button)
        wait_for(lambda: not export.running, "冬季银河 paired TIFF export", 30)
        self.assertIsNotNone(export.result_path, export.status_text.text())
        paired_record = json.loads((export.result_path / "winter_milky_way.json").read_text(encoding="utf-8"))
        self.assertEqual(paired_record["quick_develop"]["starless_method"], "pair")
        self.assertEqual(Path(paired_record["quick_develop"]["starless"]), starless)
        result_image = export.result_path / "result.tif"
        pixels = tifffile.imread(result_image)
        self.assertEqual(pixels.shape, (72, 96, 3))
        self.assertEqual(pixels.dtype, np.uint16)
        self.assertEqual([path.read_bytes() for path in (source, starless)], inputs)
        export.close()
        with patch("studio_qt.modules.darkroom_winter.show_folder") as open_result:
            click(winter.open_file)
            open_result.assert_called_once_with(str(result_image))
        self.assertIsNone(self.window._settings_dialog)
