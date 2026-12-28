"""Native Qt darkroom and export handoff regression on isolated real photos."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from studio_qt.tests.acceptance_fixtures import isolate_environment, real_fixture, snapshots, synthetic_fixture


def run(root, evidence, raw_folder=None):
    isolate_environment(root)
    import numpy as np
    import tifffile
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionSlider

    from studio_qt.app import MainWindow
    from studio_qt.tests.acceptance_driver import (button, click, drag, image_position, screenshot,
                                                    select_list_row, wait_for)

    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    window = MainWindow(autosave_path=root / "设置" / "recovery.meteorqt", restore_autosave=False)
    window.show()
    report = {}
    fixture = real_fixture(root / "fixture", raw_folder) if raw_folder else synthetic_fixture(root / "fixture")
    originals = (*fixture.originals, *fixture.sources, *fixture.raw_copies, fixture.base)
    before = snapshots(originals)
    window.settings.setValue("exportDirectory", str(root / "结果"))
    darkroom = window.darkroom
    canvas = darkroom.canvas
    left = Qt.MouseButton.LeftButton
    mods = Qt.KeyboardModifier.NoModifier

    def settle(path, mode):
        wait_for(lambda: darkroom._shown_path == str(path) and darkroom._live is not None and
                 darkroom._live.key[1] == mode and darkroom._live.key[0] == str(path), "darkroom preview", 40)

    def slide(key, distance):
        slider = darkroom._sliders[key][0]
        option = QStyleOptionSlider()
        slider.initStyleOption(option)
        center = slider.style().subControlRect(QStyle.ComplexControl.CC_Slider, option,
                                               QStyle.SubControl.SC_SliderHandle, slider).center()
        end = QPoint(max(8, min(slider.width() - 8, center.x() + distance)), center.y())
        QTest.mousePress(slider, left, mods, center)
        cached = int(canvas._image.cacheKey())
        history = len(darkroom._history)
        start = perf_counter()
        QTest.mouseMove(slider, end)
        milliseconds = (perf_counter() - start) * 1000
        assert int(canvas._image.cacheKey()) != cached and len(darkroom._history) == history
        QTest.mouseRelease(slider, left, mods, end)
        assert len(darkroom._history) == history + 1
        return round(milliseconds, 2)

    def export(trigger, options=None):
        click(trigger)
        dialog = window._export_dialog
        if options:
            for key, enabled in options.items():
                control = dialog.output_checks[key]
                if control.isChecked() != enabled:
                    QTest.mouseClick(control, left, mods, QPoint(8, control.height() // 2))
        dialog.open_after_export.setChecked(False)
        click(dialog.start_button)
        wait_for(lambda: dialog.result_path, "real TIFF/JPG export", 90)
        return dialog

    try:
        click(window.tabs["darkroom"])
        darkroom.import_paths(fixture.sources)
        settle(fixture.sources[0], 0)
        before_view = canvas.display_rect()
        report["white_drag_ms"] = slide("warmth", 55)
        first = darkroom.white["warmth"]
        QTest.qWait(1300)
        assert canvas.display_rect() == before_view
        select_list_row(window.filmstrip.view, 1)
        settle(fixture.sources[1], 0)
        assert darkroom._sliders["warmth"][0].value() == 0
        report["second_white_drag_ms"] = slide("tint", -45)
        second = darkroom.white["tint"]
        select_list_row(window.filmstrip.view, 0)
        settle(fixture.sources[0], 0)
        assert darkroom._sliders["warmth"][0].value() == first and darkroom.white.get("tint", 0) == 0
        click(darkroom.sync_button)
        assert darkroom.photo_settings[str(fixture.sources[1])]["white"]["warmth"] == first
        click(window.undo_button)
        assert darkroom.photo_settings[str(fixture.sources[1])]["white"]["tint"] == second
        click(window.redo_button)
        assert darkroom.photo_settings[str(fixture.sources[1])]["white"]["warmth"] == first

        click(darkroom._headers[1])
        wait_for(lambda: canvas._guides[0] is not None, "light-pollution guide")
        click(button(window, "高级 · 校正范围"))
        darkroom.inspector.ensureWidgetVisible(darkroom.protect_button)
        click(darkroom.protect_button)
        drag(canvas, image_position(canvas, (.75, .52)), image_position(canvas, (.91, .65)))
        assert len(canvas._guides[1]) == len(darkroom.pollution["protected"]) == 1
        QTest.keyPress(canvas, Qt.Key.Key_H)
        assert canvas._hide
        QTest.keyRelease(canvas, Qt.Key.Key_H)
        QTest.keyPress(canvas, Qt.Key.Key_Backslash)
        assert canvas._comparison
        QTest.keyRelease(canvas, Qt.Key.Key_Backslash)
        assert not canvas._hide and not canvas._comparison

        wait_for(lambda: (darkroom._live and darkroom._live.key == darkroom._live_key()) or
                 "无法生成调整预览" in window._status_text.text(), "gradient model", 40)
        if darkroom._live and darkroom._live.key == darkroom._live_key():
            report["pollution_drag_ms"] = slide("strength", -34)
        else:
            report["real_gradient_status"] = window._status_text.text()
        click(darkroom.split)
        view = canvas.display_rect()
        handle = canvas._split_rect().center().toPoint()
        drag(canvas, handle, handle + QPoint(115, 0))
        assert canvas._split_fraction > .6 and canvas.display_rect() == view
        report["guides"] = screenshot(window, canvas, evidence / "draft-dark-guides.png")

        click(darkroom._headers[2])
        window.registry.paths["starnet"] = str(root / "missing.exe")
        os.environ["STARNET2_CLI"] = str(root / "missing.exe")
        darkroom.inspector.ensureWidgetVisible(darkroom.auto_starless)
        click(darkroom.auto_starless)
        wait_for(lambda: darkroom.starless.get(darkroom.current), "built-in star separation", 60)
        assert window._settings_dialog is None
        settle(fixture.sources[0], 2)
        report["math_separation"] = screenshot(window, canvas, evidence / "draft-dark-starless.png")
        starless = Path(darkroom.starless[darkroom.current])
        assert starless.is_relative_to(window.work_cache()) and starless.is_file()
        with tifffile.TiffFile(starless) as tif:
            assert tif.pages[0].dtype == np.uint16
        report["star_drag_ms"] = slide("amount", 36)
        result = export(darkroom.export_button)
        reduced = next(result.result_path.glob("*_reduced_*.tif"))
        assert tifffile.imread(reduced).dtype == np.uint16
        assert not np.array_equal(tifffile.imread(reduced), tifffile.imread(fixture.sources[0]))
        result.close()

        composite = window.composite
        click(window.tabs["composite"])
        shape = tifffile.imread(fixture.sources[1]).shape
        points = [value * scale for point in fixture.meteor_normalized for value, scale in zip(point, shape[1::-1])]
        composite.import_screening([{"path": str(fixture.sources[1]), "tracks": [points]}])
        composite.set_base_paths([fixture.base])
        result = export(window.export_button, {"tiff": True})
        assert result.finish_paths[0].suffix.lower() in {".tif", ".tiff"}
        finished = result.finish_paths[0]
        click(result.send_darkroom)
        assert window.current_module == "darkroom" and darkroom.current == str(finished)
        settle(finished, 0)
        slide("warmth", 50)
        window.resize(1050, 670)
        report["footer"] = screenshot(window, canvas, evidence / "draft-dark-footer.png")
        assert report["footer"]["canvas_height_ratio"] >= .55
        assert all(action.isVisible() and not action.visibleRegion().isEmpty() for action in
                   (darkroom.handoff_button, darkroom.export_button))
        click(darkroom.handoff_button)
        wait_for(lambda: window.current_module == "composite", "darkroom TIFF set as clean base", 90)
        base = Path(composite.base_paths[0])
        assert tifffile.imread(base).dtype == np.uint16
        assert np.any(tifffile.imread(base) != tifffile.imread(finished))

        jpeg = export(window.export_button, {"jpg": True, "tiff": False})
        assert jpeg.finish_paths[0].suffix.lower() == ".jpg"
        click(jpeg.send_darkroom)
        assert window.current_module == "darkroom" and Path(darkroom.current).suffix.lower() == ".jpg"
        QTest.qWait(850)
        assert window.autosave_path.is_file()
        assert before == snapshots(originals)
        report.update({"source_hashes_unchanged": True, "roundtrip_16bit": True,
                       "jpeg_fallback": True, "standalone_math_separation": True, "sync_undo_redo": True})
        return report
    finally:
        window.hide()
        window._autosave.stop()
        for module in window.modules.values():
            if hasattr(module, "shutdown"):
                module.shutdown()
        QApplication.processEvents()


class DarkroomWorkflowTests(unittest.TestCase):
    def test_photo_edits_math_star_separation_and_composite_handoff(self):
        with tempfile.TemporaryDirectory(prefix="qt-m3-darkroom-") as temporary, patch.dict(os.environ):
            directory = Path(temporary)
            evidence = directory / "evidence"
            evidence.mkdir()
            report = run(directory / "profile", evidence)
        self.assertTrue(report["source_hashes_unchanged"])
        self.assertTrue(report["roundtrip_16bit"])


if __name__ == "__main__":
    evidence = Path(os.environ.get("METEOR_M3_DARKROOM_EVIDENCE", "review-artifacts/qt-studio-m3-20261227")).resolve()
    evidence.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="qt-m3-darkroom-", dir=evidence) as temporary:
        report = run(Path(temporary), evidence, Path(sys.argv[1]) if len(sys.argv) > 1 else None)
    (evidence / "darkroom-implementation-test.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
