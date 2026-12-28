"""Drive the released entry point and the Qt controls with a private test profile.

Run with ``python -m studio_qt.tests.test_m1_acceptance``. Set
``METEOR_QT_ACCEPTANCE_RAW`` to the directory of DSC04026–DSC04028 for the
photographic scenario, and ``METEOR_QT_ACCEPTANCE_EVIDENCE`` to save evidence.
"""
from __future__ import annotations

import json
import os
import runpy
import sys
import tempfile
import time
import traceback
import unittest
from pathlib import Path
from unittest.mock import patch

from studio_qt.tests.acceptance_fixtures import (
    isolate_environment, old_autosave_files, real_fixture, snapshots, synthetic_fixture,
)


ROOT = Path(__file__).resolve().parents[2]


class M1Acceptance(unittest.TestCase):
    def test_workbench(self):
        old_files = old_autosave_files()
        original_folder = os.environ.get("METEOR_QT_ACCEPTANCE_RAW")
        evidence = os.environ.get("METEOR_QT_ACCEPTANCE_EVIDENCE")
        native_captures = bool(evidence)
        reports = {"checks": [], "screenshots": []}

        with tempfile.TemporaryDirectory(prefix="meteor-qt-acceptance-", ignore_cleanup_errors=True) as name, patch.dict(os.environ):
            private = Path(name)
            artifact_root = Path(evidence).resolve() if evidence else private / "evidence"
            artifact_root.mkdir(parents=True, exist_ok=True)
            report_file = artifact_root / "acceptance-results.json"

            def flush():
                report_file.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")

            selected_originals = tuple(
                Path(original_folder) / f"DSC{frame:05}.ARW" for frame in range(4026, 4029)
            ) if original_folder else ()
            original_baseline = snapshots(old_files + selected_originals)
            reports["protected_before"] = original_baseline
            qt_sources = [ROOT / "run_studio_qt.py", *sorted(
                path for path in (ROOT / "studio_qt").rglob("*.py") if "tests" not in path.relative_to(ROOT).parts
            )]
            reports["qt_source_files"] = snapshots(qt_sources)
            isolate_environment(private / "profile")
            if not native_captures:
                os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

            fixture = real_fixture(private / "images", Path(original_folder)) if original_folder else (
                synthetic_fixture(private / "images")
            )
            chosen_inputs = fixture.sources + (fixture.base,) + fixture.raw_copies
            isolated_before = snapshots(chosen_inputs)
            reports["fixture"] = {
                "kind": "real unaltered trail, decoded and resized RAW16 copies" if original_folder else "synthetic",
                "sources": [path.name for path in fixture.sources],
                "clean_base": fixture.base.name,
            }
            if sys.platform == "win32":
                import ctypes
                # Conda's ICU 68 DLLs have versioned symbols. Qt expects Windows' ICU exports.
                ctypes.WinDLL("icuuc.dll", winmode=0x800)
                ctypes.WinDLL("icuin.dll", winmode=0x800)

            from PySide6.QtCore import QCoreApplication, QEvent, QSettings, Qt, QTimer
            from PySide6.QtWidgets import QApplication, QMainWindow

            QSettings.setDefaultFormat(QSettings.Format.IniFormat)
            QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(private / "profile"))
            QApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs)
            default_exec = QApplication.exec
            failures = []

            def run_on_shown_window():
                app = QApplication.instance()
                window = None
                try:
                    window = next(
                        window for window in app.topLevelWidgets()
                        if isinstance(window, QMainWindow) and window.isVisible()
                        and hasattr(window, "screening") and hasattr(window, "composite")
                    )
                    self.exercise(window, fixture, private, artifact_root, reports, flush)
                except BaseException:
                    failures.append(traceback.format_exc())
                    reports["error"] = failures[-1]
                finally:
                    flush()
                    if window is not None:
                        window.screening.shutdown()
                        window.composite.shutdown()
                        window.deleteLater()
                        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
                    app.exit(bool(failures))

            def drive_real_entry():
                QTimer.singleShot(80, run_on_shown_window)
                return default_exec()

            try:
                with patch.object(QApplication, "exec", staticmethod(drive_real_entry)), patch.object(
                    sys, "argv", [str(ROOT / "run_studio_qt.py")]
                ):
                    try:
                        runpy.run_path(str(ROOT / "run_studio_qt.py"), run_name="__main__")
                    except SystemExit as exit_status:
                        if exit_status.code and not failures:
                            raise
            finally:
                protected_after = snapshots(old_files + selected_originals)
                isolated_after = snapshots(chosen_inputs)
                unchanged = original_baseline == protected_after and isolated_before == isolated_after
                reports["protected_after"] = protected_after
                reports["isolated_inputs_unchanged"] = isolated_before == isolated_after
                reports["protected_files_unchanged"] = original_baseline == protected_after
                reports["qt_source_files_unchanged"] = reports["qt_source_files"] == snapshots(qt_sources)
                flush()
                self.assertTrue(unchanged, "An autosave, source original or isolated input changed")
                self.assertTrue(reports["qt_source_files_unchanged"], "Qt sources changed during acceptance")
            self.assertFalse(failures, "\n".join(failures))

    def exercise(self, window, fixture, private, artifact_root, reports, flush):
        from PySide6.QtCore import QPointF, Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QScrollArea
        from studio_qt.tests.acceptance_driver import (
            CTRL, SHIFT, button, click, drag, image_position, pick_path, screenshot, select_list_row,
            shortcut, wait_for, wheel,
        )

        def record(check, value=True):
            reports["checks"].append({"check": check, "value": value})
            flush()

        def capture(widget, canvas, filename, limit=None):
            metadata = screenshot(widget, canvas, artifact_root / filename)
            reports["screenshots"].append(metadata)
            flush()
            if limit is not None:
                self.assertGreaterEqual(metadata["canvas_height_ratio"], limit, filename)

        screening = window.screening
        composite = window.composite
        canvas = screening.canvas
        window.resize(1280, 800)
        QTest.qWait(100)
        self.assertEqual((window.width(), window.height()), (1280, 800))
        record("program entry displayed one real Qt main window")
        self.assertEqual(window.current_module, "home")
        self.assertFalse(window.filmstrip.isVisible())
        click(button(window, "筛片"))
        capture(window, screening.surface, "qt-screening-empty-1280x800.png", .65)
        for label in ("对齐", "暗房", "实拍视频", "延时视频"):
            click(button(window, label))
        click(button(window, "合成"))
        capture(window, composite.canvas, "qt-composite-empty-1280x800.png", .65)
        click(button(window, "筛片"))

        pick_path(lambda: click(button(screening, "importButton")), fixture.sources[0].parent)
        wait_for(lambda: len(screening.results) == 3 and canvas.image_size[0] > 0, "folder import with preview")
        record("native intake via real Qt directory chooser")
        review_fixture = os.environ.get("METEOR_QT_ACCEPTANCE_REVIEW_FIXTURE")
        if review_fixture:
            state = screening.dump_state()
            replayed = json.loads(Path(review_fixture).read_text(encoding="utf-8"))
            for item, source in zip(replayed, fixture.sources, strict=True):
                self.assertEqual(Path(item["path"]).name, source.name)
                item["path"] = str(source)
            screening.load_state({**state, "results": replayed, "analyzed": True})
            record("diagnostics replayed saved analysis; worker not tested in this run")
        else:
            started = time.monotonic()
            click(button(screening, "startAnalysis"))
            self.assertTrue(screening.analysis_running, "Analysis could not start")
            record("UI started the analysis worker")
            wait_for(lambda: not screening.analysis_running, "screening worker completion", seconds=180)
            self.assertTrue(screening.analyzed, screening.progress_label.text())
            record("analysis worker finished", round(time.monotonic() - started, 2))
        reports["analysis"] = [
            {"file": Path(r.path).name, "score": r.score, "candidates": len(r.candidates), "note": r.note}
            for r in screening.results
        ]
        record("three analysis results ready for review", reports["analysis"])

        first, target, last = screening.results
        self.assertEqual(Path(target.path).stem, fixture.target_stem)
        filmstrip = window.filmstrip.view
        select_list_row(filmstrip, 0)
        shortcut(canvas, Qt.Key.Key_P)
        self.assertEqual(screening.decisions.get(first.path), "accept")
        select_list_row(filmstrip, 2)
        shortcut(canvas, Qt.Key.Key_X)
        self.assertEqual(screening.decisions.get(last.path), "reject")
        shortcut(filmstrip, Qt.Key.Key_Left)
        self.assertEqual(screening.current_path, target.path)
        self.assertGreater(len(target.candidates), 0, str(reports["analysis"]))

        expected = fixture.meteor_normalized
        middle = tuple((a + b) / 2 for a, b in zip(*expected))

        def candidate_distance(candidate):
            x = (candidate.start[0] + candidate.end[0]) / (2 * target.analysis_width)
            y = (candidate.start[1] + candidate.end[1]) / (2 * target.analysis_height)
            return ((x - middle[0]) ** 2 + (y - middle[1]) ** 2) ** .5

        best = min(range(len(target.candidates)), key=lambda i: candidate_distance(target.candidates[i]))
        self.assertLess(candidate_distance(target.candidates[best]), .075)
        shortcut(canvas, Qt.Key.Key_P)
        self.assertFalse(any(candidate.label for candidate in screening.by_path[target.path].candidates))
        click(button(screening, "handoffButton"))
        wait_for(lambda: composite.isVisible() and not screening._handoff_running, "carry unconfirmed photo")
        self.assertCountEqual(composite.sources, [first.path, target.path])
        self.assertEqual(composite.layers, [])
        record("retaining a photo with a detected track did not confirm its candidate or create a layer")
        click(button(window, "筛片"))
        wait_for(lambda: screening.current_path == target.path, "return to previously selected screening frame")
        inspector = screening.right_panel.findChild(QScrollArea)
        inspector.ensureWidgetVisible(screening.candidate_list)
        select_list_row(screening.candidate_list, best)
        shortcut(screening.candidate_list, Qt.Key.Key_2)
        self.assertEqual(screening.by_path[target.path].candidates[best].label, "not_meteor")
        shortcut(screening.candidate_list, Qt.Key.Key_1)
        self.assertEqual(screening.by_path[target.path].candidates[best].label, "meteor")
        shortcut(canvas, Qt.Key.Key_P)
        record("P, X, ←, 2 and 1 through focused Qt widgets")

        original_zoom = canvas.zoom
        anchor = image_position(canvas, middle)
        before = canvas.image_point(QPointF(anchor))
        wheel(canvas, anchor)
        self.assertGreater(canvas.zoom, original_zoom)
        after = canvas.image_point(QPointF(anchor))
        self.assertLess((after - before).manhattanLength(), 1.2)
        zoomed = canvas.zoom
        manual_norm = ((middle[0] - .05, middle[1] + .06), (middle[0] + .01, middle[1] + .02))
        click(button(screening, "markMeteor"))
        click(canvas, point=image_position(canvas, manual_norm[0]))
        click(canvas, point=image_position(canvas, manual_norm[1]))
        edited = screening.by_path[target.path]
        manual = edited.candidates[-1]
        self.assertTrue(manual.manual and manual.label == "meteor")
        for actual, normalized in zip((manual.start, manual.end), manual_norm):
            self.assertAlmostEqual(actual[0] / edited.analysis_width, normalized[0], delta=.004)
            self.assertAlmostEqual(actual[1] / edited.analysis_height, normalized[1], delta=.004)
        self.assertEqual(canvas.zoom, zoomed)
        shortcut(canvas, Qt.Key.Key_Z, CTRL)
        self.assertFalse(any(candidate.manual for candidate in screening.by_path[target.path].candidates))
        shortcut(canvas, Qt.Key.Key_1, CTRL)
        self.assertAlmostEqual(canvas.zoom * canvas.devicePixelRatioF(), 1.0)
        self.assertTrue(window._metadata.text().startswith("100%"), window._metadata.text())
        shortcut(canvas, Qt.Key.Key_0, CTRL)
        self.assertAlmostEqual(canvas.zoom, original_zoom)
        QTest.keyPress(canvas, Qt.Key.Key_H)
        self.assertTrue(canvas._hide)
        QTest.keyRelease(canvas, Qt.Key.Key_H)
        self.assertFalse(canvas._hide)
        QTest.keyPress(canvas, Qt.Key.Key_Backslash)
        self.assertTrue(canvas._comparison)
        QTest.keyRelease(canvas, Qt.Key.Key_Backslash)
        self.assertFalse(canvas._comparison)
        record("mouse-anchored zoom, fit, 1:1, hold-to-hide and manual endpoints under zoom")
        capture(window, canvas, "qt-screening-loaded-1280x800.png", .65)

        quick_filter = screening.quick_filter
        rejected = quick_filter.findText("已排除")
        self.assertGreater(rejected, 0)
        shortcut(quick_filter, Qt.Key.Key_Home)
        for _ in range(rejected):
            QTest.keyClick(quick_filter, Qt.Key.Key_Down)
        self.assertEqual(quick_filter.currentText(), "已排除")
        self.assertEqual([item.path for item in screening._visible], [last.path])
        self.assertCountEqual([item.path for item in screening._kept], [first.path, target.path])
        record("photo filter changes only the displayed photo set")
        shortcut(quick_filter, Qt.Key.Key_Home)
        self.assertEqual(quick_filter.currentText(), "全部")
        select_list_row(filmstrip, 1)
        wait_for(lambda: screening.current_path == target.path, "main selected after clearing filter")
        click(button(screening, "handoffButton"))
        wait_for(lambda: composite.isVisible() and not screening._handoff_running, "one-click handoff", seconds=30)
        self.exercise_composite(window, fixture, private, capture, record)
        if fixture.raw_copies:
            click(button(window, "筛片"))
            pick_path(lambda: click(button(screening, "changeScreeningFolder")), fixture.raw_copies[0].parent)
            wait_for(lambda: len(screening.results) == 3 and all(r.path.endswith(".ARW") for r in screening.results)
                     and canvas.image_size[0] >= 7000, "genuine RAW import and full-pixel preview", seconds=45)
            self.assertCountEqual(list(fixture.raw_copies[0].parent.iterdir()), fixture.raw_copies)
            record("three genuine ARW copies imported and decoded with no source sidecars", list(canvas.image_size))

    def exercise_composite(self, window, fixture, private, capture, record):
        from PySide6.QtCore import QPoint, QPointF, Qt
        from PySide6.QtTest import QTest
        from studio_qt.tests.acceptance_driver import (
            ALT, CTRL, SHIFT, button, click, drag, hover, image_position, pick_path, select_list_row,
            shortcut, wait_for,
        )

        module = window.composite
        canvas = module.canvas
        self.assertCountEqual(module.sources, [str(path) for path in fixture.sources[:2]])
        self.assertEqual(len(module.layers), 1)
        self.assertEqual(Path(module.layers[0].source).stem, fixture.target_stem)
        self.assertFalse(module.base_paths)
        record("one-click handoff retained both chosen photos and imported only the confirmed track")

        pick_path(lambda: click(button(module, "compositeChooseBase")), fixture.base)
        wait_for(lambda: module.preview is not None and canvas.image_size[0] > 0, "base and blend preview")
        capture(window, canvas, "qt-composite-blend-1280x800.png", .65)
        photo_paths = module.sources
        select_list_row(window.filmstrip.view, photo_paths.index(module.layers[0].source))
        click(button(module, "compositeViewMaterial"))
        self.assertEqual(Path(module.current_path).stem, fixture.target_stem)
        click(button(module, "compositeDetect"))
        wait_for(lambda: not module.detect_button.isEnabled() or module._detect_job is not None,
                 "composite detector began")
        wait_for(lambda: module.detect_button.isEnabled(), "composite detector completed", seconds=80)
        found = module.proposals.get(module.current_path, [])
        self.assertGreater(len(found), 0, "Single-frame analysis did not locate the visible meteor")
        record("composite auto-detected candidate tracks using production worker", len(found))
        offered = [pair for pair in canvas._candidates
                   if canvas.viewport_rect().contains(canvas._candidate_chip(*pair[1][:2]))]
        self.assertTrue(offered, "Detection yielded no interactable on-canvas candidate")
        index, (left, right, _) = max(offered, key=lambda pair: (pair[1][1] - pair[1][0]).manhattanLength())
        chip = canvas._candidate_chip(left, right).toPoint()
        hover(canvas, chip)
        self.assertEqual(canvas._hover_candidate, index)
        click(canvas, point=chip)
        self.assertEqual(len(module.layers), 2)
        self.assertFalse(module.layers[-1].locked)
        shortcut(canvas, Qt.Key.Key_Z, CTRL)
        self.assertEqual(len(module.layers), 1)
        record("on-canvas candidate plus immediately created an editable mask and was undoable")

        # Create an independent mask on an otherwise empty patch solely for multi-layer controls.
        p0, p1, p2 = (.31, .24), (.38, .28), (.43, .32)
        shortcut(canvas, Qt.Key.Key_B)
        self.assertEqual(module.tool, "paint")
        drag(canvas, image_position(canvas, p0), image_position(canvas, p1))
        self.assertEqual(len(module.layers), 2)
        second_id = module.layers[-1].id

        def layer(key):
            return next(item for item in module.layers if item.id == key)

        old_stroke = layer(second_id).strokes[0]
        click(canvas, SHIFT, image_position(canvas, p2))
        self.assertGreaterEqual(len(layer(second_id).strokes), 2)
        self.assertEqual(layer(second_id).strokes[0].points, old_stroke.points)
        shortcut(canvas, Qt.Key.Key_E)
        drag(canvas, image_position(canvas, (.342, .250)), image_position(canvas, (.342, .272)))
        self.assertTrue(any(stroke.erase for stroke in layer(second_id).strokes))
        self.assertFalse(any(stroke.erase for stroke in module.layers[0].strokes))
        shortcut(canvas, Qt.Key.Key_B)
        before = len(layer(second_id).strokes)
        QTest.keyPress(canvas, Qt.Key.Key_Alt)
        drag(canvas, image_position(canvas, (.364, .255)), image_position(canvas, (.364, .278)), ALT)
        QTest.keyRelease(canvas, Qt.Key.Key_Alt)
        self.assertGreater(len(layer(second_id).strokes), before)
        self.assertTrue(layer(second_id).strokes[-1].erase)
        record("paint, Shift-connected union, eraser and transient Alt eraser")

        click(button(module, "compositeViewBlend"))
        select_list_row(module.layer_list, 0)
        main_id = module.layers[0].id
        self.assertEqual(len(module.layer_list.selectedItems()), 1)
        if layer(main_id).locked:
            controls = module.layer_list.itemWidget(module.layer_list.item(0))
            click(button(controls, "compositeLayer_locked"))
            self.assertFalse(layer(main_id).locked)
        brightness = module.fields["brightness_override"][0]
        before = layer(second_id).primary.brightness_override
        box_updates = []
        module.roiUpdated.connect(box_updates.append)
        shortcut(brightness, Qt.Key.Key_Right)
        first_value = layer(main_id).primary.brightness_override
        self.assertIsNotNone(first_value)
        self.assertEqual(layer(second_id).primary.brightness_override, before)
        select_list_row(module.layer_list, 1, CTRL)
        self.assertEqual(len(module.layer_list.selectedItems()), 2)
        self.assertIn("批量", module.selection_text.text())
        shortcut(brightness, Qt.Key.Key_PageUp)
        self.assertEqual(layer(main_id).primary.brightness_override, layer(second_id).primary.brightness_override)
        self.assertNotEqual(layer(main_id).primary.brightness_override, first_value)
        capture(window, canvas, "qt-composite-layers-multi-1280x800.png", .65)
        record("single and Ctrl multi-selection edit only the corresponding brightness values")

        select_list_row(module.layer_list, 0)
        shortcut(canvas, Qt.Key.Key_V)
        points = layer(main_id).primary.points
        move_position = tuple((points[0][axis] + points[-1][axis]) * .5 for axis in (0, 1))
        origin = image_position(canvas, move_position)
        preview_before = module._preview_frame.copy()
        start = (layer(main_id).primary.offset_x, layer(main_id).primary.offset_y)
        scale_before = (layer(main_id).primary.length_scale, layer(main_id).primary.width_scale)
        box_updates.clear()
        drag(canvas, origin, origin + QPoint(-38, 22))
        moved = (layer(main_id).primary.offset_x, layer(main_id).primary.offset_y)
        self.assertEqual((layer(main_id).primary.length_scale, layer(main_id).primary.width_scale), scale_before)
        self.assertLess(moved[0], start[0])
        self.assertGreater(moved[1], start[1])
        after_release = len(box_updates)
        QTest.qWait(1450)
        self.assertTrue(box_updates, "No local pixel update recorded after moving the marked meteor")
        self.assertEqual(len(box_updates), after_release, "Delayed preview work after drag settled")
        width, height = canvas.image_size
        areas = [(x1 - x0) * (y1 - y0) / (width * height) for x0, y0, x1, y1 in box_updates]
        record("movement and delayed local ROI notifications", {"boxes": list(box_updates), "fractions": areas})
        self.assertLess(max(areas), .2, f"Move recomputed broad regions: {box_updates}; image {width}×{height}")
        shortcut(canvas, Qt.Key.Key_Z, CTRL)
        self.assertEqual((layer(main_id).primary.offset_x, layer(main_id).primary.offset_y), start)
        shortcut(canvas, Qt.Key.Key_Z, CTRL | SHIFT)
        self.assertEqual((layer(main_id).primary.offset_x, layer(main_id).primary.offset_y), moved)
        QTest.qWait(300)
        self.assertNotEqual(preview_before, module._preview_frame)
        record("Ctrl+Z/Ctrl+Shift+Z restored and reapplied the visible move")

        # Rotation and longitudinal resizing use the visible on-canvas transform handles.
        def handle(name):
            point = canvas._frame[name]
            coord = point if isinstance(point, QPointF) else QPointF(*point)
            return canvas.widget_point(coord).toPoint()

        rotation = layer(main_id).primary.rotation
        rotate_handle = handle("rotate")
        drag(canvas, rotate_handle, rotate_handle + QPoint(26, 4))
        self.assertNotEqual(layer(main_id).primary.rotation, rotation)
        length = layer(main_id).primary.length_scale
        right = handle("right")
        left = handle("left")
        drag(canvas, right, right + (right - left) * .22)
        self.assertNotEqual(layer(main_id).primary.length_scale, length)
        record("direct canvas rotation and end-handle stretching")
        shortcut(canvas, Qt.Key.Key_Z, CTRL)
        shortcut(canvas, Qt.Key.Key_Z, CTRL)

        window.resize(1050, 670)
        QTest.qWait(120)
        self.assertEqual((window.width(), window.height()), (1050, 670))
        capture(window, canvas, "qt-minimum-1050x670.png", .58)
        window.resize(1280, 800)
        QTest.qWait(80)
        saved_project = private / "acceptance.meteorqt"
        original_state = json.loads(json.dumps(module.dump_state()))
        pick_path(lambda: shortcut(canvas, Qt.Key.Key_S, CTRL), saved_project)
        wait_for(saved_project.is_file, "project save via Ctrl+S and Qt file chooser")
        pick_path(lambda: shortcut(canvas, Qt.Key.Key_O, CTRL), saved_project)
        wait_for(lambda: window.project_path == saved_project and module.preview is not None,
                 "project reopen and regenerated blend preview")
        restored_state = json.loads(json.dumps(module.dump_state()))
        for field in ("layers", "sources", "base_paths", "mode"):
            self.assertEqual(restored_state[field], original_state[field])
        record("saved and reopened the independent Qt project with decisions, masks and transformations")
        self.exercise_export(window, fixture, private, capture, record)

    def exercise_export(self, window, fixture, private, capture, record):
        import numpy as np
        import tifffile
        from PIL import Image
        from PySide6.QtCore import QPoint, Qt
        from studio_qt.dialogs.export_dialog import ExportDialog
        from studio_qt.tests.acceptance_driver import CTRL, SHIFT, button, click, pick_path, shortcut, wait_for

        output_parent = private / "exports"
        output_parent.mkdir()
        shortcut(window.composite.canvas, Qt.Key.Key_E, CTRL | SHIFT)
        dialog = wait_for(lambda: next((d for d in window.findChildren(ExportDialog) if d.isVisible()), None),
                          "unified export dialog")
        self.assertFalse(dialog.isModal())
        for option in (dialog.jpg, dialog.annotated, dialog.tiff):
            if not option.isChecked():
                click(option, point=QPoint(7, option.height() // 2))
            self.assertTrue(option.isChecked(), option.text())
        pick_path(lambda: click(dialog.choose_button), output_parent)
        self.assertEqual(Path(dialog.destination.text()).resolve(), output_parent.resolve())
        capture(dialog, None, "qt-export-dialog.png")
        click(dialog.start_button)
        wait_for(lambda: not dialog.running, "export worker completion", seconds=120)
        self.assertIsNotNone(dialog.result_path, dialog.status_text.text())
        self.assertTrue(button(dialog, "打开结果文件夹").isEnabled())

        files = {"JPG": [], "annotated": [], "TIFF": []}
        for path in dialog.result_path.rglob("*"):
            if path.suffix.lower() in {".tif", ".tiff"}:
                files["TIFF"].append(path)
            if path.suffix.lower() in {".jpg", ".jpeg"}:
                files["annotated" if "来源标注" in path.stem else "JPG"].append(path)
        self.assertEqual({key: len(paths) for key, paths in files.items()}, {"JPG": 1, "annotated": 1, "TIFF": 1})
        self.assertNotIn(dialog.result_path, (fixture.base.parent, fixture.sources[0].parent, output_parent))
        self.assertEqual(len(list(output_parent.iterdir())), 1)
        result = tifffile.imread(files["TIFF"][0])
        base = tifffile.imread(fixture.base)
        with Image.open(files["JPG"][0]) as image:
            jpg = np.array(image.convert("RGB"))
        with Image.open(files["annotated"][0]) as image:
            annotated = np.array(image.convert("RGB"))
        self.assertEqual(result.dtype, np.uint16)
        self.assertGreater(int(np.unique(result[::5, ::5]).size), 256)
        self.assertEqual(result.shape, base.shape)
        self.assertEqual(jpg.shape, annotated.shape)
        self.assertEqual(jpg.shape, result.shape)
        output_change = np.abs(result.astype(np.int32) - base)
        changed = np.count_nonzero(output_change.max(axis=2) > 250)
        self.assertGreater(changed, 30)
        self.assertLess(changed, output_change.shape[0] * output_change.shape[1] // 8)
        annotated_delta = np.abs(annotated.astype(np.int32) - jpg).max(axis=2)
        self.assertGreater(np.count_nonzero(annotated_delta > 45), 30)
        comparison = np.abs(jpg.astype(np.float32) - result.astype(np.float32) * (255 / 65535))
        self.assertLess(float(np.quantile(comparison, .90)), 12)
        record("actual JPEG, source annotation and 16-bit TIFF outputs", {
            "files": {key: [str(path.relative_to(output_parent)) for path in paths] for key, paths in files.items()},
            "shape": list(result.shape), "dtype": str(result.dtype),
            "changed_TIFF_pixels_over_250": int(changed),
            "annotation_pixels_over_45": int(np.count_nonzero(annotated_delta > 45)),
            "unmarked_JPG_vs_TIFF_p90": float(np.quantile(comparison, .90)),
        })


if __name__ == "__main__":
    unittest.main(verbosity=2)
