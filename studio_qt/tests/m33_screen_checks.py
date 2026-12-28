"""M3.3 screening pause, handoffs and real Qt input checks."""
from __future__ import annotations

import json
import os
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import get_ident
from time import perf_counter
from unittest.mock import patch

import numpy as np
from PIL import Image

from background_tasks import CancellationToken
from meteor_screening_core import ScreeningCandidate, ScreeningResult, ScreeningSource, run_screening_analysis
from studio_qt.tests.acceptance_fixtures import isolate_environment, snapshots


def verify_raw_pause(root, files, decode):
    """Pause a RAW stream, then verify restored rows and actual decode calls."""
    baseline = snapshots(files)
    source = files[0].parent
    selected = tuple(ScreeningSource(path, path) for path in files)
    checkpoint = root / "review-checkpoint.json"

    def run(pause_after=None):
        token = CancellationToken("m33-screen", 1)
        events, first_pass, decoded = [], set(), set()

        def emit(event):
            events.append(event)
            if event[0] == "analysis_snapshot" and event[3] == "first_pass":
                first_pass.update(json.loads(row)["path"] for row in event[4])
                if pause_after and len(first_pass) >= pause_after:
                    token.pause_requested = True
                    token.cancel()

        def proxy(path, fallback):
            decoded.add(str(path))
            return decode(path, fallback)

        start = perf_counter()
        with patch.dict(os.environ, {"METEOR_DISABLE_PRETRAINED": "1"}), patch(
            "meteor_composer_core.detect_trails", return_value=([], 0),
        ):
            run_screening_analysis(source, 1, str(source), token, "快速预筛", checkpoint, emit, 16 << 20,
                                   selected_sources=selected, stream=True, proxy_reader=proxy)
        assert not [event for event in events if event[0] == "analysis_error"]
        return token, events, first_pass, decoded, round(perf_counter() - start, 3)

    paused, _, published, _, paused_seconds = run(pause_after=6)
    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert paused.pause_checkpoint_saved and saved["paused_by_user"]
    restored = {row["path"] for row in saved["results"]}
    assert published <= restored and 6 <= len(restored) < len(files)
    _, events, first_pass, decoded, resume_seconds = run()
    status = next(event[6] for event in events if event[0] == "analysis_finished")
    counters = status["incremental_cache"]
    assert counters["checkpoint_reused"] == len(restored)
    assert counters["first_pass_computed"] == len(files) - len(restored)
    assert first_pass == set(map(str, files))
    assert str(files[0]) not in decoded  # Outside all remaining dependency windows.
    assert snapshots(files) == baseline
    return {"frames": len(files), "restored": len(restored), "computed_after_resume": counters["first_pass_computed"],
            "proxy_reads_after_resume": len(decoded), "paused_seconds": paused_seconds, "resume_seconds": resume_seconds}


class ScreeningM33Checks(unittest.TestCase):
    def test_raw_stream_resumes_paused_checkpoint(self):
        with TemporaryDirectory(prefix="screen-m33-pause-") as temporary, patch.dict(os.environ):
            root = Path(temporary)
            isolate_environment(root / "profile")
            source = root / "input"
            source.mkdir()
            files = [source / f"DSC{i:05}.ARW" for i in range(18)]
            for number, path in enumerate(files):
                path.write_bytes(bytes([number]) * 512)
            verify_raw_pause(root, files, lambda path, _: np.full((48, 64, 3), files.index(path), np.uint8))

    def test_screening_qt_workflows(self):
        with TemporaryDirectory(prefix="screen-m33-ui-") as temporary, patch.dict(os.environ):
            root = Path(temporary)
            isolate_environment(root / "profile")
            os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
            from PySide6.QtCore import QPoint, Qt
            from PySide6.QtTest import QTest
            from PySide6.QtWidgets import QApplication
            from studio_qt.app import MainWindow
            from studio_qt.modules import screening_module
            from studio_qt.tests.acceptance_driver import click, hover, image_position, select_list_row, shortcut, wait_for

            app = QApplication.instance() or QApplication([])
            window = MainWindow(autosave_path=root / "autosave.meteorqt", restore_autosave=False, start_on_home=False)
            screen = window.screening
            window.resize(1050, 670)
            window.show()
            paths = load_screening_fixture(screen, root / "photos")
            originals = snapshots(paths)
            try:
                wait_for(lambda: screen.canvas.isVisible(), "first screening preview")
                self.assertIn("最高精度", screening_module.MODES)
                table = screen.photo_table

                def row(index, modifiers=Qt.KeyboardModifier.NoModifier):
                    item = table.topLevelItem(index)
                    table.scrollToItem(item)
                    click(table.viewport(), modifiers, table.visualItemRect(item).center())

                row(0)
                row(1, Qt.KeyboardModifier.ControlModifier)
                self.assertEqual(set(screen._table_selected_paths()), set(map(str, paths[:2])))
                shortcut(table, Qt.Key.Key_X)
                self.assertEqual([screen.decisions[str(path)] for path in paths[:2]], ["reject", "reject"])
                shortcut(table, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
                self.assertTrue(all(str(path) not in screen.decisions for path in paths[:2]))
                click(reveal(screen.auto_next), point=QPoint(8, screen.auto_next.height() // 2))
                self.assertTrue(screen.auto_next.isChecked())
                row(0)
                wait_for(lambda: screen._displayed_path == str(paths[0]), "first photo displayed")
                shortcut(screen.canvas, Qt.Key.Key_Z)
                self.assertTrue(screen.focus_candidate.isChecked())
                self.assertGreater(screen.canvas.zoom, .45)
                shortcut(screen.canvas, Qt.Key.Key_F)
                self.assertFalse(screen.focus_candidate.isChecked())
                shortcut(screen.canvas, Qt.Key.Key_1)
                self.assertEqual(screen.current_path, str(paths[0]))
                select_list_row(reveal(screen.candidate_list), 1)
                shortcut(screen.canvas, Qt.Key.Key_2)
                self.assertEqual(screen.current_path, str(paths[1]))
                wait_for(lambda: screen._displayed_path == str(paths[1]), "auto advanced photo")
                click(reveal(screen.manual_button))
                point, end = [image_position(screen.canvas, coord) for coord in ((.4, .4), (.6, .6))]
                click(screen.canvas, point=point)
                hover(screen.canvas, end)
                self.assertEqual(screen.canvas.manual_start, screen._start_point)
                self.assertGreater((screen.canvas.manual_end - screen.canvas.manual_start).manhattanLength(), 10)
                QTest.mouseClick(screen.canvas, Qt.MouseButton.RightButton, pos=end)
                self.assertIsNone(screen.canvas.manual_start)
                click(screen.canvas, point=point)
                shortcut(screen.canvas, Qt.Key.Key_Escape)
                self.assertIsNone(screen.canvas.manual_start)
                click(screen.canvas, point=point)
                click(screen.canvas, point=end)
                self.assertTrue(any(track.manual for track in screen.by_path[str(paths[1])].candidates))

                row(2)
                click(reveal(screen.mark_base))
                self.assertEqual(screen.clean_base, str(paths[2]))
                self.assertEqual(table.topLevelItem(2).text(1), "底图")
                self.assertEqual(window.filmstrip.raw_item(str(paths[2]))["badge"], "底图")
                self.assertEqual(screen.dump_state()["clean_base"], str(paths[2]))
                main_thread = get_ident()
                calls = []
                read_info = screening_module._preview_info

                def note_info(path):
                    calls.append((path, get_ident()))
                    return read_info(path)

                with patch.object(screening_module, "_preview_info", note_info):
                    click(screen.align_button)
                    wait_for(lambda: window.current_module == "alignment", "screened photos sent to alignment")
                self.assertEqual(window.alignment.reference, str(paths[2]))
                self.assertNotIn(str(paths[2]), window.alignment.sources)
                self.assertTrue(all(thread != main_thread for _, thread in calls))
                window.set_module("screening")
                click(screen.handoff_button)
                wait_for(lambda: window.current_module == "composite", "screened photos sent to composite")
                self.assertEqual(window.composite.mode, "combined")
                self.assertEqual(window.composite.base_paths, [str(paths[2])])
                self.assertNotIn(str(paths[2]), window.composite.sources)
                window.set_module("screening")
                select_list_row(window.filmstrip.view, 2)
                select_list_row(window.filmstrip.view, 3, Qt.KeyboardModifier.ControlModifier)
                self.assertEqual(set(window.filmstrip.selected_paths()), set(map(str, paths[2:])))
                open_photo_menu(window.filmstrip.view, window.filmstrip.view.visualRect(
                    window.filmstrip.model.index(3)).center())
                invoke_menu("送入「暗房」堆栈降噪 →")
                wait_for(lambda: window.current_module == "darkroom", "clean photos sent to darkroom")
                self.assertEqual((window.darkroom.mode, window.darkroom.stack), (3, "mean"))
                self.assertEqual(set(window.darkroom.paths), set(map(str, paths[2:])))
                window.set_module("screening")
                row(2)
                row(3, Qt.KeyboardModifier.ShiftModifier)
                open_photo_menu(table, table.visualItemRect(table.topLevelItem(3)).center())
                invoke_menu("从列表移除选中照片")
                self.assertEqual(len(screen.results), 2)
                self.assertEqual(screen.clean_base, "")
                self.assertEqual(snapshots(paths), originals)
            finally:
                window.save_project(root / "finished.meteorqt")
                window.close()
                app.processEvents()


def reveal(widget):
    from PySide6.QtWidgets import QApplication, QScrollArea

    parent = widget.parentWidget()
    while parent is not None and not isinstance(parent, QScrollArea):
        parent = parent.parentWidget()
    if parent is not None:
        parent.ensureWidgetVisible(widget, 4, 4)
        QApplication.processEvents()
    return widget


def open_photo_menu(view, point):
    from PySide6.QtGui import QContextMenuEvent
    from PySide6.QtWidgets import QApplication

    viewport = view.viewport()
    QApplication.sendEvent(viewport, QContextMenuEvent(QContextMenuEvent.Reason.Mouse,
                                                       point, viewport.mapToGlobal(point)))
    QApplication.processEvents()


def invoke_menu(label):
    from PySide6.QtWidgets import QApplication
    from studio_qt.tests.acceptance_driver import click

    menu = QApplication.activePopupWidget()
    action = next(item for item in menu.actions() if item.text() == label)
    click(menu, point=menu.actionGeometry(action).center())


def load_screening_fixture(screen, folder):
    folder.mkdir(parents=True)
    photos = [folder / f"DSC{index:05}.jpg" for index in range(4027, 4031)]
    for photo in photos:
        Image.new("RGB", (1280, 800), "#203549").save(photo)
    rows = [[ScreeningCandidate((560, 350), (615, 388), 76),
             ScreeningCandidate((810, 550), (862, 565), 55)],
            [ScreeningCandidate((610, 350), (660, 389), 69)], [], []]
    screen.load_state({"folder": str(folder), "analyzed": True,
                       "results": [asdict(ScreeningResult(str(photo), tracks,
                                                          max((track.score for track in tracks), default=0),
                                                          analysis_width=1280, analysis_height=800))
                                   for photo, tracks in zip(photos, rows)]})
    return photos


def resize_physical_client(window, width, height):
    """Size an existing test window in physical client pixels on Windows."""
    import ctypes
    import sys
    from ctypes import wintypes
    from PySide6.QtTest import QTest

    if sys.platform != "win32":
        raise RuntimeError("Native physical client sizing requires Windows")
    hwnd = wintypes.HWND(int(window.winId()))
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetClientRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
    user32.GetWindowRect.argtypes = user32.GetClientRect.argtypes
    user32.GetDpiForWindow.argtypes = (wintypes.HWND,)
    if user32.GetDpiForWindow(hwnd) != 144:
        raise AssertionError("The test window must run at native 150% Windows DPI")
    user32.SetWindowPos.argtypes = (wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int, wintypes.UINT)
    outer, client = wintypes.RECT(), wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(outer)) or not user32.GetClientRect(hwnd, ctypes.byref(client)):
        raise ctypes.WinError(ctypes.get_last_error())
    decoration_width = (outer.right - outer.left) - client.right
    decoration_height = (outer.bottom - outer.top) - client.bottom
    if not user32.SetWindowPos(hwnd, None, 0, 0, width + decoration_width, height + decoration_height,
                               0x16):  # SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE
        raise ctypes.WinError(ctypes.get_last_error())
    QTest.qWait(150)
    user32.GetClientRect(hwnd, ctypes.byref(client))
    actual = client.right, client.bottom
    if actual != (width, height):
        raise AssertionError(f"Native client was {actual}, expected {(width, height)}")
    return actual


def capture_screening_m33(window, photo_fixture, output, *, capture=None):
    from tifffile import TiffFile
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QScrollArea
    from studio_qt.tests.acceptance_driver import click, shortcut, wait_for

    window.set_module("screening")
    screen = window.screening
    photos = photo_fixture.sources
    with TiffFile(photos[0]) as image:
        height, width = image.pages[0].shape[:2]
    start, end = [tuple((round(x * width), round(y * height))) for x, y in photo_fixture.meteor_normalized]
    tracks = ([], [ScreeningCandidate(start, end, 82)], [])
    screen.load_state({"folder": str(photos[0].parent), "analyzed": True,
                       "results": [asdict(ScreeningResult(str(path), marks, 82 if marks else 0,
                                                          analysis_width=width, analysis_height=height))
                                   for path, marks in zip(photos, tracks)]})
    window.show()
    wait_for(lambda: screen.canvas.isVisible(), "first screening frame")
    click(reveal(screen.mark_base))
    screen.select_photo(1)
    wait_for(lambda: screen._displayed_path == str(photos[1]), "selected meteor frame")
    shortcut(screen.canvas, Qt.Key.Key_Z)
    wait_for(lambda: screen.focus_candidate.isChecked(), "candidate zoom")
    captures = {}
    def show_candidates():
        reveal(screen.focus_candidate)
        candidates = screen.candidate_list
        scroll = candidates.parentWidget()
        while not isinstance(scroll, QScrollArea):
            scroll = scroll.parentWidget()
        bottom = candidates.visualItemRect(candidates.item(0)).bottomLeft()
        point = candidates.viewport().mapTo(scroll.widget(), bottom)
        scroll.ensureVisible(point.x(), point.y(), 0, 4)
        QApplication.processEvents()

    if capture is not None:
        return capture(window, (screen.canvas,), output, "筛片_底图标记与聚焦候选", prepare=show_candidates)
    for w, h in ((1280, 800), (1050, 670)):
        resize_physical_client(window, w, h)
        show_candidates()
        coverage = screen.canvas.height() / window.height()
        path = output / f"筛片_底图标记与聚焦候选_{w}x{h}.png"
        shot = window.screen().grabWindow(int(window.winId()))
        if (shot.width(), shot.height()) != (w, h) or window.devicePixelRatioF() != 1.5:
            raise AssertionError(f"Expected {w}x{h} at 150%, got {shot.size()} at {window.devicePixelRatioF()}")
        if not shot.save(str(path)):
            raise OSError(f"Could not save isolated test window: {path}")
        if coverage < .55:
            raise AssertionError(f"Screening canvas is {coverage:.1%} at {w}x{h}")
        captures[f"{w}x{h}"] = {"canvas_fraction": coverage, "dpr": window.devicePixelRatioF(),
                                "image_size": [shot.width(), shot.height()]}
    return captures
