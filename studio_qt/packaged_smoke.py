"""Opt-in, isolated smoke test for the packaged Qt workbench."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import tifffile
from PySide6.QtCore import QPointF, QSettings, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton


def _wait(condition, description, seconds=30):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return
        QTest.qWait(20)
    raise AssertionError(description)


def _click(widget, point=None):
    assert widget is not None and widget.isVisible() and widget.isEnabled(), widget
    point = widget.visibleRegion().boundingRect().center() if point is None else point
    assert widget.visibleRegion().contains(point), (widget.objectName(), point)
    QTest.mouseClick(widget, Qt.MouseButton.LeftButton, pos=point)
    QTest.qWait(30)


def _native_dpi(window):
    result = {"platform": QApplication.platformName(), "dpr": window.devicePixelRatioF()}
    if result["platform"] == "windows":
        from ctypes import c_void_p, windll

        result["GetDpiForWindow"] = windll.user32.GetDpiForWindow(c_void_p(int(window.winId())))
    return result


def _check_components(window, root, report, record):
    from unittest.mock import patch

    from PySide6.QtWidgets import QFileDialog, QLabel

    _click(window.home.findChild(QPushButton, "homeComponents"))
    dialog = window._settings_dialog
    assert dialog.isVisible() and not dialog.isModal() and not dialog.advanced.isChecked()
    _wait(dialog.check.isEnabled, "自动检测未完成")
    assert dialog.findChild(QLabel, "componentState_raw").text() == "已找到"

    def capture(widget, name):
        path = report.with_name(f"{report.stem}-{name}.png")
        assert widget.grab().save(str(path)), path
        return str(path)

    screenshots = {"home": capture(window, "home"), "components": capture(dialog, "components")}
    _click(dialog.check)
    assert not dialog.check.isEnabled()
    _click(window.tabs["screening"])
    assert window.current_module == "screening"
    _wait(dialog.check.isEnabled, "兼容性检查未完成", seconds=85)
    assert dialog.findChild(QLabel, "componentState_raw").text() == "已就绪"
    assert dialog.findChild(QLabel, "componentState_composite").text() == "已就绪"
    diagnostic = root / "diagnostic.json"
    with patch.object(QFileDialog, "getSaveFileName", return_value=(str(diagnostic), "")):
        _click(dialog.report)
    raw_text = diagnostic.read_text(encoding="utf-8")
    assert str(root) not in raw_text and str(window.registry.path) not in raw_text
    checks = {item["key"]: item for item in json.loads(raw_text)["components"]}
    assert checks["screening"]["status"] == "passed", checks["screening"]
    if getattr(sys, "frozen", False) and sys.platform == "win32":
        assert checks["video"]["status"] == "passed", checks["video"]
        assert {item["source"] for item in checks["video"]["checks"]} == {"bundled"}
    screenshots["checked"] = capture(dialog, "checked")
    dialog.close()
    window.resize(window.minimumSize())
    QTest.qWait(65)
    for key in ("screening", "alignment", "darkroom", "live_video", "timelapse_video"):
        _click(window.tabs[key])
        current = window.modules[key]
        ratio = current.canvas.viewport_rect().height() / window.height()
        record["canvas"][key] = round(ratio, 3)
    assert min(record["canvas"].values()) >= .55, record["canvas"]
    window.registry.paths = {**window.registry.paths, "starnet": str(root / "缺失的 StarNet" / "starnet2.exe")}
    window.open_settings(components=("starnet",), message="自动分离星点需要 StarNet。也可选择已有的无星图。")
    _wait(dialog.check.isEnabled, "重新打开组件页未完成")
    download = dialog.findChild(QPushButton, "componentDownload_starnet")
    assert download.visibleRegion().boundingRect() == download.rect()
    assert not any(field.isVisible() for field in dialog.fields.values())
    screenshots["small"] = capture(dialog, "minimum")
    dialog.close()
    record["components"] = {"checks": checks, "screenshots": screenshots, "modeless": True,
                            "small_download_reachable": True, "diagnostic_redacted": True, "native": _native_dpi(window)}


def _capture(window, suffix, record, *, version="m3.1"):
    target = os.environ.get("METEOR_QT_SMOKE_SCREENSHOTS")
    if not target:
        return
    QTest.qWait(110)
    dpi = _native_dpi(window)
    assert dpi == {"platform": "windows", "dpr": 1.5, "GetDpiForWindow": 144}, dpi
    screenshot = window.screen().grabWindow(int(window.winId()))
    assert not screenshot.isNull()
    path = Path(target).resolve() / f"qt-{version}-{suffix}.png"
    assert screenshot.save(str(path), "PNG"), path
    record.setdefault("screenshots", {})[suffix] = {
        **dpi, "logical": [window.width(), window.height()],
        "physical": [screenshot.width(), screenshot.height()], "file": str(path),
    }


def _check_m32(window, root, record):
    from dataclasses import asdict

    import cv2
    from PySide6.QtCore import QPoint

    from studio_qt.live_video_review import base_intervals
    from video_meteor_core import probe_video

    record["native"] = _native_dpi(window)
    if os.environ.get("METEOR_QT_SMOKE_REQUIRE_150_DPI") == "1":
        assert record["native"] == {"platform": "windows", "dpr": 1.5, "GetDpiForWindow": 144}, record["native"]
    source = root / "input-stars.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 24, (320, 240))
    assert writer.isOpened()
    for frame in range(90):
        pixels = np.full((240, 320, 3), 12, np.uint8)
        if frame in (12, 13, 42, 43):
            cv2.line(pixels, (60, 100), (162, 119), (219, 207, 198), 2)
        writer.write(pixels)
    writer.release()
    project = root / "legacy-intervals.json"
    info = probe_video(source)
    rows = [{"frame": frame, "last_frame": frame + 1, "score": score, "review_priority": score,
             "accepted": accepted, "decision": "auto", "category": "suspected",
             "lines": [[.1875, .4167, .5063, .4958]]}
            for frame, score, accepted in ((12, 70, True), (42, 97, True), (68, 15, False))]
    rows[-1]["interference_risk"] = "recurrent_light"
    project.write_text(json.dumps({"workflow": "meteor_intervals", "video_path": str(source),
                                   "info": asdict(info), "candidates": rows, "intervals": [],
                                   "manual_ranges": []}), encoding="utf-8")
    checksums = [hashlib.sha256(path.read_bytes()).hexdigest() for path in (source, project)]
    _click(window.tabs["live_video"])
    camera = window.modules["live_video"]
    camera.import_interval_project(project)
    _wait(lambda: camera.info is not None and camera.canvas.image_size == (320, 240),
          "旧区间项目未恢复视频")
    assert [mark[3] for mark in camera.timeline.marks] == [1, 0]
    _click(camera.sort_order)
    assert [mark[3] for mark in camera.timeline.marks] == [0, 1]
    _click(camera.candidate_filter.button(3))
    assert [mark[3] for mark in camera.timeline.marks] == [2]
    _click(camera.candidate_filter.button(4))
    timeline = camera.timeline
    _click(timeline, QPoint(timeline._x(25), 18))
    assert camera._selected_interval().kind == "nonmeteor"
    camera.inspector.ensureWidgetVisible(camera.gap_speed)
    camera.gap_speed.setFocus()
    QTest.keyClick(camera.gap_speed, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    QTest.keyClicks(camera.gap_speed, "3")
    QTest.keyClick(camera.gap_speed, Qt.Key.Key_Return)
    assert [row.peak for row in base_intervals(camera.data, info) if row.kind == "nonmeteor"] == [8., 3., 8.]
    saved = root / "saved-intervals.json"
    camera.save_interval_project(saved)
    assert json.loads(saved.read_text(encoding="utf-8"))["workflow"] == "meteor_intervals"
    camera.play_mode.showPopup()
    choices = camera.play_mode.view()
    option = choices.model().index(1, 0)
    _click(choices.viewport(), choices.visualRect(option).center())
    assert camera._play_kind == "retime" and camera.output_time.text() != camera.source_time.text()
    record["live_video"] = {"sort_order": [0, 1], "interference_filtered": 1,
                            "gap_speeds": [8., 3., 8.], "legacy_reopened": True}
    cancelled = []
    window.show_progress("正在检查预览", 40, 100, module=camera, phase="预览检查",
                         cancel=lambda: cancelled.append(True))
    for width, height, minimum in ((1280, 800, .65), (1050, 670, .58)):
        window.resize(width, height)
        QTest.qWait(45)
        ratio = camera.canvas.viewport_rect().height() / height
        assert ratio >= minimum, (width, height, ratio)
        cancel = window._progress_cancel
        assert cancel.visibleRegion().boundingRect() == cancel.rect(), (width, height, cancel.visibleRegion())
        record["canvas"][f"{width}x{height}/live_video"] = round(ratio, 3)
    _click(cancel)
    assert cancelled == [True]
    window.finish_progress(module=camera, phase="预览检查")

    _click(window.tabs["timelapse_video"])
    lapse = window.modules["timelapse_video"]
    lapse.import_paths([str(source)])
    _wait(lambda: lapse.info is not None and lapse.canvas.image_size == (320, 240), "延时视频未预览")
    _click(lapse.manual)
    start = lapse.canvas.widget_point((60, 100)).toPoint()
    end = lapse.canvas.widget_point((162, 119)).toPoint()
    QTest.mousePress(lapse.canvas, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(lapse.canvas, end)
    QTest.mouseRelease(lapse.canvas, Qt.MouseButton.LeftButton, pos=end)
    assert len(lapse._rows()) == 1 and lapse._rows()[0]["lines"]
    assert lapse.can_undo()
    record["timelapse_video"] = {"manual_track": True, "undo_available": True}
    QTest.keyClick(window, Qt.Key.Key_F1)
    help_panel = getattr(window, "_help_dialog", None)
    assert help_panel is not None and help_panel.isVisible()
    help_panel.close()
    record["help"] = "F1"
    assert checksums == [hashlib.sha256(path.read_bytes()).hexdigest() for path in (source, project)]
    record["inputs_unchanged"] = True


def _observe_native_window(window, record, report, milestone):
    from ctypes import WinDLL, wintypes

    pid = os.getpid()
    title = f"MeteorStudio {milestone} smoke {pid}"
    window.setWindowTitle(title)
    window.raise_()
    window.activateWindow()
    QTest.qWait(80)
    record["native"] = _native_dpi(window)
    assert record["native"] == {"platform": "windows", "dpr": 1.5, "GetDpiForWindow": 144}, record["native"]
    user32 = WinDLL("user32")
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.IsWindowVisible.argtypes = (wintypes.HWND,)
    hwnd = int(window.winId())
    assert window.isVisible() and user32.IsWindowVisible(hwnd)
    requested = os.environ.get("METEOR_QT_SMOKE_FOREGROUND") == "1"
    if requested:
        marker = report.with_suffix(".ready.json")
        with marker.open("x", encoding="utf-8") as stream:
            json.dump({"pid": pid, "hwnd": hwnd, "title": title}, stream)
        _wait(lambda: user32.GetForegroundWindow() == hwnd,
              f"Native foreground window did not match packaged smoke HWND {hwnd}", seconds=25)
    record["native"].update(hwnd=hwnd, pid=pid, visible=True, foreground=user32.GetForegroundWindow() == hwnd)


def _check_m34(window, record, report):
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QTabBar, QToolButton, QWidget

    _observe_native_window(window, record, report, "M3.4")
    left, right, bottom = (window.findChild(QToolButton, f"toggle{side}PanelButton")
                           for side in ("Left", "Right", "Bottom"))
    view = window.findChild(QToolButton, "viewMenuButton")
    dock = window.findChild(QWidget, "bottomPanel")
    tabs = dock.findChild(QTabBar, "bottomPanelTabs")
    assert view.isVisible() and view.text() == "视图"
    assert not left.isEnabled()
    for key, tab in window.tabs.items():
        _click(tab)
        module = window.modules[key]
        canvas = module.canvas
        viewport = canvas.viewport_rect()
        record["canvas"][key] = round(viewport.height() / window.height(), 3)
        assert record["canvas"][key] >= .55, (key, record["canvas"][key])
        assert left.isEnabled() == (key in ("screening", "composite")), key
        assert right.isChecked() and bottom.isChecked(), key
        _click(right)
        assert not right.isChecked() and canvas.viewport_rect().width() > viewport.width(), key
        _click(module.findChild(QWidget, "rightPanelGutter"))
        assert right.isChecked() and canvas.viewport_rect().width() == viewport.width(), key

    _click(window.tabs["screening"])
    canvas = window.screening.canvas
    _click(left)
    canvas.setFocus()
    QTest.keyClick(canvas, Qt.Key.Key_Tab, Qt.KeyboardModifier.ShiftModifier)
    QTest.qWait(40)
    assert not any(control.isChecked() for control in (left, right, bottom))
    QTest.keyClick(canvas, Qt.Key.Key_Tab, Qt.KeyboardModifier.ShiftModifier)
    QTest.qWait(40)
    assert not left.isChecked() and right.isChecked() and bottom.isChecked()
    _click(window.screening.findChild(QWidget, "leftPanelGutter"))
    assert left.isChecked()

    canvas.setFocus()
    QTest.keyClick(canvas, Qt.Key.Key_L, Qt.KeyboardModifier.ControlModifier)
    QTest.qWait(45)
    assert dock.isVisible() and tabs.tabText(tabs.currentIndex()) == "运行日志" and not window.filmstrip.isVisible()
    canvas_bottom = canvas.mapTo(window, QPoint(0, canvas.height())).y()
    assert dock.mapTo(window, QPoint()).y() >= canvas_bottom
    _click(dock.findChild(QWidget, "bottomPanelCollapseButton"))
    assert not dock.isVisible() and not bottom.isChecked()
    _click(window.findChild(QWidget, "bottomPanelExpandButton"))
    assert dock.isVisible() and bottom.isChecked()
    _click(tabs, tabs.tabRect(0).center())
    assert window.filmstrip.isVisible()
    record["workspace_layout"] = {"right_panel_each_workspace": list(window.tabs),
                                  "mixed_zen_restored": True, "docked_log": True,
                                  "view_menu_visible": True}


def _check_m33(window, source, base, record, report):
    from dataclasses import asdict

    from PySide6.QtWidgets import QScrollArea

    from meteor_screening_core import ScreeningCandidate, ScreeningResult

    _observe_native_window(window, record, report, "M3.3")
    width, height = 510, 300
    depth = (width, height)
    before = [hashlib.sha256(path.read_bytes()).hexdigest() for path in (source, base)]
    _click(window.tabs["screening"])
    screen = window.screening
    rows = (
        ScreeningResult(str(base), [], 0, analysis_width=width, analysis_height=height),
        ScreeningResult(str(source), [ScreeningCandidate((65, 100), (199, 100), 100, label="meteor")],
                        100, analysis_width=width, analysis_height=height),
    )
    screen.load_state({"folder": str(source.parent), "current_path": str(base), "analyzed": True,
                       "results": [asdict(row) for row in rows]})
    _wait(lambda: screen.canvas.image_size == depth, "Packaged screening did not show the input frame")
    parent = screen.mark_base.parentWidget()
    while parent is not None and not isinstance(parent, QScrollArea):
        parent = parent.parentWidget()
    if parent is not None:
        parent.ensureWidgetVisible(screen.mark_base)
        QTest.qWait(30)
    _click(screen.mark_base)
    assert screen.clean_base == str(base)
    _click(screen.align_button)
    _wait(lambda: window.current_module == "alignment", "Packaged screening did not open alignment")
    assert window.alignment.sources == [str(source)] and window.alignment.reference == str(base)
    assert window.alignment.reference_size == depth and window.alignment.source_sizes[str(source)] == depth
    _click(window.tabs["screening"])
    _click(screen.handoff_button)
    _wait(lambda: window.current_module == "composite", "Packaged screening did not open compositing")
    composite = window.composite
    assert composite.mode == "combined" and composite.base_paths == [str(base)] and composite.sources == [str(source)]
    assert composite._handoff_sizes == {str(base): depth, str(source): depth}
    assert len(composite.layers) == 1
    composite.set_mode("panorama")
    _click(composite.anchor_tool)
    _wait(lambda: all(canvas.isVisible() and canvas.image_size == depth
                      for canvas in composite.anchor_canvases.values()), "Packaged panorama anchor canvases missing")
    assert len(composite.anchor_canvases) == 2
    assert before == [hashlib.sha256(path.read_bytes()).hexdigest() for path in (source, base)]
    record["photo_workflow"] = {"reference_size": list(depth), "meteor_layers": 1, "base_excluded_from_sources": True,
                                "anchor_canvases": {key: list(canvas.image_size) for key, canvas in composite.anchor_canvases.items()},
                                "inputs_unchanged": True}
    _capture(window, "panorama-anchors", record, version="m3.3")


def _check_m31(window, root, source, sky, record):
    from studio_qt.modules.home_module import NewProjectDialog
    from studio_qt.project_state import read_project

    assert window.current_module == "home" and window.pages.currentWidget() is window.home
    record["native"] = _native_dpi(window)
    if os.environ.get("METEOR_QT_SMOKE_REQUIRE_150_DPI") == "1":
        assert record["native"] == {"platform": "windows", "dpr": 1.5, "GetDpiForWindow": 144}, record["native"]
    project_name = "银拱烟测"
    modal_error = []

    def create_project():
        dialog = QApplication.activeModalWidget()
        try:
            assert isinstance(dialog, NewProjectDialog), dialog
            dialog.name.setText(project_name)
            dialog.folder.setText(str(root))
            _click(dialog.findChild(QPushButton, "createProject"))
        except Exception:
            modal_error.append(traceback.format_exc())
            if dialog is not None:
                dialog.reject()

    QTimer.singleShot(60, create_project)
    _click(window.home.findChild(QPushButton, "homeNewProject"))
    assert not modal_error, modal_error
    project = root / f"{project_name}.meteorqt"
    assert project.is_file() and window.project_path == project
    assert window.current_module == "screening"
    _click(window.home_button)
    _click(window.home.findChild(QPushButton, "workflow_panorama"))
    assert window.current_module == "composite" and window.composite.mode == "panorama"
    assert window.project_path == project

    base = source.parent / "rgba-panorama.tif"
    alpha = np.full(sky.shape[:2], 65535, np.uint16)
    alpha[:, :45] = 0
    alpha[:, 45:70] = 28000
    rgb = sky.copy()
    rgb[:] = [2600, 3700, 4900]
    rgba = np.dstack((rgb, alpha))
    tifffile.imwrite(base, rgba, photometric="rgb", extrasamples=["unassalpha"], rowsperstrip=17,
                     compression=8, resolution=(240, 300), resolutionunit="INCH")
    inputs = (source, base)
    hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs]
    window.import_composite([{"path": str(source), "segments": [[65, 100, 199, 100]]}])
    composite = window.composite
    composite.set_base_paths(base)
    assert composite.mode == "panorama" and len(composite.layers) == 1
    state = composite.dump_state()
    height, width = sky.shape[:2]
    state["panorama_placements"] = {
        str(source): {"source": str(source), "source_size": [width, height], "matrix": np.eye(3).tolist()}
    }
    # Supply the previously aligned fixture through the module's project-loading path.
    composite.load_state(state)
    window.changed()
    _wait(lambda: composite.canvas.image_size == (width, height), "Panorama preview did not finish")
    _click(window.save_button)
    meta = read_project(project)["project_meta"]
    assert all(meta.get(field) for field in ("thumbnail_jpg_b64", "summary", "saved_at"))
    assert meta["active_module"] == "composite" and meta["name"] == project_name
    assert not window.dirty and " *" not in window.windowTitle()
    _click(window.home_button)
    card = window.home.findChild(QPushButton, "recentOpenProject")
    assert card is not None and card.text() == project_name
    _click(card)
    assert window.project_path == project and window.current_module == "composite"
    assert composite.mode == "panorama" and composite.can_export()
    record["project"] = {"new_save_recent": True, "name": project_name, "summary": meta["summary"],
                         "thumbnail_jpeg_bytes": len(meta["thumbnail_jpg_b64"]) * 3 // 4}

    expected = ("screening", "alignment", "composite", "darkroom", "live_video", "timelapse_video")
    assert tuple(window.tabs) == expected, tuple(window.tabs)
    for width_ui, height_ui in ((1280, 800), (1050, 670)):
        window.resize(width_ui, height_ui)
        for key, tab in window.tabs.items():
            _click(tab)
            module = window.modules[key]
            assert window.current_module == key and window.pages.currentWidget() is module
            viewport = int(module.canvas.viewport_rect().height())
            ratio = viewport / window.height()
            record["canvas"][f"{width_ui}x{height_ui}/{key}"] = {
                "window": [window.width(), window.height()], "viewport": viewport, "ratio": round(ratio, 3),
            }
            assert (window.width(), window.height()) == (width_ui, height_ui), record["canvas"]
            assert ratio >= .55, record["canvas"]
    window.resize(1280, 800)
    _click(window.tabs["composite"])
    _click(window.export_button)
    dialog = window._export_dialog
    assert "16 位 RGBA TIFF" in dialog.summary.text(), dialog.summary.text()
    dialog.destination.setText(str(source.parent))
    assert not dialog.start_button.isEnabled() and "原片" in dialog.path_error.text(), dialog.path_error.text()
    destination = root / "成品"
    dialog.destination.setText(str(destination))
    dialog.prefix.setText("银拱_交付")
    dialog.open_after_export.setChecked(False)
    if "meteor_layer" in dialog.output_checks:
        dialog.output_checks["meteor_layer"].setChecked(True)
    assert dialog.start_button.isEnabled() and "银拱_交付" in dialog.path_preview.text()
    _capture(dialog, "export-center", record)
    _click(dialog.start_button)
    _wait(lambda: not dialog.running, dialog.status_text.text(), 90)
    assert dialog.result_path is not None and dialog.result_path.parent == destination, dialog.status_text.text()
    assert dialog.result_path.name.startswith("银拱_交付_") and dialog.files.count() >= 2
    assert dialog.send_darkroom.isVisible()
    panorama, = dialog.finish_paths
    first = tifffile.imread(panorama)
    assert first.dtype == np.uint16 and first.shape == rgba.shape
    np.testing.assert_array_equal(first[..., 3], alpha)
    assert np.any(first[..., :3] != rgba[..., :3])
    record["panorama_export"] = {"files": [dialog.files.item(i).text() for i in range(dialog.files.count())],
                                 "shape": list(first.shape), "alpha_identical": True}
    _capture(dialog, "export-completed", record)
    _click(dialog.send_darkroom)
    darkroom = window.darkroom
    assert window.current_module == "darkroom" and Path(darkroom.current) == panorama
    _wait(lambda: darkroom.canvas.image_size == (width, height) and darkroom.sample.isEnabled(),
          "Darkroom did not display the handed-off RGBA panorama")
    darkroom.inspector.ensureWidgetVisible(darkroom.sample)
    _click(darkroom.sample)
    _click(darkroom.canvas, darkroom.canvas.widget_point(QPointF(49, 180)).toPoint())
    _wait(lambda: bool(darkroom.white.get("neutral")), "Sampling near the transparent border did not update white balance")
    _click(window.export_button)
    dialog = window._export_dialog
    dialog.destination.setText(str(destination))
    dialog.prefix.setText("银拱_白平衡")
    dialog.open_after_export.setChecked(False)
    _click(dialog.start_button)
    _wait(lambda: not dialog.running, dialog.status_text.text(), 90)
    assert dialog.result_path is not None and dialog.send_composite.isVisible(), dialog.status_text.text()
    edited, = dialog.finish_paths
    output = tifffile.imread(edited)
    assert output.dtype == np.uint16 and output.shape == rgba.shape
    np.testing.assert_array_equal(output[..., 3], alpha)
    assert np.any(output[..., :3] != first[..., :3])
    with tifffile.TiffFile(panorama) as input_tiff, tifffile.TiffFile(edited) as result_tiff:
        prior, page = input_tiff.pages[0], result_tiff.pages[0]
        assert int(page.compression) == 8 and tuple(page.extrasamples) == (2,)
        for tag in ("XResolution", "YResolution", "ResolutionUnit"):
            assert page.tags[tag].value == prior.tags[tag].value, tag
        resolution = [page.tags[tag].value for tag in ("XResolution", "YResolution")]
    _click(dialog.send_composite)
    assert window.current_module == "composite" and composite.mode == "panorama"
    assert composite.base_paths == [str(edited)]
    assert hashes == [hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs]
    record["darkroom_export"] = {"files": [edited.name], "compression": 8, "extra_samples": [2],
                                "resolution": resolution, "alpha_identical": True, "rgb_changed": True,
                                "returned_as_panorama_base": True, "inputs_unchanged": True}


def _check_m35(window, source, record):
    from PySide6.QtWidgets import QAbstractButton, QDialog, QLineEdit, QTreeWidget, QWidget

    from ctypes import c_void_p, windll

    record["native"] = _native_dpi(window)
    assert record["native"] == {"platform": "windows", "dpr": 1.5, "GetDpiForWindow": 144}, record["native"]
    assert windll.user32.IsWindowVisible(c_void_p(int(window.winId())))
    assert window.current_module == "home"
    for key in ("screening", "alignment", "composite", "panorama", "darkroom"):
        step = window.findChild(QAbstractButton, f"workflow_{key}")
        assert step is not None and step.isVisible(), key
    dialog_check = {}

    def create_empty_project():
        dialog = window.findChild(QDialog, "newProjectDialog")
        try:
            assert dialog is not None and dialog.isVisible()
            assert dialog.windowTitle() == "新建星野项目"
            assert dialog.findChild(QLineEdit, "newProjectName").text() == "未命名项目"
            assert dialog.findChild(QWidget, "newProjectWorkflow") is None
            _click(dialog.findChild(QAbstractButton, "createProject"))
            dialog_check["passed"] = True
        except Exception:
            dialog_check["error"] = traceback.format_exc()
            if dialog is not None:
                dialog.reject()

    QTimer.singleShot(60, create_empty_project)
    _click(window.findChild(QAbstractButton, "homeNewProject"))
    assert dialog_check.get("passed"), dialog_check
    assert window.current_module == "screening" and window.history.cursor == 0

    screening = window.modules["screening"]
    screening.import_paths([str(source)])
    _wait(lambda: screening.current_path == str(source) and all(screening.canvas.image_size), "screening preview")
    screening.canvas.setFocus()
    QTest.keyClick(screening.canvas, Qt.Key.Key_P)
    _wait(lambda: screening.decisions.get(str(source)) == "accept", "screening keep shortcut")
    before_handoff = window.history.cursor
    _click(screening.align_button)
    _wait(lambda: window.current_module == "alignment" and window.alignment.sources, "screening to alignment")
    history_tip = window.undo_button.toolTip()
    assert "撤销" in history_tip and "对齐" in history_tip, history_tip
    assert window.history.cursor == before_handoff + 1
    handoff = window.history.entries[-1]
    assert (handoff.source, handoff.target) == ("screening", "alignment")
    assert str(source) in window.alignment.sources

    _click(window.tabs["composite"])
    window.composite.canvas.setFocus()
    QTest.keyClick(window.composite.canvas, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    _wait(lambda: window.current_module == "screening", "undo handoff returned to screening")
    assert window.history.cursor == before_handoff and not window.alignment.sources
    assert screening.decisions.get(str(source)) == "accept"
    assert window.redo_button.isEnabled()
    QTest.keyClick(screening.canvas, Qt.Key.Key_Z,
                   Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
    _wait(lambda: window.current_module == "alignment" and window.alignment.sources, "redo alignment handoff")
    window.alignment.canvas.setFocus()
    QTest.keyClick(window.alignment.canvas, Qt.Key.Key_H,
                   Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier)
    tabs = window.bottom_panel.tabs
    _wait(lambda: tabs.tabText(tabs.currentIndex()) == "操作历史" and tabs.isVisible(), "history tab shortcut")
    history = window.findChild(QTreeWidget, "operationHistoryList")
    assert history is not None and history.isVisible()
    first = history.topLevelItem(before_handoff)
    assert first and first.data(0, Qt.ItemDataRole.UserRole) == before_handoff
    history.scrollToItem(first)
    _click(history.viewport(), history.visualItemRect(first).center())
    _wait(lambda: window.current_module == "screening" and not window.alignment.sources, "click earlier history row")
    record["m35"] = {"home_pipeline_visible": True, "new_project_without_workflow": True,
                     "empty_project_workspace": "screening",
                     "undo_handoff_from_other_workspace": True, "redo_handoff": True,
                     "history_panel_shortcut": True, "history_row_click": True, "undo_tooltip": history_tip,
                     "steps": [entry.label for entry in window.history.entries]}


def _check_winter_gradient(window, source, record):
    from unittest.mock import patch
    from studio_qt.modules.darkroom_winter import _settings

    def wait_for_preview(condition, description):
        deadline = time.monotonic() + 30
        while not condition() and time.monotonic() < deadline:
            QApplication.processEvents()
            time.sleep(.02)
        assert condition(), description

    window.resize(1280, 800)
    _click(window.tabs["darkroom"])
    darkroom = window.darkroom
    darkroom.inspector.ensureWidgetVisible(darkroom._headers[5])
    _click(darkroom._headers[5])
    panel, canvas = darkroom.winter, darkroom.canvas
    sky = np.zeros((300, 510), np.uint8)
    sky[:275] = 255
    with (patch("pretrained_detection.sky_mask", return_value=sky),
          patch.object(window, "show_error", wraps=window.show_error) as errors):
        darkroom.import_paths([source])
        wait_for_preview(lambda: errors.called or darkroom._shown_path, "winter preview")
        assert not errors.called, str(errors.call_args)
        assert darkroom._shown_path and Path(darkroom._shown_path) == source, "winter preview"
        settings = _settings(panel.state)
        before = settings["lp_gradient"]
        assert before["enabled"] and before["auto"] and settings["ground_blend"] == 55
        darkroom.inspector.ensureWidgetVisible(panel.gradient_header)
        _click(panel.gradient_header)
        darkroom.inspector.ensureWidgetVisible(panel.gradient_drag)
        _click(panel.gradient_drag)
        width, height = canvas.image_size
        start = canvas._gradient_handles[1]
        at = canvas.widget_point((start.x() * width, start.y() * height)).toPoint()
        to = (at.toPointF() + QPointF(30, 18)).toPoint()
        view = canvas.display_rect()
        QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=at)
        QTest.mouseMove(canvas, to, 35)
        QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=to)
        after = _settings(panel.state)["lp_gradient"]
        assert not after["auto"] and after["end_xy"] != before["end_xy"]
        _wait(lambda: window.undo_button.isEnabled(), "undo gesture enabled")
        _click(window.undo_button)
        assert _settings(panel.state)["lp_gradient"] == before
        _click(window.redo_button)
        assert _settings(panel.state)["lp_gradient"] == after
        wait_for_preview(lambda: not darkroom._jobs.activeThreadCount(), "winter preview after redo")
        QApplication.processEvents()
        assert not errors.called, str(errors.call_args)
        assert canvas.display_rect() == view
    record["winter_gradient"] = {"preset": "natural", "ground_blend": settings["ground_blend"],
                                 "manual_end_xy": after["end_xy"], "undo_redo": True,
                                 "canvas_ratio": canvas.viewport_rect().height() / window.height()}


def _directml_evidence(window, root, source, record):
    from meteor_screening_core import screening_fast_preview
    from pretrained_detection import composite_directml_session, detect_pretrained, predict_meteor
    from screening_inference_backend import create_screening_model
    import onnxruntime

    screening = window.modules["screening"]
    assert not screening.directml.isChecked(), "Screening must default to CPU"
    probe_path = Path(os.environ.get("METEOR_QT_SMOKE_SCREENING_SOURCE", source)).resolve()
    require_dml = os.environ.get("METEOR_QT_SMOKE_REQUIRE_DML") == "1"
    with probe_path.open("rb") as stream:
        before = hashlib.file_digest(stream, "sha256").hexdigest()
    probe = screening_fast_preview(probe_path)
    cpu, cpu_provider = create_screening_model(force_cpu=True)
    cpu_prediction = predict_meteor(probe, cpu, cache=False)
    screening.directml.click()
    assert window.settings.value("screeningDirectML", False, type=bool)
    selected, provider = create_screening_model(profile_prefix=str(root / "metdetpy-ort") if require_dml else None)
    selected_prediction = predict_meteor(probe, selected, cache=False)
    session = selected.backend.model_session
    record["screening"] = {"default_provider": cpu_provider, "selected_provider": provider,
                           "session_providers": session.get_providers(),
                           "runtime_version": onnxruntime.__version__, "runtime": onnxruntime.__file__,
                           "input": str(probe_path), "input_sha256": before,
                           "cpu_proposals": len(cpu_prediction.proposals),
                           "selected_proposals": len(selected_prediction.proposals)}
    if require_dml:
        assert provider == "DmlExecutionProvider", provider
        assert selected.backend.run_count > 0
        cpu_tracks = detect_pretrained(probe, prediction=cpu_prediction)
        gpu_tracks = detect_pretrained(probe, prediction=selected_prediction)
        assert cpu_tracks and gpu_tracks and list(cpu_tracks) == list(gpu_tracks), (cpu_tracks, gpu_tracks)
        assert max(score for _, _, score in gpu_tracks) >= 75, gpu_tracks
        record["screening"]["positive_tracks"] = list(gpu_tracks)
        profile = Path(session.end_profiling())
        events = json.loads(profile.read_text(encoding="utf-8"))
        kernels = {}
        for event in events:
            if event.get("name", "").endswith("_kernel_time"):
                provider_name = event.get("args", {}).get("provider")
                if provider_name:
                    kernels[provider_name] = kernels.get(provider_name, 0) + 1
        assert kernels.get("DmlExecutionProvider", 0) > 0, kernels
        record["screening"]["profile_kernel_events"] = kernels
        if getattr(sys, "frozen", False):
            import ctypes

            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
            kernel.GetModuleHandleW.restype = ctypes.c_void_p
            kernel.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint]
            kernel.GetModuleFileNameW.restype = ctypes.c_uint
            for dll in ("DirectML.dll", "onnxruntime_pybind11_state.pyd"):
                handle = kernel.GetModuleHandleW(dll)
                filename = ctypes.create_unicode_buffer(32768)
                assert handle and kernel.GetModuleFileNameW(handle, filename, len(filename)), dll
                path = Path(filename.value).resolve()
                assert path.parent == (Path(sys._MEIPASS) / "onnxruntime" / "capi").resolve(), path
                record["screening"][dll] = str(path)

        # Run the same positive through the real workspace buttons. Neighboring
        # frames set the temporal context without moving the original files.
        original_neighbors = sorted(probe_path.parent.glob(f"*{probe_path.suffix}"))
        middle = original_neighbors.index(probe_path) if probe_path in original_neighbors else -1
        assert 0 < middle < len(original_neighbors) - 1, "The positive fixture needs one neighboring frame on each side"
        neighbors = original_neighbors[middle - 1:middle + 2]
        screening_inputs = root / "screening_real_preview"
        screening_inputs.mkdir()
        previews = []
        for original in neighbors:
            path = screening_inputs / original.with_suffix(".tif").name
            tifffile.imwrite(path, probe if original == probe_path else screening_fast_preview(original), photometric="rgb")
            previews.append(path)
        window.resize(1280, 800)
        window.tabs["screening"].click()
        screening.import_paths(previews)
        _wait(lambda: len(screening.results) == 3 and not screening._busy_import, "Screening could not open the fixture")
        _click(screening.start_button)
        _wait(lambda: screening.analyzed or not screening.analysis_running,
              f"Screening did not complete: {screening.progress_label.text()}", 120)
        assert screening.analyzed and not screening.analysis_running, screening.progress_label.text()
        assert "GPU（DirectML）" in screening.progress_label.text(), screening.progress_label.text()
        screening_positive = screening.by_path[str(previews[1].resolve())]
        assert screening_positive.candidates, "The positive real photo produced no screening candidates"
        record["screening"]["workspace_positive_candidates"] = len(screening_positive.candidates)

        positive = root / "positive.tif"
        clean = previews[0]
        tifffile.imwrite(positive, probe, photometric="rgb")
        window.import_composite([{"path": str(positive), "segments": []}], clean)
        composite = window.composite
        composite.select_photo(str(positive))
        _click(composite.detect_button)
        _wait(lambda: composite._detect_job is None, "Composite did not complete detection", 60)
        proposed = composite.proposals.get(str(positive.resolve()), ())
        composite_session = composite_directml_session()
        assert composite_session is not None and composite_session.get_providers()[0] == provider
        assert any((item.auto_score or 0) >= 75 for item in proposed), proposed
        record["composite_detection"] = {"session_providers": composite_session.get_providers(),
                                         "workspace_positive_candidates": len(proposed)}
    screening.directml.click()
    assert not window.settings.value("screeningDirectML", True, type=bool)
    with probe_path.open("rb") as stream:
        assert before == hashlib.file_digest(stream, "sha256").hexdigest()
    record["screening"]["input_unchanged"] = True


def _check_video_p23(window, root, report, record):
    from collections import Counter
    from copy import deepcopy
    from ctypes import WinDLL, wintypes
    from unittest.mock import patch
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QToolButton

    import onnxruntime
    import pretrained_detection
    import video_meteor_core
    from video_timelapse_detection import TimelapseMeteorModel

    fault = os.environ.get("METEOR_QT_SMOKE_P23_FAULT") == "1"
    timelapse_path = Path(os.environ["METEOR_QT_SMOKE_P23_TIMELAPSE"]).resolve(strict=True)
    live_path = Path(os.environ["METEOR_QT_SMOKE_P23_LIVE"]).resolve(strict=True)
    before = {path: path.stat() for path in (timelapse_path, live_path)}
    window.resize(1280, 800)
    QTest.qWait(80)
    native = WinDLL("user32")
    native.IsWindowVisible.argtypes = (wintypes.HWND,)
    record["native"] = {**_native_dpi(window), "hwnd": int(window.winId()), "pid": os.getpid(),
                        "visible": bool(native.IsWindowVisible(int(window.winId())))}
    assert record["native"]["visible"] and QApplication.platformName() == "windows"

    def wait_native(condition, description, seconds=30):
        import threading

        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if condition():
                return
            # The scan worker and FFmpeg raw-video pipe need to make progress
            # while this test drives Qt from the application's main thread.
            QApplication.processEvents()
            time.sleep(.02)
        frames = sys._current_frames()
        record["waiting_threads"] = {thread.name: traceback.format_stack(frames[thread.ident])
                                     for thread in threading.enumerate() if thread.ident in frames}
        raise AssertionError(description)

    sky4 = os.environ.get("METEOR_QT_SMOKE_PROFILE") == "video-sky4"
    if not fault:
        _click(window.tabs["live_video"])
        live = window.modules["live_video"]
        live.import_paths([str(live_path)])
        wait_native(lambda: live.info and live._canvas_path, "Camera video preview did not load")
        recognition, = [control for control in live.findChildren(QToolButton) if control.text() == "识别"]
        live.inspector.ensureWidgetVisible(recognition)
        if not recognition.isChecked():
            _click(recognition)
        live.inspector.ensureWidgetVisible(live.decode_mode)
        QTest.keyClick(live.decode_mode, Qt.Key.Key_Down)
        assert live.decode_mode.currentData() == "cpu" and live.data["decode_mode"] == "cpu"
        live.inspector.ensureWidgetVisible(live.scan_button)
        history_start = len(window.history.entries)
        record["live_scan_button"] = {"visible": live.scan_button.isVisible(), "enabled": live.scan_button.isEnabled()}
        _click(live.scan_button)
        try:
            wait_native(lambda: live._operation is None, "Camera video scan did not complete", 60)
            assert live._rows(), window._status_text.text()
        finally:
            record["live_scan_state"] = {"operation": repr(live._operation), "rows": len(live._rows()),
                                         "status": window._status_text.text(), "progress": window._progress.value(),
                                         "progress_label": window._progress_time.text()}
        labels = [entry.label for entry in window.history.entries[history_start:]]
        assert labels == ["生成实拍流星候选", "应用实拍轨迹复核"], labels
        row, = live._rows()
        state = deepcopy(live.data["scan"])
        flight = row["track_lifecycle"]
        assert (row["frame"], flight["flight_end_frame"], flight["afterglow_end_frame"], row["last_frame"]) == (67, 101, 104, 110), row
        _click(window.undo_button)
        assert live._rows()[0]["last_frame"] == 104
        _click(window.undo_button)
        assert not live._rows()
        _click(window.redo_button)
        _click(window.redo_button)
        assert live.data["scan"] == state
        wait_native(lambda: live.info and live._canvas_path and not live._frame_pending,
                    "Camera preview did not return after redo")
        _click(live.timeline, QPoint(live.timeline._x(97), live.timeline.height()-3))
        wait_native(lambda: abs(live._source_frame-97) <= 1 and not live._frame_pending,
                    "Camera timeline did not show the selected fireball frame")
        ratio = live.canvas.viewport_rect().height() / window.height()
        assert ratio >= .55, ratio
        record["live"] = {"history": labels, "flight": [67, 101], "afterglow_end": 104,
                          "refined_last_frame": 110, "preview_frame": live._source_frame,
                          "canvas_ratio": ratio}
        window.grab().save(str(report.with_suffix(".live.png")))

    _click(window.tabs["timelapse_video"])
    lapse = window.modules["timelapse_video"]
    lapse.import_paths([str(timelapse_path)])
    wait_native(lambda: lapse.info and lapse._canvas_path, "Timelapse video preview did not load")
    assert lapse.gpu_inference.isChecked(), "Auto GPU must apply with empty isolated settings"
    assert (lapse.info.width, lapse.info.height) == (3840, 2560)

    models = []
    diagnostics = {}
    failures = []
    init = TimelapseMeteorModel.__init__
    analyze = video_meteor_core.analyze_video

    def model_with_profile(self, use_gpu, **kwargs):
        assert use_gpu
        init(self, use_gpu, profile_prefix=str(root / "timelapse-dml"))
        if self.model is None:
            return
        models.append(self.model)
        if fault:
            def fail(*args, **kwargs):
                failures.append("injected DirectML forward failure")
                return None

            self.model.backend.forward = fail

    def collect_diagnostics(*args, **kwargs):
        result = analyze(*args, **kwargs)
        diagnostics.update(kwargs["diagnostics"])
        return result

    lapse.inspector.ensureWidgetVisible(lapse.scan_button)
    with patch.object(TimelapseMeteorModel, "__init__", model_with_profile), \
            patch.object(video_meteor_core, "analyze_video", collect_diagnostics):
        _click(lapse.scan_button)
        wait_native(lambda: lapse._operation is None, "Timelapse video scan did not complete", 150)
    status = window._status_text.text()
    assert diagnostics.get("ai_reviewed_frames") and lapse._rows(), (diagnostics, status)
    model, = models
    session = model.backend.model_session
    assert session.get_providers()[0] == "DmlExecutionProvider"
    with Path(session.end_profiling()).open(encoding="utf-8") as profile_file:
        kernels = Counter(entry.get("args", {}).get("provider") for entry in json.load(profile_file)
                          if entry.get("name", "").endswith("_kernel_time"))
    providers = set(diagnostics["ai_backends_used"])
    if fault:
        cpu = pretrained_detection._meteor_net
        assert failures and providers == {"CPUExecutionProvider"} and "CPU" in status
        assert cpu.backend.run_count > 0 and cpu.backend.model_session.get_providers()[0] == "CPUExecutionProvider"
        record["fallback"] = {"faults": failures, "cpu_onnx_runs": cpu.backend.run_count}
    else:
        assert providers == {"DmlExecutionProvider"} and kernels["DmlExecutionProvider"] > 0 and "DirectML" in status
        assert model.backend.run_count > 0
    ratio = lapse.canvas.viewport_rect().height() / window.height()
    assert ratio >= .55, ratio
    record["timelapse"] = {"runtime": onnxruntime.__file__, "runtime_version": onnxruntime.__version__,
                          "kernel_events": dict(kernels), "providers": sorted(providers), "status": status,
                          "ai_reviewed_frames": len(diagnostics["ai_reviewed_frames"]), "rows": len(lapse._rows()),
                          "canvas_ratio": ratio, "default_gpu_checkbox": True}
    if getattr(sys, "frozen", False):
        import ctypes

        kernel = WinDLL("kernel32")
        kernel.GetModuleHandleW.argtypes = (ctypes.c_wchar_p,)
        kernel.GetModuleHandleW.restype = ctypes.c_void_p
        kernel.GetModuleFileNameW.argtypes = (ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint)
        kernel.GetModuleFileNameW.restype = ctypes.c_uint
        for name in ("DirectML.dll", "onnxruntime_pybind11_state.pyd"):
            dll = kernel.GetModuleHandleW(name)
            filename = ctypes.create_unicode_buffer(32768)
            assert dll and kernel.GetModuleFileNameW(dll, filename, len(filename)), name
            location = Path(filename.value).resolve()
            assert location.parent == (Path(sys._MEIPASS) / "onnxruntime" / "capi").resolve(), location
            record["timelapse"][name] = str(location)
    record["sources_unchanged"] = all((p.stat().st_mtime_ns, p.stat().st_size) == (st.st_mtime_ns, st.st_size)
                                      for p, st in before.items())
    assert record["sources_unchanged"]
    window.grab().save(str(report.with_suffix(".timelapse.png")))
    if sky4:
        _check_video_track_labels(window, lapse, report, record, wait_native)


def _check_video_track_labels(window, lapse, report, record, wait_native):
    from shutil import copy2
    from video_track_learning import feedback_status

    mode = "timelapse"
    assert not lapse.track_learning_section.isChecked()
    assert feedback_status(mode)["positive"] == feedback_status(mode)["negative"] == 0
    index, = (i for i, row in enumerate(lapse._rows()) if row["frame"] == 142)
    rows = lapse.candidates
    item, = [rows.topLevelItem(position) for position in range(rows.topLevelItemCount())
             if rows.topLevelItem(position).data(0, Qt.ItemDataRole.UserRole) == index]
    lapse.inspector.ensureWidgetVisible(rows)
    rows.scrollToItem(item)
    _click(rows.viewport(), rows.visualItemRect(item).center())
    assert lapse._active() == index and lapse.track_line.count() >= 2
    wait_native(lambda: lapse._source_frame == 142 and not lapse._frame_pending,
                "Double-track frame was not visible")

    def click_control(widget):
        lapse.inspector.ensureWidgetVisible(widget)
        _click(widget)

    preliminary = feedback_status(mode)
    click_control(lapse.keep)
    assert lapse._rows()[index]["accepted"] and feedback_status(mode) == preliminary
    click_control(lapse.reject)
    assert not lapse._rows()[index]["accepted"] and feedback_status(mode) == preliminary

    click_control(lapse.track_learning_section)
    assert lapse.track_learning_section.isChecked() and lapse.track_line.isEnabled()
    choices = [lapse.track_line.itemText(i) for i in range(lapse.track_line.count())]
    assert len(set(choices)) == len(choices)
    row_snapshot = lapse._rows()[index].copy()
    for i in range(2):
        lapse.inspector.ensureWidgetVisible(lapse.track_line)
        if i:
            QTest.keyClick(lapse.track_line, Qt.Key.Key_Down)
        assert lapse.track_line.currentIndex() == i
        preview = report.with_name(f"{report.stem}-selected-line-{i + 1}.png")
        assert window.grab().save(str(preview)), preview
        click_control(lapse.track_is_meteor)
        wait_native(lambda: not lapse._track_jobs, "Single-track label did not complete", 45)
        assert lapse._rows()[index] == row_snapshot
        assert feedback_status(mode)["positive"] == i + 1, lapse.track_learning_summary.text()

    click_control(lapse.train_tracks)
    wait_native(lambda: not lapse._track_jobs, "Insufficient-sample training check did not complete", 45)
    assert not feedback_status(mode)["trained"]
    assert "8" in lapse.track_learning_summary.text(), lapse.track_learning_summary.text()
    sizes = {}
    for title, size in (("1280x800", window.size()), ("minimum", window.minimumSize())):
        window.resize(size)
        QTest.qWait(120)
        lapse.inspector.ensureWidgetVisible(lapse.track_line)
        caption = report.with_name(f"{report.stem}-track-{title}.png")
        assert window.grab().save(str(caption)), caption
        ratio = lapse.canvas.viewport_rect().height() / window.height()
        sizes[title] = {"size": [window.width(), window.height()], "canvas_ratio": ratio,
                        "screenshot": str(caption)}
    record["track_labels"] = {"feedback": feedback_status(mode), "same_frame": 142, "choices": choices,
                              "event_rejected": not row_snapshot["accepted"], "layouts": sizes,
                              "insufficient_data_status": lapse.track_learning_summary.text()}
    assert all(layout["canvas_ratio"] >= .55 for layout in sizes.values()), sizes
    seed_path = os.environ.get("METEOR_QT_SMOKE_SKY4_LEARNING_SEED")
    if seed_path:
        profile = report.parent / "synthetic-learning"
        profile.mkdir()
        copy2(seed_path, profile / "video_track_feedback.sqlite3")
        original_profile = os.environ["METEOR_TRACK_LEARNING_DIR"]
        try:
            os.environ["METEOR_TRACK_LEARNING_DIR"] = str(profile)
            assert feedback_status(mode)["eligible"] and not feedback_status(mode)["trained"]
            click_control(lapse.train_tracks)
            wait_native(lambda: not lapse._track_jobs, "Synthetic training did not complete", 45)
            assert feedback_status(mode)["trained"], lapse.track_learning_summary.text()
            record["synthetic_train_click"] = {"feedback": feedback_status(mode),
                                               "status": lapse.track_learning_summary.text()}
        finally:
            os.environ["METEOR_TRACK_LEARNING_DIR"] = original_profile


def _check_winter_linear(window, report, record):
    from shutil import copytree
    from unittest.mock import patch
    from PySide6.QtWidgets import QFileDialog
    from experiments.winter_milky_way.linear_winter import load_project

    project = Path(os.environ["METEOR_QT_SMOKE_WINTER_STACK"]).resolve(strict=True)
    recipe = Path(os.environ["METEOR_QT_SMOKE_WINTER_RECIPE"]).resolve(strict=True)
    cache = Path(os.environ["METEOR_QT_SMOKE_WINTER_CACHE"]).resolve(strict=True)
    inputs = load_project(project)
    assets = (inputs.settings, inputs.manifest, inputs.stack, inputs.reference, inputs.ground)
    before = {path: (path.stat().st_size, path.stat().st_mtime_ns) for path in assets}
    copytree(cache, window.work_cache() / "winter" / "linear")
    window.resize(1280, 800)
    window.start_workflow("winter")
    darkroom = window.darkroom
    panel = darkroom.winter

    def click(widget):
        darkroom.inspector.ensureWidgetVisible(widget)
        _click(widget)

    def wait_for_worker(condition, description, seconds=75):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            QApplication.processEvents()
            if condition():
                return
            time.sleep(.02)
        raise AssertionError(description)

    with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(project)], "")):
        click(panel.choose_sources)
    click(panel.lens_header)
    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(recipe), "")):
        click(panel.choose_recipe)
    click(panel.lens_header)
    assert panel.sliders["lp_reblend"].value() == 25
    click(panel.run)
    wait_for_worker(lambda: panel.token is None, "Linear preparation did not finish")
    assert panel.prepared_current, "The installed package could not prepare the real linear stack"
    prepared = panel.prepared
    slider = panel.sliders["lp_reblend"]
    wait_for_worker(lambda: darkroom._shown_path == panel.selected, "Linear preview did not appear")
    assert slider.isEnabled()
    with patch.object(QFileDialog, "getExistingDirectory", return_value=str(report.parent / "exports")):
        click(panel.choose_output)
    click(panel.run)
    wait_for_worker(lambda: panel.token is None, "Linear export did not finish", 100)
    assert panel.result, "Linear export did not produce a result"
    path = Path(panel.result["image"])
    with tifffile.TiffFile(path) as result:
        page = result.pages[0]
        assert page.dtype == np.uint16 and page.shape == (*inputs.shape, 3) and 34675 in page.tags
    assert prepared is panel.prepared and prepared.diagnostics["flat"]["mode"] == "adobe-lcp"
    assert before == {path: (path.stat().st_size, path.stat().st_mtime_ns) for path in assets}
    record["winter_linear"] = {"image": str(path), "size": list(reversed(inputs.shape)), "lp_reblend": slider.value(),
                               "adobe_lcp": prepared.diagnostics["flat"]["path"], "inputs_unchanged": True}


def run(app, window_type):
    env_names = ("METEOR_QT_SMOKE_REPORT", "METEOR_QT_AUTOSAVE", "METEOR_QT_SETTINGS")
    if not all(os.environ.get(name) for name in env_names):
        return 2
    raw_paths = [Path(os.environ[name]).expanduser() for name in env_names]
    if any(path.is_symlink() for path in raw_paths):
        return 2
    report, autosave, settings = paths = [path.resolve() for path in raw_paths]
    if len(set(paths)) != 3 or len({path.parent for path in paths}) != 1 or any(path.exists() for path in paths):
        return 2
    report.parent.mkdir(parents=True, exist_ok=True)
    record = {"passed": False, "canvas": {}}
    window = None
    profile = os.environ.get("METEOR_QT_SMOKE_PROFILE")

    # Windows can hold a panorama source's read mapping until process exit.
    with tempfile.TemporaryDirectory(prefix="qt-smoke-", dir=report.parent,
                                     ignore_cleanup_errors=profile == "m33") as directory:
        root = Path(directory)
        os.environ["METEOR_RUNTIME_LOG"] = str(root / "runtime.log")
        os.environ["METEOR_CACHE_CONFIG"] = str(root / "cache-settings.json")
        os.environ["METEOR_CACHE_DIR"] = str(root / "cache")
        try:
            window = window_type(autosave_path=autosave, settings=QSettings(str(settings), QSettings.Format.IniFormat),
                                 restore_autosave=False)
            window.show()
            inputs = root / "inputs"
            inputs.mkdir()
            source = inputs / "source.tiff"
            base = inputs / "base.tiff"
            sky = np.full((300, 510, 3), 2300, np.uint16)
            meteor = sky.copy()
            meteor[98:102, 65:200] += 33000
            for path, pixels in ((source, meteor), (base, sky)):
                tifffile.imwrite(path, pixels, photometric="rgb", compression=8 if profile == "m33" else None)
            hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in (source, base)]

            def check_canvas():
                failed = []
                for width, height, minimum in ((1280, 800, .65), (1050, 670, .58)):
                    window.resize(width, height)
                    for key, tab in window.tabs.items():
                        tab.click()
                        app.processEvents()
                        module = window.modules[key]
                        assert window.pages.currentWidget() is module
                        viewport = int(module.canvas.viewport_rect().height())
                        ratio = viewport / window.height()
                        record["canvas"][f"{width}x{height}/{key}"] = {
                            "window": [window.width(), window.height()], "page": module.height(),
                            "viewport": viewport, "ratio": round(ratio, 3),
                        }
                        if ratio < minimum:
                            failed.append(f"{width}x{height}/{key}: {ratio:.1%}")
                return failed

            def check_export():
                undersized = check_canvas()
                window.import_composite([{"path": str(source), "segments": [[65, 100, 199, 100]]}], base)
                assert window.composite.can_export() and not window.composite.layers[0].locked
                assert window.undo_button.isEnabled()
                dialog = window.open_export()
                assert dialog is not None
                dialog.destination.setText(str(root / "exports"))
                dialog.tiff.setChecked(True)
                dialog.start_button.click()
                deadline = time.monotonic() + 45
                while dialog.running and time.monotonic() < deadline:
                    app.processEvents()
                    time.sleep(.02)
                assert dialog.result_path is not None, dialog.status_text.text()
                output, = (dialog.result_path / "final_tiff").glob("*.tif*")
                rendered = tifffile.imread(output)
                assert rendered.dtype == np.uint16 and rendered.shape == sky.shape
                assert int(rendered[100, 122, 0]) > int(sky[100, 122, 0]) + 2000
                assert np.array_equal(rendered[-10:, -10:], sky[-10:, -10:])
                assert hashes == [hashlib.sha256(path.read_bytes()).hexdigest() for path in (source, base)]
                record["composite"] = {"tiff": str(rendered.dtype), "inputs_unchanged": True}
                assert not undersized, "Canvas below minimum: " + ", ".join(undersized)

            def exercise():
                try:
                    if profile in {"video-p23", "video-sky4"}:
                        _check_video_p23(window, root, report, record)
                        record["passed"] = True
                        return
                    if profile in {"release", "sky4-composite"}:
                        check_export()
                        record["native"] = _native_dpi(window)
                        record["passed"] = True
                        return
                    if profile == "components":
                        _check_components(window, root, report, record)
                        record["passed"] = True
                        return
                    if profile == "winter-gradient":
                        _check_winter_gradient(window, source, record)
                        assert hashes == [hashlib.sha256(path.read_bytes()).hexdigest() for path in (source, base)]
                        record["passed"] = True
                        return
                    if profile == "winter-linear":
                        _check_winter_linear(window, report, record)
                        record["passed"] = True
                        return
                    if profile == "m35":
                        _check_m35(window, source, record)
                        record["passed"] = True
                        return
                    if profile == "m34":
                        _check_m34(window, record, report)
                        record["passed"] = True
                        return
                    if profile == "m33":
                        _check_m33(window, source, base, record, report)
                        record["passed"] = True
                        return
                    if profile == "m32":
                        _check_m32(window, root, record)
                        record["passed"] = True
                        return
                    if profile == "m31":
                        _check_m31(window, root, source, sky, record)
                        record["passed"] = True
                        return
                    check_export()
                    if sys.platform == "win32":
                        _directml_evidence(window, root, source, record)
                    record["passed"] = True
                except Exception:
                    record["error"] = traceback.format_exc()
                finally:
                    for module in window.modules.values():
                        module.shutdown()
                    if profile == "m33":
                        window.composite._preview_executor.shutdown(wait=True)
                    window._autosave.stop()
                    app.removeEventFilter(window)
                    window.hide()
                    app.quit()

            QTimer.singleShot(0, exercise)
            app.exec()
            window.deleteLater()
            app.processEvents()
        except Exception:
            record["error"] = traceback.format_exc()
        if (root / "runtime.log").is_file():
            record["log"] = (root / "runtime.log").read_text(encoding="utf-8")
    with report.open("x", encoding="utf-8") as file:
        json.dump(record, file, ensure_ascii=False, indent=2)
    return 0 if record["passed"] else 1
