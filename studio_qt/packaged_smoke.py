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
        QApplication.processEvents()
        time.sleep(.012)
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


def _check_project_tabs(workbench, root, report, record):
    from dataclasses import asdict
    from unittest.mock import patch

    import cv2
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    from studio_qt.modules.live_video_module import LiveVideoModule
    from studio_qt.project_state import PROJECT_FORMAT, read_project, write_project
    from studio_qt.video_project import initial_live_video
    from video_meteor_core import probe_video

    workbench.resize(1280, 800)
    projects, sources = [], []
    for name, shade in (("左侧", 36), ("右侧", 78), ("草稿", 109)):
        directory = root / name
        directory.mkdir()
        video = directory / "photographed.mp4"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 24, (320, 192))
        assert writer.isOpened()
        try:
            for i in range(80):
                pixels = np.full((192, 320, 3), shade, np.uint8)
                if 19 <= i <= 24 or 51 <= i <= 55:
                    cv2.line(pixels, (120, 80), (244, 125), (180, 210, 239), 2)
                writer.write(pixels)
        finally:
            writer.release()
        source = str(video)
        sources.append(source)
        state = initial_live_video()
        state["scan"] = {"workflow": "meteor_intervals", "video_path": source, "info": asdict(probe_video(video)),
                         "candidates": [{"frame": start, "last_frame": end, "decision": "meteor",
                                         "score": 90, "accepted": True, "lines": []}
                                        for start, end in ((19, 24), (51, 55))]}
        if name == "草稿":
            path = directory / "草稿区间.json"
            path.write_text(json.dumps(state["scan"]), encoding="utf-8")
        else:
            path = directory / "流星.meteorqt"
            data = {"format": PROJECT_FORMAT, "module": "live_video", "screening": {}, "composite": {},
                    "project_meta": {"name": "流星"}, "live_video": {"paths": [source], "current": source,
                                                                    "states": {source: state}, "stage": 0}}
            if name == "右侧":
                legacy_key = LiveVideoModule._clip_annotation_key(state["scan"], {"members": [0]})
                data["asset_annotations"] = {legacy_key: {"name": "北侧", "note": "旧备注", "rating": 3}}
                state.pop("retime_profiles", None)
                state.update(transition=2, transition_curve="linear", buffer_seconds=.2,
                             interval_speeds=[{"kind": "meteor", "start": 19, "end": 25, "peak": .7}])
            write_project(path, data)
        projects.append(path)
    before_sources = [hashlib.sha256(Path(path).read_bytes()).digest() for path in sources]
    a_path, b_path, draft_path = projects

    def open_from_home(path):
        assert workbench.current_project is None
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            _click(workbench.home_page.home.findChild(QPushButton, "homeOpenProject"))
            _wait(lambda: workbench.current_project is not None and
                  workbench.project_for_path(path) is workbench.current_project, f"open {path.name} from home")

    open_from_home(a_path)
    a = workbench.current_project
    assert a.project_path == a_path, a._status_text.text()
    a_module = a.modules["live_video"]
    _wait(a_module.source_ready, "first project decoded")
    _click(a.home_button)
    assert workbench.current_project is None and a.current_module == "live_video"
    open_from_home(b_path)
    b = workbench.current_project
    assert b.project_path == b_path, b._status_text.text()
    b_module = b.modules["live_video"]
    _wait(b_module.source_ready, "second project decoded")
    tabs = workbench.project_tabs
    assert a is not b and tabs.count() == len(workbench.projects) == 2
    assert {tabs.tabText(index) for index in range(2)} == {"流星 · 左侧", "流星 · 右侧"}
    assert a_module.current == sources[0] and b_module.current == sources[1]
    assert b.asset_annotations[legacy_key]["label"] == "北侧 · 旧备注"
    assert any(item.kind == "meteor" and item.peak == .7 for item in b_module._timeline_intervals)
    old_mapping = tuple(b_module._mapping())
    assert old_mapping and not b.dirty and not b_module.data.get("retime_profiles")
    assert workbench.window() is a.window() is b.window()
    assert not any(tab.isVisible() for project in (a, b) for tab in project.tabs.values())

    def project_tab(project):
        index = next(i for i in range(tabs.count()) if tabs.tabData(i) == workbench.project_id(project))
        _click(tabs, tabs.tabRect(index).center())
        assert workbench.current_project is project

    def card(project, row=0, *, modifiers=Qt.KeyboardModifier.NoModifier, label=False):
        strip = project.filmstrip
        view = strip.view
        index = strip.model.index(row)
        rect = view.visualRect(index)
        point = rect.center()
        if label:
            caption = view.itemDelegate().label_rect(rect, view.fontMetrics())
            point = QPoint(round(caption.left()) + 4, round(caption.center().y()))
        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, modifiers, point)
        QApplication.processEvents()
        return strip.annotation_key(strip.model.items[row]["path"])

    project_tab(a)
    assert a.current_module == "live_video"
    a_key = card(a)
    a_view = a.filmstrip.view
    a_selected = a.filmstrip.selected_paths()
    a_decision = a_module._rows()[0]["decision"]
    QTest.keyClick(a_view, Qt.Key.Key_Q)
    assert a_module._rows()[0]["decision"] == "exclude"
    QTest.keyClick(a_view, Qt.Key.Key_Q)
    assert a_module._rows()[0]["decision"] == a_decision
    assert not a.asset_annotations
    before_annotation = a.history.cursor
    QTest.keyClick(a_view, Qt.Key.Key_P)
    QTest.keyClick(a_view, Qt.Key.Key_7)
    QTest.keyClick(a_view, Qt.Key.Key_2)
    card(a, label=True)
    editor = a.filmstrip._label_editor
    assert editor is not None and a.filmstrip.selected_paths() == a_selected
    QTest.keyClicks(editor, "P X E Q 123")
    QTest.keyClick(editor, Qt.Key.Key_Return)
    metadata = a.asset_annotations[a_key]
    assert (metadata["flag"], metadata["rating"], metadata["color"], metadata["label"]) == (
        "flagged", 2, "yellow", "P X E Q 123")
    assert a_module._rows()[0]["decision"] == a_decision and a.history.cursor == before_annotation + 4
    before_b = b_path.read_bytes()
    QTest.keyClick(a_view, Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)
    _wait(lambda: not a.dirty and read_project(a_path)["asset_annotations"][a_key]["label"] == "P X E Q 123",
          "Ctrl+S wrote only the foreground project")
    assert b_path.read_bytes() == before_b and set(b.asset_annotations) == {legacy_key}
    assert tuple(b_module._mapping()) == old_mapping

    proof = report.with_name(f"{report.stem}-two-video-projects.png")
    assert workbench.grab().save(str(proof))
    project_tab(b)
    b_key = card(b)
    QTest.keyClick(b.filmstrip.view, Qt.Key.Key_9)
    b_cursor = b.history.cursor
    project_tab(a)
    QTest.keyClick(a_view, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert a.asset_annotations[a_key]["label"] == "" and b.asset_annotations[b_key]["color"] == "blue"
    assert b.history.cursor == b_cursor
    QTest.keyClick(a_view, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
    assert a.asset_annotations[a_key]["label"] == "P X E Q 123"
    assert a.current_module == "live_video"
    _click(a.home_button)
    open_from_home(b_path)
    assert workbench.current_project is b and len(workbench.projects) == 2
    _click(b.home_button)
    open_from_home(draft_path)
    draft = workbench.current_project
    assert len(workbench.projects) == 3 and draft is not b and draft.project_path is None
    _wait(draft.modules["live_video"].source_ready, "unnamed project decoded")
    draft_key = card(draft)
    QTest.keyClick(draft.filmstrip.view, Qt.Key.Key_8)
    assert draft.dirty
    assert len({project._recovery_writer for project in (a, b, draft)}) == 3
    _wait(lambda: draft._recovery_writer.recovery_path is not None, "independent draft autosaved")
    recovery = draft._recovery_writer.recovery_path
    assert recovery in workbench.active_drafts() and read_project(recovery)["asset_annotations"][draft_key]["color"] == "green"
    assert a._recovery_writer.recovery_path is b._recovery_writer.recovery_path is None

    def cancel_close():
        popup = QApplication.activeModalWidget()
        assert isinstance(popup, QMessageBox)
        _click(next(button for button in popup.buttons() if button.text() == "继续编辑"))

    QTimer.singleShot(120, cancel_close)
    QTest.keyClick(draft.filmstrip.view, Qt.Key.Key_W, Qt.KeyboardModifier.ControlModifier)
    assert len(workbench.projects) == 3 and workbench.current_project is draft and draft.dirty
    project_tab(b)
    QTest.keyClick(b.filmstrip.view, Qt.Key.Key_W, Qt.KeyboardModifier.ControlModifier)
    assert workbench.project_for_path(b_path) is None and len(workbench.projects) == 2
    saved_b = read_project(b_path)["asset_annotations"][b_key]
    assert (saved_b["color"], saved_b["label"], saved_b["name"], saved_b["note"]) == (
        "blue", "北侧 · 旧备注", "北侧", "旧备注")
    assert draft.dirty and workbench.project_for_path(a_path) is a
    assert [hashlib.sha256(Path(path).read_bytes()).digest() for path in sources] == before_sources
    record["native"] = _native_dpi(workbench)
    record["project_tabs"] = {"screenshot": str(proof), "same_kind_projects": 2, "same_path_focus": True,
                              "save_foreground_only": True, "undo_foreground_only": True,
                              "unnamed_close_cancelled": True, "named_auto_saved_on_close": True,
                              "label_keyboard_and_candidate_judgment": True, "unchanged_sources": True}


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


def _check_live_playhead(window, root, report, record):
    from copy import deepcopy
    from dataclasses import asdict

    import cv2
    from PySide6.QtCore import QPoint
    from studio_qt.modules.video_base import _time
    from studio_qt.project_state import read_project
    from video_meteor_core import probe_video, read_video_frame

    window.resize(1280, 800)
    source = root / "playhead-frames.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 24, (320, 240))
    assert writer.isOpened()
    lines = [(20, 25, (62, 97), (158, 113)), (70, 74, (141, 141), (252, 175)),
             (113, 113, (16, 181), (63, 195))]
    try:
        rng = np.random.default_rng(512)
        sky = np.full((240, 320, 3), (19, 14, 11), np.uint8)
        for x, y in rng.integers((30, 26), (320, 240), size=(190, 2)):
            sky[y, x] = rng.integers(70, 180)
        for frame in range(144):
            pixels = sky.copy()
            pixels[:27, :30] = 20 + frame
            for first, last, begin, end in lines:
                if first <= frame <= last:
                    cv2.line(pixels, begin, end, (220, 236, 252), 2)
            writer.write(pixels)
    finally:
        writer.release()
    info = probe_video(source)
    candidates = [
        {"frame": first, "last_frame": last, "score": 90, "accepted": True, "decision": "meteor",
         "lines": [[begin[0] / 320, begin[1] / 240, end[0] / 320, end[1] / 240]],
         "track_lifecycle": {"brightness_observations": [[frame, 180 - 10 * (frame - first)]
                                                        for frame in range(first, last + 1)]}}
        for first, last, begin, end in lines]
    review = root / "playhead-review.json"
    review.write_text(json.dumps({"workflow": "meteor_intervals", "video_path": str(source), "info": asdict(info),
                                  "candidates": candidates, "intervals": [], "manual_ranges": [],
                                  "qt_buffer_seconds": .25, "transition_seconds": .2}), encoding="utf-8")
    _click(window.tabs["live_video"])
    module = window.modules["live_video"]
    assert not module.preview_times.isVisible()
    module.import_interval_project(review)
    _wait(module.source_ready, "first video frame")
    assert module.preview_times.isVisible()
    assert module.preview_times.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    assert module.preview_times.pos() == QPoint(8, 8)

    strip = window.filmstrip

    def card(number, modifiers=Qt.KeyboardModifier.NoModifier):
        index = strip.model.index(strip.model.rows[f"meteor-clip:{source}:{number}"])
        point = strip.view.visualRect(index).center()
        QTest.mouseClick(strip.view.viewport(), Qt.MouseButton.LeftButton, modifiers, pos=point)

    def screenshot(name):
        path = report.with_name(f"{report.stem}-{name}.png")
        assert window.grab().save(str(path)), path
        return str(path)

    scrubs = {}

    def drag(name, ruler, frames, source_frame):
        initial, *targets = frames
        module._pause_review()
        ruler.setValue(initial)
        ruler.fit_interval(max(0, min(frames) - 1), min(ruler.maximum(), max(frames) + 1))
        initial_view = (ruler.view_start, ruler.view_span)
        assert ruler.view_span < ruler.maximum()
        before_state = deepcopy((module.data["scan"], module.data["live"], strip.selected_paths(),
                                 module._selected_interval_frame))
        history = window.history.cursor
        readings, releases = [], []
        on_release = lambda: releases.append(ruler.value())
        ruler.sliderReleased.connect(on_release)

        def read_frame(expected):
            source_index = source_frame(expected)
            brightness = int(read_video_frame(source, source_index)[10, 10, 2])
            source_label = f"原片  {_time(source_index, info.fps)} / {_time(info.frames, info.fps)}"
            _wait(lambda: ruler.value() == expected and module.source_time.text() == source_label and
                  abs(module.canvas.image_for_thumbnail().pixelColor(10, 10).red() - brightness) <= 2,
                  f"{name}: decoded source frame {source_index} and watermark, ruler {ruler.value()}", 4)
            readings.append({"ruler_frame": expected, "source_frame": source_index,
                             "source_time": module.source_time.text(), "effect_time": module.output_time.text()})

        y = ruler._track_top - 4
        QTest.mousePress(ruler, Qt.MouseButton.LeftButton, pos=QPoint(ruler._x(initial), y))
        try:
            for expected in targets[:-1]:
                QTest.mouseMove(ruler, QPoint(ruler._x(expected), y), delay=16)
                read_frame(expected)
        finally:
            QTest.mouseRelease(ruler, Qt.MouseButton.LeftButton, pos=QPoint(ruler._x(targets[-1]), y))
            ruler.sliderReleased.disconnect(on_release)
        read_frame(targets[-1])
        assert releases == [targets[-1]] and not module._timer.isActive(), (name, releases)
        assert (ruler.view_start, ruler.view_span) == initial_view, name
        assert window.history.cursor == history and before_state == (
            module.data["scan"], module.data["live"], strip.selected_paths(), module._selected_interval_frame), name
        scrubs[name] = readings

    ruler = module.timeline
    ruler.setValue(10)
    thin = next(item for item in ruler._segments if item.kind == "meteor" and item.source_start == 113)
    track_y = (ruler._track_top + ruler._track_bottom) // 2
    assert ruler._x(thin.end) - ruler._x(thin.start) <= 10
    _click(ruler, QPoint(round((ruler._x(thin.start) + ruler._x(thin.end)) / 2), track_y))
    assert module._selected_interval().start == thin.source_start
    card(0)
    card(1, Qt.KeyboardModifier.ControlModifier)
    assert len(strip.selected_paths()) == 2
    drag("original", ruler, (16, 28, 37, 42), lambda frame: frame)
    ruler.reset_view()
    original = screenshot("original")

    _click(module.play_mode)
    assert module._play_kind == "retime"
    duration = len(module._positions)
    retime_frames = (duration // 3, 5 * duration // 12, duration // 2, 7 * duration // 12)
    assert any(module._source_frame_at(frame) != frame for frame in retime_frames[1:])
    drag("retime", ruler, retime_frames, module._source_frame_at)
    ruler.reset_view()
    retime = screenshot("retime")

    _click(module.stages.button(1))
    assert module.output_time.text() == "同屏  — / —"
    module.live_base.setCurrentIndex(module.live_base.findData(0))
    card(1)
    module.inspector.ensureWidgetVisible(module.overlay_add)
    _click(module.overlay_add)
    drag("same_source", module.live_timeline, (16, 25, 33, 39), lambda frame: frame)

    _click(module.play_mode)
    _wait(lambda: module._play_kind == "same" and not module._prepare_pending, "completed same-screen preview")
    module._pause_review()
    ruler = module.live_timeline
    start = module._same_source_start
    drag("same_preview", ruler, (start + 2, start + 8, start + 14, start + 17), lambda frame: frame)
    same = screenshot("same")
    module.timeline.setValue(module.timeline.maximum())
    last = module.timeline.maximum() + start
    assert ruler.value() == last
    ruler.setValue(min(info.frames - 1, last + 12))
    assert ruler.value() == last and module.timeline.value() == module.timeline.maximum()

    _click(module.stages.button(0))
    if module._play_kind != "source":
        _click(module.play_mode)
    ruler = module.timeline
    ruler.setValue(12)
    ruler.fit_interval(14, 34)
    first = next(item for item in ruler._segments if item.kind == "meteor" and item.source_start == 20)
    y = (ruler._track_top + ruler._track_bottom) // 2
    start, end = QPoint(ruler._x(first.end), y), QPoint(ruler._x(first.end + 3), y)
    QTest.mousePress(ruler, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(ruler, end, delay=16)
    QTest.mouseRelease(ruler, Qt.MouseButton.LeftButton, pos=end)
    assert any(item.kind == "meteor" and item.start == 20 and item.end == first.end + 3
               for item in module._timeline_intervals)

    formal = root / "isolated-autosave.meteorqt"
    assert window.save_project(formal)
    previous = formal.read_bytes()
    card(0)
    setting = module.segment_speed
    module.inspector.ensureWidgetVisible(setting)
    _click(setting)
    QTest.keyClick(setting, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    QTest.keyClicks(setting, "0.6")
    QTest.keyClick(setting, Qt.Key.Key_Return)
    assert sorted(item.peak for item in module._timeline_intervals if item.kind == "meteor") == [.6, 1., 1.]
    _wait(lambda: not window.dirty and formal.read_bytes() != previous, "named project autosaved to its own file", 10)
    persisted = read_project(formal)["live_video"]["states"][str(source)]
    assert any(row.get("peak") == .6 and row["kind"] == "meteor" for row in persisted["retime_profiles"])
    unexpected_dialogs = []
    guard = QTimer()

    def watch_unsaved_prompt():
        dialog = QApplication.activeModalWidget()
        if dialog is not None:
            unexpected_dialogs.append(dialog.windowTitle())
            dialog.reject()

    guard.timeout.connect(watch_unsaved_prompt)
    guard.start(80)
    try:
        assert window.load_project(formal)
        _wait(module.source_ready, "reload the stored formal project from disk")
    finally:
        guard.stop()
    assert not unexpected_dialogs and not window.dirty
    assert sorted(item.peak for item in module._timeline_intervals if item.kind == "meteor") == [.6, 1., 1.]
    record["native"] = _native_dpi(window)
    record["playhead"] = {"scrubs": scrubs, "narrow_click": True, "bounds_still_editable": True,
                          "same_clamps_at_end": True, "screenshots": [original, retime, same],
                          "named_autosave_reopened_without_prompt": True}


def _check_live_clip_filmstrip(window, root, report, record):
    from dataclasses import asdict
    from shutil import copyfile
    import subprocess
    from unittest.mock import patch

    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QContextMenuEvent
    from PySide6.QtWidgets import QFileDialog, QInputDialog, QLabel, QLineEdit, QMenu, QToolButton

    import cv2

    from video_export_summary import probe_video_export_source
    from video_meteor_core import ffmpeg_executable, ffmpeg_subprocess_options, probe_video

    window.resize(1280, 800)
    source, alternate = root / "demo-meteors.mp4", root / "second-video.mp4"
    silent = root / "fixture-frames.mp4"
    writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"), 24, (320, 240))
    assert writer.isOpened()
    try:
        rng = np.random.default_rng(91)
        sky = np.full((240, 320, 3), (20, 15, 10), np.uint8)
        for x, y in rng.integers((0, 0), (320, 240), size=(190, 2)):
            sky[y, x] = rng.integers(70, 170)
        for frame in range(132):
            pixels = sky.copy()
            if 20 <= frame < 24:
                cv2.line(pixels, (60, 100), (162, 119), (245, 224, 193), 2)
            if 64 <= frame < 68:
                cv2.line(pixels, (145, 45), (277, 96), (245, 199, 217), 2)
            writer.write(pixels)
    finally:
        writer.release()
    ffmpeg = ffmpeg_executable()
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(silent),
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
                    "-c:v", "copy", "-c:a", "aac", "-shortest", str(source)], check=True,
                   **ffmpeg_subprocess_options(ffmpeg))
    copyfile(source, alternate)
    info = probe_video(source)
    project = root / "reviewed.json"
    candidates = [
        {"frame": frame, "last_frame": frame + 3, "thumbnail_frame": frame + 1, "score": 95,
         "accepted": True, "decision": "meteor", "category": "suspected", "lines": [line],
         "track_lifecycle": {"brightness_observations": [[frame + offset, value]
                         for offset, value in enumerate((100, 180, 142, 65))]}}
        for frame, line in [(20, [.19, .42, .51, .50]), (64, [.45, .19, .87, .40])]
    ]
    project.write_text(json.dumps({"workflow": "meteor_intervals", "video_path": str(source),
                                   "info": asdict(info), "candidates": candidates, "intervals": [],
                                   "manual_ranges": []}), encoding="utf-8")

    _click(window.tabs["live_video"])
    module = window.modules["live_video"]
    strip = window.filmstrip
    repeated_export_labels = {"导出片段设置", "编码画质", "片段向前保留", "片段向后保留", "选择输出目录"}
    assert all(child.text() not in repeated_export_labels for cls in (QToolButton, QPushButton, QLabel)
               for child in module.stage_pages.findChildren(cls))
    assert module.quality is None
    assert strip.model.rowCount() == 0 and not module.source_switch.isVisible()
    assert not module.stages.button(0).isVisible() and not module.timeline_pages.isVisible()
    center = module.canvas._empty.findChild(QPushButton)
    assert center.text() == "导入视频" and center.isVisible()
    empty = report.with_name(f"{report.stem}-empty.png")
    assert window.grab().save(str(empty)), empty
    with patch.object(QFileDialog, "getOpenFileNames", return_value=([], "")):
        _click(center)
    assert not module.paths and center.isVisible()
    with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(source)], "")):
        _click(center)
    _wait(lambda: module.info is not None and module.canvas.image_size == (320, 240), "initial source frame")
    assert not center.isVisible() and module.stages.button(0).isVisible()
    assert module.data["buffer_seconds"] == .3
    assert (module.data["before"], module.data["after"]) == (2., 2.)
    assert strip.model.rowCount() == 0 and not module.source_switch.isVisible()
    _click(module.stages.button(1))
    assert module.stage == 1 and strip.model.rowCount() == 0
    _click(module.stages.button(0))
    timeline = module.timeline
    track_y = (timeline._track_top + timeline._track_bottom) // 2
    start, end = QPoint(timeline._x(15), track_y), QPoint(timeline._x(22), track_y)
    QTest.mousePress(timeline, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier, pos=start)
    QTest.mouseMove(timeline, end)
    QTest.mouseRelease(timeline, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier, pos=end)
    _wait(lambda: strip.model.rowCount() == 1, "timeline manual range before a scan")
    assert strip.model.items[0]["kind"] == "video_clip"
    assert (module.buffer_before.value(), module.buffer_after.value()) == (.3, .3)
    _click(window.undo_button)
    assert strip.model.rowCount() == 0

    def top_export(kind, response=None, message=None, can_continue=False):
        _click(window.export_button)
        menu = window.video_export_menu
        assert [action.objectName() for action in menu.actions()] == [
            "exportVideo_retime", "exportVideo_collection", "exportVideo_live_same"]
        action = next(action for action in menu.actions() if action.objectName() == f"exportVideo_{kind}")
        seen = []
        if response is not None:
            def respond():
                dialog = QApplication.activeModalWidget()
                assert dialog.objectName() == "liveExportSetupDialog"
                seen.append(dialog.text())
                answers = {item.text(): item for item in dialog.buttons()}
                assert ("使用默认设置继续" in answers) == can_continue
                QTest.mouseClick(answers[response], Qt.MouseButton.LeftButton)

            QTimer.singleShot(100, respond)
        _click(menu, menu.actionGeometry(action).center())
        if response is not None:
            assert len(seen) == 1 and message in seen[0], seen
        dialog = window._export_dialog
        return dialog if dialog is not None and dialog.isVisible() else None

    assert top_export("collection", "取消", "请先在胶片带选") is None
    module.import_interval_project(project)
    module.import_paths([str(alternate)])
    _wait(lambda: module.info is not None and strip.model.rowCount() == 2, "reviewed clip cards")

    def clip_rows():
        assert strip.model.rowCount() == 2
        assert all(row["kind"] == "video_clip" and row["video_clip_source"] == str(source)
                   for row in strip.model.items), strip.model.items

    def choose_source(item):
        menu = module.source_menu

        def click_action():
            action = menu.actions()[item]
            QTest.mouseClick(menu, Qt.MouseButton.LeftButton, pos=menu.actionGeometry(action).center())

        QTimer.singleShot(100, click_action)
        _click(module.source_switch)

    clip_rows()
    assert module.source_switch.visibleRegion().boundingRect() == module.source_switch.rect()
    choose_source(1)
    _wait(lambda: module.current == str(alternate) and module._canvas_path == str(alternate), "second source")
    assert strip.model.rowCount() == 0
    choose_source(0)
    _wait(lambda: module.current == str(source) and module._canvas_path == str(source), "return to reviewed source")
    clip_rows()
    _click(module.stages.button(1))
    assert top_export("live_same", "取消", "选择用作背景的底片") is None
    assert top_export("retime", "去设置", "还没有调整过变速", can_continue=True) is None and module.stage == 0
    _click(module.stages.button(1))
    default_export = top_export("retime", "使用默认设置继续", "还没有调整过变速", can_continue=True)
    assert default_export.output_kind == "retime" and default_export.snapshot["stage"] == 0 and module.stage == 1
    default_export.close()
    _click(module.stages.button(0))
    _wait(lambda: all(strip.thumbnail(row) is not None for row in strip.model.items), "clip thumbnails")
    screenshot = report.with_name(f"{report.stem}-clips.png")
    assert window.grab().save(str(screenshot)), screenshot

    assert module.play.text() == "" and module.play_mode.text() == "切换预览"
    assert module.timeline._mode == "source"
    assert absent_controls(module)
    original_clip_speed = [row.peak for row in module._timeline_intervals if row.kind == "meteor"]
    assert original_clip_speed == [1., 1.]
    assert any(row.kind == "buffer" and row.peak == 1 for row in module._timeline_intervals)
    assert any(row.kind == "nonmeteor" and row.peak == 8 for row in module._timeline_intervals)
    _click(module.play_mode)
    assert module.play_mode.text() == "切换原片" and module.timeline._mode == "retime"
    retimed = report.with_name(f"{report.stem}-preview.png")
    _wait(lambda: module._canvas_path == str(source) and not module._frame_pending, "retimed frame")
    assert window.grab().save(str(retimed)), retimed
    _click(module.play_mode)
    assert module.timeline._mode == "source"

    def card(index, modifiers=Qt.KeyboardModifier.NoModifier):
        point = strip.view.visualRect(strip.model.index(index)).center()
        QTest.mouseClick(strip.view.viewport(), Qt.MouseButton.LeftButton, modifiers, pos=point)
        QTest.qWait(30)

    def choose_speed(speed, confirmation=None, selected=0, changed=0):
        field = module.segment_speed
        module.inspector.ensureWidgetVisible(field)
        _click(field)
        field.selectAll()
        QTest.keyClicks(field, str(speed))
        feedback = []
        if confirmation is not None:
            def confirm():
                dialog = QApplication.activeModalWidget()
                if dialog is None:
                    return
                feedback.append(dialog.text())
                action = next(button for button in dialog.buttons() if button.text() == confirmation)
                QTest.mouseClick(action, Qt.MouseButton.LeftButton)

            QTimer.singleShot(120, confirm)
        QTest.keyClick(field, Qt.Key.Key_Return)
        QTest.qWait(30)
        if confirmation is not None:
            assert len(feedback) == 1 and f"已选 {selected} 个" in feedback[0] and f"其中 {changed} 个" in feedback[0]

    def meteor_speeds():
        return [row.peak for row in module._timeline_intervals if row.kind == "meteor"]

    card(0)
    stop = module._review_end
    assert module._timer.isActive() and 0 < stop < info.frames - 1
    _wait(lambda: not module._timer.isActive(), "clip preview reached its end")
    assert module.timeline.value() == stop
    choose_speed(.6)
    assert sorted(meteor_speeds()) == [.6, 1.]
    cursor = window.history.cursor
    choose_speed(.1)
    assert sorted(meteor_speeds()) == [.6, 1.] and window.history.cursor == cursor
    assert "0.25" in window._status_text.text()

    card(1, Qt.KeyboardModifier.ControlModifier)
    assert len(module._selected_clips) == 2 and sorted(meteor_speeds()) == [.6, 1.]
    assert window.history.cursor == cursor
    choose_speed(.6, "取消", selected=2, changed=1)
    assert sorted(meteor_speeds()) == [.6, 1.] and window.history.cursor == cursor
    choose_speed(.6, "应用修改", selected=2, changed=1)
    assert meteor_speeds() == [.6, .6] and window.history.cursor == cursor + 1
    _click(window.undo_button)
    assert sorted(meteor_speeds()) == [.6, 1.]

    buffered = next(row for row in module._timeline_intervals if row.kind == "buffer" and row.end - row.start >= 8)
    right_click = QPoint(timeline._x((buffered.start + buffered.end) / 2), track_y)

    def select_speed_action():
        menu = QApplication.activePopupWidget()
        assert isinstance(menu, QMenu)
        action = next(action for action in menu.actions() if action.text() == "输入区间速度…")
        QTest.mouseClick(menu, Qt.MouseButton.LeftButton, pos=menu.actionGeometry(action).center())

    def confirm_right_click_speed():
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, QInputDialog)
        field = dialog.findChild(QLineEdit)
        field.selectAll()
        QTest.keyClicks(field, "0.75")
        QTest.keyClick(field, Qt.Key.Key_Return)

    QTimer.singleShot(100, select_speed_action)
    QTimer.singleShot(200, confirm_right_click_speed)
    QTest.mouseClick(timeline, Qt.MouseButton.RightButton, pos=right_click)
    assert any(row.kind == "buffer" and row.peak == .75 for row in module._timeline_intervals)

    from PySide6.QtWidgets import QComboBox
    from studio_qt.live_video_review import interval_identity, interval_parameters
    from video_workflow_presets import load_video_preset, preset_interval_parameters

    def gap_settings():
        return {interval_identity(item): interval_parameters(module.data, module.info, item)["curve"]
                for item in module._timeline_intervals if item.kind == "nonmeteor"}

    gaps_before = gap_settings()
    gap = next(item for item in module._timeline_intervals if item.kind == "nonmeteor")
    _click(timeline, QPoint(timeline._x((gap.start + gap.end) / 2), track_y))
    curve = module.speed_curve
    module.inspector.ensureWidgetVisible(curve)
    assert curve.isVisible() and not module.segment_speed.isVisible()
    presets = curve.findChild(QComboBox)
    assert presets is not None and presets.count() >= 5
    presets.showPopup()
    options = presets.view()
    preset_index = next(index for index in range(presets.count()) if presets.itemData(index) == "quick_fast")
    _click(options.viewport(), options.visualRect(options.model().index(preset_index, 0)).center())
    gaps_after = gap_settings()
    assert {key for key in gaps_before if gaps_before[key] != gaps_after[key]} == {interval_identity(gap)}
    from studio_qt.widgets.video_speed_curve import SpeedCurveGraph, _point

    graph = curve.findChild(SpeedCurveGraph)
    module.inspector.ensureWidgetVisible(graph)
    node = next(value for value in graph.points[1:-1] if value[1] < 32.)
    node_start = _point(graph._bounds(), node).toPoint()
    node_end = node_start + QPoint(0, -8)
    before_drag = window.history.cursor
    QTest.mousePress(graph, Qt.MouseButton.LeftButton, pos=node_start)
    QTest.mouseMove(graph, node_end, delay=16)
    assert gap_settings() == gaps_after and window.history.cursor == before_drag
    QTest.mouseRelease(graph, Qt.MouseButton.LeftButton, pos=node_end)
    edited_gaps = gap_settings()
    assert window.history.cursor == before_drag + 1
    assert {key for key in gaps_after if gaps_after[key] != edited_gaps[key]} == {interval_identity(gap)}
    assert window.grab().save(str(report.with_name(f"{report.stem}-curve.png")))
    last_buffer = next(row for row, following in zip(module._timeline_intervals, module._timeline_intervals[1:])
                       if row.kind == "buffer" and following.kind == "nonmeteor")
    start = QPoint(timeline._x(last_buffer.end), track_y)
    end = QPoint(timeline._x(last_buffer.end - 5), track_y)
    QTest.mousePress(timeline, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(timeline, end)
    QTest.mouseRelease(timeline, Qt.MouseButton.LeftButton, pos=end)
    assert module.data["buffer_overrides"]
    saved = root / "speed-project.meteorqt"
    assert window.save_project(saved) and window.load_project(saved)
    _wait(module.source_ready, "reopened Qt speed project")
    assert sorted(meteor_speeds()) == [.6, 1.] and gap_settings()[interval_identity(gap)] == edited_gaps[interval_identity(gap)]
    assert module.data["buffer_overrides"]
    assert any(row.kind == "buffer" and row.peak == .75 for row in module._timeline_intervals)
    assert module.video_export_status("retime") == ("", False)

    card(0)
    retime_preset = root / "retime.meteorretime"

    def preset_action(prefix, action, path, curve=False):
        section = module.findChild(QToolButton, f"{prefix}PresetSection")
        module.inspector.ensureWidgetVisible(section)
        if not section.isChecked():
            _click(section)
        control = module.findChild(QPushButton, f"{prefix}Preset{action}")
        module.inspector.ensureWidgetVisible(control)
        clicked = []

        def choose():
            menu = control.menu()
            assert menu.isVisible()
            item = menu.actions()[int(curve)]
            QTest.mouseClick(menu, Qt.MouseButton.LeftButton, pos=menu.actionGeometry(item).center())
            clicked.append(True)

        method = "getSaveFileName" if action == "Save" else "getOpenFileName"
        with patch.object(QFileDialog, method, return_value=(str(path), "")):
            QTimer.singleShot(100, choose)
            _click(control)
            _wait(lambda: clicked, "preset menu selection", 3)

    preset_action("retime", "Save", retime_preset)
    assert retime_preset.is_file(), window._status_text.text()
    preset_doc = json.loads(retime_preset.read_text(encoding="utf-8"))
    assert str(source) not in json.dumps(preset_doc)
    assert preset_interval_parameters(load_video_preset(retime_preset, "retime"))["peak"] == .6
    card(1)
    history_before = window.history.cursor
    preset_action("retime", "Load", retime_preset)
    assert meteor_speeds() == [.6, .6] and window.history.cursor == history_before + 1
    _click(window.undo_button)
    assert sorted(meteor_speeds()) == [.6, 1.]

    card(0)
    card(1, Qt.KeyboardModifier.ShiftModifier)
    assert len(strip.selected_paths()) == 2
    _click(module.timeline, QPoint(module.timeline._x(35), 13))
    edit_cursor = module.timeline.value()
    _click(module.stages.button(1))
    clip_rows()
    assert module.timeline_pages.currentWidget() is module.live_timeline
    renamed = root / "wrong-schema.meteorsame"
    copyfile(retime_preset, renamed)
    before = json.dumps(module.data["live"], sort_keys=True)
    preset_action("same", "Load", renamed)
    assert json.dumps(module.data["live"], sort_keys=True) == before
    assert "无法载入同屏配置" in window._status_text.text()
    _click(module.live_timeline, QPoint(module.live_timeline._x(72), 13))
    other_cursor = module.timeline.value()
    assert edit_cursor != other_cursor
    _click(module.stages.button(0))
    assert module.timeline.value() == edit_cursor
    _click(module.stages.button(1))
    assert module.timeline.value() == other_cursor

    module.live_base.setCurrentIndex(module.live_base.findData(0))
    overlay = next(index for index, row in enumerate(strip.model.items)
                   if row["path"] == f"meteor-clip:{source}:1")
    card(overlay)
    module.inspector.ensureWidgetVisible(module.overlay_add)
    _click(module.overlay_add)
    assert module.data["live"]["overlay_indices"] == [1]
    _click(module.play_mode)
    try:
        _wait(lambda: module._play_kind == "same" and not module._prepare_pending, "same-screen preview", 35)
    except AssertionError as exc:
        batch = module._live_ready_batch
        changed = {key: (value, module.data["live"].get(key)) for key, value in batch[2]["live"].items()
                   if value != module.data["live"].get(key)} if batch else {}
        raise AssertionError((module.live_hint.isVisible(), module.live_progress.text(),
                              window._status_text.text(), module._prepare_pending, bool(batch), module._play_kind,
                              module._jobs.activeThreadCount(), changed)) from exc
    if module._timer.isActive():
        _click(module.play)
    assert module.play_mode.text() == "切换原片"
    same = report.with_name(f"{report.stem}-same.png")
    assert window.grab().save(str(same)), same
    _click(module.play_mode)
    assert module._play_kind == "source"
    _click(module.play_mode)
    _wait(lambda: module._play_kind == "same", "return to same-screen preview")

    _click(module.stages.button(0))
    same_export = top_export("live_same")
    assert same_export.snapshot["stage"] == 1 and same_export.snapshot["output_plan"]["output_frames"] > 0
    same_export.close()
    QTest.qWait(60)
    card(0)
    card(1, Qt.KeyboardModifier.ControlModifier)
    clip_destination = root / "selected-outputs"
    clip_destination.mkdir()
    selected = strip.selected_paths()
    before_scan = json.dumps(module.data["scan"], sort_keys=True)

    def open_card_export(index, count, kind="clips"):
        submenu = []

        def choose_action():
            menu = QApplication.activePopupWidget()
            action = next(action for action in menu.actions() if action.text() == f"导出所选 {count} 段")
            submenu.append(action.menu())
            menu.setActiveAction(action)
            QTest.keyClick(menu, Qt.Key.Key_Right)

        def choose_kind():
            menu = submenu[0]
            names = [action.text() for action in menu.actions()]
            assert names == (["分别导出 MP4", "导出为合集 MP4"] if count > 1 else ["分别导出 MP4"]), names
            target = menu.actions()[kind == "collection"]
            QTest.mouseClick(menu, Qt.MouseButton.LeftButton, pos=menu.actionGeometry(target).center())

        point = strip.view.visualRect(strip.model.index(index)).center()
        QTimer.singleShot(100, choose_action)
        QTimer.singleShot(240, choose_kind)
        QTest.mouseClick(strip.view.viewport(), Qt.MouseButton.RightButton, pos=point)
        context = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, point, strip.view.viewport().mapToGlobal(point))
        QApplication.sendEvent(strip.view.viewport(), context)
        _wait(lambda: window._export_dialog is not None and window._export_dialog.isVisible(),
              f"selected {kind} settings dialog", 3)
        dialog = window._export_dialog
        assert dialog and dialog.isVisible() and len(dialog.clip_keys) == count and dialog.output_kind == kind
        _wait(lambda: dialog._source_media.get("has_audio") is True, "selected source audio metadata")
        assert dialog.clip_before.value() == dialog.clip_after.value() == 0
        assert dialog.clip_before.isVisible() and dialog.clip_after.isVisible()
        assert dialog.output_name.isVisible() and dialog.destination.isVisible()
        dialog.destination.setText(str(clip_destination))
        return dialog

    first = open_card_export(1, 2)
    assert first.clip_keys == selected and strip.selected_paths() == selected
    first.close()
    QTest.qWait(60)
    assert not any(clip_destination.iterdir())
    first = open_card_export(1, 2)
    first.output_name.setText("轨迹")
    project_quality = module.export_quality()
    quality = first.quality_group.button(1)
    _click(quality, QPoint(8, quality.rect().center().y()))
    assert (first.form_values()["quality"], module.export_quality()) == (1, project_quality)
    first.include_audio.setChecked(False)
    first.resolution.setCurrentIndex(first.resolution.findData(-1))
    first.custom_resolution.setValue(180)
    _click(first.start_button)
    _wait(lambda: first.result_path is not None, "two selected MP4 clips")
    output_paths = sorted(Path(first.result_path).glob("*.mp4"))
    assert [path.name for path in output_paths] == ["轨迹_001.mp4", "轨迹_002.mp4"]
    metadata = [probe_video_export_source(path) for path in output_paths]
    assert all((row["frames"], row["width"], row["height"], row["has_audio"]) == (4, 240, 180, False)
               for row in metadata), metadata
    first.close()
    QTest.qWait(60)
    collection = open_card_export(1, 2, "collection")
    collection.output_name.setText("选中合集.mp4")
    collection.clip_before.setValue(1.)
    collection.clip_after.setValue(1.)
    _click(collection.start_button)
    _wait(lambda: collection.result_path is not None, "selected collection with overlapping padding", 45)
    collection_media = probe_video_export_source(Path(collection.result_path) / "选中合集.mp4")
    assert collection_media["frames"] == 92 and collection_media["has_audio"], collection_media
    collection.close()
    QTest.qWait(60)
    card(1)
    _click(module.stages.button(1))
    second = open_card_export(1, 1)
    second.output_name.setText("单段.mp4")
    _click(second.start_button)
    _wait(lambda: second.result_path is not None, "single selected MP4 from same-screen")
    output_paths = list(Path(second.result_path).glob("*.mp4"))
    assert [path.name for path in output_paths] == ["单段.mp4"]
    summary = probe_video_export_source(output_paths[0])
    assert summary["frames"] == 4 and summary["has_audio"], summary
    assert json.dumps(module.data["scan"], sort_keys=True) == before_scan
    second.close()

    ratios = {}
    minimum = window.minimumSize()
    for width, height in ((1050, 670), (minimum.width(), minimum.height())):
        window.resize(width, height)
        QTest.qWait(60)
        assert module.source_switch.visibleRegion().boundingRect() == module.source_switch.rect()
        canvas_ratio = module.canvas.viewport_rect().height() / window.height()
        assert canvas_ratio >= .55, (width, height, canvas_ratio)
        ratios[f"{width}x{height}"] = round(canvas_ratio, 3)

    module.load_state({})
    bad = root / "unreadable.mp4"
    bad.write_bytes(b"unreadable source")
    with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(bad)], "")):
        _click(center)
    _wait(lambda: "无法打开视频" in window._status_text.text() or "无法读取视频" in window._status_text.text(),
          "failed video read", 8)
    assert center.isVisible() and not module.timeline_pages.isVisible() and not module.can_export()
    with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(source)], "")):
        _click(center)
    _wait(module.source_ready, "recover from unreadable video by choosing a new file")
    record["native"] = _native_dpi(window)
    record["live_clip_filmstrip"] = {"empty_before_review": True, "reviewed_clips": 2,
                                    "switches_between_two_videos": True, "clip_stop_frame": stop,
                                    "independent_cursors": [edit_cursor, other_cursor], "batch_selection": True,
                                    "speed_0_6_round_trip": True, "timeline_add_before_scan": True,
                                    "right_click_buffer_speed": .75, "failed_import_recovery": True,
                                    "context_exports": {"multiple": 2, "single": 1, "frames_each": 4, "cancel": True,
                                                        "collection_frames": 92, "resized": [240, 180],
                                                        "audio_switch": True, "named_outputs": True},
                                    "top_export_preconditions": {"fixed_three_choices": True,
                                                                 "missing_setup_prompt": True,
                                                                 "cross_stage_snapshots": True},
                                    "preset_roundtrip_and_foreign_type_rejection": True,
                                    "canvas_ratios": ratios,
                                    "screenshots": [str(path) for path in (empty, screenshot, retimed, same)]}


def absent_controls(module):
    from PySide6.QtWidgets import QAbstractButton

    forbidden = ("导入文件夹", "载入区间项目", "时间线工具", "标记流星片段", "轨迹学习",
                 "训练个人模型", "保存区间项目", "恢复上次编辑")
    return all(not any(name in button.text() for name in forbidden)
               for button in module.findChildren(QAbstractButton))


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
    _click(camera.play_mode)
    assert camera._play_kind == "retime" and camera.play_mode.text() == "切换原片"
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
    from PySide6.QtWidgets import QToolButton, QWidget

    _observe_native_window(window, record, report, "M3.4")
    left, right, bottom = (window.findChild(QToolButton, f"toggle{side}PanelButton")
                           for side in ("Left", "Right", "Bottom"))
    view = window.findChild(QToolButton, "viewMenuButton")
    dock = window.findChild(QWidget, "bottomPanel")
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
        if key in ("live_video", "timelapse_video"):
            assert not right.isEnabled() and not bottom.isEnabled() and not window.export_button.isEnabled(), key
            continue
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
    before = canvas.viewport_rect()
    QTest.keyClick(canvas, Qt.Key.Key_L, Qt.KeyboardModifier.ControlModifier)
    QTest.qWait(45)
    rail = window.log_rail
    assert window.log_panel.isVisible() and not window.log_panel.isWindow()
    assert window.log_panel.parentWidget() is rail and rail.button.isChecked()
    assert rail.mapToGlobal(rail.rect().topRight()).x() < canvas.mapToGlobal(canvas.rect().topLeft()).x()
    assert dock.isVisible() and window.filmstrip.isVisible()
    narrowed = canvas.viewport_rect()
    assert narrowed.height() == before.height() and narrowed.width() < before.width()
    width = window.log_panel.width()
    center = rail.sash.rect().center()
    QTest.mousePress(rail.sash, Qt.MouseButton.LeftButton, pos=center)
    QTest.mouseMove(rail.sash, center + QPoint(26, 0), delay=35)
    QTest.mouseRelease(rail.sash, Qt.MouseButton.LeftButton, pos=center + QPoint(26, 0))
    _wait(lambda: window.log_panel.width() > width and canvas.viewport_rect().width() < narrowed.width(),
          f"Log sash resize from {width}, resulting width {window.log_panel.width()}", 2)
    _click(dock.findChild(QWidget, "bottomPanelCollapseButton"))
    assert not dock.isVisible() and not bottom.isChecked()
    _click(window.findChild(QWidget, "bottomPanelExpandButton"))
    assert dock.isVisible() and bottom.isChecked()
    _click(window.log_panel.findChild(QWidget, "closeRuntimeLogButton"))
    assert window.filmstrip.isVisible() and not window.log_panel.isVisible() and rail.button.isVisible()
    assert canvas.viewport_rect() == before
    record["workspace_layout"] = {"right_panel_workspaces": ["screening", "alignment", "composite", "darkroom"],
                                  "video_panels_wait_for_decode": True,
                                  "mixed_zen_restored": True, "left_log_docked_and_resizable": True,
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
    from studio_qt.project_state import read_project

    assert window.current_module == "home" and window.pages.currentWidget() is window.home
    record["native"] = _native_dpi(window)
    if os.environ.get("METEOR_QT_SMOKE_REQUIRE_150_DPI") == "1":
        assert record["native"] == {"platform": "windows", "dpr": 1.5, "GetDpiForWindow": 144}, record["native"]
    project_name = "银拱烟测"
    project = root / f"{project_name}.meteorqt"
    _click(window.home.findChild(QPushButton, "workflow_composite"))
    mode = window.composite.empty_mode
    mode.setFocus()
    QTest.keyClick(mode, Qt.Key.Key_End)
    assert window.current_module == "composite" and window.composite.mode == "panorama"
    assert window.save_project(project) and window.project_path == project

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
    from PySide6.QtWidgets import QAbstractButton, QTreeWidget

    from ctypes import c_void_p, windll

    record["native"] = _native_dpi(window)
    assert record["native"] == {"platform": "windows", "dpr": 1.5, "GetDpiForWindow": 144}, record["native"]
    assert windll.user32.IsWindowVisible(c_void_p(int(window.winId())))
    assert window.current_module == "home"
    for key in ("screening", "alignment", "composite", "darkroom"):
        step = window.findChild(QAbstractButton, f"workflow_{key}")
        assert step is not None and step.isVisible(), key
    _click(window.findChild(QAbstractButton, "workflow_screening"))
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
    previous_focal = window.alignment.reference_focal.value()
    window.alignment.reference_focal.setValue(24 if previous_focal != 24 else 30)
    edited_focal = window.alignment.reference_focal.value()
    local_step = window.history.cursor
    window.alignment.canvas.setFocus()
    QTest.keyClick(window.alignment.canvas, Qt.Key.Key_H,
                   Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier)
    _wait(lambda: window.history_window.isVisible(), "floating history shortcut")
    assert not window.history_window.isModal() and window.filmstrip.isVisible()
    history = window.findChild(QTreeWidget, "operationHistoryList")
    assert history is not None and history.isVisible()
    rows = [history.topLevelItem(row) for row in range(history.topLevelItemCount())]
    assert {row.data(0, Qt.ItemDataRole.UserRole) for row in rows} == {before_handoff + 1, local_step}
    crossed = next(row for row in rows if "带入对齐" in row.text(1))
    assert not crossed.flags() & Qt.ItemFlag.ItemIsSelectable
    _click(history.viewport(), history.visualItemRect(crossed).center())
    window.jump_from_history_panel(before_handoff)
    assert window.current_module == "alignment" and window.history.cursor == local_step
    local = next(row for row in rows if row.text(1) == "本段操作前")
    _click(history.viewport(), history.visualItemRect(local).center())
    assert window.current_module == "alignment" and window.alignment.sources
    assert window.alignment.reference_focal.value() == previous_focal
    redo = next(history.topLevelItem(row) for row in range(history.topLevelItemCount())
                if history.topLevelItem(row).data(0, Qt.ItemDataRole.UserRole) == local_step)
    _click(history.viewport(), history.visualItemRect(redo).center())
    assert window.alignment.reference_focal.value() == edited_focal
    record["m35"] = {"home_pipeline_visible": True, "direct_tool_workspace": True,
                     "empty_project_workspace": "screening",
                     "undo_handoff_from_other_workspace": True, "redo_handoff": True,
                     "history_panel_shortcut": True, "local_history_row_click": True, "undo_tooltip": history_tip,
                     "history_handoff_row_disabled": True,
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


def run(app, window_type, *, workbench_type=None):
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
    use_workbench = profile in {"project-tabs", "photo-workflow", "recent-project-loading", "home-lifecycle", "scan-modal",
                                "scan-auto-refine", "hybrid-video-scan", "live-composite", "live-review", "live-background-drag"}

    # Windows can hold a panorama source's read mapping until process exit.
    with tempfile.TemporaryDirectory(prefix="qt-smoke-", dir=report.parent,
                                     ignore_cleanup_errors=profile == "m33") as directory:
        root = Path(directory)
        os.environ["METEOR_RUNTIME_LOG"] = str(root / "runtime.log")
        os.environ["METEOR_CACHE_CONFIG"] = str(root / "cache-settings.json")
        os.environ["METEOR_CACHE_DIR"] = str(root / "cache")
        try:
            target = workbench_type if use_workbench else window_type
            window = target(autosave_path=autosave, settings=QSettings(str(settings), QSettings.Format.IniFormat),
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
                    if profile == "live-background-drag":
                        from studio_qt.packaged_live_review_smoke import check_background_drag

                        check_background_drag(window, root, report, record, click=_click, wait=_wait, native_dpi=_native_dpi)
                        record["passed"] = True
                        return
                    if profile == "live-review":
                        from studio_qt.packaged_live_review_smoke import check

                        check(window, root, report, record, click=_click, wait=_wait, native_dpi=_native_dpi)
                        record["passed"] = True
                        return
                    if profile == "live-composite":
                        from studio_qt.packaged_live_composite_smoke import check

                        check(window, root, report, record, click=_click, wait=_wait, native_dpi=_native_dpi)
                        record["passed"] = True
                        return
                    if profile == "hybrid-video-scan":
                        from studio_qt.packaged_dynamic_scan_smoke import check

                        check(window, root, report, record, click=_click, wait=_wait, native_dpi=_native_dpi)
                        record["passed"] = True
                        return
                    if profile == "scan-auto-refine":
                        from studio_qt.packaged_photo_workflow_smoke import check_automatic_refinement

                        check_automatic_refinement(window, root, report, record,
                                                   click=_click, wait=_wait, native_dpi=_native_dpi)
                        record["passed"] = True
                        return
                    if profile == "home-lifecycle":
                        from studio_qt.packaged_photo_workflow_smoke import check_home_lifecycle

                        check_home_lifecycle(window, root, source, report, record,
                                             click=_click, wait=_wait, native_dpi=_native_dpi)
                        record["passed"] = True
                        return
                    if profile == "scan-modal":
                        from studio_qt.packaged_photo_workflow_smoke import check_scan_modal

                        check_scan_modal(window, root, report, record, click=_click, wait=_wait, native_dpi=_native_dpi)
                        record["passed"] = True
                        return
                    if profile == "recent-project-loading":
                        from studio_qt.packaged_photo_workflow_smoke import check_recent_open

                        check_recent_open(window, root, report, record, click=_click, wait=_wait, native_dpi=_native_dpi)
                        record["passed"] = True
                        return
                    if profile == "photo-workflow":
                        from studio_qt.packaged_photo_workflow_smoke import check

                        check(window, root, report, record, click=_click, wait=_wait, native_dpi=_native_dpi)
                        record["passed"] = True
                        return
                    if profile == "project-tabs":
                        _check_project_tabs(window, root, report, record)
                        record["passed"] = True
                        return
                    if profile == "live-playhead":
                        _check_live_playhead(window, root, report, record)
                        record["passed"] = True
                        return
                    if profile == "live-clip-filmstrip":
                        _check_live_clip_filmstrip(window, root, report, record)
                        record["passed"] = True
                        return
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
                    if use_workbench:
                        for project in list(window.projects.values()):
                            window._remove_project(project)
                    else:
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
