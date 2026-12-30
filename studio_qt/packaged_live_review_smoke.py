"""Native Qt regression for grouped near tracks, clip loops and in-place rejection."""
import json
import os
from pathlib import Path
from threading import Event
from unittest.mock import patch

from PySide6.QtCore import QPoint, QPointF, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QApplication, QDoubleSpinBox, QFileDialog, QInputDialog, QLabel,
                               QMenu, QPushButton, QTabBar, QToolButton)

from studio_qt.packaged_dynamic_scan_smoke import choose_ground_mask
from studio_qt.tests.acceptance_fixtures import snapshots


def check_background_drag(workbench, root, report, record, *, click, wait, native_dpi):
    if os.environ.get("METEOR_QT_SMOKE_LIVE_FRAME_CACHE") == "1":
        return check_display_frame_cache(workbench, root, record, wait=wait, native_dpi=native_dpi)
    if os.environ.get("METEOR_QT_SMOKE_LIVE_GROUND") == "1":
        return check_ground_exclusion(workbench, root, record, wait=wait, native_dpi=native_dpi)
    if os.environ.get("METEOR_QT_SMOKE_LIVE_CURVES") == "1":
        return check_custom_curves(workbench, root, report, record, wait=wait, native_dpi=native_dpi)
    if os.environ.get("METEOR_QT_SMOKE_LIVE_BATCH_CURVE") == "1":
        return check_batch_gap_curve(workbench, root, report, record, wait=wait, native_dpi=native_dpi)
    if os.environ.get("METEOR_QT_SMOKE_LIVE_SEARCH") == "1":
        return check_candidate_search(workbench, root, report, record, wait=wait, native_dpi=native_dpi)
    fixture = Path(os.environ["METEOR_QT_SMOKE_LIVE_REVIEW_FIXTURE"]).resolve(strict=True)
    data = json.loads(fixture.read_text(encoding="utf-8"))
    data["candidates"] = [data["candidates"][0]]
    data["qt_buffer_seconds"] = .3
    data["qt_live"] = {"base_index": -1, "base_mode": "manual", "overlay_group": [0], "overlay_indices": [0],
                       "source_bounds": [2, 148], "onset_min": 0., "onset_max": 0.}
    reviewed = root / "background-drag.json"
    reviewed.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    workbench.resize(1280, 800)
    home = workbench.home_page.home
    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(reviewed), "")):
        click(home.findChild(QPushButton, "homeOpenProject"))
    wait(lambda: workbench.current_project is not None, "isolated reviewed project opens")
    video = workbench.current_project.live_video
    wait(video.source_ready, "source preview decoded")
    choose_ground_mask(click, wait)
    click(video.stages.button(1))
    axis = video.live_timeline
    start, end = data["candidates"][0]["frame"], data["candidates"][0]["last_frame"] + 1
    halfway = (start + end) // 2
    assert halfway * 2 == start + end and axis.bounds == (2, 148)

    def drag_background_end(target):
        y = round(axis._track_rect().center().y())
        QTest.mousePress(axis, Qt.MouseButton.LeftButton, pos=QPoint(axis._x(axis.bounds[1]), y))
        QTest.mouseMove(axis, QPoint(axis._x(target), y), delay=16)
        QTest.mouseRelease(axis, Qt.MouseButton.LeftButton, pos=QPoint(axis._x(target), y))
        QApplication.processEvents()
        return axis.bounds[1]

    original_base = axis.base
    excluded_endpoint = drag_background_end(halfway)
    assert excluded_endpoint < start and video._live_background_native == (), excluded_endpoint
    included_endpoint = drag_background_end(halfway + 1)
    assert included_endpoint > end and video._live_background_native == (0,), included_endpoint
    assert video.live_count.text() == "原片保留 1 · 手动 0 · 随机 0"
    assert axis.base == original_base and video.live_background_end.value() == included_endpoint / video.info.fps
    proof = report.with_suffix(".background.png")
    assert workbench.grab().save(str(proof))
    assert drag_background_end(halfway) == excluded_endpoint
    assert video._live_background_native == () and video.data["live"]["overlay_indices"] == [0]
    record["native"] = native_dpi(workbench)
    record["background_drag"] = {"half": halfway, "exclusion_edge": excluded_endpoint,
                                  "inclusion_edge": included_endpoint, "base_unchanged": True,
                                  "overlay_restored": True, "screenshot": str(proof)}


def _click_ready(widget, point=None):
    assert widget is not None and widget.isVisible() and widget.isEnabled()
    point = widget.visibleRegion().boundingRect().center() if point is None else point
    assert widget.visibleRegion().contains(point), (widget.objectName(), point)
    QTest.mouseClick(widget, Qt.MouseButton.LeftButton, pos=point)
    QApplication.processEvents()


def check_display_frame_cache(workbench, root, record, *, wait, native_dpi):
    import time

    import cv2
    import numpy as np

    def make_source(path, offset):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 25., (320, 180))
        assert writer.isOpened(), path
        try:
            for frame in range(88):
                writer.write(np.full((180, 320, 3), (frame, 110, offset), np.uint8))
        finally:
            writer.release()

    first, second, replacement = (root / f"{name}.mkv" for name in ("source", "second", "replacement"))
    for path, offset in ((first, 40), (second, 80), (replacement, 120)):
        make_source(path, offset)
    fixture = root / "display-cache-project.json"
    fixture.write_text(json.dumps({
        "workflow": "meteor_intervals", "video_path": str(first), "candidates": [],
        "manual_ranges": [[15, 27], [47, 53]], "qt_meteor_speed": 50, "transition_seconds": .1,
        "qt_background_speed": 8,
    }), encoding="utf-8")
    workbench.resize(1280, 800)
    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(fixture), "")):
        _click_ready(workbench.home_page.home.findChild(QPushButton, "homeOpenProject"))
    wait(lambda: workbench.current_project is not None, "display-cache fixture opens")
    project = workbench.current_project
    video = project.live_video
    wait(video.source_ready, "first cache fixture frame is displayed")
    choose_ground_mask(_click_ready, wait)
    decoder, cache = video._frame_decoder, video._display_frames

    def frame_presented(index, red=40):
        canvas = video.canvas
        if canvas.presented_frame != (video._frame_version, index):
            return False
        color = canvas.image_for_thumbnail().pixelColor(20, 20)
        return (color.red(), color.green(), color.blue()) == (red, 110, index)

    def timeline_point(frame):
        return QPoint(video.timeline._x(frame), 5)

    def seek(frame, red=40):
        _click_ready(video.timeline, timeline_point(frame))
        actual = video._source_frame_at(frame)
        wait(lambda: frame_presented(actual, red), f"exact displayed frame {actual}/{red}")

    metrics = {}
    for cached in (False, True):
        cache.clear()
        cache.enabled = cached
        cache.byte_limit = 0
        cache._memory_checked = float("-inf")
        before = decoder.reads
        started = time.monotonic()
        for _ in range(3):
            for frame in (16, 19, 22, 19):
                seek(frame)
        metrics["cached" if cached else "uncached"] = {
            "reads": decoder.reads - before, "seconds": round(time.monotonic() - started, 3),
        }
    assert metrics["uncached"]["reads"] == 12 and metrics["cached"]["reads"] == 3, metrics
    assert cache.hits >= 9 and 0 < cache.bytes_used <= cache.byte_limit

    QTest.mousePress(video.timeline, Qt.MouseButton.LeftButton, pos=timeline_point(29))
    QTest.mouseMove(video.timeline, timeline_point(35))
    QTest.mouseMove(video.timeline, timeline_point(56))
    QTest.mouseRelease(video.timeline, Qt.MouseButton.LeftButton, pos=timeline_point(56))
    wait(lambda: frame_presented(56) and video._frame_job is None, "latest real slider drag wins")
    before = decoder.reads
    seek(19)
    assert decoder.reads == before, "rewind reused the display image"

    key = next(iter(video._clip_cards))
    strip = project.filmstrip
    item = strip.model.index(strip.model.rows[key])
    _click_ready(strip.view.viewport(), strip.view.visualRect(item).center())
    lead, stop = video._review_loop_range
    visited = []
    video.timeline.valueChanged.connect(visited.append)
    wait(lambda: sum(a == stop and b == lead for a, b in zip(visited, visited[1:])) >= 2,
         "two real playback loops retain the current frame window")
    _click_ready(video.play)
    wait(lambda: video._frame_job is None, "loop paused and any in-flight frame finished")
    assert all(cache.contains(index) for index in range(lead, stop + 1))

    _click_ready(video.stages.button(2))
    _click_ready(video.play_mode)
    assert video._play_kind == "retime"
    seekable = next(i for i in range(video.timeline.maximum())
                    if video._source_frame_at(i) == video._source_frame_at(i + 1))
    seek(seekable)
    before = decoder.reads
    seek(seekable + 1)
    assert decoder.reads == before
    _click_ready(video.play_mode)
    assert video._play_kind == "source"
    wait(lambda: video._frame_job is None, "settled after switching back to original")

    cache._memory_checked = float("-inf")
    with patch("studio_qt.video_display_frames.display_frame_budget", return_value=320 * 180 * 3 * 2):
        for frame in (69, 70, 71):
            seek(frame)
        assert cache.frame_bytes > 0 and 0 < cache.bytes_used <= cache.byte_limit
        assert len(cache._frames) <= 2

    failures = []
    original_read = decoder.read

    def fail_once(version, index):
        if index == 77:
            decoder.release()
            raise ValueError("display-cache fixture read error")
        return original_read(version, index)

    with (patch.object(decoder, "read", side_effect=fail_once),
          patch.object(project, "show_error", side_effect=lambda message, *args, **kwargs: failures.append(message))):
        _click_ready(video.timeline, timeline_point(77))
        wait(lambda: len(failures) == 1 and not video._frame_pending, "recoverable foreground decode error")
    seek(77)

    with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(second)], "")):
        _click_ready(video.append_video)

    def switch_to(path):
        def choose():
            menu = video.source_menu
            action = next((item for item in menu.actions() if item.text() == path.name), None)
            if action is not None and menu.isVisible():
                _click_ready(menu, menu.actionGeometry(action).center())
            elif menu.isVisible():
                menu.close()

        QTimer.singleShot(50, choose)
        _click_ready(video.source_switch)

    switch_to(second)
    wait(lambda: video.current == str(second) and video.source_ready(), "second source selected with its own pixels")
    choose_ground_mask(_click_ready, wait)
    seek(77, 80)
    switch_to(first)
    wait(lambda: video.current == str(first) and video.source_ready(), "back to first source")
    seek(77)
    wait(lambda: decoder.capture is None, "paused source releases the decoder while retaining its cached images")
    version = video._frame_version
    replacement.replace(first)
    wait(lambda: video.source_ready() and video._frame_version != version and frame_presented(77, 120),
         "file watcher invalidates and replaces the displayed pixels at the same path")
    record["native"] = native_dpi(workbench)
    record["display_cache"] = {**metrics, "rewind_cache_hit": True, "true_loops": 2,
                               "retime_reused_source": True, "bounded_cache_bytes": 320 * 180 * 3 * 2,
                               "drag_last_request": True, "source_switch": True, "path_replacement": True,
                               "read_error_recovery": True, "idle_release": True}


def check_candidate_search(workbench, root, report, record, *, wait, native_dpi):
    from copy import deepcopy
    from shutil import copyfile

    import numpy as np
    from PySide6.QtGui import QInputMethodEvent
    from video_ground_mask import encode_mask

    fixture = Path(os.environ["METEOR_QT_SMOKE_LIVE_REVIEW_FIXTURE"]).resolve(strict=True)
    payload = json.loads(fixture.read_text(encoding="utf-8"))
    original = Path(payload["video_path"]).resolve(strict=True)
    inputs = snapshots([fixture, original])
    source = root / f"C0085{original.suffix}"
    copyfile(original, source)
    first, second = payload["candidates"]
    second["thumbnail_frame"] = first["thumbnail_frame"] + 4
    candidates = [{"frame": 110, "last_frame": 112, "decision": "exclude", "accepted": False,
                   "score": 12, "lines": [[.06, .12, .15, .12]]} for _ in range(100)]
    for number, frame in ((1, 40), (11, 80), (100, 130)):
        candidates[number - 1].update(frame=frame, last_frame=frame + 2, decision="meteor", accepted=True, score=70)
    candidates[36:38] = first, second
    payload.update(video_path=str(source), candidates=candidates, candidate_filter="全部", merge_nearby=True,
                   merge_gap_seconds=.2, ground_exclusion=encode_mask(np.zeros((80, 160), np.uint8)))
    payload["qt_live"] = {"base_index": -1, "base_mode": "manual", "overlay_group": [36, 37],
                          "overlay_indices": [36, 37], "source_bounds": [2, 148], "onset_min": 0., "onset_max": 0.}
    reviewed = root / "candidate-search.json"
    reviewed.write_text(json.dumps(payload), encoding="utf-8")
    workbench.resize(1280, 800)
    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(reviewed), "")):
        _click_ready(workbench.home_page.home.findChild(QPushButton, "homeOpenProject"))
    wait(lambda: workbench.current_project is not None, "number-search project opens")
    project = workbench.current_project
    video, strip = project.live_video, project.filmstrip
    wait(video.source_ready, "number-search source image is ready")
    assert "序号" in strip.search.placeholderText()
    group = next(key for key, row in video._clip_cards.items() if set(row["members"]) == {36, 37})
    ordinary = {number: next(key for key in strip.model.rows if number in strip.raw_item(key)["candidate_labels"])
                for number in (1, 11, 100)}
    full_order = tuple(strip.model.rows)
    decisions = deepcopy(video._rows())
    overlays = tuple(video._live_state()["overlay_indices"])

    def enter(query):
        strip.search.setFocus()
        QTest.keyClick(strip.search, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        if not query:
            QTest.keyClick(strip.search, Qt.Key.Key_Backspace)
        elif query.isascii():
            QTest.keyClicks(strip.search, query)
        else:
            commit = QInputMethodEvent()
            commit.setCommitString(query)
            QApplication.sendEvent(strip.search, commit)
        QApplication.processEvents()
        assert strip.search.text() == query

    def expect(number, key):
        assert tuple(strip.model.rows) == (key,)
        assert strip.matched_candidate_number(key) == number
        assert strip.model.items[0]["list_label"].startswith(f"#{number} · ")

    for number, key in ordinary.items():
        enter(str(number))
        expect(number, key)
    enter("#999")
    assert not strip.model.rows
    enter("")
    assert tuple(strip.model.rows) == full_order
    enter("C0085")
    assert tuple(strip.model.rows) == full_order
    annotation = strip.annotation_key(ordinary[11])
    project._set_filmstrip_annotations((annotation,), {"label": "314159", "flag": "flagged"})
    enter("314159")
    assert tuple(strip.model.rows) == (ordinary[11],) and strip.matched_candidate_number(ordinary[11]) is None
    enter("#314159")
    assert not strip.model.rows
    strip.flag_filter.setCurrentIndex(strip.flag_filter.findData("flagged"))
    enter("#38")
    assert not strip.model.rows
    enter("11")
    expect(11, ordinary[11])
    strip.flag_filter.setCurrentIndex(strip.flag_filter.findData(""))
    _click_ready(video.candidate_filter.button(3))
    enter("#38")
    assert not strip.model.rows
    _click_ready(video.candidate_filter.button(0))

    for stage in (0, 2, 1):
        if video.stage != stage:
            _click_ready(video.stages.button(stage))
        enter(" ＃00038 ")
        expect(38, group)
        index = strip.model.index(0)
        _click_ready(strip.view.viewport(), strip.view.visualRect(index).center())
        assert video._active() == 37 and video._filmstrip_focus == group
        assert video.selected_clip_keys() == (group,)
        if stage != 1:
            assert video._review_loop_members == (37,)
        else:
            assert tuple(video._live_state()["overlay_indices"]) == overlays
        if video._timer.isActive():
            _click_ready(video.play)
        wait(lambda: abs(video._source_frame - second["thumbnail_frame"]) < 4,
             f"stage {stage} decodes the searched member")
    assert workbench.grab().save(str(report.with_suffix(".search.png")))
    enter("")
    assert tuple(strip.model.rows) == full_order
    _click_ready(video.manage_overlays)
    video.inspector.ensureWidgetVisible(video.overlay_manager_search)
    video.overlay_manager_search.setFocus()
    QTest.keyClicks(video.overlay_manager_search, "#38")
    assert video.overlay_manager.currentItem().text(0).startswith("#38 · ")
    video.inspector.ensureWidgetVisible(video.overlay_manager_action)
    _click_ready(video.overlay_manager_action)
    assert tuple(video._live_state()["overlay_indices"]) == (36,)
    assert video._live_request()[4]["overlay_indices"] == (36,)
    assert "加回" in video.overlay_manager_action.text()
    _click_ready(video.overlay_manager_action)
    assert tuple(video._live_state()["overlay_indices"]) == overlays
    assert video._rows() == decisions and snapshots([fixture, original]) == inputs
    record["native"] = native_dpi(workbench)
    record["candidate_search"] = {"full_number_hits": [1, 11, 100], "member": 38,
                                   "stages": [0, 2, 1], "preserves_card_and_decisions": True,
                                   "clear_empty_annotation_and_source_search": True,
                                   "flag_and_candidate_filters": True,
                                   "same_card_second_overlay_removed_and_restored_independently": True}


def check_ground_exclusion(workbench, root, record, *, wait, native_dpi):
    import numpy as np

    from video_ground_mask import decode_mask, encode_mask

    fixture = Path(os.environ["METEOR_QT_SMOKE_LIVE_REVIEW_FIXTURE"]).resolve(strict=True)
    data = json.loads(fixture.read_text(encoding="utf-8"))
    source = Path(data["video_path"]).resolve(strict=True)
    inputs = snapshots([fixture, source])
    upper = np.zeros((80, 160), np.uint8)
    upper[:38] = 255
    saved = encode_mask(upper)
    data.update(ground_exclusion=saved, refine_after_scan=False, candidate_filter="全部")
    data["candidates"] = [
        {"frame": frame, "last_frame": frame + 6, "accepted": decision != "exclude", "decision": decision,
         "category": "meteor", "score": 95, "lines": [[.2, y, .35, y + .02]], **extra}
        for frame, y, decision, extra in (
            (20, .2, "auto", {}),
            (40, .7, "auto", {"ground_review_risk": "recurrent_ground_light"}),
            (60, .2, "meteor", {"manual_track": True}),
            (80, .2, "exclude", {}),
            (100, .7, "auto", {}),
        )
    ]
    original = [True, True, True, False, True]
    removed = [False, False, True, False, True]
    reviewed = root / "ground-review.json"
    reviewed.write_text(json.dumps(data), encoding="utf-8")
    home = workbench.home_page.home
    workbench.resize(1280, 800)

    def open_project(path):
        workbench.show_home()
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            _click_ready(home.findChild(QPushButton, "homeOpenProject"))
        wait(lambda: workbench.current_project is not None, "isolated ground project opens")
        project = workbench.current_project
        video = project.live_video
        wait(video.source_ready, "source image decodes")
        settled = []
        QTimer.singleShot(150, lambda: settled.append(True))
        wait(lambda: settled, "initial mask prompt state settles")
        return project, video

    def decisions(video):
        return [row["accepted"] for row in video._rows()]

    def close(project):
        tab = next(key for key, value in workbench.projects.items() if value is project)
        assert workbench.close_project_tab(tab) is not False

    project, video = open_project(reviewed)
    assert video._ground_dialog is None and video.scan_button.isEnabled()
    assert decisions(video) == original
    assert [video.stages.button(index).text() for index in (0, 2, 1)] == ["筛选过滤", "变速", "同屏"]
    assert video.exclude_ground.isVisible() and video.exclude_ground.isEnabled()
    _click_ready(video.exclude_ground)
    assert decisions(video) == removed
    assert video._rows()[2:5] == data["candidates"][2:5]
    assert "2 条" in video.ground_exclusion_status.text()
    history = len(project.history.entries)
    _click_ready(video.exclude_ground)
    assert len(project.history.entries) == history and "没有命中" in video.ground_exclusion_status.text()
    _click_ready(video.undo_exclude_ground)
    assert decisions(video) == original
    _click_ready(video.exclude_ground)
    formal = root / "ground-confirmed.meteorqt"
    assert project.save_project(formal) is not False
    close(project)

    project, video = open_project(formal)
    assert video._ground_dialog is None and video.scan_button.isEnabled() and decisions(video) == removed
    workbench.resize(700, 446)
    QApplication.processEvents()
    _click_ready(video.stages.button(1))
    footer = video.live_preview
    assert footer.text() == "生成预览" and footer.isVisible() and not video.inspector.isAncestorOf(footer)
    original_position = footer.mapTo(video.inspector_shell, QPoint())
    assert original_position.y() >= video.inspector.geometry().bottom()
    scrollbar = video.inspector.verticalScrollBar()
    assert scrollbar.maximum() > 0
    scrollbar.setValue(scrollbar.maximum())
    QApplication.processEvents()
    assert footer.mapTo(video.inspector_shell, QPoint()) == original_position
    _click_ready(video.stages.button(0))
    workbench.resize(1280, 800)
    QApplication.processEvents()
    _click_ready(video.ground_mask_edit)
    wait(lambda: video._ground_dialog is not None, "saved mask can be opened explicitly")
    dialog = video._ground_dialog
    assert dialog.result_mask == saved
    _click_ready(dialog.findChild(QPushButton, "liveGroundMaskCancel"))
    assert video.scan_button.isEnabled() and decisions(video) == removed
    scan_arguments = []

    def rescan(path, _ignore, _mode, _progress, _cancel, *, ground_exclusion, ground_progress):
        scan_arguments.append((str(path), ground_exclusion))
        return video.info, [], [], {}

    with patch("video_workflow.scan_review", side_effect=rescan):
        _click_ready(video.scan_button)
        wait(lambda: scan_arguments and not video.has_modal_scan(), "rescan uses the saved mask")
    assert scan_arguments == [(str(source), saved)] and video._ground_dialog is None
    close(project)

    legacy = root / "ground-in-scan.meteorqt"
    older = json.loads(formal.read_text(encoding="utf-8"))
    state = older["live_video"]["states"][str(source)]
    state["ground_exclusion"] = None
    state["scan"]["ground_exclusion"] = saved
    legacy.write_text(json.dumps(older), encoding="utf-8")
    project, video = open_project(legacy)
    assert video._ground_dialog is None and video.scan_button.isEnabled()
    assert video._confirmed_ground_mask() == saved
    close(project)

    broken = root / "ground-invalid.json"
    broken.write_text(json.dumps({**data, "ground_exclusion": {**saved, "png_base64": "invalid"}}), encoding="utf-8")
    project, video = open_project(broken)
    wait(lambda: video._ground_dialog is not None, "a damaged mask needs confirmation")
    assert not video.scan_button.isEnabled()
    _click_ready(video._ground_dialog.findChild(QPushButton, "liveGroundMaskCancel"))
    assert not video.scan_button.isEnabled()
    _click_ready(video.ground_mask_edit)
    _click_ready(video._ground_dialog.findChild(QPushButton, "liveGroundMaskSkip"))
    assert video.scan_button.isEnabled()
    skipped = root / "ground-skipped.meteorqt"
    assert project.save_project(skipped) is not False
    close(project)
    project, video = open_project(skipped)
    assert video._ground_dialog is None and video.scan_button.isEnabled()
    assert video._confirmed_ground_mask() is not None
    assert not decode_mask(video._confirmed_ground_mask(), 1, 1).any()
    assert snapshots([fixture, source]) == inputs
    record["native"] = native_dpi(workbench)
    record["ground_exclusion"] = {"mask_and_risk_removed": 2, "no_match_history_unchanged": True,
                                  "manual_judgments_preserved": True, "saved_mask_reused_by_scan": True,
                                  "legacy_scan_mask_reused": True,
                                  "invalid_mask_blocks_scan_until_confirmed": True,
                                  "explicitly_empty_mask_reopens_without_prompt": True,
                                  "small_window_same_preview_pinned_below_scroll": True}


def check_custom_curves(workbench, root, report, record, *, wait, native_dpi):
    import numpy as np
    from PySide6.QtWidgets import QWidget
    from video_ground_mask import encode_mask

    fixture = Path(os.environ["METEOR_QT_SMOKE_LIVE_REVIEW_FIXTURE"]).resolve(strict=True)
    payload = json.loads(fixture.read_text(encoding="utf-8"))
    source = Path(payload["video_path"]).resolve(strict=True)
    inputs = snapshots([fixture, source])
    payload["ground_exclusion"] = encode_mask(np.zeros((80, 160), np.uint8))
    payload["qt_live"]["onset_max"] = 1.25
    imported = root / "curve-source.json"
    imported.write_text(json.dumps(payload), encoding="utf-8")
    workbench.resize(1280, 800)

    def open_project(path):
        workbench.show_home()
        home = workbench.home_page.home
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            _click_ready(home.findChild(QPushButton, "homeOpenProject"))
        wait(lambda: workbench.current_project is not None, "curve project opens")
        project = workbench.current_project
        wait(project.live_video.source_ready, "curve project decodes")
        return project, project.live_video

    def edit_points(graph):
        saved = graph.points
        plot = graph._curve_rect()
        count = project.history.cursor
        position = QPointF(plot.left() + .36 * plot.width(), plot.top() + .24 * plot.height()).toPoint()
        _click_ready(graph, position)
        added = graph.points
        assert len(added) == len(saved) + 1 and len(project.history.entries) == count + 1
        index = min(range(1, len(added) - 1), key=lambda row: abs(added[row][0] - .36))
        start = graph._point_position(index).toPoint()
        end = start + QPoint(round(.05 * plot.width()), round(.16 * plot.height()))
        QTest.mousePress(graph, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(graph, end)
        assert len(project.history.entries) == count + 1
        QTest.mouseRelease(graph, Qt.MouseButton.LeftButton, pos=end)
        QApplication.processEvents()
        moved = graph.points
        assert len(moved) == len(added) and moved[index] != added[index]
        assert len(project.history.entries) == count + 2
        _click_ready(graph, graph._point_position(index).toPoint())
        QTest.keyClick(graph, Qt.Key.Key_Delete)
        QApplication.processEvents()
        assert len(graph.points) == len(added) - 1 and len(project.history.entries) == count + 3
        _click_ready(project.undo_button)
        assert graph.points == moved and project.history.cursor == count + 2
        return moved

    project, video = open_project(imported)
    _click_ready(video.stages.button(2))
    axis = video.timeline
    segment = max((part for part in axis._segments if part.kind == "nonmeteor"),
                  key=lambda part: part.end - part.start)
    _click_ready(axis, QPoint(axis._x((segment.start + segment.end) // 2),
                              round((axis._track_top + axis._track_bottom) / 2)))
    speed = video.speed_curve.findChild(QWidget, "nonmeteorSpeedCurveGraph")
    video.inspector.ensureWidgetVisible(speed)
    QApplication.processEvents()
    speed_points = edit_points(speed)
    retime_profiles = json.loads(json.dumps(video.data["retime_profiles"]))
    assert any(tuple(map(tuple, profile.get("curve", ()))) == speed_points for profile in retime_profiles)
    if os.environ.get("METEOR_QT_SMOKE_LIVE_CURVE_VISIBILITY") == "1":
        preset = video.speed_curve.preset
        video.inspector.ensureWidgetVisible(preset)
        point = preset.model().index(preset.findData("original"), 0)
        preset.showPopup()
        preset.view().scrollTo(point)
        _click_ready(preset.view().viewport(), preset.view().visualRect(point).center())
        assert speed.points == ((0., 1.), (1., 1.))
        _click_ready(project.undo_button)
        assert speed.points == speed_points
        exported_curve = root / "saved-speed.meteorretimecurve"
        save_curve = project.findChild(QPushButton, "retimePresetSave").menu().actions()[1]
        load_curve = project.findChild(QPushButton, "retimePresetLoad").menu().actions()[1]
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(exported_curve), "")):
            save_curve.trigger()
        assert exported_curve.is_file()
        preset.showPopup()
        preset.view().scrollTo(point)
        _click_ready(preset.view().viewport(), preset.view().visualRect(point).center())
        assert speed.points == ((0., 1.), (1., 1.))
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(exported_curve), "")):
            load_curve.trigger()
        assert speed.points == speed_points

        strip = project.filmstrip
        for row, modifiers in ((0, Qt.KeyboardModifier.NoModifier), (1, Qt.KeyboardModifier.ControlModifier)):
            index = strip.model.index(row)
            strip.view.scrollTo(index)
            QTest.mouseClick(strip.view.viewport(), Qt.MouseButton.LeftButton, modifiers,
                             pos=strip.view.visualRect(index).center())
            QApplication.processEvents()
            assert speed.isVisible() and speed.isEnabled() and speed.duration is None
            assert "统一曲线" in video.gap_curve_caption.text()
        assert len(video.selected_clip_keys()) == 2 and video.segment_speed.isEnabled()

        buffer = max((item for item in axis._segments if item.kind == "buffer"), key=lambda item: item.end - item.start)
        coordinate = QPoint(axis._x((buffer.start + buffer.end) // 2), round((axis._track_top + axis._track_bottom) / 2))
        _click_ready(axis, coordinate)
        assert video._selected_interval().kind == "buffer" and speed.isVisible() and speed.isEnabled()
        assert speed.duration is None

        _click_ready(video.stages.button(0))
        gap = next(item for item in axis._segments if (item.source_start, item.source_end) ==
                   (segment.source_start, segment.source_end) and item.kind == "nonmeteor")
        coordinate = QPoint(axis._x((gap.start + gap.end) // 2), round((axis._track_top + axis._track_bottom) / 2))
        chosen = []

        def choose_curve_action():
            menu = QApplication.activePopupWidget()
            if isinstance(menu, QMenu):
                action = next((action for action in menu.actions() if action.objectName() == "editNonmeteorSpeedCurve"), None)
                if action is not None:
                    chosen.append(True)
                    _click_ready(menu, menu.actionGeometry(action).center())

        QTimer.singleShot(75, choose_curve_action)
        QTimer.singleShot(2000, lambda: QApplication.activePopupWidget().close()
                          if isinstance(QApplication.activePopupWidget(), QMenu) else None)
        QTest.mouseClick(axis, Qt.MouseButton.RightButton, pos=coordinate)
        wait(lambda: chosen and video.stage == 2 and speed.hasFocus() and speed.isEnabled(),
             "right-click from screening reveals the same editable curve")
        assert speed.points == speed_points
        assert json.loads(json.dumps(video.data["retime_profiles"])) == retime_profiles

        workbench.resize(700, 446)
        video.inspector.ensureWidgetVisible(speed)
        QApplication.processEvents()
        assert speed.visibleRegion().boundingRect().height() >= speed._curve_rect().height()
        assert workbench.grab().save(str(report.with_suffix(".speed-curve.png")))
        no_gap = root / "no-nonmeteor.json"
        no_gap.write_text(json.dumps({**payload, "candidates": [], "manual_ranges": [[0, payload["info"]["frames"]]]}),
                          encoding="utf-8")
        _, no_gap_video = open_project(no_gap)
        _click_ready(no_gap_video.stages.button(2))
        assert no_gap_video.gap_curve_caption.text() == "当前没有非流星段"
        assert no_gap_video.gap_curve_caption.isVisible() and not no_gap_video.speed_curve.isVisible()
        assert snapshots([fixture, source]) == inputs
        record["native"] = native_dpi(workbench)
        record["gap_curve_visibility"] = {"unified_for_single_batch_and_buffer": True,
                                          "screening_context_menu_reveals_correct_gap": True,
                                          "add_move_preset_and_undo": True, "empty_state_visible": True,
                                          "compact_curve_visible": True, "curve_configuration_round_trip": True}
        return
    _click_ready(video.play_mode)
    assert video._play_kind == "retime" and len(video._positions) > 0
    retime_frames = len(video._positions)

    _click_ready(video.stages.button(1))
    density = video.live_density_editor
    video.inspector.ensureWidgetVisible(density)
    QApplication.processEvents()
    density_points = edit_points(density)
    assert tuple(map(tuple, video.data["live"]["density"])) == density_points
    project_path = root / "custom-curves.meteorqt"
    assert project.save_project(project_path) is not False
    tab = next(key for key, value in workbench.projects.items() if value is project)
    assert workbench.close_project_tab(tab)

    project, video = open_project(project_path)
    assert tuple(map(tuple, video.data["live"]["density"])) == density_points
    assert video.data["retime_profiles"] == retime_profiles
    assert tuple(map(tuple, video._live_request()[3]["onset_density"])) == density_points
    _click_ready(video.live_preview)
    wait(lambda: video._same_preview is not None and not video.has_modal_scan(), "curve preview renders", 60)
    same_frames = video._same_preview.total
    assert same_frames > 0
    assert workbench.grab().save(str(report.with_suffix(".curve-preview.png")))
    exports = report.parent / "curve-exports"
    exports.mkdir()
    same = video.export(video.export_snapshot(output_kind="live_same"), exports,
                        {"live_same": True, "output_name": "出场曲线", "include_audio": False})
    retime = video.export(video.export_snapshot(output_kind="retime"), exports,
                          {"retime": True, "output_name": "变速曲线", "include_audio": False})
    assert list(Path(same).glob("*.mp4")) and list(Path(retime).glob("*.mp4"))
    assert snapshots([fixture, source]) == inputs
    record["native"] = native_dpi(workbench)
    record["custom_curves"] = {"added_moved_undone_and_reopened": True, "speed_points": speed_points,
                               "density_points": density_points, "retime_preview_frames": retime_frames,
                               "same_preview_frames": same_frames, "retime_export": str(retime),
                               "same_export": str(same)}


def check_batch_gap_curve(workbench, root, report, record, *, wait, native_dpi):
    import cv2
    import numpy as np
    from PySide6.QtWidgets import QMessageBox
    from meteor_cli_video import interval_plan
    from studio_qt.live_video_review import interval_parameters, intervals_for_export
    from video_ground_mask import encode_mask

    fixture = Path(os.environ["METEOR_QT_SMOKE_LIVE_REVIEW_FIXTURE"]).resolve(strict=True)
    data = json.loads(fixture.read_text(encoding="utf-8"))
    source = Path(data["video_path"]).resolve(strict=True)
    inputs = snapshots([fixture, source])
    data["ground_exclusion"] = encode_mask(np.zeros((80, 160), np.uint8))
    old = root / "saved-eight-times.json"
    old.write_text(json.dumps({**data, "qt_background_speed": 8}), encoding="utf-8")
    fresh = root / "without-saved-speed.json"
    fresh.write_text(json.dumps({**data, "intervals": []}), encoding="utf-8")
    workbench.resize(1280, 800)

    def open_project(path):
        workbench.show_home()
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            _click_ready(workbench.home_page.home.findChild(QPushButton, "homeOpenProject"))
        wait(lambda: workbench.current_project is not None, "batch-curve project opens")
        project = workbench.current_project
        wait(project.live_video.source_ready, "batch-curve video has a first frame")
        return project, project.live_video

    def gaps(video):
        return [item for item in intervals_for_export(video.data, video.info) if item.kind == "nonmeteor"]

    new_project, new_video = open_project(fresh)
    _click_ready(new_video.stages.button(2))
    assert new_video.data["background_speed"] == 40 and {item.peak for item in gaps(new_video)} == {40}
    assert all(curve[0][1] == curve[-1][1] == 1 and max(speed for _, speed in curve) == 40
               for curve in (interval_parameters(new_video.data, new_video.info, gap)["curve"] for gap in gaps(new_video)))
    project, video = open_project(old)
    _click_ready(video.stages.button(2))
    initial_gaps = gaps(video)
    assert video.data["background_speed"] == 8 and len(initial_gaps) >= 3
    assert {item.peak for item in initial_gaps} == {8}
    original_other = [item.to_dict() for item in intervals_for_export(video.data, video.info) if item.kind != "nonmeteor"]
    axis, speed = video.timeline, video.speed_curve

    def choose_gap(gap):
        point = QPoint(axis._x((gap.start + gap.end) // 2), round((axis._track_top + axis._track_bottom) / 2))
        _click_ready(axis, point)
        assert video._selected_interval().start == gap.start and speed.isEnabled()

    def preset(key):
        combo = speed.preset
        video.inspector.ensureWidgetVisible(combo)
        index = combo.model().index(combo.findData(key), 0)
        assert index.isValid()
        combo.showPopup()
        combo.view().scrollTo(index)
        _click_ready(combo.view().viewport(), combo.view().visualRect(index).center())

    def submit(action, accept, overridden):
        seen = []

        def choose():
            dialog = QApplication.activeModalWidget()
            if isinstance(dialog, QMessageBox) and dialog.objectName() == "applyAllNonmeteorCurvesDialog":
                seen.append(dialog.text())
                if accept:
                    _click_ready(dialog.findChild(QPushButton, "confirmApplyAllNonmeteorCurves"))
                else:
                    QTest.keyClick(dialog, Qt.Key.Key_Escape)

        QTimer.singleShot(100, choose)
        action()
        assert seen and f"共有 {len(initial_gaps)} 个" in seen[0] and f"覆盖其中 {overridden} 个" in seen[0]

    def config(name, path):
        save = name == "Save"
        menu = project.findChild(QPushButton, f"retimePreset{name}").menu()
        action = next(action for action in menu.actions() if action.text() == "仅曲线")
        dialog = "getSaveFileName" if save else "getOpenFileName"
        with patch.object(QFileDialog, dialog, return_value=(str(path), "")):
            action.trigger()

    initial_unified = speed.points
    assert speed.graph.duration is None and speed.isEnabled() and not video.apply_all_gap_curves.isVisible()
    assert not video.interval_scope.isVisible()
    cursor = project.history.cursor
    submit(lambda: preset("smooth_fast_40"), False, 0)
    assert speed.points == initial_unified and project.history.cursor == cursor
    assert video.data["nonmeteor_curve"] is None

    choose_gap(initial_gaps[1])
    preset("quick_fast")
    choose_gap(initial_gaps[0])
    preset("smooth_fast_40")
    assert max(rate for _, rate in speed.points) == 40.
    plot = speed.graph._curve_rect()
    video.inspector.ensureWidgetVisible(speed.graph)
    QApplication.processEvents()
    point = QPointF(plot.left() + .43 * plot.width(), plot.top() + .24 * plot.height()).toPoint()
    _click_ready(speed.graph, point)
    shape = speed.points
    assert len(shape) == 9 and .42 < shape[4][0] < .44
    local_curve = root / "single-curve.meteorretimecurve"
    config("Save", local_curve)
    assert local_curve.is_file()
    assert video.apply_all_gap_curves.isVisible() and speed.graph.duration is not None
    video.inspector.ensureWidgetVisible(video.return_to_unified_gap_curve)
    _click_ready(video.return_to_unified_gap_curve)
    assert speed.points == initial_unified and speed.graph.duration is None
    raw_profiles = json.dumps(video.data["retime_profiles"], sort_keys=True)
    path = next(iter(project.filmstrip.model.rows))
    index = project.filmstrip.model.index(project.filmstrip.model.rows[path])
    project.filmstrip.view.scrollTo(index)
    _click_ready(project.filmstrip.view.viewport(), project.filmstrip.view.visualRect(index).center())
    if video._timer.isActive():
        _click_ready(video.play)
    selection = video.selected_clip_keys()
    assert selection == (path,) and speed.isEnabled() and speed.points == initial_unified
    assert speed.graph.duration is None and not video.apply_all_gap_curves.isVisible()
    original_same = json.dumps(video.data["live"], sort_keys=True)
    history = project.history.cursor

    submit(lambda: preset("smooth_fast_40"), False, 2)
    assert project.history.cursor == history and video.data["nonmeteor_curve"] is None
    assert json.dumps(video.data["retime_profiles"], sort_keys=True) == raw_profiles
    submit(lambda: config("Load", local_curve), True, 2)
    assert project.history.cursor == history + 1 and video.selected_clip_keys() == selection
    assert tuple(map(tuple, video.data["nonmeteor_curve"])) == shape and not video.apply_all_gap_curves.isVisible()
    assert not video.data["retime_profiles"] and all(item.speed_curve == shape for item in gaps(video))
    assert [item.to_dict() for item in intervals_for_export(video.data, video.info) if item.kind != "nonmeteor"] == original_other
    assert json.dumps(video.data["live"], sort_keys=True) == original_same
    _click_ready(project.undo_button)
    assert video.data["nonmeteor_curve"] is None and json.dumps(video.data["retime_profiles"], sort_keys=True) == raw_profiles
    _click_ready(project.redo_button)
    assert all(item.speed_curve == shape for item in gaps(video))
    video.inspector.ensureWidgetVisible(speed.graph)
    QApplication.processEvents()
    plot = speed.graph._curve_rect()
    point = QPointF(plot.left() + .54 * plot.width(), plot.top() + .4 * plot.height()).toPoint()
    cursor = project.history.cursor
    submit(lambda: _click_ready(speed.graph, point), True, 0)
    assert project.history.cursor == cursor + 1 and len(speed.points) == len(shape) + 1
    _click_ready(project.undo_button)
    assert speed.points == shape
    shared_file = root / "shared-curve.meteorretimecurve"
    config("Save", shared_file)
    assert shared_file.is_file()
    video.inspector.ensureWidgetVisible(speed.reset)
    submit(lambda: _click_ready(speed.reset), True, 0)
    assert video.data["nonmeteor_curve"] is None and speed.points == initial_unified
    submit(lambda: config("Load", shared_file), True, 0)
    assert all(item.speed_curve == shape for item in gaps(video))
    choose_gap(initial_gaps[1])
    preset("original")
    assert gaps(video)[1].peak == 1 and gaps(video)[0].speed_curve == shape
    video.inspector.ensureWidgetVisible(speed.reset)
    _click_ready(speed.reset)
    assert all(item.speed_curve == shape for item in gaps(video))
    _click_ready(video.stages.button(0))
    _click_ready(video.stages.button(2))
    assert speed.points == shape and speed.graph.duration is None and not video.apply_all_gap_curves.isVisible()

    path = root / "unified-curve.meteorqt"
    assert project.save_project(path) is not False
    tab = next(key for key, value in workbench.projects.items() if value is project)
    assert workbench.close_project_tab(tab)
    project, video = open_project(path)
    assert all(item.speed_curve == shape for item in gaps(video))
    assert new_project.live_video.data["nonmeteor_curve"] is None
    _click_ready(video.play_mode)
    assert video._play_kind == "retime"
    preview_frames = len(video._positions)
    cli_path = root / "cli-curve-copy.json"
    cli_path.write_text(json.dumps(video._interval_project()), encoding="utf-8")
    cli = interval_plan({"project_path": str(cli_path)})
    assert cli["retimed_frames"] == preview_frames
    assert all(tuple(map(tuple, item["speed_curve"])) == shape for item in cli["intervals"] if item["kind"] == "nonmeteor")
    exports = report.parent / "batch-curve-export"
    exports.mkdir()
    destination = video.export(video.export_snapshot(output_kind="retime"), exports,
                               {"retime": True, "output_name": "统一非流星曲线", "include_audio": False})
    clip, = Path(destination).glob("*.mp4")
    capture = cv2.VideoCapture(str(clip))
    try:
        assert capture.isOpened() and round(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == preview_frames
    finally:
        capture.release()
    assert snapshots([fixture, source]) == inputs
    record["native"] = native_dpi(workbench)
    record["batch_gap_curve"] = {"gap_count": len(initial_gaps), "replaced_overrides": 2,
                                "cancel_and_single_undo_preserve_original": True, "single_reset_inherits": True,
                                "global_edit_and_config_without_selected_gap": True, "explicit_return_to_global": True,
                                "fresh_default": 40, "loaded_old_default": 8,
                                "preview_cli_and_export_frames": preview_frames, "export": str(clip)}


def check(workbench, root, report, record, *, click, wait, native_dpi):
    fixture = Path(os.environ["METEOR_QT_SMOKE_LIVE_REVIEW_FIXTURE"]).resolve(strict=True)
    data = json.loads(fixture.read_text(encoding="utf-8"))
    source = Path(data["video_path"]).resolve(strict=True)
    inputs = snapshots([fixture, source])
    data["qt_live"] = {"base_index": -1, "overlay_group": [], "overlay_indices": [], "source_bounds": None,
                       "onset_min": 0., "onset_max": 0.}
    data.update(transition_seconds=".12", qt_buffer_seconds=.3,
                merge_nearby=True, merge_gap_seconds=.2, candidate_sort_key="time")
    # Keep the true overlapping tracks in the middle of the card order.
    for frame in (120, 295):
        data["candidates"].append({"frame": frame, "last_frame": frame + 1, "accepted": True,
                                   "decision": "meteor", "category": "meteor", "score": 70,
                                   "lines": [[.2, .35, .35, .37]]})
    reviewed = root / "reviewed.json"
    reviewed.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    workbench.resize(1280, 800)
    home = workbench.home_page.home

    def open_project(path):
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            click(home.findChild(QPushButton, "homeOpenProject"))
        wait(lambda: workbench.current_project is not None, "isolated reviewed project opens")
        project = workbench.current_project
        video = project.live_video
        wait(video.source_ready, "native video frame decoded")
        choose_ground_mask(click, wait)
        return project, video

    project, video = open_project(reviewed)
    strip = project.filmstrip
    prefix = f"meteor-clip:{video.current}:"
    group_key = next(key for key, row in video._clip_cards.items() if set(row["members"]) == {0, 1})
    manual_key = f"{prefix}-1"
    assert strip.raw_item(group_key)["badge"] == "2 颗流星"

    def choose(path):
        index = strip.model.index(strip.model.rows[path])
        strip.view.scrollTo(index)
        click(strip.view.viewport(), strip.view.visualRect(index).center())

    frames = []
    video.timeline.valueChanged.connect(frames.append)
    choose(group_key)
    lead, stop = video._review_loop_range
    assert stop - lead >= 105 and video._timer.isActive()
    wait(lambda: len(video.canvas._candidates) == 8 and not video._frame_pending, "two original trajectory boxes")
    assert {item[1][2] for item in video.canvas._candidates} == {"focused_meteor", "meteor"}
    proof = report.with_suffix(".two-boxes.png")
    assert workbench.grab().save(str(proof))
    wait(lambda: sum(left == stop and right == lead for left, right in zip(frames, frames[1:])) >= 2,
         "two real-time playback loops stay inside the reviewed group", 30)
    if video._timer.isActive():
        click(video.play)
    parked = video.timeline.value()
    QTest.qWait(300)
    assert not video._timer.isActive() and video.timeline.value() == parked
    video.canvas.setFocus()
    QTest.keyClick(video.canvas, Qt.Key.Key_Space)
    wait(lambda: video._timer.isActive() and video.timeline.value() != parked, "space resumes the focused loop")
    choose(manual_key)
    wait(lambda: video._timer.isActive() and video._review_loop_range[1] < lead,
         "another card switches playback to its own interval")
    choose(group_key)

    click(video.candidate_filter.button(2))
    choose(group_key)
    order = tuple(strip.model.rows)
    scroll_before = strip.view.horizontalScrollBar().value()
    video.canvas.setFocus()
    QTest.keyClick(video.canvas, Qt.Key.Key_Q)
    assert tuple(strip.model.rows) == order and strip.view.horizontalScrollBar().value() == scroll_before
    assert strip.raw_item(group_key)["selection_blocked"] and group_key not in strip.selected_paths()
    assert video._filmstrip_focus == group_key and all(row["decision"] == "exclude" for row in video._rows()[:2])
    usable = tuple(key for key in order if key != group_key)
    QTest.keyClick(video.canvas, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    assert strip.selected_paths() == usable and video._filmstrip_focus == group_key
    assert strip.view.horizontalScrollBar().value() == scroll_before
    if strip.search.isVisible():
        strip.search.setText("#3")
        assert len(strip.model.items) == 1
        strip.search.setFocus()
        QTest.keyClick(strip.search, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        assert strip.search.selectedText() == "#3"
        strip.view.setFocus()
        QTest.keyClick(strip.view, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        assert len(strip.selected_paths()) == 1 and strip.selected_paths()[0] in usable
        strip.clear_filters()
    choose(group_key)
    strip.view.setFocus()
    QTest.keyClick(strip.view, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    assert strip.selected_paths() == usable and video._filmstrip_focus == group_key
    choose(group_key)
    try:
        video.export_clip_snapshot((group_key,))
    except ValueError:
        pass
    else:
        raise AssertionError("a rejected group was eligible for export")
    position = order.index(group_key)
    assert 0 < position < len(order) - 1
    video.canvas.setFocus()
    QTest.keyClick(video.canvas, Qt.Key.Key_Right)
    assert video._filmstrip_focus == order[position + 1]
    choose(group_key)
    strip.view.setFocus()
    QTest.keyClick(strip.view, Qt.Key.Key_Left)
    assert video._filmstrip_focus == order[position - 1]
    choose(group_key)
    assert video._filmstrip_focus == group_key and group_key not in strip.selected_paths()
    video.canvas.setFocus()
    QTest.keyClick(video.canvas, Qt.Key.Key_Q)
    assert tuple(strip.model.rows) == order and not strip.raw_item(group_key)["selection_blocked"]
    assert all(row["accepted"] for row in video._rows()[:2])

    choose(group_key)
    video.inspector.ensureWidgetVisible(video.group_members)
    table = video.group_members
    row = next(table.topLevelItem(number) for number in range(table.topLevelItemCount())
               if table.topLevelItem(number).data(0, Qt.ItemDataRole.UserRole) == (0,))
    cell = table.visualItemRect(row)
    click(table.viewport(), QPoint(16, cell.center().y()))
    assert video._active() == 0 and video._review_loop_members == (0,)
    target = table.findChild(QToolButton, "liveReviewMember-reject-0")
    click(target)
    assert video._rows()[0]["decision"] == "exclude" and video._rows()[1]["accepted"]
    assert video._active() == 1 and video._review_loop_members == (1,)
    assert tuple(strip.model.rows) == order and group_key in strip.selected_paths()
    assert video.export_clip_snapshot((group_key,))["clip_ranges"] == ((170, 277),)
    restore = video.group_members.findChild(QToolButton, "liveReviewMember-reject-0")
    assert restore.text() == "恢复"
    click(restore)
    assert video._rows()[0]["accepted"] and video._rows()[1]["accepted"]

    choose(group_key)
    click(video.play)
    ruler = video.timeline
    item = next(item for item in ruler._segments if item.kind == "meteor" and item.source_start == 170)
    y = (ruler._track_top + ruler._track_bottom) // 2
    start, end = QPoint(ruler._x(item.end), y), QPoint(ruler._x(item.end + 4), y)
    QTest.mousePress(ruler, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(ruler, end, delay=16)
    QTest.mouseRelease(ruler, Qt.MouseButton.LeftButton, pos=end)
    wait(lambda: video._review_loop_range is not None and video._review_loop_range[1] > stop,
         "dragging the end updates the paused loop")
    assert not video._timer.isActive()

    shared_cards = tuple(strip.model.rows)
    shared_selection = video.selected_clip_keys()
    filter_value = video.candidate_filter.checkedId()
    review_playhead = ruler.value()
    click(video.stages.button(2))
    assert video.stage == 2 and video.buffer_before.isVisible() and not video.scan_button.isVisible()
    assert not video.add_meteor.isVisible() and video.inspector_shell.isAncestorOf(video.stages.button(2))
    assert tuple(strip.model.rows) == shared_cards and video.selected_clip_keys() == shared_selection
    video.timeline.setValue(91)
    click(video.stages.button(0))
    assert video.timeline.value() == review_playhead and video.scan_button.isVisible()
    click(video.stages.button(2))
    assert video.timeline.value() == 91 and video.candidate_filter.checkedId() == filter_value
    click(video.stages.button(1))
    assert video._review_loop_range is None
    assert tuple(strip.model.rows) == shared_cards and video.selected_clip_keys() == shared_selection
    assert set(video._selected_overlay_indices()) == {0, 1}
    assert not video.data["live"]["overlay_indices"]
    assert video.live_background_start.isVisible() and video.live_background_end.isEnabled()
    assert video.live_timeline.bounds[1] < 145 and not video.live_preview.isEnabled() and not video.play_mode.isVisible()
    end_field = video.live_background_end.lineEdit()
    click(end_field)
    QTest.keyClick(end_field, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    QTest.keyClicks(end_field, "5.800")
    QTest.keyClick(end_field, Qt.Key.Key_Return)
    assert video.data["live"]["source_bounds"][1] == 145 and video.live_timeline.bounds[1] == 145
    source_axis = video.live_timeline
    y = round(source_axis._track_rect().center().y())
    start_drag = QPoint(source_axis._x(145), y)
    end_drag = QPoint(source_axis._x(149), y)
    QTest.mousePress(source_axis, Qt.MouseButton.LeftButton, pos=start_drag)
    QTest.mouseMove(source_axis, end_drag, delay=16)
    QTest.mouseRelease(source_axis, Qt.MouseButton.LeftButton, pos=end_drag)
    endpoint = video.data["live"]["source_bounds"][1]
    assert endpoint > 145 and abs(video.live_background_end.value() - endpoint / video.info.fps) < .001

    def confirm_batch():
        dialog = QApplication.activeModalWidget()
        if dialog is not None:
            click(next(button for button in dialog.findChildren(QPushButton) if button.text() == "应用修改"))

    video.inspector.ensureWidgetVisible(video.overlay_add)
    QTimer.singleShot(100, confirm_batch)
    click(video.overlay_add)
    assert set(video.data["live"]["overlay_indices"]) == {0, 1}
    assert video.data["live"]["base_index"] == -1

    def enter_seconds(field, value):
        edit = field.lineEdit()
        click(edit)
        QTest.keyClick(edit, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        QTest.keyClicks(edit, value)
        QTest.keyClick(edit, Qt.Key.Key_Return)

    def set_dialog_time():
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, QInputDialog)
        enter_seconds(dialog.findChild(QDoubleSpinBox), "0.280")

    def choose_single_track():
        menu = QApplication.activePopupWidget()
        assert isinstance(menu, QMenu)
        action = next(action for action in menu.actions() if action.text() == "流星 #1")
        QTimer.singleShot(70, set_dialog_time)
        click(menu, menu.actionGeometry(action).center())

    video.inspector.ensureWidgetVisible(video.manual_onset_button)
    QTimer.singleShot(70, choose_single_track)
    click(video.manual_onset_button)
    assert video.data["live"]["manual_onsets"]["0"]["seconds"] == .28
    assert video._live_request()[-1]["manual_onsets"][0] == 7
    onset_row = video.manual_onsets_panel
    field = onset_row.findChild(QDoubleSpinBox, "liveManualOnsetFrame-0")
    video.inspector.ensureWidgetVisible(field)
    notice = onset_row.findChild(QLabel, "liveManualOnsetNotice-0")
    enter_seconds(field, "-20.000")
    assert video.data["live"]["manual_onsets"]["0"]["seconds"] == -20 and video.live_preview.isEnabled()
    assert "超出背景起点" in notice.text() and "本次不可见" in notice.text()
    enter_seconds(field, "30.000")
    assert video.data["live"]["manual_onsets"]["0"]["seconds"] == 30 and video.live_preview.isEnabled()
    assert "超出背景终点" in notice.text() and "本次不可见" in notice.text()
    enter_seconds(field, "0.280")
    assert video.live_preview.isEnabled()
    video.inspector.ensureWidgetVisible(video.live_background_end)
    enter_seconds(video.live_background_end, "9.200")
    assert video.data["live"]["source_bounds"][1] >= 278
    assert {0, 1}.issubset(video._live_request()[-1]["native_indices"])
    assert not video._live_request()[-1]["overlay_indices"] and video.live_preview.isEnabled()
    assert video.data["live"]["manual_onsets"]["0"]["seconds"] == .28 and field.isReadOnly()
    enter_seconds(video.live_background_end, f"{endpoint / video.info.fps:.3f}")
    assert set(video._live_request()[-1]["overlay_indices"]) == {0, 1}
    assert video._live_request()[-1]["manual_onsets"][0] == 7
    video.inspector.ensureWidgetVisible(video.live_density_editor)
    assert video.live_preview.isVisible() and video.live_preview.isEnabled()
    started, release, cancelled = Event(), Event(), Event()

    def wait_for_cancel(*_args, cancel_event, **_options):
        started.set()
        if cancel_event.wait(6):
            cancelled.set()
        assert release.wait(6)
        raise RuntimeError("preview-cancelled-by-test")

    with patch("video_live_same_screen.prepare_live_same_screen", side_effect=wait_for_cancel):
        try:
            click(video.live_preview)
            wait(lambda: started.is_set() and video.has_modal_scan(), "preview generation holds the native modal")
            modal = QApplication.activeModalWidget()
            assert modal.objectName() == "liveVideoPreviewScanDialog"
            cancel = modal.findChild(QPushButton, "liveVideoPreviewScanCancel")
            assert cancel.text() == "取消生成预览" and video._same_preview is None
            assert [button for button in modal.findChildren(QPushButton) if button.isEnabled()] == [cancel]
            QTest.keyClick(modal, Qt.Key.Key_Tab, Qt.KeyboardModifier.ControlModifier)
            QTest.keyClick(modal, Qt.Key.Key_H, Qt.KeyboardModifier.ControlModifier)
            assert workbench.current_project is project and video.stage == 1
            click(cancel)
            wait(cancelled.is_set, "cancel reaches preview worker")
            assert video.has_modal_scan() and not cancel.isEnabled() and video._same_preview is None
        finally:
            release.set()
        wait(lambda: not video.has_modal_scan() and not video._prepare_pending, "cancel unlocks after worker exit")
    click(video.live_preview)
    wait(lambda: video._same_preview is not None and not video._prepare_pending and video._live_ready_batch,
         "both real tracks complete same-screen preparation", 60)
    assert len(video._live_ready_batch[4]) == 3 and not video.canvas._candidates
    expected_frames = endpoint - video.data["live"]["source_bounds"][0]
    assert video._same_preview.total == expected_frames
    if video._timer.isActive():
        click(video.play)
    from video_meteor_core import probe_video

    export_root = report.parent / "verified-background-export"
    export_root.mkdir()
    output = video.export(video.export_snapshot(output_kind="live_same"), export_root,
                          {"live_same": True, "include_audio": False, "output_name": "背景范围"})
    encoded, = Path(output).glob("*.mp4")
    assert probe_video(encoded).frames == expected_frames
    named = root / "preserved.meteorqt"
    with patch.object(QFileDialog, "getSaveFileName", return_value=(str(named), "")):
        click(project.save_button)
    tabs = workbench.project_tabs
    click(tabs.tabButton(tabs.currentIndex(), QTabBar.ButtonPosition.RightSide))
    wait(lambda: workbench.current_project is None, "the named project closes")
    _, restored = open_project(named)
    assert set(restored.data["live"]["overlay_indices"]) == {0, 1}
    assert restored.data["live"]["manual_onsets"]["0"]["seconds"] == .28
    assert len(restored.data["scan"]["candidates"]) == 4

    click(restored.stages.button(0))
    restored.timeline.setValue(130)
    wait(lambda: not restored._frame_pending, "manual marking frame decoded")
    restored.inspector.ensureWidgetVisible(restored.add_meteor)
    click(restored.add_meteor)
    restored.inspector.ensureWidgetVisible(restored.mark_track_position)
    click(restored.mark_track_position)
    wait(lambda: restored._manual_track_gesture.active, "marking enters the real canvas gesture")
    canvas = restored.canvas
    area = canvas.display_rect()
    start = QPointF(area.left() + area.width() * .26, area.top() + area.height() * .38).toPoint()
    end = QPointF(area.left() + area.width() * .39, area.top() + area.height() * .42).toPoint()
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(canvas, end, delay=15)
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=end)
    manual = restored._rows()[-1]
    assert manual["manual_track"] and manual["decision"] == "meteor" and len(manual["lines"]) == 1
    assert restored.mark_track_position.text() == "重新标记流星位置"
    click(restored.mark_track_position)
    wait(lambda: restored._manual_track_gesture.active, "existing manual position can be edited")
    QTest.keyClick(canvas, Qt.Key.Key_Escape)
    assert not restored._manual_track_gesture.active and restored._rows()[-1] == manual
    assert snapshots([fixture, source]) == inputs

    record["native"] = native_dpi(workbench)
    record["live_review"] = {"two_distinct_boxes": True, "near_group_kept": True, "loops": 2,
                             "space_pause_and_resume": True, "changed_clip_and_boundary": True,
                             "rejected_in_place_and_recoverable": True, "both_overlays_saved_and_reopened": True,
                             "partial_rejection_and_neighbor_navigation": True, "manual_position_and_cancel": True,
                             "select_all_from_canvas_and_strip_with_filters": True,
                             "inspector_tabs_share_cards_filters_and_selection": True,
                             "background_bounds_before_overlays_follow_field_and_ruler": True,
                             "background_range_rendered_frames": expected_frames,
                             "fixed_preview_button_reachable_with_curve_scrolled": True,
                             "only_cancel_during_preview_generation": True,
                             "background_absorbs_and_releases_independent_tracks": True,
                             "manual_onset_warning_and_restoration": True,
                             "screenshot": str(proof)}
