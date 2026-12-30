"""Native Qt acceptance for the guided meteor-photo workflow."""

import os
from dataclasses import asdict
from pathlib import Path
from threading import Event, current_thread, main_thread
from unittest.mock import patch

import numpy as np
import tifffile
from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QPushButton, QScrollArea, QWidget

from meteor_screening_core import ScreeningCandidate, ScreeningResult
from studio_qt.project_state import PROJECT_FORMAT, read_project, read_project_with_revision, write_project
from studio_qt.tests.acceptance_fixtures import snapshots, synthetic_fixture


def check(workbench, root, report, record, *, click, wait, native_dpi):
    from studio_qt.app import _APPLICATION_ICON

    workbench.resize(1280, 800)
    expected_icon = QIcon(str(_APPLICATION_ICON)).pixmap(64).toImage()
    assert not expected_icon.isNull() and workbench.windowIcon().pixmap(64).toImage() == expected_icon
    fixture = synthetic_fixture(root / "photographs")
    inputs = (fixture.base, *fixture.sources)
    original = snapshots(inputs)
    candidates = [path for path in fixture.sources if path.stem == fixture.target_stem]
    meteor, = candidates
    before_pixels = tifffile.imread(fixture.base)
    height, width = before_pixels.shape[:2]
    home = workbench.home_page.home
    assert len(home.findChildren(QPushButton, "startPhotoWorkflow")) == 1
    assert not home.findChildren(QPushButton, "workflow_panorama")
    home_proof = report.with_name(f"{report.stem}-home.png")
    assert workbench.grab().save(str(home_proof))
    layouts = record["workflow_layout"] = {}

    def observe_layout(project, stage):
        module = project.modules[project.current_module]
        for window_width, window_height in ((1280, 800), (700, 446)):
            workbench.resize(window_width, window_height)
            QApplication.processEvents()
            QTest.qWait(30)
            bar = project.photo_workflow_bar
            widgets = [*bar.steps.buttons(), bar.base_type, bar.advance]
            visible = [widget for widget in widgets if widget.isVisible()]
            layouts[f"{stage}/{workbench.width()}x{workbench.height()}"] = {
                "viewport_ratio": round(module.canvas.viewport_rect().height() / workbench.height(), 3),
                "visible_workflow_controls": all(widget.visibleRegion().boundingRect().width() >= widget.width() - 2
                                                 for widget in visible),
            }
        workbench.resize(1280, 800)
        QApplication.processEvents()

    def screen_fixture(project, base_source):
        module = project.screening
        with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(path) for path in inputs], "")):
            click(module.import_files)
        wait(lambda: str(meteor) in module.by_path, "loaded the photo sequence")

        # Supply a known confirmed track to test the workflow independently of detection.
        start, end = (tuple(round(axis * size) for axis, size in zip(point, (width, height)))
                      for point in fixture.meteor_normalized)
        results = [ScreeningResult(str(path), [], 0, analysis_width=width, analysis_height=height) for path in inputs]
        for item in results:
            if item.path in (str(meteor), str(base_source)):
                item.candidates.append(ScreeningCandidate(start, end, 100, label="meteor"))
                item.score = 100
        module.load_state({"folder": str(meteor.parent), "current_path": str(meteor), "analyzed": True,
                           "clean_base": str(base_source), "results": [asdict(item) for item in results]})
        wait(lambda: module.current_path == str(meteor) and module.canvas.image_size == (width, height),
             "confirmed meteor shown in the screening workspace")
        return module

    def start(kind):
        assert workbench.current_project is None
        click(home.findChild(QPushButton, "startPhotoWorkflow"))
        project = workbench.current_project
        assert project.current_module == "darkroom"
        bar = project.photo_workflow_bar
        if bar.base_type.currentData() != kind:
            bar.base_type.setFocus()
            QTest.keyClick(bar.base_type, Qt.Key.Key_End if kind == "panorama" else Qt.Key.Key_Home)
        assert bar.base_type.currentData() == kind
        darkroom = project.darkroom
        with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(fixture.base)], "")):
            click(darkroom.canvas._empty.findChild(QPushButton))
        wait(lambda: darkroom.current == str(fixture.base) and darkroom.canvas.image_size == (width, height),
             "loaded the original darkroom base")
        observe_layout(project, f"{kind}/base")
        control = darkroom._sliders["warmth"][0]
        darkroom.inspector.ensureWidgetVisible(control)
        value_before = darkroom.white.get("warmth", 0)
        control.setFocus()
        for _ in range(3):
            QTest.keyClick(control, Qt.Key.Key_Right)
        assert darkroom.white.get("warmth", 0) > value_before
        wait(bar.advance.isEnabled, "developed base can advance")
        click(bar.advance)
        wait(lambda: project.current_module == "screening", "the processed base leads to screening")
        state = project._state()["photo_workflow"]
        base = Path(state["base"]["developed_path"])
        assert state["base_kind"] == kind and state["base"]["source_path"] == str(fixture.base)
        assert base.resolve().is_relative_to(report.parent) and base != fixture.base
        edited = tifffile.imread(base)
        assert edited.dtype == np.uint16 and edited.shape == before_pixels.shape
        assert np.any(edited != before_pixels)
        screen_fixture(project, fixture.base)
        observe_layout(project, f"{kind}/screening")
        click(bar.advance)
        return project, bar, base

    ordinary, ordinary_bar, ordinary_base = start("single")
    wait(lambda: ordinary.current_module == "alignment", "ordinary photos reach individual alignment")
    alignment = ordinary.alignment
    assert alignment.reference == str(ordinary_base) and alignment.sources == [str(meteor)]
    assert alignment.reference_size == (width, height) and not ordinary_bar.advance.isVisible()
    observe_layout(ordinary, "ordinary/alignment")
    path = root / "ordinary.meteorqt"
    assert ordinary.save_project(path)
    saved = read_project(path)
    assert saved["photo_workflow"]["base"]["developed_path"] == str(ordinary_base)
    assert workbench.close_project_tab(workbench.project_id(ordinary))
    assert workbench.open_project(path)
    ordinary = workbench.current_project
    assert ordinary.alignment.reference == str(ordinary_base) and ordinary.alignment.sources == [str(meteor)]
    assert tifffile.imread(ordinary_base).dtype == np.uint16
    alignment_executed = os.environ.get("METEOR_QT_R7_LIVE_ALIGNMENT") == "1"
    if alignment_executed:
        alignment = ordinary.alignment
        wait(alignment.align_button.isEnabled, "alignment action ready")
        # Fixture TIFFs omit EXIF lens data. Exercise the ordinary focal length inputs.
        alignment.focal.setValue(24)
        alignment.reference_focal.setValue(24)
        click(alignment.align_button)
        assert alignment._operation is not None, ordinary._status_text.text()
        wait(lambda: ordinary.current_module == "composite" or alignment._operation is None,
             "Siril and PTGui alignment and handoff completed", 95)
        assert ordinary.current_module == "composite", ordinary._status_text.text()
        assert alignment.results and ordinary.composite.sources == [str(meteor)]
        assert ordinary.composite.base_paths == [str(ordinary_base)]

    click(ordinary.home_button)
    panorama, panorama_bar, panorama_base = start("panorama")
    wait(lambda: panorama.current_module == "composite", "panorama photos reach panorama compositing")
    composite = panorama.composite
    wait(lambda: composite.preview is not None and composite.canvas.image_size == (width, height),
         "processed panorama decoded for compositing")
    assert panorama is not ordinary and len(workbench.projects) == 2
    assert composite.mode == "panorama" and composite.base_paths == [str(panorama_base)]
    assert composite.sources == [str(meteor)] and len(composite.layers) == 1
    assert composite.anchor_tool.isVisible() and not panorama_bar.advance.isVisible()
    observe_layout(panorama, "panorama/composite")
    panorama_proof = report.with_name(f"{report.stem}-panorama.png")
    assert workbench.grab().save(str(panorama_proof))

    click(panorama.home_button)
    independent_button = home.findChild(QPushButton, "workflow_darkroom")
    click(independent_button)
    independent = workbench.current_project
    assert independent not in (ordinary, panorama) and independent.current_module == "darkroom"
    assert not independent._state().get("photo_workflow")
    assert not independent.darkroom.paths and snapshots(inputs) == original
    assert all(value["viewport_ratio"] >= .55 and value["visible_workflow_controls"] for value in layouts.values()), layouts
    record["native"] = native_dpi(workbench)
    record["photo_workflow"] = {"developed_tiff_dtype": "uint16", "developed_pixels_changed": True,
                                "ordinary_alignment_and_reopen": True, "panorama_compositing": True,
                                "actual_alignment_completed": alignment_executed,
                                "independent_workspaces": True, "projects_isolated": True,
                                "inputs_unchanged": True, "confirmed_fixture_track": True,
                                "one_home_composite_workflow": True, "qt_icon_matches_asset": True,
                                "screenshots": [str(home_proof), str(panorama_proof)]}


def check_recent_open(workbench, root, report, record, *, click, wait, native_dpi):
    import cv2
    from PySide6.QtWidgets import QLabel

    from studio_qt.video_project import initial_live_video
    from video_meteor_core import probe_video

    workbench.resize(1100, 710)
    valid = root / "recent-valid.meteorqt"
    broken = root / "recent-invalid.meteorqt"
    cancelled = root / "recent-cancelled.meteorqt"
    media = root / "recent-first-frame.mp4"
    writer = cv2.VideoWriter(str(media), cv2.VideoWriter_fourcc(*"mp4v"), 24, (160, 96))
    assert writer.isOpened()
    try:
        for brightness in range(16, 40, 4):
            writer.write(np.full((96, 160, 3), brightness, np.uint8))
    finally:
        writer.release()
    source = str(media)
    data = {"format": PROJECT_FORMAT, "module": "live_video", "screening": {}, "composite": {},
            "project_meta": {"name": "最近项目测试"},
            "live_video": {"paths": [source], "current": source, "states": {source: initial_live_video()}, "stage": 0}}
    write_project(valid, data)
    write_project(cancelled, data)
    broken.write_text('{"format":"meteor-studio-qt-v1","screening":{', encoding="utf-8")
    initial = workbench.home_page
    initial.settings.setValue("recentProjects", [str(valid), str(broken), str(cancelled)])
    initial.home.refresh_recent()

    def button(project, path):
        QApplication.processEvents()
        matches = [widget for widget in project.home.findChildren(QPushButton, "recentOpenProject")
                   if widget.toolTip() == str(path) and widget.isVisible()]
        assert len(matches) == 1, (str(path), project.recent_projects())
        widget = matches[0]
        project.home.findChild(QScrollArea).ensureWidgetVisible(widget)
        QApplication.processEvents()
        return widget

    def spinner():
        dialogs = QApplication.topLevelWidgets()
        return next((dialog.findChild(QWidget, "projectOpenSpinner") for dialog in dialogs
                     if dialog.objectName() == "projectOpenProgress" and dialog.isVisible()), None)

    gates = {path: Event() for path in (valid, broken, cancelled)}
    frame_gate, probing = Event(), Event()
    cancelled_read_finished = Event()
    opened = []

    def delayed_read(path):
        path = Path(path)
        opened.append((path, current_thread() is not main_thread()))
        assert gates[path].wait(5), "test did not release isolated read"
        try:
            return read_project_with_revision(path)
        finally:
            if path == cancelled:
                cancelled_read_finished.set()

    def delayed_probe(path):
        if Path(path) == media:
            probing.set()
            assert frame_gate.wait(5), "test did not release first video frame"
        return probe_video(path)

    def animation_frames():
        seen = set()

        def different_paint_frames():
            current = spinner()
            if current is not None and current.isVisible():
                seen.add(current.grab().toImage().constBits().tobytes())
            return len(seen) >= 3

        wait(different_paint_frames, "loading spinner draws three animation frames", 2)
        return len(seen)

    def spin_while_reading(project, path):
        click(button(project, path))
        wait(lambda: spinner() is not None and any(source == path for source, _ in opened),
             f"loading spinner shown while reading {path.name}", 3)
        return animation_frames()

    with (patch("studio_qt.app.read_project_with_revision", side_effect=delayed_read),
          patch("video_meteor_core.probe_video", side_effect=delayed_probe)):
        try:
            valid_frames = spin_while_reading(initial, valid)
            evidence = report.with_name(f"{report.stem}-spinner.png")
            assert spinner().window().grab().save(str(evidence))
            assert workbench.current_project is None
            gates[valid].set()
            wait(lambda: probing.is_set() and spinner() is not None and
                 spinner().window().findChild(QLabel, "projectOpenStage").text() == "正在读取视频首帧…",
                 "spin while the video first frame is pending")
            media_frames = animation_frames()
            assert workbench.current_project is None
            frame_gate.set()
            wait(lambda: spinner() is None and workbench.current_project is not None and
                 workbench.current_project.project_path == valid, "open valid recent project")
            project = workbench.current_project
            assert project.modules["live_video"].source_ready()
            from studio_qt.packaged_dynamic_scan_smoke import choose_ground_mask

            choose_ground_mask(click, wait)

            click(project.home_button)
            count = len(workbench.projects)
            click(button(initial, valid))
            assert workbench.current_project is project and project.current_module == "live_video"
            assert len(workbench.projects) == count and spinner() is None and len(opened) == 1

            click(project.home_button)
            failure_frames = spin_while_reading(initial, broken)
            gates[broken].set()
            wait(lambda: spinner() is None and "打开项目失败" in initial._status_text.text(), "clear spinner after failed read")
            assert workbench.current_project is None and len(workbench.projects) == count

            cancel_frames = spin_while_reading(initial, cancelled)
            click(spinner().window().findChild(QPushButton, "cancelProjectOpen"))
            assert spinner() is None and workbench.current_project is None and len(workbench.projects) == count
            gates[cancelled].set()
            wait(cancelled_read_finished.is_set, "cancelled read finishes in the background")
            QTest.qWait(100)
            assert spinner() is None and workbench.project_for_path(cancelled) is None and len(workbench.projects) == count
            assert opened == [(valid, True), (broken, True), (cancelled, True)]
        finally:
            for gate in gates.values():
                gate.set()
            frame_gate.set()
    record["native"] = native_dpi(workbench)
    record["recent_project_loading"] = {"success_animation_frames": valid_frames, "failure_animation_frames": failure_frames,
                                         "first_frame_loading_animation_frames": media_frames,
                                         "cancel_animation_frames": cancel_frames, "cancelled_read_ignored": True,
                                         "background_reads": len(opened), "existing_project_focused": True,
                                         "failure_closed_progress": True, "screenshot": str(evidence)}


def check_home_lifecycle(workbench, root, image, report, record, *, click, wait, native_dpi):
    from PySide6.QtCore import QMimeData, QPoint, QPointF, QTimer, QUrl
    from PySide6.QtGui import QDragEnterEvent, QDropEvent
    from PySide6.QtWidgets import QMessageBox, QTabBar

    workbench.resize(1280, 800)
    shell = workbench.home_page
    home = shell.home
    tabs = workbench.project_tabs
    no_projects = lambda: home.isVisible() and workbench.current_project is None and not workbench.projects and tabs.count() == 0
    assert no_projects()
    assert all(not home.findChild(QPushButton, name) for name in ("homeNewProject", "homeImportMedia"))
    assert all(not button.isVisible() or not button.isEnabled() for button in (
        shell.save_button, shell.undo_button, shell.redo_button, shell.history_button, shell.export_button))
    if shell.project_button.isVisible():
        click(shell.project_button)
        assert not any("新建" in action.text() or "导入素材" in action.text() for action in shell.project_menu.actions())
        shell.project_menu.hide()
    with (patch.object(QFileDialog, "getSaveFileName", return_value=("", "")) as save_dialog,
          patch.object(QFileDialog, "getOpenFileNames", return_value=([], "")) as import_dialog):
        for key in (Qt.Key.Key_S, Qt.Key.Key_N, Qt.Key.Key_I, Qt.Key.Key_Z, Qt.Key.Key_W):
            QTest.keyClick(shell, key, Qt.KeyboardModifier.ControlModifier)
        assert no_projects() and not save_dialog.called and not import_dialog.called and not shell.autosave_path.exists()
    proof = report.with_name(f"{report.stem}-home.png")
    assert workbench.grab().save(str(proof))

    def open_button():
        return home.findChild(QPushButton, "homeOpenProject")

    def close_tab(project):
        index = next(i for i in range(tabs.count()) if tabs.tabData(i) == workbench.project_id(project))
        click(tabs.tabButton(index, QTabBar.ButtonPosition.RightSide))

    with patch.object(QFileDialog, "getOpenFileName", return_value=("", "")):
        click(open_button())
    assert no_projects()

    routes = {"workflow_screening": "screening", "workflow_alignment": "alignment", "workflow_composite": "composite",
              "workflow_live_video": "live_video", "workflow_timelapse_video": "timelapse_video",
              "workflow_winter": "darkroom", "workflow_control_points": "alignment", "startPhotoWorkflow": "darkroom"}
    for key, expected in routes.items():
        click(home.findChild(QPushButton, key))
        project = workbench.current_project
        assert project and project.current_module == expected and project.project_path is None and tabs.count() == 1
        assert "未命名项目" not in tabs.tabText(0)
        assert bool(project._state().get("photo_workflow")) == (key == "startPhotoWorkflow")
        close_tab(project)
        wait(no_projects, f"close empty {key} and return home", 2)

    click(home.findChild(QPushButton, "workflow_darkroom"))
    project = workbench.current_project
    darkroom = project.darkroom
    source = str(image)
    original = snapshots([image])
    with patch.object(QFileDialog, "getOpenFileNames", return_value=([source], "")):
        click(darkroom.canvas._empty.findChild(QPushButton))
    wait(lambda: darkroom.current == source and all(darkroom.canvas.image_size), "photo imported inside darkroom")
    with patch.object(QFileDialog, "getSaveFileName", return_value=("", "")) as save_dialog:
        click(project.save_button)
    assert save_dialog.call_count == 1 and project.project_path is None
    named = root / "首次正式保存.meteorqt"
    with patch.object(QFileDialog, "getSaveFileName", return_value=(str(named), "")) as save_dialog:
        click(project.save_button)
    assert save_dialog.call_count == 1 and named.is_file() and project.project_path == named
    assert project.project_name == named.stem and tabs.tabText(0) == named.stem
    control = darkroom._sliders["warmth"][0]
    darkroom.inspector.ensureWidgetVisible(control)
    control.setFocus()
    QTest.keyClick(control, Qt.Key.Key_Right)
    warmth = darkroom.white["warmth"]
    assert warmth != 0
    wait(lambda: not project.dirty and
         read_project(named)["darkroom"]["photo_settings"][source]["white"].get("warmth") == warmth,
         "named project autosaves the real darkroom edit")

    click(project.home_button)
    assert workbench.current_project is None and tabs.count() == 1 and project.current_module == "darkroom"
    click(tabs, tabs.tabRect(0).center())
    assert workbench.current_project is project and darkroom.white["warmth"] == warmth
    close_tab(project)
    wait(no_projects, "close the named project and return home", 2)

    def drop_path(path):
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(path))])
        point = home.rect().center()
        enter = QDragEnterEvent(QPoint(point), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton,
                               Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(home, enter)
        if enter.isAccepted():
            drop = QDropEvent(QPointF(point), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton,
                              Qt.KeyboardModifier.NoModifier)
            QApplication.sendEvent(home, drop)
            assert drop.isAccepted()

    drop_path(named)
    wait(lambda: workbench.current_project is not None and workbench.current_project.project_path == named,
         "Qt project file drop opened the saved project")
    reopened = workbench.current_project
    wait(lambda: reopened.darkroom.current == source and all(reopened.darkroom.canvas.image_size), "reopened saved photo")
    assert reopened.darkroom.white["warmth"] == warmth

    recovery = shell.autosave_path
    recovered_data = read_project(named)
    recovered_data["dirty"] = True
    recovered_data["project_path"] = ""
    recovered_data["project_meta"]["name"] = "隔离恢复项目"
    assert not recovery.exists()
    write_project(recovery, recovered_data)
    click(reopened.home_button)
    restore = home.findChild(QPushButton, "restoreDraft")
    wait(restore.isVisible, "the independent homepage shows the saved recovery")
    click(restore)
    restored = workbench.current_project
    assert restored and restored is not reopened and restored.dirty and restored.project_path is None
    wait(lambda: restored.darkroom.current == source and all(restored.darkroom.canvas.image_size), "restored draft photo")
    assert restored.darkroom.white["warmth"] == warmth and tabs.count() == 2

    def discard_draft():
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, QMessageBox)
        click(next(button for button in dialog.buttons() if button.text() == "放弃更改"))

    QTimer.singleShot(80, discard_draft)
    close_tab(restored)
    assert len(workbench.projects) == 1 and not recovery.exists()
    if workbench.current_project is None:
        click(tabs, tabs.tabRect(0).center())
    close_tab(reopened)
    wait(no_projects, "close the last project without creating an empty tab", 2)
    assert snapshots([image]) == original
    record["native"] = native_dpi(workbench)
    record["home_lifecycle"] = {"start_and_last_close_without_tabs": True, "opening_cancelled_cleanly": True,
                                "inactive_project_shortcuts_on_home": True, "direct_tools": len(routes) + 1,
                                "tool_import": True, "first_save_named": True, "named_autosave_reopened": True,
                                "project_file_drop": True, "isolated_draft_restored": True, "screenshot": str(proof)}


def _short_scan_video(root):
    import cv2
    from video_meteor_core import probe_video

    media = root / "short-scan.mp4"
    writer = cv2.VideoWriter(str(media), cv2.VideoWriter_fourcc(*"mp4v"), 24, (320, 180))
    assert writer.isOpened()
    try:
        for frame in range(72):
            image = np.full((180, 320, 3), 28 + frame // 8, np.uint8)
            if 22 <= frame < 29:
                cv2.line(image, (60, 71), (204, 99), (234, 244, 251), 2)
            writer.write(image)
    finally:
        writer.release()
    return media, probe_video(media)


def check_scan_modal(workbench, root, report, record, *, click, wait, native_dpi):
    from copy import deepcopy

    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QToolButton
    from studio_qt.packaged_dynamic_scan_smoke import choose_ground_mask

    workbench.resize(1280, 800)
    media, media_info = _short_scan_video(root)
    before = snapshots([media])
    home = workbench.home_page.home
    click(home.findChild(QPushButton, "workflow_darkroom"))
    other = workbench.current_project
    verified = []

    def native_click(widget, point=None):
        offset = widget.rect().center() if point is None else point
        target = workbench.mapFromGlobal(widget.mapToGlobal(offset))
        QTest.mouseClick(workbench.windowHandle(), Qt.MouseButton.LeftButton, pos=target)
        QApplication.processEvents()

    for module_id, dialog_id, cancel_id, worker_path in (
            ("live_video", "liveVideoScanDialog", "liveVideoScanCancel", "video_workflow.scan_review"),
            ("timelapse_video", "timelapseVideoScanDialog", "timelapseVideoScanCancel", "video_meteor_core.analyze_video")):
        click(workbench.current_project.home_button)
        click(home.findChild(QPushButton, f"workflow_{module_id}"))
        project = workbench.current_project
        module = project.modules[module_id]
        with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(media)], "")):
            click(module.canvas._empty.findChild(QPushButton))
        wait(module.source_ready, f"{module_id} video decoded")
        if module_id == "live_video":
            choose_ground_mask(click, wait)
        manual = module.add_meteor if module_id == "live_video" else module.add_frame
        if module_id == "timelapse_video" and not manual.isVisible():
            heading = next(button for button in module.inspector.findChildren(QToolButton) if button.text() == "管理事件")
            module.inspector.ensureWidgetVisible(heading)
            click(heading)
        module.inspector.ensureWidgetVisible(manual)
        click(manual)
        assert module._rows(), f"{module_id} can edit the input video"
        if module_id == "live_video":
            module.data["refine_after_scan"] = False
        other_index = next(i for i in range(workbench.project_tabs.count())
                           if workbench.project_tabs.tabData(i) == workbench.project_id(other))

        for outcome in ("cancel", "failure", "success"):
            entered, release = Event(), Event()
            requests = []
            old_scan = deepcopy(module.data.get("scan"))
            old_frame = module.timeline.value()
            old_rows = len(module._rows())
            old_selection = project.filmstrip.selected_paths()
            old_history = project.history.cursor

            def work(*args, **kwargs):
                if module_id == "live_video":
                    requests.append(args[4])
                entered.set()
                assert release.wait(10), "test did not release the scan worker"
                if outcome == "failure":
                    raise RuntimeError("scan-fixture-failure")
                return (media_info, [], [], {}) if module_id == "live_video" else (media_info, [])

            with patch(worker_path, side_effect=work):
                try:
                    module.inspector.ensureWidgetVisible(module.scan_button)
                    click(module.scan_button)
                    wait(lambda: entered.is_set() and module.has_modal_scan(), "native modal scan started")
                    dialog = QApplication.activeModalWidget()
                    assert dialog is not None and dialog.objectName() == dialog_id
                    cancel = dialog.findChild(QPushButton, cancel_id)
                    assert cancel.isVisible() and cancel.isEnabled()
                    assert {button.objectName() for button in dialog.findChildren(QPushButton)
                            if button.isVisible() and button.isEnabled()} == {cancel_id}
                    if outcome == "cancel":
                        screenshot = report.with_name(f"{report.stem}-{module_id}.png")
                        assert dialog.grab().save(str(screenshot))
                        native_click(workbench.project_tabs, workbench.project_tabs.tabRect(other_index).center())
                        native_click(project.home_button)
                        native_click(module.timeline, QPoint(module.timeline.width() * 2 // 3, 10))
                        native_click(project.filmstrip.view.viewport())
                        QTest.keyClick(dialog, Qt.Key.Key_Tab, Qt.KeyboardModifier.ControlModifier)
                        for key in (Qt.Key.Key_Z, Qt.Key.Key_S, Qt.Key.Key_O, Qt.Key.Key_H, Qt.Key.Key_W):
                            QTest.keyClick(dialog, key, Qt.KeyboardModifier.ControlModifier)
                        QTest.keyClick(dialog, Qt.Key.Key_Q)
                        assert workbench.current_project is project and project.current_module == module_id
                        assert module.timeline.value() == old_frame and project.filmstrip.selected_paths() == old_selection
                        assert module.data.get("scan") == old_scan and project.history.cursor == old_history
                        assert len(module._rows()) == old_rows and QApplication.activeModalWidget() is dialog
                        click(cancel)
                        if requests:
                            assert requests[0].is_set()
                        assert module.has_modal_scan() and dialog.isVisible() and not cancel.isEnabled()
                    release.set()
                    wait(lambda: not module.has_modal_scan() and QApplication.activeModalWidget() is not dialog,
                         f"{outcome} unlocks {module_id}")
                    if outcome == "cancel":
                        assert module.data.get("scan") == old_scan and project.history.cursor == old_history
                    elif outcome == "failure":
                        assert module.data.get("scan") == old_scan and "scan-fixture-failure" in project._status_text.text()
                    else:
                        assert "完成" in project._status_text.text()
                finally:
                    release.set()
            module.inspector.ensureWidgetVisible(manual)
            assert manual.isEnabled()
        verified.append(module_id)

    assert snapshots([media]) == before
    record["native"] = native_dpi(workbench)
    record["modal_scan"] = {"workspaces": verified, "mouse_and_shortcuts_blocked": True,
                             "locked_until_cancel_completes": True, "cancel_preserves_results": True,
                             "unlocks_after_success_and_failure": True, "unchanged_source": True}


def check_automatic_refinement(workbench, root, report, record, *, click, wait, native_dpi):
    from copy import deepcopy

    from PySide6.QtWidgets import QToolButton
    from studio_qt.packaged_dynamic_scan_smoke import choose_ground_mask

    workbench.resize(1280, 800)
    media, info = _short_scan_video(root)
    original = snapshots([media])
    home = workbench.home_page.home
    click(home.findChild(QPushButton, "workflow_live_video"))
    project = workbench.current_project
    live = project.modules["live_video"]
    with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(media)], "")):
        click(live.canvas._empty.findChild(QPushButton))
    wait(live.source_ready, "first real frame before scanning")
    choose_ground_mask(click, wait)
    live.inspector.ensureWidgetVisible(live.add_meteor)
    click(live.add_meteor)
    assert live._rows() and live.data["refine_after_scan"]
    proof = report.with_name(f"{report.stem}-refinement.png")

    for outcome in ("cancel", "failure", "success"):
        scan_started, scan_release, refine_started, refine_release = (Event() for _ in range(4))
        tokens = []
        previous = deepcopy(live.data["scan"])
        cursor = project.history.cursor
        clip_rows = tuple(project.filmstrip.model.rows)

        def scan(path, ignore, decode, progress, cancel, **kwargs):
            tokens.append(cancel)
            scan_started.set()
            assert scan_release.wait(6), "scan worker was not released"
            progress(100, "扫描已完成")
            return info, [], [], {}

        def refine(data, source, progress, cancel):
            tokens.append(cancel)
            progress(45, "正在精修入选轨迹")
            refine_started.set()
            assert refine_release.wait(6), "automatic refinement worker was not released"
            if outcome == "failure":
                raise RuntimeError("auto-refine-test-error")
            data["refinement_fixture"] = outcome
            return data, {}

        with (patch("video_workflow.scan_review", side_effect=scan),
              patch("video_timing_refine.refine_project_video_timing", side_effect=refine)):
            try:
                live.inspector.ensureWidgetVisible(live.scan_button)
                click(live.scan_button)
                wait(lambda: scan_started.is_set() and live.has_modal_scan(), "blocking scan dialog")
                dialog = QApplication.activeModalWidget()
                assert dialog is not None and dialog.objectName() == "liveVideoScanDialog"
                scan_release.set()
                wait(lambda: refine_started.is_set() and "精修" in dialog.message.text(), "automatic refinement progress")
                assert tokens[0] is tokens[1] and QApplication.activeModalWidget() is dialog
                assert live.has_modal_scan() and live.data["scan"] == previous and project.history.cursor == cursor
                if outcome == "cancel":
                    assert dialog.grab().save(str(proof))
                    point = workbench.mapFromGlobal(project.home_button.mapToGlobal(project.home_button.rect().center()))
                    QTest.mouseClick(workbench.windowHandle(), Qt.MouseButton.LeftButton, pos=point)
                    QTest.keyClick(dialog, Qt.Key.Key_Tab, Qt.KeyboardModifier.ControlModifier)
                    QTest.keyClick(dialog, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
                    assert workbench.current_project is project and project.history.cursor == cursor
                    cancel = dialog.findChild(QPushButton, "liveVideoScanCancel")
                    click(cancel)
                    assert tokens[1].is_set() and live.has_modal_scan() and dialog.isVisible() and not cancel.isEnabled()
                refine_release.set()
                wait(lambda: not live.has_modal_scan() and QApplication.activeModalWidget() is not dialog,
                     f"automatic refinement {outcome} finished")
                if outcome == "success":
                    assert live.data["scan"]["refinement_fixture"] == "success"
                    assert project.history.cursor == cursor + 1 and tuple(project.filmstrip.model.rows) == clip_rows
                else:
                    assert live.data["scan"] == previous and project.history.cursor == cursor
                    assert tuple(project.filmstrip.model.rows) == clip_rows
                if outcome == "failure":
                    assert "auto-refine-test-error" in project._status_text.text()
            finally:
                scan_release.set()
                refine_release.set()

    if not live.refine_button.isVisible():
        section = next(button for button in live.inspector.findChildren(QToolButton) if button.text() == "识别")
        live.inspector.ensureWidgetVisible(section)
        click(section)
    live.inspector.ensureWidgetVisible(live.refine_button)
    manual_started, manual_release = Event(), Event()

    def manual_refine(data, source, progress, cancel):
        manual_started.set()
        assert manual_release.wait(6)
        return data, {}

    with patch("video_timing_refine.refine_project_video_timing", side_effect=manual_refine):
        try:
            click(live.refine_button)
            wait(manual_started.is_set, "manual refinement worker starts")
            assert not live.has_modal_scan() and QApplication.activeModalWidget() is None
        finally:
            manual_release.set()
        wait(lambda: live._operation is None, "manual refinement returns")
    assert snapshots([media]) == original
    record["native"] = native_dpi(workbench)
    record["automatic_refinement"] = {"single_modal_window": True, "shared_cancel_token": True,
                                      "no_intermediate_commit": True, "cancel_and_failure_keep_previous": True,
                                      "success_is_one_edit": True, "manual_scope_unchanged": True,
                                      "unchanged_source": True, "screenshot": str(proof)}
