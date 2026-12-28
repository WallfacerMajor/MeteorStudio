"""Isolated, native Qt review and timeline checks on the existing 4K clip."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from studio_qt.tests.acceptance_fixtures import isolate_environment, old_autosave_files, snapshots


def exercise(root, evidence):
    from PySide6.QtCore import QPoint, QSettings, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QScrollArea, QToolButton

    from studio_qt.app import MainWindow
    from studio_qt.tests.acceptance_driver import click, drag, screenshot, shortcut, wait_for, wheel
    from software_registry import SoftwareRegistry

    app = QApplication([])
    settings = QSettings(str(root / "settings.ini"), QSettings.Format.IniFormat)
    settings.setValue("exportDirectory", str(root / "outputs"))
    registry = SoftwareRegistry(root / "software.json")
    window = MainWindow(autosave_path=root / "autosave.json", settings=settings,
                        registry=registry, restore_autosave=False)
    window.resize(1280, 800)
    window.show()
    try:
        click(window.tabs["live_video"])
        module = window.modules["live_video"]
        sample = next(Path("review-artifacts/video-r16-export-20261219-1710").glob("*.mp4")).resolve()
        source_before = snapshots([sample])
        module.import_paths([str(sample)])
        wait_for(lambda: module.info and module._canvas_path, "4K source video")
        click(module.scan_button)
        wait_for(lambda: not module._scan_pending and module._rows(), "actual 4K meteor scan", 180)
        rows = module._rows()
        first = module.candidates.item(0)
        selected = first.data(Qt.ItemDataRole.UserRole)
        click(module.candidates.viewport(), point=module.candidates.visualItemRect(first).center())
        assert module._active() == selected and module._timer.isActive()
        stop = module._review_end
        wait_for(lambda: not module._timer.isActive(), "candidate preview auto stop", 18)
        assert module.timeline.value() == stop and module._active() == selected

        shortcut(module.canvas, Qt.Key.Key_Left)
        assert module.timeline.value() == stop - 1
        shortcut(module.canvas, Qt.Key.Key_Right)
        assert module.timeline.value() == stop
        shortcut(module.canvas, Qt.Key.Key_Space)
        assert module._timer.isActive()
        shortcut(module.canvas, Qt.Key.Key_Space)
        assert not module._timer.isActive()
        shortcut(module.canvas, Qt.Key.Key_X)
        assert rows[selected]["decision"] == "exclude"
        click(module.candidate_filter.button(3))
        assert module.candidates.count() and all(module._review_state(rows[module.candidates.item(i).data(
            Qt.ItemDataRole.UserRole)]) == 3 for i in range(module.candidates.count()))
        shortcut(module.canvas, Qt.Key.Key_P)
        assert rows[selected]["decision"] == "meteor"
        click(module.candidate_filter.button(2))
        assert module.candidates.count() and module.candidate_count.text()
        shortcut(module.canvas, Qt.Key.Key_2)
        assert rows[selected]["decision"] == "exclude"
        shortcut(module.canvas, Qt.Key.Key_1)
        assert rows[selected]["decision"] == "meteor"
        click(module.candidate_filter.button(0))
        for _ in range(2):
            shortcut(module.canvas, Qt.Key.Key_N)
            if module._timer.isActive():
                assert module._review_state(rows[module._active()]) == 1
                shortcut(module.canvas, Qt.Key.Key_Space)
                break

        timeline = module.timeline
        focus = QPoint(timeline.width() * 3 // 5, 17)
        anchor = timeline._frame(focus.x())
        initial_span = timeline.view_span
        wheel(timeline, focus, 480)
        assert timeline.view_span < initial_span and abs(timeline._frame(focus.x()) - anchor) < .001
        before_pan = timeline.view_start
        drag(timeline, focus, focus + QPoint(45, 0))
        assert timeline.view_start < before_pan
        QTest.mouseClick(timeline, Qt.MouseButton.RightButton, pos=focus)
        assert timeline.view_span == initial_span
        mark = timeline.marks[selected]
        focus = QPoint(timeline._x((mark[0] + mark[1]) / 2), 8)
        wheel(timeline, focus, 360)
        click(timeline, point=focus)
        assert module._active() == selected and module._timer.isActive()
        shortcut(module.canvas, Qt.Key.Key_Space)

        boundary = module.end_seconds
        module.inspector.ensureWidgetVisible(boundary)
        old_end = rows[selected]["last_frame"]
        shortcut(boundary, Qt.Key.Key_Down)
        shortcut(boundary, Qt.Key.Key_Return)
        assert rows[selected]["last_frame"] == max(rows[selected]["frame"], old_end - 1)
        advanced, = [widget for widget in module.findChildren(QToolButton)
                     if widget.text() == "高级 · 检测与导出"]
        module.inspector.ensureWidgetVisible(advanced)
        click(advanced)
        module.inspector.ensureWidgetVisible(module.transition)
        assert module.transition.value() == 1 and module.transition.singleStep() == .1
        shortcut(module.transition, Qt.Key.Key_Up)
        assert module.data["transition"] == 11 and module.transition.value() == 1.1
        module.inspector.verticalScrollBar().setValue(0)
        mark = timeline.marks[selected]
        click(timeline, point=QPoint(timeline._x((mark[0] + mark[1]) / 2), 8))
        wait_for(lambda: not module._timer.isActive(), "updated candidate preview", 18)
        visible = screenshot(window, module.canvas, evidence / "draft-video.png")
        assert visible["canvas_height_ratio"] >= .55

        window.resize(1050, 670)
        small = {}
        for key, actions in {"live_video": (module.export_button,),
                             "screening": (window.modules["screening"].align_button, window.modules["screening"].handoff_button),
                             "alignment": (window.modules["alignment"].align_button, window.modules["alignment"].handoff_button)}.items():
            click(window.tabs[key])
            page = window.modules[key]
            scroll, = page.findChildren(QScrollArea)
            positions = [action.mapTo(window, QPoint()).y() for action in actions]
            for _ in range(5):
                wheel(scroll.viewport(), scroll.viewport().rect().center(), -480)
            assert [action.mapTo(window, QPoint()).y() for action in actions] == positions
            assert all(action.visibleRegion().boundingRect().size() == action.size() for action in actions)
            ratio = page.canvas.viewport_rect().height() / window.height()
            assert ratio >= .55
            small[key] = ratio
        assert snapshots([sample]) == source_before
        return {"video": visible, "small_canvas": small, "scanned_candidates": len(rows),
                "candidate_preview_stop": stop, "source_unchanged": True}
    finally:
        window._autosave.stop()
        app.removeEventFilter(window)
        for module in window.modules.values():
            module.shutdown()
        window.hide()
        app.processEvents()


if __name__ == "__main__":
    evidence = Path(sys.argv[1]).resolve()
    user_autosaves = old_autosave_files()
    before = snapshots(user_autosaves)
    with TemporaryDirectory(prefix="qt-m3-video-", ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        isolate_environment(root)
        result = exercise(root, evidence)
    assert snapshots(user_autosaves) == before
    (evidence / "video-m3-source.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
