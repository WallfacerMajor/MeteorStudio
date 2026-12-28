"""Photo workflow parity checks with isolated 150% DPI Qt interactions."""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QScrollArea, QToolButton

from meteor_screening_core import ScreeningCandidate, ScreeningResult
from studio_qt.app import MainWindow
from studio_qt.tests.acceptance_driver import button, click, screenshot, shortcut, wait_for
from studio_qt.tests.acceptance_fixtures import isolate_environment, snapshots


def choose(combo, label):
    combo.setFocus()
    QTest.keyClick(combo, Qt.Key.Key_Home)
    for _ in range(combo.findText(label)):
        QTest.keyClick(combo, Qt.Key.Key_Down)
    assert combo.currentText() == label


def reveal(widget):
    parent = widget.parentWidget()
    while parent is not None and not isinstance(parent, QScrollArea):
        parent = parent.parentWidget()
    if parent is not None:
        parent.ensureWidgetVisible(widget, 4, 4)
        QApplication.processEvents()
    return widget


def run(root, evidence=None):
    isolate_environment(root / "profile")
    app = QApplication.instance() or QApplication([])
    window = MainWindow(autosave_path=root / "autosave.meteorqt", restore_autosave=False)
    window.resize(1050, 670)
    window.show()
    photos = root / "input"
    photos.mkdir()
    paths = [photos / f"DSC{index:05}.jpg" for index in range(4027, 4031)]
    for path in paths:
        Image.new("RGB", (900, 600), "#203549").save(path)
    original_files = snapshots(paths)
    captures = {}
    try:
        window.set_module("screening")
        screening = window.screening
        rows = [[ScreeningCandidate((50, 62), (110, 104), 72),
                 ScreeningCandidate((240, 290), (420, 390), 35, temporal_status="weak_review")],
                [ScreeningCandidate((240, 290), (420, 390), 61)], []]
        items = [asdict(ScreeningResult(str(path), tracks, max((track.score for track in tracks), default=0),
                                       analysis_width=900, analysis_height=600))
                 for path, tracks in zip(paths, rows)]
        screening.load_state({"folder": str(photos), "results": items, "analyzed": True})
        wait_for(lambda: screening.canvas.image_size == (900, 600), "first screened photo")
        click(button(window, "详细筛选"))
        header = screening.photo_table.header()
        click(header.viewport(), point=QPoint(header.sectionPosition(3) + 12, header.height() // 2))
        assert header.isSortIndicatorShown() and header.sortIndicatorSection() == 3
        assert header.sectionPosition(3) + header.sectionSize(3) <= header.viewport().width()
        assert (screening.photo_table.fontMetrics().horizontalAdvance(paths[0].stem) + 6
                <= header.sectionSize(0))
        click(header.viewport(), point=QPoint(header.sectionPosition(2) + 12, header.height() // 2))
        click(header.viewport(), point=QPoint(header.sectionPosition(2) + 12, header.height() // 2))
        assert [item.path for item in screening._visible] == [str(path) for path in reversed(paths[:3])]
        assert [item["path"] for item in window.filmstrip.model.items] == [item.path for item in screening._visible]
        choose(screening.tag_filter, "弱迹待核")
        assert screening.photo_table.topLevelItemCount() == len(window.filmstrip.model.items) == 1
        assert screening.current_path == str(paths[0])
        original_view = screening.canvas.display_rect()
        click(screening.unconfirmed, point=QPoint(7, screening.unconfirmed.height() // 2))
        assert screening.canvas.display_rect() == original_view
        if evidence:
            click(header.viewport(), point=QPoint(header.sectionPosition(3) + 12, header.height() // 2))
            captures["screening"] = screenshot(window, screening.canvas, evidence / "筛片_筛选_1050x670.png")
        click(button(window, "清除筛选"))
        assert screening.photo_table.topLevelItemCount() == 3
        management = next(item for item in screening.findChildren(QToolButton) if item.text() == "候选管理")
        click(reveal(management))
        click(reveal(screening.select_all_tracks))
        assert len(screening.candidate_list.selectedItems()) == 2
        click(reveal(screening.remove_tracks))
        assert screening.candidate_list.count() == 0
        shortcut(screening.canvas, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        assert screening.candidate_list.count() == 2
        assert snapshots(paths) == original_files

        window.set_module("alignment")
        alignment = window.alignment
        alignment.import_paths(paths[:3])
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(paths[3]), "")):
            click(button(window, "选择对齐参考图"))
        wait_for(lambda: alignment.reference_focal.isVisible(), "reference metadata")
        assert alignment.reference_focal.isVisible() and alignment.reference_focal.value() == 0
        alignment.reference_focal.setValue(24)
        lab = next(item for item in alignment.findChildren(QToolButton) if item.text() == "对齐实验室")
        click(reveal(lab))
        reveal(alignment.lab_canvas)
        click(alignment.lab_enabled, point=QPoint(8, alignment.lab_enabled.height() // 2))
        choose(alignment.lab_projection, "等距柱状")
        choose(alignment.lab_canvas, "170%")
        try:
            wait_for(lambda: alignment.canvas.image_size == (900, 600), "alignment source preview", 5)
        except AssertionError as error:
            raise AssertionError((window._status_text.text(), alignment.canvas.image_size, alignment.current)) from error
        if evidence:
            captures["alignment"] = screenshot(window, alignment.canvas, evidence / "对齐_实验室_1050x670.png")
            window.resize(1280, 800)
            captures["alignment_large"] = screenshot(window, alignment.canvas, evidence / "对齐_实验室_1280x800.png")
        with patch.object(alignment, "_software", return_value=(root / "siril.exe", root / "ptgui.exe")):
            export = alignment.export_snapshot()
        assert (export["reference_focal"], export["projection"], export["canvas_scale"]) == (24, "equirectangular", 1.7)
        output = root / "result"
        output.mkdir()
        result = {"base_layer": str(paths[3]), "items": [
            {"source": str(path), "status": "对齐失败", "message": "星点数少", "focal_length": 24.0,
             "output_layer": None, "control_points": 4, "sky_coverage": .78, "median_error": 1.5}
            for path in paths[:3]]}
        (output / "alignment_manifest.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        alignment.export_completed(output)
        details = next(item for item in alignment.findChildren(QToolButton) if item.text() == "当前行详情")
        click(reveal(details))
        alignment.inspector.ensureWidgetVisible(alignment.find_review)
        click(alignment.find_review)
        assert "78.0%" in alignment.align_note.text()
        alignment.inspector.ensureWidgetVisible(alignment.mark_creative)
        click(alignment.mark_creative)
        assert alignment.results[str(paths[0])]["status"] == "创意放置"
        click(alignment.find_review)
        alignment.inspector.ensureWidgetVisible(alignment.mark_discarded)
        click(alignment.mark_discarded)
        assert alignment.results[str(paths[1])]["status"] == "已丢弃"
        with patch.object(window, "import_composite") as handoff:
            click(alignment.handoff_button)
            wait_for(lambda: handoff.called, "alignment handoff")
        assert [item["path"] for item in handoff.call_args.args[0]] == [str(paths[0]), str(paths[2])]
        assert snapshots(paths) == original_files
        assert all(item["canvas_height_ratio"] >= .55 for item in captures.values())
    finally:
        window.save_project(root / "tested.meteorqt")
        window.close()
        app.processEvents()
    return captures


if __name__ == "__main__":
    with TemporaryDirectory(prefix="meteor-qt-m32-photos-") as temp:
        target = os.environ.get("METEOR_M32_PHOTO_EVIDENCE")
        print(json.dumps(run(Path(temp), Path(target) if target else None), ensure_ascii=False, indent=2))
