"""Qt event-path and real-export regression for M3.2 timelapse and darkroom."""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from studio_qt.tests.acceptance_fixtures import isolate_environment, snapshots


def _video_fixture(path):
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, (320, 180))
    if not writer.isOpened():
        raise OSError("Unable to write the test video.")
    for frame in range(50):
        pixels = np.full((180, 320, 3), 28, np.uint8)
        if frame in (8, 9, 27):
            cv2.line(pixels, (84, 66), (190, 111), (225, 229, 244), 3, cv2.LINE_AA)
        writer.write(pixels)
    writer.release()


def _open_group(module, caption):
    from PySide6.QtWidgets import QToolButton

    from studio_qt.tests.acceptance_driver import click

    field = next(widget for widget in module.findChildren(QToolButton) if widget.text() == caption)
    if not field.isChecked():
        module.inspector.ensureWidgetVisible(field)
        click(field)


def _test_timelapse(window, source, evidence):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from studio_qt.tests.acceptance_driver import click, drag, screenshot, shortcut, wait_for
    from video_meteor_core import probe_video

    click(window.tabs["timelapse_video"])
    module = window.timelapse_video
    module.import_paths([source])
    wait_for(lambda: module.info is not None and module.canvas._image is not None, "first timelapse frame")

    def push(control):
        module.inspector.ensureWidgetVisible(control)
        click(control)

    def paint(frame):
        module.timeline.setValue(frame)
        wait_for(lambda: not module._frame_pending, "seek meteor frame")
        push(module.manual)
        a = module.canvas.widget_point((84, 66)).toPoint()
        b = module.canvas.widget_point((190, 111)).toPoint()
        drag(module.canvas, a, b)

    paint(8)
    paint(9)
    paint(27)
    assert len(module._rows()) == 3
    assert module._rows()[0]["strokes"]
    push(module.undo_mask) if module.undo_mask.isVisible() else click(window.undo_button)
    assert len(module._rows()) == 2
    click(window.redo_button)
    assert len(module._rows()) == 3

    _open_group(module, "管理事件")
    module.inspector.ensureWidgetVisible(module.candidates)
    tree = module.candidates
    for n, modifiers in ((0, Qt.KeyboardModifier.NoModifier), (1, Qt.KeyboardModifier.ControlModifier)):
        item = tree.topLevelItem(n)
        QTest.mouseClick(tree.viewport(), Qt.MouseButton.LeftButton, modifiers, tree.visualItemRect(item).center())
    push(module.merge)
    assert len(module._rows()) == 2 and module._current_row()["last_frame"] == 9
    push(module.lock)
    assert module._current_row()["locked"] and not module.reject.isEnabled() and not module.split.isEnabled()
    push(module.lock)
    push(module.split)
    assert len(module._rows()) == 3 and sorted(row["frame"] for row in module._rows()) == [8, 9, 27]

    _open_group(module, "高级")
    _open_group(module, "编辑流星蒙版")
    module.inspector.ensureWidgetVisible(module.previous_frame)
    shortcut(module.canvas, Qt.Key.Key_2)
    wait_for(lambda: module._painted_review and module._painted_review[0][3] == 1, "extracted meteor layer")
    assert module.canvas._image.pixelColor(2, 2).value() < 5
    shortcut(module.canvas, Qt.Key.Key_3)
    wait_for(lambda: module._painted_review and module._painted_review[0][3] == 2, "composited meteor layer")
    assert module.canvas._image.pixelColor(2, 2).value() > 10
    QTest.keyPress(module.canvas, Qt.Key.Key_H)
    assert module.canvas._hide
    QTest.keyRelease(module.canvas, Qt.Key.Key_H)
    assert not module.canvas._hide
    shortcut(module.canvas, Qt.Key.Key_1)
    shortcut(module.canvas, Qt.Key.Key_E)
    wait_for(lambda: not module._frame_pending, "original frame before erase")
    a, b = (module.canvas.widget_point(point).toPoint() for point in ((105, 72), (128, 84)))
    drag(module.canvas, a, b)
    assert module._current_row()["strokes"][-1]["erase"]
    click(window.undo_button)
    assert not module._current_row()["strokes"][-1]["erase"]

    _open_group(module, "流星效果与播放速度")
    module.effect_scope.setCurrentIndex(1)
    module.effect_fields["brightness"].setValue(1.5)
    assert module._current_row()["brightness"] == 1.5 and module._current_row()["use_custom"]
    push(module.reset_effect)
    assert not module._current_row()["use_custom"]
    module.effect_scope.setCurrentIndex(0)
    module.lapse_speed.setValue(50)

    push(module.scan_button)
    wait_for(lambda: not module._scan_pending, "real timelapse candidate scan", 30)
    assert {row["frame"] for row in module._rows() if row.get("decision") == "meteor"} == {8, 9, 27}
    previous = json.loads(json.dumps(module._rows()))
    push(module.scan_button)
    wait_for(lambda: module._scan_pending and window._progress_cancel.isVisible(), "cancel button during scan")
    click(window._progress_cancel)
    wait_for(lambda: not module._scan_pending, "scan cancelled")
    assert module._rows() == previous

    push(module.retain)
    push(module.preview)
    wait_for(lambda: module._play_kind == "same" and module.timeline.value() > 0, "same-screen playback")
    push(module.original)
    module.inspector.verticalScrollBar().setValue(0)
    captures = {}
    for size in ((1050, 670), (1280, 800)):
        window.resize(*size)
        QTest.qWait(40)
        assert module.canvas.height() / window.height() >= .55
        captures[str(size[0])] = screenshot(window, module.canvas, evidence / f"延时视频-{size[0]}.png")
    click(module.export_button)
    dialog = window._export_dialog
    dialog.output_checks["dynamic"].setChecked(True)
    dialog.open_after_export.setChecked(False)
    click(dialog.start_button)
    wait_for(lambda: dialog.result_path, "same-screen and dynamic MP4 export", 60)
    produced = {path.stem.split("_")[-1]: probe_video(path) for path in dialog.result_path.glob("*.mp4")}
    assert set(produced) == {"同屏", "动态"}
    assert all((info.width, info.height) == (320, 180) for info in produced.values())
    assert produced["动态"].frames == 99
    dialog.close()
    project = source.parent.parent / "saved.meteorqt"
    assert window.save_project(project)
    assert window.load_project(project)
    QTest.qWait(850)
    assert module.data["retain"] and len(module._rows()) == 3
    return {"images": captures, "encoded_frames": {key: info.frames for key, info in produced.items()},
            "cancel_kept_events": True, "project_roundtrip": True}


def _test_darkroom(window, root, evidence):
    import numpy as np
    import tifffile
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from studio_qt.tests.acceptance_driver import click, screenshot, wait_for
    from studio_qt.modules.darkroom_module import BATCH_REPORT

    photo_folder = root / "photos"
    photo_folder.mkdir()
    a, b, broken = (photo_folder / name for name in ("第一张.tif", "第二张.tif", "损坏.tif"))
    pixels = np.empty((256, 384, 3), np.uint16)
    pixels[:, :, :] = np.array([22000, 19000, 17000], np.uint16)
    for photo in (a, b):
        tifffile.imwrite(photo, pixels, photometric="rgb")
    broken.write_bytes(b"invalid TIFF sample")
    before = snapshots((a, b, broken))
    click(window.tabs["darkroom"])
    module = window.darkroom
    module.import_paths([a, b, broken])
    wait_for(lambda: module._shown_path == str(a), "first darkroom photograph")

    def push(control):
        module.inspector.ensureWidgetVisible(control)
        click(control)

    push(module.suggest)
    wait_for(lambda: module._neutral_points, "recommended neutral references")
    prior = dict(module.white)
    module.neutral_choice.setCurrentIndex(1)
    wait_for(lambda: module._neutral_pending is not None and not module.can_export(), "temporary calibration")
    assert module.white == prior and module.canvas._anchor_points
    push(module.cancel_neutral)
    assert module.white == prior and module.can_export()
    module.neutral_choice.setCurrentIndex(2)
    push(module.apply_neutral)
    assert module.white["neutral"] != [1, 1, 1]
    _open_group(module, "高级 · 改机校准")
    _open_group(module, "设备预设")
    camera = module.equipment["camera"]
    module.inspector.ensureWidgetVisible(camera)
    camera.setFocus()
    QTest.keyClicks(camera, "Sony A7")
    QTest.keyClick(camera, Qt.Key.Key_Return)
    assert module.white["equipment"]["camera"] == "Sony A7"
    push(module.carry_calibration)
    view = window.filmstrip.view
    item = view.model().index(1, 0)
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=view.visualRect(item).center())
    wait_for(lambda: module.current == str(b), "select next photo")
    assert module.white["equipment"]["camera"] == "Sony A7" and not module.carry_white

    _open_group(module, "整组素材")
    window.resize(1050, 670)
    module.inspector.ensureWidgetVisible(module.materials)
    batch_capture = screenshot(window, module.canvas, evidence / "暗房-整组素材-1050.png")
    assert module.canvas.height() / window.height() >= .55
    push(module.export_batch)
    dialog = window._export_dialog
    assert dialog.output_checks["batch"].isChecked()
    dialog.open_after_export.setChecked(False)
    click(dialog.start_button)
    wait_for(lambda: dialog.result_path, "partial batch TIFF export", 30)
    outputs = list(dialog.result_path.glob("*.tif"))
    assert len(outputs) == 2 and all(tifffile.imread(path).dtype == np.uint16 for path in outputs)
    report = (dialog.result_path / BATCH_REPORT).read_text(encoding="utf-8-sig")
    assert "损坏.tif" in report and "失败 1 张" in dialog.status_text.text()
    dialog.close()

    module.inspector.ensureWidgetVisible(module.materials)
    damaged = module.materials.item(2)
    QTest.mouseClick(module.materials.viewport(), Qt.MouseButton.LeftButton,
                     pos=module.materials.visualItemRect(damaged).center())
    push(module.remove_materials)
    assert module.paths == [str(a), str(b)]
    _open_group(module, "批量画质体检")
    click(module.export_button)
    dialog = window._export_dialog
    dialog.open_after_export.setChecked(False)
    click(dialog.start_button)
    wait_for(lambda: module.quality_table.topLevelItemCount() == 2, "two quality rows", 30)
    dialog.close()
    _open_group(module, "白平衡与改机校准")
    module.inspector.ensureWidgetVisible(module.suggest)
    push(module.suggest)
    wait_for(lambda: len(module._neutral_points) > 0, "second photo recommendations")
    window.resize(1280, 800)
    module.inspector.verticalScrollBar().setValue(0)
    suggestion_capture = screenshot(window, module.canvas, evidence / "暗房-推荐取样-1280.png")
    assert module.canvas.height() / window.height() >= .55
    assert snapshots((a, b, broken)) == before
    return {"images": [batch_capture, suggestion_capture], "tiff_16bit": len(outputs), "quality_rows": 2,
            "failed_file_reported": True, "source_fingerprints_unchanged": True}


def run(root, evidence):
    isolate_environment(root)
    from PySide6.QtWidgets import QApplication

    from studio_qt.app import MainWindow
    from studio_qt.theme import apply_theme

    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    apply_theme(app)
    window = MainWindow(autosave_path=root / "autosave.meteorqt", restore_autosave=False)
    window.settings.setValue("exportDirectory", str(root / "output"))
    window.resize(1050, 670)
    window.show()
    inputs = root / "videos"
    inputs.mkdir()
    video = inputs / "延时样本.mp4"
    _video_fixture(video)
    before = snapshots((video,))
    try:
        video_result = _test_timelapse(window, video, evidence)
        assert snapshots((video,)) == before
        return {"timelapse": video_result, "darkroom": _test_darkroom(window, root, evidence)}
    finally:
        window.hide()
        window._autosave.stop()
        for module in window.modules.values():
            module.shutdown()
        QApplication.processEvents()


class TimelapseDarkroomWorkflowTests(unittest.TestCase):
    def test_event_edits_video_export_and_photo_batch_export(self):
        with TemporaryDirectory(prefix="m32-timelapse-darkroom-") as temporary, patch.dict(os.environ):
            directory = Path(temporary)
            evidence = directory / "evidence"
            evidence.mkdir()
            results = run(directory / "profile", evidence)
        self.assertTrue(results["timelapse"]["project_roundtrip"])
        self.assertTrue(results["darkroom"]["source_fingerprints_unchanged"])


if __name__ == "__main__":
    evidence = Path(os.environ.get("METEOR_M32_EVIDENCE",
                                   "review-artifacts/qt-studio-m3.2-20261227/isolation")).resolve()
    evidence.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="m32-timelapse-darkroom-") as temporary:
        results = run(Path(temporary), evidence)
    (evidence / "timelapse-darkroom-tests.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                                           encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False))
