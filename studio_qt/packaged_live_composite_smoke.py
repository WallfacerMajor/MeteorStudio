"""Short real-footage Qt preview and export acceptance for live compositing."""
import json
import os
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDoubleSpinBox, QFileDialog, QInputDialog, QLabel, QMenu, QPushButton

from studio_qt.packaged_dynamic_scan_smoke import choose_ground_mask
from studio_qt.tests.acceptance_fixtures import snapshots
from video_meteor_core import same_clip_frame
from video_playback_plan import build_playback_plan


def _read_frame(path, number):
    capture = cv2.VideoCapture(str(path))
    try:
        assert capture.isOpened() and capture.set(cv2.CAP_PROP_POS_FRAMES, number), (path, number)
        assert round(capture.get(cv2.CAP_PROP_POS_FRAMES)) == number
        ok, frame = capture.read()
        assert ok, (path, number)
        return frame
    finally:
        capture.release()


def _check_canvas_tracks(workbench, module, project, target, other, report, *, click, wait):
    preview = module._same_preview
    canvas = module.canvas
    if module._timer.isActive():
        click(module.play)

    def point_for(kind, index):
        for frame in (10, 20, 30, 38, 52, 68, 84, 100):
            if frame >= preview.total:
                continue
            module.timeline.setValue(frame)
            wait(lambda: canvas.presented_frame == (preview, frame), f"output frame {frame} is painted")
            for footprint in preview._recent_hits.get(frame, ()):
                if footprint.index != index or footprint.kind != kind:
                    continue
                ys, xs = footprint.mask.nonzero()
                for candidate in (len(xs) // 2, 0, -1):
                    x = footprint.x + xs[candidate] + .5
                    y = footprint.y + ys[candidate] + .5
                    matches = preview.hit_tracks(frame, x / module.info.width, y / module.info.height)
                    if len(matches) == 1 and matches[0].index == index:
                        return frame, canvas.widget_point((x, y)).toPoint()
        raise AssertionError(f"Could not find rendered light for {kind} #{index + 1}")

    def context(point):
        QTest.mouseClick(canvas, Qt.MouseButton.RightButton, pos=point)
        QApplication.processEvents()
        wait(lambda: any(menu.isVisible() for menu in canvas.findChildren(QMenu, "livePreviewMeteorMenu")),
             "real right click opens the track menu")
        return next(menu for menu in canvas.findChildren(QMenu, "livePreviewMeteorMenu") if menu.isVisible())

    base = module.data["live"]["base_index"]
    _, base_point = point_for("base", base)
    read_only = context(base_point)
    assert len(read_only.actions()) == 1 and not read_only.actions()[0].isEnabled()
    assert "底片" in read_only.actions()[0].text()
    read_only.close()

    frame, point = point_for("overlay", target)
    click(module.play)
    assert module._timer.isActive()
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=point)
    QApplication.processEvents()
    assert not module._timer.isActive() and module._same_track_marker.hit.index == target
    assert module._same_track_marker.isVisible()
    screenshot = report.with_suffix(".canvas-meteor.png")
    assert workbench.grab().save(str(screenshot))

    pending = (frame + 7) % preview.total
    get = preview.get
    with patch.object(preview, "get", side_effect=lambda requested: None if requested == pending else get(requested)):
        module.timeline.setValue(pending)
        assert not module._same_track_marker.isVisible()
        assert canvas.presented_frame == (preview, frame)
        menu = context(point)
        assert module.timeline.value() == frame
    action = next(action for action in menu.actions() if action.objectName() == f"liveRemoveOverlay-{target}")
    assert action.text() == f"移出叠加 #{target + 1}"
    before = project.history.cursor
    card_selection = module.selected_clip_keys()
    click(menu, menu.actionGeometry(action).center())
    wait(lambda: module._same_preview is not None and module._same_preview is not preview and
         canvas.presented_frame == (module._same_preview, frame), "single removal regenerates the same output frame", 45)
    assert project.history.cursor == before + 1 and not module._timer.isActive()
    assert tuple(module.data["live"]["overlay_indices"]) == (other,)
    assert module.selected_clip_keys() == card_selection and module.data["live"]["base_index"] == base
    assert not module._same_track_marker.isVisible()
    preview = module._same_preview
    last_frame, last_point = point_for("overlay", other)
    last_source_frame = module._same_source_start + last_frame
    menu = context(last_point)
    last_action = next(action for action in menu.actions() if action.objectName() == f"liveRemoveOverlay-{other}")
    click(menu, menu.actionGeometry(last_action).center())
    assert not module.data["live"]["overlay_indices"]
    assert module._play_kind == "source" and module._source_frame == last_source_frame
    click(project.undo_button)
    click(project.undo_button)
    assert set(module.data["live"]["overlay_indices"]) == {target, other}
    return {"clicked_candidate": target + 1, "preserved_overlay": other + 1, "output_frame": frame,
            "used_painted_frame_while_request_pending": True, "base_read_only": True,
            "same_frame_reappeared_after_removal": True, "last_removal_showed_original_in_place": True,
            "undo_restored_overlay": True,
            "marker": str(screenshot)}


def _check_onset_overflow(module, candidate, other, *, click, wait):
    module.inspector.ensureWidgetVisible(module.manual_onset_button)
    with patch.object(QInputDialog, "getDouble", return_value=(-.6, True)):
        click(module.manual_onset_button)
    panel = module.manual_onsets_panel
    field = panel.findChild(QDoubleSpinBox, f"liveManualOnsetFrame-{candidate}")
    warning = panel.findChild(QLabel, f"liveManualOnsetNotice-{candidate}")
    assert field is not None and field.value() == -.6
    assert "超出背景起点 0.600 秒" in warning.text() and "仅显示" in warning.text()
    assert module.live_preview.isEnabled()

    module.inspector.ensureWidgetVisible(field)
    line = field.lineEdit()
    click(line)
    QTest.keyClick(line, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    QTest.keyClicks(line, "10.000")
    QTest.keyClick(line, Qt.Key.Key_Return)
    assert field.value() == 10. and "超出背景终点" in warning.text() and "不可见" in warning.text()
    same = module._live_request()[4]
    assert not same["manual_onset_warnings"][candidate]["visible"]
    assert candidate not in same["rendered_overlay_indices"] and other in same["rendered_overlay_indices"]
    assert module.live_preview.isEnabled()
    click(module.live_preview)
    wait(lambda: module._same_preview is not None and not module.has_modal_scan(), "out-of-range onset still previews", 45)
    return {"negative_seconds_kept": -.6, "positive_seconds_kept": 10., "other_overlay_visible": other + 1,
            "late_warning": warning.text(), "preview_frames": module._same_preview.total}


def check(workbench, root, report, record, *, click, wait, native_dpi):
    fixture = Path(os.environ["METEOR_QT_SMOKE_LIVE_COMPOSITE_FIXTURE"]).resolve(strict=True)
    payload = json.loads(fixture.read_text(encoding="utf-8"))
    source = Path(payload["video_path"]).resolve(strict=True)
    inputs = snapshots([fixture, source])
    workbench.resize(1280, 800)
    home = workbench.home_page.home
    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(fixture), "")):
        click(home.findChild(QPushButton, "homeOpenProject"))
    wait(lambda: workbench.current_project is not None, "the reviewed real video opens")
    project = workbench.current_project
    module = project.modules["live_video"]
    wait(module.source_ready, "the source preview displays the first decoded frame")
    choose_ground_mask(click, wait)
    click(module.stages.button(1))
    combo = module.live_base
    base = int(os.environ.get("METEOR_QT_SMOKE_LIVE_COMPOSITE_BASE", "1"))
    overlay = int(os.environ.get("METEOR_QT_SMOKE_LIVE_COMPOSITE_OVERLAY", "0"))
    extra = os.environ.get("METEOR_QT_SMOKE_LIVE_COMPOSITE_EXTRA")
    extra = int(extra) if extra is not None else None
    module.inspector.ensureWidgetVisible(combo)
    index = combo.model().index(combo.findData(base), 0)
    assert index.isValid()
    combo.showPopup()
    combo.view().scrollTo(index)
    click(combo.view().viewport(), combo.view().visualRect(index).center())
    assert module.data["live"]["base_index"] == base
    filmstrip = project.filmstrip

    def select_card(candidate):
        key = f"meteor-clip:{module.current}:{candidate}"
        row = filmstrip.model.index(filmstrip.model.rows[key])
        filmstrip.view.scrollTo(row)
        click(filmstrip.view.viewport(), filmstrip.view.visualRect(row).center())

    if extra in module.data["live"]["overlay_indices"]:
        select_card(extra)
        module.inspector.ensureWidgetVisible(module.overlay_remove)
        click(module.overlay_remove)
    select_card(overlay)
    if overlay in module.data["live"]["overlay_indices"]:
        module.inspector.ensureWidgetVisible(module.overlay_remove)
        click(module.overlay_remove)
        assert overlay not in module.data["live"]["overlay_indices"]
    module.inspector.ensureWidgetVisible(module.overlay_add)
    click(module.overlay_add)
    assert module.data["live"]["overlay_indices"] == [overlay]
    click(module.live_preview)
    wait(lambda: module._same_preview is not None and not module._prepare_pending and module._live_ready_batch,
         "the complete same-screen preview is available", 60)
    if module._timer.isActive():
        click(module.play)
    assert not module._timer.isActive() and module._play_kind == "same"

    _, _, _, info, clips, suppressed, timing, _, _ = module._live_ready_batch
    plan = build_playback_plan(info, clips, clips[0].start_frame, suppressed,
                               overlay_offsets=timing["overlay_offsets"],
                               base_source_bounds=(timing["source_start"], timing["source_end"]))
    active = [(age + plan.onset, layer) for age, layers in plan.overlay_schedule.items()
              for layer in layers if 0 <= age + plan.onset < plan.output_frames and layer.live_background is not None]
    assert active, "the reviewed overlay has source-background samples for matching"
    frame, layer = max(active, key=lambda row: np.max(row[1].residual))
    producer = module._same_preview
    assert producer.total == timing["output_frames"] and producer._composite_at_source_resolution
    module.timeline.setValue(frame)
    wait(lambda: producer.get(frame) is not None and not module._same_timer.isActive(),
         f"composed preview frame {frame} is displayed")
    rendered_preview = producer.get(frame)
    source_index = timing["source_start"] + frame
    target_pixels = _read_frame(source, source_index)
    expected = same_clip_frame(target_pixels, source_index, frame, plan.onset, plan.base_clip, clips,
                               plan.overlay_schedule, plan.natural_removal)
    reference_preview = cv2.resize(expected, producer.size, interpolation=cv2.INTER_AREA)
    np.testing.assert_array_equal(rendered_preview, reference_preview)
    screenshot = report.with_suffix(".preview.png")
    assert workbench.grab().save(str(screenshot))

    export_root = report.parent / "same-screen-export"
    export_root.mkdir()
    export_project, _, _, _, _ = module._live_request()
    _, preview_cache = module._live_cache
    export_cache = module._live_export_cache(export_project)
    assert export_cache["selected"][overlay] is preview_cache["selected"][overlay]
    assert export_cache is not preview_cache
    preview_stats = preview_cache["stats"]
    output = module.export(module.export_snapshot(output_kind="live_same"), export_root,
                           {"live_same": True, "output_name": "实拍同屏", "include_audio": False})
    assert preview_cache["stats"] is preview_stats
    exported, = Path(output).glob("*.mp4")
    exported_pixels = _read_frame(exported, frame)
    assert exported_pixels.shape == target_pixels.shape
    assert (exported_pixels != target_pixels).any()
    error = np.abs(exported_pixels.astype(np.int16) - expected)
    roi_error = error[layer.y0:layer.y1, layer.x0:layer.x1]
    assert error.mean() < 7 and roi_error.mean() < 24, (error.mean(), roi_error.mean())
    record["native"] = native_dpi(workbench)
    record["same_screen"] = {"base": base, "overlay": overlay, "source_frame": source_index,
                              "output_frame": frame, "output_frames": producer.total,
                              "preview_matches_pre_encode": True, "preview": str(screenshot),
                              "read_only_source_layers_shared_between_cache_snapshots": True,
                              "export": str(exported), "export_mean_pixel_error": round(float(error.mean()), 3),
                              "overlay_mean_pixel_error": round(float(roi_error.mean()), 3)}

    if extra is not None:
        select_card(extra)
        module.inspector.ensureWidgetVisible(module.overlay_add)
        click(module.overlay_add)
        assert set(module.data["live"]["overlay_indices"]) == {overlay, extra}
        click(module.live_preview)
        assert module._prepare_pending and module.has_modal_scan()
        wait(lambda: module._same_preview is not None and not module._prepare_pending and module._live_ready_batch,
             "the extended same-screen preview is available", 60)
        assert module._live_cache[1] is preview_cache
        assert preview_cache["selected"][overlay] is export_cache["selected"][overlay]
        stats = preview_cache["stats"]
        assert (stats["reused_tracks"], stats["extracted_tracks"]) == (2, 1), stats
        assert stats["decoded_frames"] > 0
        assert "复用 2 颗，提取 1 颗" in module.live_progress.text()
        assert not module.has_modal_scan()
        record["same_screen_incremental"] = stats
        if os.environ.get("METEOR_QT_SMOKE_LIVE_COMPOSITE_CANVAS") == "1":
            record["same_screen_canvas"] = _check_canvas_tracks(workbench, module, project, extra, overlay,
                                                              report, click=click, wait=wait)
            select_card(overlay)
            record["same_screen_onset_overflow"] = _check_onset_overflow(module, overlay, extra, click=click, wait=wait)

    assert snapshots([fixture, source]) == inputs
