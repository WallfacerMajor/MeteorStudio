"""Camera footage review, variable speed editing and live meteor composition."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from bisect import bisect_left
from functools import lru_cache
import hashlib
import json
from math import hypot, isfinite
from pathlib import Path
from threading import Event

from studio_qt.history import history_edit

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, QSize, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout, QHeaderView,
                               QInputDialog, QLineEdit, QMenu, QMessageBox, QPushButton,
                               QStackedWidget, QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from studio_qt.live_video_review import (FILTERS, SORTS, base_intervals, default_shared_nonmeteor_curve,
                                        interval_identity, interval_parameters,
                                        intervals_for_export as _intervals, review_groups, selection_parameters,
                                        set_interval_parameters, shared_nonmeteor_curve_counts, shared_nonmeteor_curve_updates,
                                        source_ranges as _ranges, strongest_live_background)
from studio_qt.modules.video_base import (VideoBase, _time, export_destination, export_progress,
                                         staged_video_export, video_audio_stage, video_setting_caption)
from studio_qt.modules.workflow_widgets import button, label, section, show_folder
from studio_qt.shortcuts import is_delete_key
from studio_qt.video_project import initial_live_composite, initial_live_video
from video_candidate_sort import restore_sort_preference
from studio_qt.widgets.video_live_timeline import LiveSourceTimeline
from studio_qt.widgets.video_manual_track import ManualTrackGesture
from studio_qt.widgets.video_manual_onsets import ONSET_EDIT_LIMIT, ManualOnsetsPanel
from studio_qt.widgets.video_onset_density import OnsetDensityEditor
from video_ground_mask import confirmed_ground_exclusion, filter_confirmed_ground, saved_ground_exclusion
from video_intervals import DEFAULT_LIVE_BACKGROUND_SPEED, DEFAULT_METEOR_BUFFER_SECONDS, normalize_speed_curve
from video_meteor_core import ENCODING_QUALITIES, VideoInfo


def _imported_live_settings(project):
    """Carry the old review's exact choices into the Qt project copy."""
    live = initial_live_composite()
    base = project.get("same_screen_base_index")
    live["base_index"] = base if isinstance(base, int) and not isinstance(base, bool) else None
    if live["base_index"] is not None:
        live["base_mode"] = "manual"
    live["overlay_indices"] = [value for value in project.get("same_screen_indices", [])
                               if isinstance(value, int) and not isinstance(value, bool) and value != base]
    bounds = project.get("same_screen_source_bounds")
    if isinstance(bounds, (list, tuple)) and len(bounds) == 2 and all(
            isinstance(value, int) and not isinstance(value, bool) for value in bounds):
        live["source_bounds"] = list(bounds)
    def seconds(*keys, fallback):
        for key in keys:
            try:
                value = float(project[key])
                if 0 <= value < 86400:
                    return value
            except (KeyError, TypeError, ValueError):
                pass
        return fallback
    live["onset_min"] = seconds("same_screen_onset_min_seconds",
                                  "same_screen_first_onset_seconds", fallback=0.0)
    live["onset_max"] = seconds("same_screen_onset_max_seconds",
                                  "same_screen_last_onset_seconds",
                                  "same_screen_stagger_seconds", fallback=1.2)
    live["fingerprints"] = dict(project.get("same_screen_fingerprints") or {})
    return live

def _live_fingerprint(project, track):
    if track.get("base_only"):
        evidence = ("manual_background", track["start"], track["end"])
    else:
        evidence = [(project["candidates"][index].get("frame"),
                     project["candidates"][index].get("last_frame"),
                     project["candidates"][index].get("trajectory_group_id"),
                     project["candidates"][index].get("lines")) for index in track["members"]]
    return json.dumps(evidence, sort_keys=True, ensure_ascii=False)


@lru_cache
def _playback_icon(name):
    pixmap = QPixmap(44, 44)
    pixmap.fill(Qt.GlobalColor.transparent)
    pixmap.setDevicePixelRatio(2)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#dce7f4"))
    if name == "pause":
        painter.drawRoundedRect(QRectF(6, 4, 3, 14), .8, .8)
        painter.drawRoundedRect(QRectF(13, 4, 3, 14), .8, .8)
    else:
        shapes = {
            "play": ((6, 3), (18, 11), (6, 19)),
            "previous": ((15, 4), (6, 11), (15, 18)),
            "next": ((7, 4), (16, 11), (7, 18)),
            "first": ((17, 4), (8, 11), (17, 18)),
            "last": ((5, 4), (14, 11), (5, 18)),
        }
        painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in shapes[name]]))
        if name in ("first", "last"):
            painter.drawRoundedRect(QRectF(4 if name == "first" else 16, 4, 2.5, 14), .7, .7)
    painter.end()
    return QIcon(pixmap)


class _LiveInspectorPages(QStackedWidget):
    def minimumSizeHint(self):
        page = self.currentWidget()
        return page.minimumSizeHint() if page is not None else QSize()

    def sizeHint(self):
        page = self.currentWidget()
        return page.sizeHint() if page is not None else QSize()


def read_interval_project(source):
    """Validate and translate a read-only interval project before opening it."""
    project = json.loads(Path(source).read_text(encoding="utf-8"))
    if not isinstance(project, dict) or project.get("workflow") != "meteor_intervals":
        raise ValueError("请选择视频流星剪辑保存的区间项目 JSON")
    if not isinstance(project.get("candidates"), list):
        raise ValueError("项目缺少流星筛选结果")
    info = project.get("info")
    if info is not None and (not isinstance(info, dict) or any(
            field in info and (not isinstance(info[field], (int, float)) or isinstance(info[field], bool) or
                               not 0 < info[field] < float("inf")) for field in ("fps", "frames", "width", "height"))):
        raise ValueError("区间项目的视频信息无效")
    for item in project["candidates"]:
        if (not isinstance(item, dict) or not isinstance(item.get("frame"), int) or
                isinstance(item["frame"], bool) or item["frame"] < 0 or
                not isinstance(item.get("last_frame", item["frame"]), int) or item.get("last_frame", item["frame"]) < item["frame"]
                or not isinstance(item.get("lines", []), list) or
                not isinstance(item.get("score", 0), (int, float)) or not isfinite(item.get("score", 0)) or
                any(not isinstance(line, (list, tuple)) or len(line) != 4 or
                    not all(isinstance(value, (int, float)) and isfinite(value) for value in line)
                    for line in item.get("lines", []))):
            raise ValueError("区间项目包含无效的流星候选")
    manual = project.get("manual_ranges", [])
    if not isinstance(manual, list) or any(
            not isinstance(bounds, (list, tuple)) or len(bounds) != 2 or
            not all(isinstance(frame, int) and not isinstance(frame, bool) for frame in bounds) or
            not 0 <= bounds[0] < bounds[1] for bounds in manual):
        raise ValueError("区间项目包含无效的手动片段")
    if not isinstance(project.get("video_path"), str) or not project["video_path"].strip():
        raise ValueError("区间项目未指定原视频")
    video = Path(project["video_path"]).expanduser().resolve()
    if not video.is_file():
        raise ValueError(f"原视频不存在：{video}")
    path = str(video)
    imported = deepcopy(project)
    imported["video_path"] = path
    state = initial_live_video()
    state["scan"] = imported
    state["ground_exclusion"] = deepcopy(imported.get("ground_exclusion"))
    imported_settings = imported.get("qt_live") or {}
    state["live"] = {**_imported_live_settings(imported), **imported_settings}
    if "base_mode" not in imported_settings and state["live"]["base_index"] is not None:
        state["live"]["base_mode"] = "manual"
    state["ignore"] = int(imported.get("ignore_bottom", 0))
    state["before"] = float(imported.get("before_seconds", 2))
    state["after"] = float(imported.get("after_seconds", 2))
    state["transition"] = round(float(imported.get("transition_seconds", 1)) * 10)
    curve = imported.get("transition_curve")
    state["transition_curve"] = curve if curve in ("linear", "smooth") else "smooth"
    state["buffer_seconds"] = float(imported.get("qt_buffer_seconds", imported.get("buffer_seconds", 1.)))
    state["buffer_overrides"] = deepcopy(imported.get("qt_buffer_overrides", imported.get("buffer_overrides", [])))
    state["retime_profiles"] = deepcopy(imported.get("qt_retime_profiles", []))
    if imported.get("qt_nonmeteor_curve") is not None:
        state["nonmeteor_curve"] = normalize_speed_curve(imported["qt_nonmeteor_curve"])
    state["merge_nearby"] = bool(imported.get("merge_nearby", True))
    state["merge_gap"] = float(imported.get("merge_gap_seconds", 1))
    state["sensitivity"] = int(imported.get("sensitivity", 50))
    state["decode_mode"] = imported.get("decode_mode", "auto")
    state["refine_after_scan"] = bool(imported.get("refine_after_scan", True))
    state["frame"] = int(imported.get("qt_frame", 0))
    cursors = imported.get("qt_video_cursors", {})
    if not isinstance(cursors, dict):
        raise ValueError("区间项目的播放位置无效")
    state["video_cursors"] = {key: value for key, value in cursors.items()
                              if key in ("source_0", "source_1", "source_2", "retime", "same") and isinstance(value, int)}
    setup = imported.get("qt_export_setup", {})
    if isinstance(setup, dict):
        state["export_setup"] = {kind: True for kind in ("retime", "live_same") if setup.get(kind) is True}

    state["locator"] = bool(imported.get("qt_locator", True))
    state["output_dir"] = str(imported.get("output_dir") or "")
    state["candidate_sort"], state["candidate_descending"] = restore_sort_preference(
        imported.get("candidate_sort_key", imported.get("candidate_sort")),
        imported.get("candidate_sort_desc", imported.get("candidate_descending")))
    state["same_screen_sort"], state["same_screen_descending"] = restore_sort_preference(
        imported.get("same_screen_sort_key", imported.get("same_screen_sort")),
        imported.get("same_screen_sort_desc", imported.get("same_screen_descending")), "visual")
    scope = imported.get("candidate_filter")
    state["candidate_filter"] = next((index for index, title in FILTERS.items() if title == scope), 4)
    from video_intervals import VideoInterval, normalize_meteor_speed
    intervals = normalize_meteor_speed([VideoInterval(**item) for item in imported.get("intervals", [])])
    if not imported["candidates"] and not imported.get("manual_ranges"):
        imported["manual_ranges"] = [(item.start, item.end) for item in intervals if item.kind == "meteor"]
    state["background_speed"] = imported.get("qt_background_speed", round(max(
        (item.peak for item in intervals if item.kind == "nonmeteor"), default=DEFAULT_LIVE_BACKGROUND_SPEED)))
    state["meteor_speed"] = imported.get("qt_meteor_speed", 100)
    state["interval_speeds"] = imported.get("qt_interval_speeds", [
        asdict(item) for item in intervals if item.peak !=
        (state["background_speed"] if item.kind == "nonmeteor" else state["meteor_speed"] / 100)])
    if imported.get("quality") in ENCODING_QUALITIES:
        state["quality"] = ENCODING_QUALITIES.index(imported["quality"])
    active = imported.get("selected_candidate_index", -1)
    if isinstance(active, int) and 0 <= active < len(imported["candidates"]):
        state["active"] = active
    return {"paths": [path], "current": path, "states": {path: state},
            "stage": 0, "candidate_filter": state["candidate_filter"]}


def _preview_track_caption(hit):
    if hit.kind == "overlay":
        return f"#{hit.index + 1}"
    role = "底片" if hit.kind == "base" else "原位"
    return f"#{hit.index + 1} · {role}" if hit.index >= 0 else role


class _PreviewTrackMarker(QWidget):
    def __init__(self, canvas):
        super().__init__(canvas)
        self.setObjectName("livePreviewTrackMarker")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.hit = None
        self._clicked_point = None
        canvas.zoomChanged.connect(self._sync_view)
        self.hide()

    def set_hit(self, hit, clicked_point=None):
        self.hit = hit
        self._clicked_point = clicked_point
        self.setAccessibleName(_preview_track_caption(hit) if hit is not None else "")
        self.setVisible(hit is not None)
        self._sync_view()
        if hit is not None:
            self.raise_()

    def _sync_view(self, *_):
        if self.hit is not None:
            self.setGeometry(self.parentWidget().viewport_rect().toAlignedRect())
            self.update()

    def paintEvent(self, _event):
        if self.hit is None:
            return
        canvas = self.parentWidget()
        width, height = canvas.image_size
        x0, y0, x1, y1 = self.hit.bounds
        anchor = getattr(self.hit, "anchor", None) or ((x0 + x1) / 2, (y0 + y1) / 2)
        point = canvas.widget_point((anchor[0] * width, anchor[1] * height))
        visible = QRectF(self.rect()).intersected(canvas.display_rect())
        if not visible.contains(point) and self._clicked_point is not None:
            point = canvas.widget_point(self._clicked_point)
        if not visible.contains(point):
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setClipRect(visible)
        ink = QColor("#9ce7fb" if self.hit.kind == "overlay" else "#eee1bb")
        painter.setPen(QPen(ink, 1.5))
        radius = 8.
        painter.drawEllipse(point, radius, radius)
        text = _preview_track_caption(self.hit)
        label_width = painter.fontMetrics().horizontalAdvance(text) + 12
        label_height = painter.fontMetrics().height() + 4
        x = point.x() + radius + 8
        if x + label_width > visible.right():
            x = max(visible.left(), point.x() - radius - label_width - 8)
        y = point.y() - radius - label_height - 5
        if y < visible.top():
            y = min(visible.bottom() - label_height, point.y() + radius + 5)
        label = QRectF(x, y, label_width, label_height)
        connection = QPointF(max(label.left(), min(label.right(), point.x())),
                             max(label.top(), min(label.bottom(), point.y())))
        delta = connection - point
        distance = hypot(delta.x(), delta.y())
        if distance > radius:
            painter.drawLine(point + delta * (radius / distance), connection)
        painter.fillRect(label, QColor(16, 21, 29, 225))
        painter.drawText(label, Qt.AlignmentFlag.AlignCenter, text)


class LiveVideoModule(VideoBase):
    judgment_keys = {Qt.Key.Key_E: True, Qt.Key.Key_Q: False}
    judgment_labels = ("E", "Q")
    operationProgress = Signal(object, float, str)
    livePrepareProgress = Signal(int, float, str)
    module_id = "live_video"
    module_caption = "实拍视频"
    import_caption = "导入视频"
    initial_state = staticmethod(initial_live_video)

    def __init__(self, window):
        self.stage = 0
        self._inspector_scroll = {}
        self._positions = ()
        self._live_rows = []
        self._live_overlay_rows = []
        self._live_cache = (None, {})
        self._clip_cards = {}
        self._selected_clips = ()
        self._filmstrip_focus = ""
        self._clip_preview_active = False
        self._review_loop_key = ""
        self._review_loop_range = None
        self._review_loop_members = ()
        self._review_navigation = ("", ())
        self._manual_track_target = None
        self._timeline_intervals = ()
        self._selected_segment = None
        self._same_plan = None
        self._live_background_view = None
        self._live_background_native = ()
        self._resume_same_paused = False
        self._live_preview_from_start = False
        self._operation = None
        self._operation_percent = 0
        self._review_groups = []
        self._group_by_candidate = {}
        self._review_trajectory_ids = {}
        self._selected_interval_frame = None
        self._explicit_gap_curve = None
        self._position_key = None
        self._render_positions = ()
        self._same_source_start = 0
        self._same_hit_press = None
        self._same_hit_menu = None
        self._same_track_marker = None
        self._live_preview_resume_frame = None
        self._live_cancel_event = None
        self._live_request_token = 0
        self._live_ready_batch = None
        self._live_preview_requested = False
        self._ground_dialog = None
        self._ground_prompted = set()
        self._ground_confirmation = (None, None, None)
        super().__init__(window)
        self._same_track_marker = _PreviewTrackMarker(self.canvas)
        self.canvas.imagePressed.connect(self._press_same_track)
        self.canvas.imageReleased.connect(self._release_same_track)
        self.canvas.gestureCancelled.connect(self._cancel_same_track_press)
        self.live_timeline.seekStarted.connect(self._clear_same_track)
        self._manual_track_gesture = ManualTrackGesture(self.canvas)
        self._manual_track_gesture.committed.connect(self._commit_manual_track)
        self._manual_track_gesture.cancelled.connect(self._cancel_manual_track)
        self._ground_prompt_timer = QTimer(self)
        self._ground_prompt_timer.setSingleShot(True)
        self._ground_prompt_timer.timeout.connect(self._prompt_ground_mask)
        self.sourceLoadFinished.connect(self._queue_ground_mask)
        self.operationProgress.connect(self._operation_progress, Qt.ConnectionType.QueuedConnection)
        self.livePrepareProgress.connect(self._live_prepare_progress, Qt.ConnectionType.QueuedConnection)

    def _build_controls(self):
        self.toolbar.addStretch()
        self.source_switch = QToolButton()
        self.source_switch.setText("切换视频")
        self.source_switch.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.source_menu = QMenu(self.source_switch)
        self.source_menu.setToolTipsVisible(True)
        self.source_menu.aboutToShow.connect(self._populate_source_menu)
        self.source_switch.setMenu(self.source_menu)
        self.source_switch.hide()
        self.toolbar.addWidget(self.source_switch)
        self.append_video = button("添加视频", self._choose_files)
        self.toolbar.addWidget(self.append_video)
        self.set_empty_action(self.import_caption, self._choose_files)
        self._build_transport()

        self.inspector_tabs = QWidget(self.inspector_shell)
        self.inspector_tabs.setObjectName("liveInspectorTabs")
        self.inspector_tabs.setProperty("panel", True)
        nav = QHBoxLayout(self.inspector_tabs)
        nav.setContentsMargins(6, 4, 6, 3)
        nav.setSpacing(4)
        self.stages = QButtonGroup(self)
        for stage, title, key in ((0, "筛选过滤", "review"), (2, "变速", "retime"), (1, "同屏", "same")):
            tab = button(title, lambda checked=False, stage=stage: self._select_stage(stage))
            tab.setObjectName(f"liveInspector-{key}")
            tab.setCheckable(True)
            self.stages.addButton(tab, stage)
            nav.addWidget(tab, 1)
        self.stages.button(0).setChecked(True)
        self.inspector_shell.layout().insertWidget(0, self.inspector_tabs)
        preview_bar = QWidget(self.inspector_shell)
        preview_layout = QVBoxLayout(preview_bar)
        preview_layout.setContentsMargins(6, 3, 6, 3)
        self.live_preview = button("生成预览", self._play_live_preview, primary=True)
        self.live_preview.setObjectName("liveSamePreview")
        preview_layout.addWidget(self.live_preview)
        self.inspector_shell.layout().addWidget(preview_bar)
        self.stage_pages = _LiveInspectorPages()
        self.panel.addWidget(self.stage_pages)
        review = QWidget()
        review_layout = QVBoxLayout(review)
        review_layout.setContentsMargins(0, 0, 0, 0)
        filters = [(index, FILTERS[index]) for index in (4, 2, 1, 3, 0)]
        self._build_review(review_layout, "扫描流星", None,
                           filters=filters, default_filter=4)
        self.keep.setToolTip("E：将当前选中的候选入选。")
        self.reject.setToolTip("Q：排除选中的候选，或恢复当前已排除项。")
        self.scan_button.setObjectName("live_scan")
        scan_row = QHBoxLayout()
        scan_position = review_layout.indexOf(self.scan_button)
        review_layout.removeWidget(self.scan_button)
        scan_row.addWidget(self.scan_button, 1)
        self.force_scan_button = button("强制重扫", lambda: self.scan(force=True))
        self.force_scan_button.setObjectName("live_force_scan")
        self.force_scan_button.setToolTip("重新从源视频解码并检测流星，保留手工判断和标记。")
        scan_row.addWidget(self.force_scan_button)
        review_layout.insertLayout(scan_position, scan_row)
        self.canvas_tools = QWidget()
        self.canvas_tools.setObjectName("liveCanvasTools")
        self.canvas_tools.setProperty("panel", True)
        tools = QVBoxLayout(self.canvas_tools)
        tools.setContentsMargins(5, 5, 5, 5)
        self.ground_mask_edit = button("地景蒙版", self._open_ground_mask)
        self.ground_mask_edit.setObjectName("liveGroundMaskEdit")
        tools.addWidget(self.ground_mask_edit)
        tools.addStretch()
        self.layout().insertWidget(0, self.canvas_tools)
        ground_actions = QHBoxLayout()
        self.exclude_ground = button("排除地景干扰", lambda: self._apply_ground_exclusion())
        self.exclude_ground.setObjectName("liveExcludeGround")
        self.undo_exclude_ground = button("撤回地景排除", lambda: self._apply_ground_exclusion(undo=True))
        self.undo_exclude_ground.setObjectName("liveUndoExcludeGround")
        ground_actions.addWidget(self.exclude_ground)
        ground_actions.addWidget(self.undo_exclude_ground)
        review_layout.addLayout(ground_actions)
        self.ground_exclusion_status = label("", muted=True, wrap=True)
        self.ground_exclusion_status.setObjectName("liveGroundExclusionStatus")
        review_layout.addWidget(self.ground_exclusion_status)
        self._build_candidate_actions(review_layout)
        self._build_recognition_controls(review_layout)
        review_layout.addStretch()
        retime = QWidget()
        retime_layout = QVBoxLayout(retime)
        retime_layout.setContentsMargins(0, 0, 0, 0)
        self._build_retime_controls(retime_layout)
        retime_layout.addStretch()
        self.stage_pages.addWidget(review)
        self.stage_pages.addWidget(self._build_live_controls())
        self.stage_pages.addWidget(retime)

        self.result_button = button("打开结果文件夹", self._open_result)
        self.footer.add_button(self.result_button)

    def _build_retime_controls(self, layout):
        self._interval_settings_section, playback = section(layout, "区间设置", opened=True)
        self.interval_scope = label("点击时间线选择区间", muted=True, wrap=True)
        playback.addWidget(self.interval_scope)
        self.interval_duration = label("", muted=True, wrap=True)
        playback.addWidget(self.interval_duration)
        self.speed_row = QWidget()
        speed = QHBoxLayout(self.speed_row)
        speed.setContentsMargins(0, 0, 0, 0)
        self.speed_caption = label("区间速度")
        speed.addWidget(self.speed_caption)
        self.segment_speed = QLineEdit()
        self.segment_speed.setAccessibleName("区间倍速")
        self.segment_speed.setPlaceholderText("输入速度")
        self.segment_speed.setMaximumWidth(120)
        self.segment_speed.editingFinished.connect(self._commit_speed_editor)
        self.speed_caption.setBuddy(self.segment_speed)
        speed.addWidget(self.segment_speed)
        playback.addWidget(self.speed_row)
        self._displayed_speed = ""
        self.buffer_before = self._spin(playback, "流星前缓冲", -.01, 60, DEFAULT_METEOR_BUFFER_SECONDS,
                                        " 秒", None, decimals=2)
        self.buffer_after = self._spin(playback, "流星后缓冲", -.01, 60, DEFAULT_METEOR_BUFFER_SECONDS,
                                       " 秒", None, decimals=2)
        self.buffer_seconds = self._spin(playback, "缓冲长度", -.01, 60, DEFAULT_METEOR_BUFFER_SECONDS,
                                         " 秒", None, decimals=2)
        self._interval_timing_fields = {"buffer_before": self.buffer_before, "buffer_after": self.buffer_after,
                                        "buffer_seconds": self.buffer_seconds}
        for parameter, control in self._interval_timing_fields.items():
            control.setKeyboardTracking(False)
            control.setSpecialValueText("混合值")
            control.valueChanged.connect(lambda value, key=parameter: self._set_local_timing(key, value))
            control.setToolTip("设置变速时保留的缓冲时长。导出独立片段的前后保留可另行调整。")
        self._build_gap_curve_controls(playback)
        self._build_video_preset_controls(layout, "retime")

    def _build_gap_curve_controls(self, layout):
        from studio_qt.widgets.video_speed_curve import VideoSpeedCurve

        heading = label("非流星段速度曲线")
        heading.setObjectName("nonmeteorSpeedCurveSection")
        layout.addWidget(heading)
        self.gap_curve_caption = label("当前没有非流星段", muted=True, wrap=True)
        self.gap_curve_caption.setObjectName("nonmeteorSpeedCurveCaption")
        layout.addWidget(self.gap_curve_caption)
        self.return_to_unified_gap_curve = button("返回统一设置", self._return_to_unified_gap_curve)
        self.return_to_unified_gap_curve.setObjectName("returnToUnifiedGapCurve")
        layout.addWidget(self.return_to_unified_gap_curve)
        self.speed_curve = VideoSpeedCurve()
        self.speed_curve.pointsChanged.connect(self._set_gap_curve)
        self.speed_curve.resetRequested.connect(lambda: self._set_gap_curve(None))
        layout.addWidget(self.speed_curve)
        self.apply_all_gap_curves = button("应用到所有非流星段", self._apply_all_gap_curves)
        self.apply_all_gap_curves.setObjectName("applyAllNonmeteorCurves")
        layout.addWidget(self.apply_all_gap_curves)

    def _build_recognition_controls(self, layout):
        _, recognition = section(layout, "识别")
        self._build_recognition(recognition)
        _, advanced = section(layout, "合并相近片段")
        self.merge_nearby = QCheckBox("合并相近候选")
        self.merge_nearby.toggled.connect(lambda value: self._set_value("merge_nearby", value))
        advanced.addWidget(self.merge_nearby)
        self.merge_gap = self._spin(advanced, "间隔严格小于", 0, 60, 1., " 秒", "merge_gap", decimals=2)
        self.merge_gap.setKeyboardTracking(False)
        advanced.addWidget(label("相近候选可整组判断。已入选的短间隔原速通过，片段合并，合集去重。",
                                 muted=True, wrap=True))
        self.locator = QCheckBox("显示定位框 (H)")
        self.locator.toggled.connect(lambda value: self._set_value("locator", value))
        recognition.addWidget(self.locator)

    def _create_timeline(self):
        from studio_qt.widgets.video_velocity_timeline import VelocityTimeline

        return VelocityTimeline()

    def _build_transport(self):
        super()._build_transport()
        controls = self._transport
        self.timeline_scale.hide()
        self.time.hide()
        controls.removeWidget(self.timeline)
        self.play.setFixedWidth(34)
        self.play.setIconSize(QSize(22, 22))
        self.timeline_pages = QStackedWidget()
        self.timeline_pages.addWidget(self.timeline)
        self.live_timeline = LiveSourceTimeline()
        self.live_timeline.boundsChanged.connect(self._live_bounds_changed)
        self.timeline_pages.addWidget(self.live_timeline)
        self.display.addWidget(self.timeline_pages)

        self.timeline.segment_selected.connect(self._select_timeline_segment)
        self.timeline.segment_speed_requested.connect(self._timeline_segment_menu)
        self.timeline.segment_added.connect(self._add_timeline_range)
        self.timeline.segment_bounds_changed.connect(self._change_timeline_bounds)
        self.timeline.set_source_mapper(self._display_boundary_to_source)
        self.live_timeline.valueChanged.connect(self._seek_same_display)
        self.live_timeline.seekStarted.connect(self._pause_review)
        self.live_timeline.sliderReleased.connect(self.window_api.remember_view)

        self.play_mode = button("切换预览", self._toggle_preview_mode)
        controls.insertWidget(0, self.play_mode)
        controls.insertStretch(1)
        self.preview_times = QWidget(self.canvas)
        self.preview_times.setObjectName("livePreviewTimes")
        self.preview_times.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.preview_times.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.preview_times.setStyleSheet(
            "#livePreviewTimes { background-color: rgba(15, 20, 29, 185); border-radius: 4px; }"
            "#livePreviewTimes QLabel { color: #e5edf6; background: transparent; }")
        times = QVBoxLayout(self.preview_times)
        times.setContentsMargins(8, 4, 8, 4)
        times.setSpacing(1)
        self.source_time = label("")
        self.output_time = label("")
        times.addWidget(self.source_time)
        times.addWidget(self.output_time)
        self.preview_times.move(8, 8)
        self.preview_times.hide()
        self._transport_widget = controls.parentWidget()
        self.compact_transport = QWidget()
        compact_layout = QHBoxLayout(self.compact_transport)
        compact_layout.setContentsMargins(0, 0, 0, 0)
        compact_layout.setSpacing(2)
        self._compact_transport = False
        self.display.addWidget(self.compact_transport)
        self.compact_transport.hide()
        self._play_navigation = []
        for number, (icon, caption, action) in enumerate((
                ("first", "跳到开头", lambda: self._seek_transport(0)),
                ("previous", "上一帧", lambda: self._step_frame(-1)),
                ("next", "下一帧", lambda: self._step_frame(1)),
                ("last", "跳到终点", lambda: self._seek_transport(self.timeline.maximum())),
        )):
            tool = button("", action)
            tool.setFixedWidth(34)
            tool.setIconSize(QSize(20, 20))
            tool.setIcon(_playback_icon(icon))
            tool.setAccessibleName(caption)
            tool.setToolTip(caption)
            controls.insertWidget(2 + number + (number >= 2), tool)
            self._play_navigation.append(tool)
        controls.addStretch()
        self._update_play_caption()

    def _seek_transport(self, frame):
        if self.info:
            self._clear_review_loop()
            self._pause_review()
            self.timeline.setValue(frame)
            self.window_api.remember_view()

    def _update_play_caption(self):
        playing = self._timer.isActive()
        self.play.setText("")
        self.play.setIcon(_playback_icon("pause" if playing else "play"))
        caption = "暂停播放" if playing else "播放"
        self.play.setToolTip(caption)
        self.play.setAccessibleName(caption)
        self.play_mode.setText("切换原片" if self._play_kind != "source" else "切换预览")
        self.play_mode.setVisible(self.source_ready() and (self.stage == 2 or self._play_kind == "same"))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not hasattr(self, "stage_pages"):
            return
        short = self.window().height() < 720
        compact_height = 42 if self.window().height() < 540 else 48 if short else 71
        self.timeline.set_compact_height(compact_height)
        self.live_timeline.set_compact_height(compact_height)
        compact_header = self.window().height() < 540
        if getattr(self, "_compact_header", None) != compact_header:
            self._compact_header = compact_header
            style = "QPushButton, QToolButton { min-height:16px; padding:0 6px; }" if compact_header else ""
            for control in (self.source_switch, self.append_video):
                control.setStyleSheet(style)
        if short != self._compact_transport:
            self._compact_transport = short
            if short:
                self.compact_transport.layout().addWidget(self._transport_widget)
                self.compact_transport.layout().addWidget(self.timeline_pages, 1)
            else:
                self.display.insertWidget(self.display.indexOf(self.canvas) + 1, self._transport_widget)
                self.display.addWidget(self.timeline_pages)
            self._show_ready_controls()
        for i, tool in enumerate(self._play_navigation):
            tool.setVisible(not short or self.width() >= 850 or i in (1, 2))

    def _show_ready_controls(self):
        ready = self.source_ready()
        self.toolbar.parentWidget().setVisible(ready)
        self.inspector_tabs.setVisible(ready)
        self.live_preview.parentWidget().setVisible(ready and self.stage == 1)
        self.stage_pages.setEnabled(ready)
        self.inspector.setVisible(ready)
        self._transport_widget.setVisible(ready)
        self.timeline_pages.setVisible(ready)
        self.compact_transport.setVisible(ready and self._compact_transport)
        self.preview_times.setVisible(ready)
        self.play_mode.setVisible(ready and (self.stage == 2 or self._play_kind == "same"))

    def _populate_source_menu(self):
        self.source_menu.clear()
        for path in self.paths:
            action = self.source_menu.addAction(Path(path).name)
            action.setToolTip(path)
            action.setCheckable(True)
            action.setChecked(path == self.current)
            action.triggered.connect(lambda checked=False, source=path: self.select_photo(source))

    def _build_candidate_actions(self, layout):
        sorting = QHBoxLayout()
        self.candidate_sort = QComboBox()
        self.candidate_sort.setAccessibleName("候选排序")
        for key, title in SORTS.items():
            self.candidate_sort.addItem(title, key)
        self.candidate_sort.activated.connect(self._set_candidate_sort)
        sorting.addWidget(self.candidate_sort, 1)
        self.sort_order = button("改为升序", self._toggle_sort_order)
        sorting.addWidget(self.sort_order)
        layout.insertLayout(3, sorting)
        self.member_box = QWidget()
        members = QVBoxLayout(self.member_box)
        members.setContentsMargins(0, 0, 0, 0)
        members.addWidget(label("组内流星"))
        self.group_members = QTreeWidget()
        self.group_members.setObjectName("liveReviewGroupMembers")
        self.group_members.setAccessibleName("组内流星")
        self.group_members.setColumnCount(2)
        self.group_members.setHeaderHidden(True)
        self.group_members.setRootIsDecorated(False)
        self.group_members.setIndentation(0)
        header = self.group_members.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.group_members.itemClicked.connect(self._pick_group_member)
        members.addWidget(self.group_members)
        layout.addWidget(self.member_box)
        edits = QHBoxLayout()
        self.add_meteor = button("添加流星", self._add_current_meteor)
        self.remove_meteor = button("删除选中流星区间", self._delete_meteor_range)
        edits.addWidget(self.add_meteor)
        edits.addWidget(self.remove_meteor)
        layout.addLayout(edits)
        self.mark_track_position = button("标记流星位置", self._begin_manual_track)
        self.mark_track_position.setObjectName("liveMarkMeteorPosition")
        layout.addWidget(self.mark_track_position)
        self.apply_times = button("应用起止时间", self._apply_times)
        self.start_seconds.editingFinished.disconnect()
        self.end_seconds.editingFinished.disconnect()
        layout.addWidget(self.apply_times)

    def _build_recognition(self, layout):
        self.info_label = label("", muted=True, wrap=True)
        layout.addWidget(self.info_label)
        self.ignore = self._spin(layout, "忽略画面底部", 0, 80, 0, "%", "ignore")
        self.sensitivity = self._spin(layout, "自动入选最低流星分", 0, 100, 50, " 分",
                                      "sensitivity")
        self.sensitivity.setKeyboardTracking(False)
        self.decode_mode = QComboBox()
        self.decode_mode.setAccessibleName("解码方式")
        for title, key in (("自动解码", "auto"), ("CPU 解码", "cpu"),
                           ("NVIDIA 解码", "nvidia"), ("CPU + 显卡并行解码", "hybrid")):
            self.decode_mode.addItem(title, key)
        self.decode_mode.activated.connect(lambda _: self._set_value("decode_mode",
                                                                    self.decode_mode.currentData()))
        layout.addWidget(self.decode_mode)
        self.auto_refine = QCheckBox("扫描后精修入选轨迹")
        self.auto_refine.toggled.connect(lambda value: self._set_value("refine_after_scan", value))
        layout.addWidget(self.auto_refine)
        self.refine_button = button("精修已入选轨迹", self._refine_timing)
        layout.addWidget(self.refine_button)
        self.ground_review = button("复核地景与车灯风险", self._review_ground)
        layout.addWidget(self.ground_review)
        self.public_model_review = button("用公开模型复核候选…", self._review_with_public_model)
        self.public_model_review.setToolTip("NightSkyUCP 权重仅供非商业研究。模型分用于候选排序。")
        layout.addWidget(self.public_model_review)

    def showEvent(self, event):
        super().showEvent(event)
        if hasattr(self, "_ground_prompt_timer"):
            self._queue_ground_mask()

    def hideEvent(self, event):
        self._clear_same_track()
        super().hideEvent(event)

    def _queue_ground_mask(self, ready=True):
        if ready:
            self._ground_prompt_timer.start(0)

    def _confirmed_ground_mask(self):
        spec = saved_ground_exclusion(self.data) if self.data is not None else None
        source, previous, valid = self._ground_confirmation
        if self.current != source or spec is not previous:
            valid = confirmed_ground_exclusion(spec)
            self._ground_confirmation = self.current, spec, valid
        return valid

    def _prompt_ground_mask(self):
        if (not self.isVisible() or not self.source_ready() or self.current in self._ground_prompted or
                self._confirmed_ground_mask() is not None or self._ground_dialog is not None):
            return
        if QApplication.activeModalWidget() is not None:
            self._ground_prompt_timer.start(100)
            return
        self._open_ground_mask()

    def _open_ground_mask(self):
        if not self.source_ready() or self._operation or self._ground_dialog is not None:
            return
        from studio_qt.widgets.video_ground_mask_dialog import VideoGroundMaskDialog

        image = self.canvas.image_for_thumbnail()
        if image is None:
            return
        self._cancel_manual_track()
        self._pause_review()
        source, state = self.current, self.data
        self._ground_prompted.add(source)
        dialog = VideoGroundMaskDialog(self.window(), source, self._source_frame, image,
                                       (self.info.width, self.info.height), self._confirmed_ground_mask())
        self._ground_dialog = dialog

        def finished(result):
            if self._ground_dialog is not dialog:
                return
            self._ground_dialog = None
            if source == self.current and state is self.data and result == QDialog.DialogCode.Accepted:
                try:
                    self._save_ground_mask(dialog.result_mask)
                except (KeyError, TypeError, ValueError) as error:
                    self.window_api.show_error(f"无法确认地景蒙版：{error}", module=self)
            elif source == self.current and state is self.data and self._confirmed_ground_mask() is None:
                self.window_api.show_status("请确认地景蒙版或选择不排除地景，再开始扫描。", module=self)
            self._refresh()
            dialog.deleteLater()

        dialog.finished.connect(finished)
        dialog.open()

    @history_edit("确认地景蒙版并更新入选", scope="clip")
    def _save_ground_mask(self, mask):
        state = self.data
        before = self._rows()
        rows = filter_confirmed_ground(before, mask, self.info.width, self.info.height, state["sensitivity"])
        dropped = sum(bool(old.get("accepted")) and not new.get("accepted") for old, new in zip(before, rows))
        restored = sum(not old.get("accepted") and bool(new.get("accepted")) for old, new in zip(before, rows))
        if saved_ground_exclusion(state) != mask or rows != before:
            scan = state["scan"]
            if rows != before:
                scan = {**scan, "candidates": rows}
                scan["intervals"] = [asdict(item) for item in base_intervals({**state, "scan": scan}, self.info)]
            self._checkpoint()
            state.update(ground_exclusion=mask, scan=scan)
            if dropped or restored:
                self._invalidate_live_prepare()
                self._refresh_live_tracks()
            self._after_review_edit()
        message = ["已确认地景蒙版"]
        if dropped:
            message.append(f"已过滤 {dropped} 条自动入选")
        if restored:
            message.append(f"恢复 {restored} 条符合条件的自动入选")
        self.window_api.show_status(" · ".join(message), module=self)

    @history_edit(lambda _module, *, undo=False: "撤回地景排除" if undo else "排除地景干扰",
                  label_from_args=True, scope="clip")
    def _apply_ground_exclusion(self, *, undo=False):
        if not self.source_ready() or not self._rows() or self._operation or self._ground_dialog:
            return
        mask = self._confirmed_ground_mask()
        if mask is None and not undo:
            return
        from video_ground_review import apply_auto_ground_rejection, undo_auto_ground_rejection

        before = self._rows()
        project = {**self.data["scan"], "info": asdict(self.info), "ground_exclusion": mask}
        result = (undo_auto_ground_rejection(project) if undo else
                  apply_auto_ground_rejection(project, use_saved_mask=True))
        rows = result["candidates"]
        if undo:
            for row in rows:
                if row.get("decision", "auto") == "auto" and row.get("ground_mask_excluded"):
                    row["accepted"] = False
        changed = sum(bool(old.get("accepted")) != bool(new.get("accepted"))
                      for old, new in zip(before, rows))
        if rows != before:
            self._checkpoint()
            scan = {**self.data["scan"], "candidates": rows}
            scan["intervals"] = [asdict(item) for item in base_intervals({**self.data, "scan": scan}, self.info)]
            self.data["scan"] = scan
            self._invalidate_live_prepare()
            self._after_review_edit()
        if undo:
            message = f"已恢复 {changed} 条自动入选" if changed else "没有可恢复的自动入选片段"
        else:
            message = f"已排除 {changed} 条自动入选的地景干扰" if changed else "没有命中可排除的自动入选片段"
        self.ground_exclusion_status.setText(message)
        self.ground_exclusion_status.show()
        self.window_api.show_status(message, module=self)

    def _refresh_ground_actions(self):
        idle = self._operation is None and not self._prepare_pending and self._ground_dialog is None
        ready = self.source_ready()
        confirmed = ready and self._confirmed_ground_mask() is not None
        rows = self._rows()
        restorable = sum(bool(row.get("ground_auto_removed_restore")) and row.get("decision", "auto") == "auto"
                         for row in rows)
        self.ground_mask_edit.setEnabled(ready and idle)
        self.scan_button.setEnabled(confirmed and idle)
        self.scan_button.setToolTip("源视频和扫描条件一致时复用已完成的检测。" if confirmed else
                                    "先在左侧确认地景蒙版或选择不排除地景。")
        self.force_scan_button.setVisible(bool(rows or (self.data and self.data["scan"].get("qt_scan_detection"))))
        self.force_scan_button.setEnabled(confirmed and idle)
        self.exclude_ground.setEnabled(idle and confirmed and bool(rows))
        if not idle:
            hint = "当前视频操作完成后可排除地景干扰。"
        elif not confirmed:
            hint = "先在左侧确认地景蒙版或选择不排除地景。"
        elif not rows:
            hint = "先扫描流星再排除地景干扰。"
        else:
            hint = "按已保存蒙版和已有地景、车灯复核结果移出自动入选片段。"
        self.exclude_ground.setToolTip(hint)
        self.undo_exclude_ground.setVisible(bool(restorable))
        self.undo_exclude_ground.setEnabled(idle and ready and bool(restorable))
        status = (f"已排除 {restorable} 条自动入选片段" if restorable else
                  hint if ready and not self.exclude_ground.isEnabled() else "")
        self.ground_exclusion_status.setText(status)
        self.ground_exclusion_status.setVisible(bool(status))

    def _run_operation(self, kind, phase, work):
        if self._operation is not None:
            return
        self._cancel_manual_track()
        token = Event()
        self._operation = token, phase
        self._operation_percent = 0
        self._scan_pending = kind == "scan"
        self._prepare_pending = kind == "live"
        if self._scan_pending:
            self._show_scan_dialog(phase, "liveVideo")
        self._refresh()
        self._operation_progress(token, 0, phase)

        def update(percent, message):
            if token.is_set():
                raise RuntimeError("操作已取消")
            self.operationProgress.emit(token, percent, message)

        self._run(("operation", kind, token), lambda: work(update, token))

    def _operation_progress(self, token, percent, message):
        if self._operation is None or self._operation[0] is not token or token.is_set():
            return
        self._operation_percent = max(self._operation_percent, min(100, round(percent)))
        if self._scan_dialog is not None:
            self._scan_dialog.update_progress(self._operation_percent, message)
        self.window_api.show_progress(message, self._operation_percent, 100, module=self,
                                      phase=self._operation[1],
                                      cancel=None if self.has_modal_scan() else self.cancel_operation)

    def cancel_operation(self):
        if self._operation is not None:
            token, phase = self._operation
            token.set()
            if self._scan_dialog is not None:
                self._scan_dialog.cancelling()
            self.window_api.show_progress("正在取消操作…", self._operation_percent, 100,
                                          module=self, phase=phase,
                                          cancel=None if self.has_modal_scan() else self.cancel_operation)
        elif self._live_cancel_event is not None:
            self._cancel_live_preview()

    def _end_operation(self, message=""):
        _, phase = self._operation
        self._operation = None
        self._scan_pending = self._prepare_pending = False
        self.window_api.finish_progress(message, module=self, phase=phase)
        self._refresh()
        self._close_scan_dialog()

    def scan(self, *, force=False):
        if not self.info or self.stage != 0 or self._operation is not None:
            return
        ground_mask = self._confirmed_ground_mask()
        if ground_mask is None:
            self._open_ground_mask()
            return
        source = self.current
        source_info = self.info
        state = deepcopy(self.data)
        before = state["scan"]

        def work(update, cancel):
            from studio_qt.live_scan_cache import preserve_reviewed_tracks, reusable_scan, scan_key
            from video_workflow import initial_interval_project, scan_review

            path = Path(source)
            identity_args = (path, source_info, state["ignore"], state["decode_mode"], ground_mask, cancel)
            key = scan_key(*identity_args)
            reuse = not force and reusable_scan(before, key)
            refine = state["refine_after_scan"] and (not reuse or not before["qt_scan_detection"]["refined"])
            if reuse and (not refine or not before["candidates"]):
                return source, before, None, False, True, state["active"]
            scan_end = 85. if state["refine_after_scan"] else 100.
            active = state["active"]
            if reuse:
                project = deepcopy(before)
                info = source_info
                verified = True
                update(scan_end, "已复用扫描结果，正在精修入选轨迹…")
            else:
                detect_end = scan_end * .8
                update(0., "正在从源视频重新扫描…" if force or before else "正在扫描源视频…")
                info, events, risks, _ = scan_review(
                    path, state["ignore"], state["decode_mode"],
                    lambda value, message: update(detect_end * value / 100., message), cancel,
                    ground_exclusion=ground_mask,
                    ground_progress=lambda value, message: update(detect_end + (scan_end - detect_end) * value / 100., message))
                if (info.width, info.height, info.fps, info.frames) != (
                        source_info.width, source_info.height, source_info.fps, source_info.frames):
                    raise ValueError("源视频的尺寸、帧率或帧数已变化，请重新打开视频。")
                verified = getattr(info, "_scan_complete", False)
                project = initial_interval_project(path, info, events, risks, state["sensitivity"],
                                                   state["ignore"], state["decode_mode"], ground_exclusion=ground_mask)
                rows, old_indexes = preserve_reviewed_tracks(before.get("candidates", ()), project["candidates"])
                active = old_indexes.get(active, -1)
                project["manual_ranges"] = deepcopy(before.get("manual_ranges", []))
                project["candidates"] = filter_confirmed_ground(rows, ground_mask, info.width, info.height,
                                                                state["sensitivity"])
            project["intervals"] = [asdict(item) for item in base_intervals({**state, "scan": project}, info)]
            refined = bool(refine and project["candidates"])
            if refined:
                from video_timing_refine import refine_project_video_timing

                update(scan_end, "正在精修入选轨迹…")
                project, _ = refine_project_video_timing(
                    project, path, lambda value, message: update(scan_end + (100. - scan_end) * value / 100., message),
                    cancel)
            if key is not None and scan_key(*identity_args) != key:
                raise ValueError("源视频或检测条件在扫描期间发生变化，本次结果未应用。")
            if key is not None and verified:
                project["qt_scan_detection"] = {"key": key, "refined": bool(state["refine_after_scan"])}
            return source, before, project, refined, reuse, active

        self._run_operation("scan", "强制重扫" if force else "扫描流星", work)

    def _refine_timing(self):
        if not self.info or not self._rows() or self._operation is not None:
            return
        source = self.current
        before = deepcopy(self.data["scan"])
        project = self._interval_project()

        def work(update, cancel):
            from video_timing_refine import refine_project_video_timing

            refined, report = refine_project_video_timing(project, source, update, cancel)
            return source, before, refined, report

        self._run_operation("refine", "精修入选轨迹", work)

    def _review_with_public_model(self):
        if not self.info or not self._rows() or self._operation is not None:
            return
        picked, _ = QFileDialog.getOpenFileName(
            self, "选择实拍复核模型（非商业研究）", "", "视频复核模型 (*.json)")
        if not picked:
            return

        source = self.current
        before = deepcopy(self.data["scan"])
        project = self._interval_project()

        def work(update, cancel):
            from video_external_model import read_public_model
            from video_ground_review import review_public_live_candidates

            model = read_public_model(picked, ("live", "live_clip"))
            scored, report = review_public_live_candidates(project, source, model, update, cancel)
            return source, before, scored, report

        self._run_operation("public_model", "用模型复核实拍轨迹", work)

    def _review_ground(self):
        if not self.info or not self._rows() or self._operation is not None:
            return
        source = self.current
        before = deepcopy(self.data["scan"])
        project = self._interval_project()

        def work(update, cancel):
            from video_ground_review import review_ground_candidates

            reviewed, report = review_ground_candidates(project, source, update)
            return source, before, reviewed, report

        self._run_operation("ground", "复核地景与车灯", work)

    def _job_result(self, key, result):
        if not isinstance(key[1], tuple) or key[1][0] != "operation":
            return super()._job_result(key, result)
        _, kind, token = key[1]
        if key[0] != self._generation or self._operation is None or self._operation[0] is not token:
            return
        if token.is_set():
            self._end_operation("已取消操作，保留已有结果")
            return
        if kind == "scan":
            message = ""
            try:
                message = self._install_scan_result(result)
            finally:
                self._end_operation(message)
            return
        self._end_operation()
        if kind == "live":
            self._preview_result(kind, result)
        else:
            self._install_review_result(kind, result)

    @history_edit("生成实拍流星候选")
    def _install_scan_result(self, result):
        source, before, project, refined, reused, active = result
        state = self.states.get(source)
        if state is None or state["scan"] != before:
            return "候选已更新，本次结果未应用"
        if project is None:
            return f"已复用扫描结果 · {len(before['candidates'])} 条候选"
        if source == self.current:
            self._checkpoint()
        state.update(scan=project, active=active)
        self._after_review_edit()
        suffix = " · 已精修入选轨迹" if refined else ""
        method = "已复用扫描结果" if reused else "扫描完成"
        return f"{method} · {len(project['candidates'])} 条候选{suffix}"

    @history_edit("应用实拍轨迹复核")
    def _install_review_result(self, kind, result):
        source, before, project, report = result
        state = self.states.get(source)
        if state is None or state["scan"] != before:
            self.window_api.show_status("候选已更新，本次结果未应用", module=self)
            return
        if source == self.current:
            self._checkpoint()
        state["scan"] = project
        if kind == "public_model":
            count = report["public_review_count"]
            if count:
                state.update(candidate_sort="public_model", candidate_descending=True)
            message = f"已用模型复核 {count} 条轨迹"
            if count:
                message += f" · {report['public_review_below_threshold']} 条低于复核阈值"
        elif kind == "refine":
            message = "已完成入选轨迹精修"
        else:
            message = f"地景与车灯复核完成 · {report['risk_count']} 条风险"
        self._after_review_edit()
        self.window_api.show_status(message, module=self)

    def _operation_error(self, key, error, details):
        _, _, token = key[1]
        if key[0] == self._generation and self._operation is not None and self._operation[0] is token:
            cancelled = token.is_set()
            self._end_operation("已取消操作，保留已有结果" if cancelled else "")
            if not cancelled:
                self.window_api.show_error(f"视频处理未完成：{error}", details, module=self)

    def _build_live_controls(self):
        self.live_panel = QWidget()
        self.live_panel.setObjectName("live_same_screen_panel")
        live = QVBoxLayout(self.live_panel)
        live.setContentsMargins(0, 0, 0, 0)
        live.setSpacing(6)
        live.addWidget(label("选择原片背景流星"))
        self.live_base = QComboBox()
        self.live_base.setObjectName("live_base")
        self.live_base.currentIndexChanged.connect(self._live_base_changed)
        live.addWidget(self.live_base)
        self.live_base_detail = label("", muted=True, wrap=True)
        live.addWidget(self.live_base_detail)
        self.live_background_start = self._spin(live, "背景起点（原片）", 0, 0, 0, " 秒", None, decimals=3)
        self.live_background_end = self._spin(live, "背景终点（原片）", 0, 0, 0, " 秒", None, decimals=3)
        for field, name in ((self.live_background_start, "liveBackgroundStart"),
                            (self.live_background_end, "liveBackgroundEnd")):
            field.setObjectName(name)
            field.setKeyboardTracking(False)
            field.valueChanged.connect(self._commit_live_background)
        self.live_range_readout = label("", muted=True)
        live.addWidget(self.live_range_readout)
        self.live_count = label("", muted=True)
        live.addWidget(self.live_count)
        overlay_actions = QHBoxLayout()
        self.overlay_add = button("添加所选叠加", lambda: self._edit_overlay_selection(True))
        self.overlay_remove = button("移出所选叠加", lambda: self._edit_overlay_selection(False))
        overlay_actions.addWidget(self.overlay_add)
        overlay_actions.addWidget(self.overlay_remove)
        live.addLayout(overlay_actions)
        self.manage_overlays, manager = section(live, "管理叠加")
        self.manage_overlays.setObjectName("liveManageOverlays")
        self.manage_overlays.toggled.connect(self._toggle_overlay_manager)
        self.overlay_manager_search = QLineEdit()
        self.overlay_manager_search.setObjectName("liveOverlayManagerSearch")
        self.overlay_manager_search.setAccessibleName("查找叠加流星编号")
        self.overlay_manager_search.setPlaceholderText("查找编号，例如 #12")
        self.overlay_manager_search.setMaxLength(20)
        self.overlay_manager_search.setClearButtonEnabled(True)
        self.overlay_manager_search.textChanged.connect(self._filter_overlay_manager)
        manager.addWidget(self.overlay_manager_search)
        self.overlay_manager = QTreeWidget()
        self.overlay_manager.setObjectName("liveOverlayManagerList")
        self.overlay_manager.setAccessibleName("按编号选择一颗同屏流星")
        self.overlay_manager.setColumnCount(2)
        self.overlay_manager.setHeaderHidden(True)
        self.overlay_manager.setRootIsDecorated(False)
        self.overlay_manager.setUniformRowHeights(True)
        self.overlay_manager.setFixedHeight(32)
        self.overlay_manager.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.overlay_manager.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.overlay_manager.currentItemChanged.connect(self._sync_overlay_manager_action)
        manager.addWidget(self.overlay_manager)
        self.overlay_manager_action = button("移出此颗叠加", self._edit_managed_overlay)
        self.overlay_manager_action.setObjectName("liveChangeOverlayTrack")
        self.overlay_manager_action.setEnabled(False)
        manager.addWidget(self.overlay_manager_action)
        self.manual_onset_button = button("设出场时间…", self._choose_selected_onset)
        self.manual_onset_button.setObjectName("liveChooseManualOnset")
        live.addWidget(self.manual_onset_button)
        self.manual_onsets_panel = ManualOnsetsPanel()
        self.manual_onsets_panel.frameChanged.connect(self._set_selected_onset)
        self.manual_onsets_panel.resetRequested.connect(self._reset_selected_onset)
        live.addWidget(self.manual_onsets_panel)
        live.addWidget(label("随机出场区间（成片秒数）"))
        onset_row = QVBoxLayout()
        onset_row.setContentsMargins(0, 0, 0, 0)
        onset_row.setSpacing(4)
        live.addLayout(onset_row)
        self.live_first_onset = self._spin(onset_row, "从", 0, 3600, 0, " 秒", None, decimals=2)
        self.live_first_onset.setObjectName("live_first_onset")
        self.live_last_onset = self._spin(onset_row, "到", 0, 3600, 1.2, " 秒", None, decimals=2)
        self.live_last_onset.setObjectName("live_last_onset")
        self.live_first_onset.valueChanged.connect(self._live_time_changed)
        self.live_last_onset.valueChanged.connect(self._live_time_changed)
        self.live_density_preset = QComboBox()
        self.live_density_preset.setObjectName("live_density_preset")
        for caption, key in (("原有随机节奏", "original"), ("均匀", "even"),
                             ("开头密集", "early"), ("结尾密集", "late"),
                             ("中段密集", "middle"), ("两波出场", "waves"),
                             ("自定义", "custom")):
            self.live_density_preset.addItem(caption, key)
        self.live_density_preset.currentIndexChanged.connect(self._live_preset_changed)
        live.addWidget(self.live_density_preset)
        self.live_density_editor = OnsetDensityEditor()
        self.live_density_editor.setObjectName("live_density_editor")
        self.live_density_editor.pointsChanged.connect(self._live_density_changed)
        live.addWidget(self.live_density_editor)
        self.live_hint = label("", muted=True, wrap=True)
        live.addWidget(self.live_hint)
        self.live_progress = label("", muted=True, wrap=True)
        self.live_progress.hide()
        live.addWidget(self.live_progress)
        self._build_video_preset_controls(live, "live_same")
        live.addStretch()
        return self.live_panel

    def _build_video_preset_controls(self, layout, kind):
        heading, controls = section(layout, "配置")
        heading.setObjectName("retimePresetSection" if kind == "retime" else "samePresetSection")
        row = QHBoxLayout()
        prefix = "retime" if kind == "retime" else "same"
        for caption, save, name in (("导出配置", True, "Save"), ("载入配置", False, "Load")):
            control = QPushButton(caption)
            control.setObjectName(f"{prefix}Preset{name}")
            menu = QMenu(control)
            menu.addAction("完整配置", lambda checked=False, save=save: self._choose_video_preset(kind, save=save))
            menu.addAction("仅曲线", lambda checked=False, save=save: self._choose_video_preset(f"{kind}_curve", save=save))
            control.setMenu(menu)
            row.addWidget(control)
        controls.addLayout(row)

    def _selected_retime_intervals(self):
        item = self._selected_interval()
        if item is None:
            return []
        return (self._selected_meteor_intervals() if item.kind == "meteor" else []) or [item]

    def _confirm_same_preset(self, text):
        dialog = QMessageBox(QMessageBox.Icon.Question, "应用同屏配置", text, parent=self)
        apply = dialog.addButton("应用同屏配置", QMessageBox.ButtonRole.AcceptRole)
        cancel = dialog.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(cancel)
        dialog.setEscapeButton(cancel)
        dialog.exec()
        return dialog.clickedButton() is apply

    def _choose_video_preset(self, kind, *, save):
        from video_workflow_presets import (load_video_preset, preset_interval_parameters, preset_state_updates,
                                            preset_suffix, save_video_preset)

        if not self.source_ready() or self._operation:
            return
        labels = {"retime": "变速配置", "retime_curve": "变速曲线",
                  "live_same": "同屏配置", "live_same_curve": "同屏节奏曲线"}
        caption = labels[kind]
        unified = kind == "retime_curve" and self.stage == 2 and self._single_gap_curve() is None
        targets = self._selected_retime_intervals() if kind.startswith("retime") else []
        gaps = self._nonmeteor_intervals() if unified else []
        if unified and not gaps:
            self.window_api.show_status("当前没有非流星段。", module=self)
            return
        if (kind == "retime_curve" and not unified and
                (not targets or any(item.kind != "nonmeteor" for item in targets))):
            self.window_api.show_status("请先在时间线上选择非流星段，再导出或载入变速曲线。", module=self)
            return
        if kind.startswith("retime") and not unified and not targets:
            self.window_api.show_status(f"请先选择要{'导出' if save else '应用'}{caption}的区间。", module=self)
            return
        suffix = preset_suffix(kind)
        pattern = f"{caption} (*{suffix})"
        suggested = f"{Path(self.current).stem}_{caption}{suffix}" if save else ""
        choose = QFileDialog.getSaveFileName if save else QFileDialog.getOpenFileName
        name, _ = choose(self, f"{'导出' if save else '载入'}{caption}", suggested, pattern)
        if not name:
            return
        source = Path(name)
        try:
            if save:
                if not source.suffix:
                    source = source.with_name(source.name + suffix)
                save_video_preset(source, kind, self.data, selected=targets or None, info=self.info, fps=self.info.fps,
                                  nonmeteor_curve=self._unified_gap_points(gaps) if unified else None)
                self.window_api.show_status(f"已导出{caption} · {source.name}", module=self)
            else:
                loaded = load_video_preset(source, kind)
                if kind.startswith("retime"):
                    local = preset_interval_parameters(loaded)
                    kind_required = local.pop("kind")
                    if unified:
                        points = local["curve"] or default_shared_nonmeteor_curve(self.data, self.info, gaps, legacy=local)
                        self._apply_shared_gap_curve(points)
                        return
                    if any(item.kind != kind_required for item in targets):
                        title = {"meteor": "流星片段", "buffer": "缓冲段", "nonmeteor": "非流星段"}[kind_required]
                        raise ValueError(f"此配置适用于{title}，请先调整所选区间。")
                    self._set_retime_parameters(local, caption=f"载入{caption}")
                    return
                if len(self._selected_clips) > 1:
                    live = self.data["live"]
                    if preset_state_updates(loaded, self.data)["live"] != live:
                        count = len(live.get("overlay_indices", []))
                        scope = (f"当前同屏已有 {count} 颗叠加流星，将更新它们的出场设置。" if count else
                                 "当前同屏尚无叠加流星，添加后会使用此配置。")
                        if not self._confirm_same_preset(f"已选择 {len(self._selected_clips)} 个片段。{scope}"):
                            return
                self._apply_same_preset(loaded)
        except (OSError, TypeError, ValueError) as error:
            self.window_api.show_error(f"无法{'导出' if save else '载入'}{caption}：{error}", module=self)

    @history_edit("载入同屏配置", scope="clip")
    def _apply_same_preset(self, loaded):
        from video_workflow_presets import preset_state_updates

        if not self.source_ready():
            return
        values = preset_state_updates(loaded, self.data)
        self._checkpoint()
        self._invalidate_live_prepare()
        self._remember_export_setup("live_same")
        self.data.update(values)
        self._refresh()
        self.window_api.changed()
        self.window_api.show_status("已载入同屏配置", module=self)

    def _interval_project(self):
        state = self.data
        live = self._live_state()
        sort, descending = restore_sort_preference(state.get("candidate_sort"),
                                                   state.get("candidate_descending"))
        live_sort, live_descending = restore_sort_preference(state.get("same_screen_sort"),
                                                             state.get("same_screen_descending"), "visual")
        return {**deepcopy(state["scan"]), "version": 3, "workflow": "meteor_intervals",
                "video_path": self.current, "info": asdict(self.info),
                "ground_exclusion": deepcopy(saved_ground_exclusion(state)),
                "output_dir": state["output_dir"], "candidates": deepcopy(self._rows()),
                "manual_ranges": deepcopy(state["scan"].get("manual_ranges", [])),
                "intervals": [asdict(item) for item in base_intervals(state, self.info)],
                "sensitivity": state["sensitivity"], "decode_mode": state["decode_mode"],
                "ignore_bottom": state["ignore"], "refine_after_scan": state["refine_after_scan"],
                "quality": ENCODING_QUALITIES[state["quality"]], "before_seconds": state["before"],
                "after_seconds": state["after"], "transition_seconds": state["transition"] / 10,
                "transition_curve": state.get("transition_curve", "smooth"),
                "qt_buffer_seconds": state.get("buffer_seconds", 1.),
                "qt_buffer_overrides": deepcopy(state.get("buffer_overrides", [])),
                "qt_retime_profiles": deepcopy(state.get("retime_profiles", [])),
                "qt_nonmeteor_curve": deepcopy(state.get("nonmeteor_curve")),
                "candidate_sort_key": sort, "candidate_sort_desc": descending,
                "same_screen_sort_key": live_sort, "same_screen_sort_desc": live_descending,
                "candidate_filter": FILTERS[state["candidate_filter"]], "selected_candidate_index": state["active"],
                "merge_nearby": state["merge_nearby"], "merge_gap_seconds": state["merge_gap"],
                "same_screen_indices": live["overlay_indices"],
                "same_screen_base_index": live["base_index"], "same_screen_source_bounds": live["source_bounds"],
                "same_screen_onset_min_seconds": live["onset_min"], "same_screen_onset_max_seconds": live["onset_max"],
                "same_screen_fingerprints": live["fingerprints"], "qt_live": deepcopy(live),
                "qt_frame": state["frame"], "qt_locator": state["locator"],
                "qt_video_cursors": deepcopy(state.get("video_cursors", {})),
                "qt_export_setup": deepcopy(state.get("export_setup", {})),
                "qt_interval_speeds": deepcopy(state["interval_speeds"]),
                "qt_background_speed": state["background_speed"], "qt_meteor_speed": state["meteor_speed"]}

    def save_interval_project(self, destination):
        from studio_qt.project_state import is_recovery_path, write_project

        path = Path(destination)
        if (is_recovery_path(self.window_api.autosave_path.resolve(), path.resolve()) or
                path.name.casefold().startswith("video_intervals_autosave")):
            raise ValueError("自动保存记录只用于恢复，请另存为区间项目")
        if path.exists() and path.suffix.casefold() != ".json":
            raise ValueError("请选择 JSON 项目文件")
        write_project(path, self._interval_project())
        self.window_api.show_status(f"已保存区间项目 · {path.name}", module=self)

    @history_edit("导入实拍剪辑项目")
    def import_interval_project(self, source):
        project = read_interval_project(source)
        path = project["current"]
        state = project["states"][path]
        self.paths = list(dict.fromkeys([*self.paths, path]))
        self.states[path] = state
        self._live_cache = (None, {})
        self.stage = 0
        self.candidate_filter.button(state["candidate_filter"]).setChecked(True)
        if self.current == path:
            self._return_to_source()
            self._refresh()
            self._probe()
        else:
            self.select_photo(path)
        self._refresh()
        self._queue_posters()
        self.window_api.changed()
        self.window_api.show_status(f"已导入 {len(state['scan']['candidates'])} 条筛选结果，可进入多流星原速同屏", module=self)

    def refresh_filmstrip(self):
        items = []
        self._clip_cards = {}
        if (self.data and
                (self.data["scan"].get("candidates") or self.data["scan"].get("manual_ranges"))):
            from video_live_same_screen import list_selected_tracks

            project = self._live_project()
            rows = list_selected_tracks(project)
            fps = self.info.fps if self.info else float((project.get("info") or {}).get("fps") or 25)
            live = self._live_state()
            base = live["base_index"]
            overlays = set(live["overlay_indices"])
            native = set(self._live_background_native) if self.stage == 1 else set()
            tracks = {row["index"]: row for row in rows}
            tracks_by_member = {member: row for row in rows for member in row["members"]}
            if self.stage == 1:
                self._refresh_candidates()
            manual = [row for row in rows if row["index"] < 0] if self.candidate_filter.checkedId() in (0, 2, 4) else []
            rows = [self._review_card(group, tracks, tracks_by_member) for group in self._review_groups] + manual
            for row in rows:
                key = f"meteor-clip:{self.current}:{row['index']}"
                self._clip_cards[key] = row
                members = [project["candidates"][index] for index in row["members"]]
                thumb = max(members, key=lambda item: item.get("score", 0)).get("thumbnail_frame") if members else None
                frame = max(row["start"], min(row["end"] - 1,
                            int(thumb) if thumb is not None else (row["start"] + row["end"] - 1) // 2))
                track_count = row.get("track_count", 0)
                selectable = self._card_is_selectable(row)
                identities = self._card_live_tracks(row)
                roles = ["底片"] if base in identities else []
                original_count = sum(index in native for index in identities)
                if original_count:
                    roles.append(f"{original_count} 颗原位" if track_count > 1 else "原片保留")
                overlay_count = sum(index in overlays and index not in native for index in identities)
                if overlay_count:
                    roles.append(f"{overlay_count} 颗叠加" if track_count > 1 else "叠加")
                badge = ("排除" if not selectable else
                         " · ".join(roles) if self.stage == 1 and roles else
                         f"{track_count} 颗 · 部分排除" if track_count > 1 and row.get("excluded") else
                         f"{track_count} 颗流星" if track_count > 1 else
                         "已合并" if len(row["members"]) > 1 else "手调" if "已调边界" in row["label"] else
                         "入选" if row.get("accepted", True) else "排除" if row.get("excluded") else "待复核")
                duration = f"{(row['end'] - row['start']) / fps:.2f} 秒"
                detail = f"{max(item.get('score', 0) for item in members)} 分 · {duration}" if members else duration
                model_scores = [item["public_track_review"]["score"] for item in members if item.get("public_track_review")]
                if model_scores and self.data.get("candidate_sort") == "public_model":
                    detail = f"模型 {max(model_scores):.1f} · {duration}"
                items.append({"path": key, "kind": "video_clip", "video_clip_source": self.current,
                              "annotation_key": self._clip_annotation_key(project, row),
                              "video_clip_frame": frame, "video_clip_crop": self._clip_thumbnail_crop(members),
                              "selection_blocked": not selectable,
                              "candidate_labels": {index + 1: f"#{index + 1} · {_time(member['frame'], fps)}"
                                                   for index, member in zip(row["members"], members)},
                              "detail": detail,
                              "title": f"#{row['index'] + 1} · {_time(row['start'], fps)}" if row["index"] >= 0 else
                                       f"手动 · {_time(row['start'], fps)}",
                              "badge": badge, "state": "keep" if row.get("accepted", True) else
                              "reject" if row.get("excluded") else "review",
                              "tooltip": f"点击预览 {_time(row['start'], fps)}–{_time(row['end'], fps)} · {row['label']}"})
        focus = self._filmstrip_focus if self._filmstrip_focus in self._clip_cards else None
        self._selected_clips = self.selected_clip_keys()
        self._sync_review_loop()
        self.window_api.set_filmstrip(self, items, focus, preserve_scroll=True,
                                     selection_keys=self._selected_clips)
        if self.stage == 1:
            self._update_overlay_actions()

    def _review_card(self, group, tracks, tracks_by_member):
        index = group["representative_index"]
        track = tracks.get(index, {})
        choices = tuple(dict.fromkeys(tracks_by_member[member]["index"] for member in group["members"]
                                      if member in tracks_by_member and tracks_by_member[member]["eligible"]))
        card = {**track, **group, "index": index, "eligible": bool(choices), "live_track_indices": choices,
                "track_count": len(self._card_trajectory_rows(group["members"], include_excluded=True)),
                "label": self._group_caption(group)}
        corrected = [tracks_by_member[member] for member in group["members"]
                     if member in tracks_by_member and self._rows()[member].get("decision") == "edited"]
        if corrected:
            bounds = [(row["start"], row["end"]) for row in corrected]
            bounds.extend((row["frame"], row.get("last_frame", row["frame"]) + 1) for row in
                          (self._rows()[member] for member in group["members"])
                          if row.get("decision") != "edited")
            card.update(start=min(start for start, end in bounds), end=max(end for start, end in bounds),
                        label="已调边界")
        return card

    def set_filmstrip_selection(self, keys, *, keep_focus=False):
        previous = self._selected_clips
        self._selected_clips = tuple(key for key in keys if key in self._clip_cards and
                                     self._card_is_selectable(self._clip_cards[key]))
        if self._selected_clips:
            self._explicit_gap_curve = None
        if self.stage == 1:
            if self._selected_clips != previous and self._live_state()["base_mode"] == "auto":
                self._refresh_live_tracks(selection_changed=True)
                self.refresh_filmstrip()
            else:
                self._update_overlay_actions()
        if not self.info or not self._selected_clips:
            return
        if self._filmstrip_focus not in self._selected_clips and not (keep_focus and self._filmstrip_focus in self._clip_cards):
            self._filmstrip_focus = next(iter(self._selected_clips), "")
        if self._review_loop_key and self._review_loop_key != self._filmstrip_focus:
            if self._filmstrip_focus:
                self._review_loop_key = self._filmstrip_focus
                self._sync_review_loop()
            else:
                self._clear_review_loop()
                self._pause_review()
        row = self._clip_cards.get(self._filmstrip_focus)
        active = self._active()
        if row and active not in row["members"]:
            active = row["index"]
        self.data["active"] = active if row and active >= 0 else -1
        self._selected_interval_frame = (self._rows()[active]["frame"] if row and active >= 0 else
                                         row["start"] if row else None)
        self._remember_review_focus()
        if self.stage != 1:
            self._update_selection_controls()
            self._mark_timeline()
        self._overlay(self._source_frame)

    @staticmethod
    def _clip_annotation_key(project, row):
        """Track identity independent of review row number and edited clip edges."""
        from studio_qt.asset_annotations import asset_path_key

        candidates = project.get("candidates") or []
        members = [candidates[index] for index in row["members"]]
        group_ids = {str(item.get("trajectory_group_id")) for item in members
                     if item.get("trajectory_group_id") is not None}
        if len(group_ids) == 1:
            identity = ["group", next(iter(group_ids))]
        elif members:
            anchors = [[item.get("frame"), item.get("lines")] for item in members]
            identity = ["tracks", sorted(anchors, key=lambda item: json.dumps(item, default=str))]
        else:
            identity = ["manual", row["start"], row["end"]]
        payload = json.dumps([asset_path_key(project["video_path"]), identity],
                             sort_keys=True, ensure_ascii=False, default=str)
        return "video-clip:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _clip_thumbnail_crop(members):
        lines = [line for row in members for line in row.get("lines", ()) if len(line) >= 4]
        if not lines:
            return None
        try:
            xs = [float(line[index]) for line in lines for index in (0, 2)]
            ys = [float(line[index]) for line in lines for index in (1, 3)]
        except (TypeError, ValueError):
            return None
        if not all(0 <= value <= 1 for value in [*xs, *ys]):
            return None
        width = min(1., max(.28, (max(xs) - min(xs)) * 1.6))
        height = min(1., max(.28, (max(ys) - min(ys)) * 1.6))
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        left, top = max(0., min(cx - width / 2, 1 - width)), max(0., min(cy - height / 2, 1 - height))
        return round(left, 4), round(top, 4), round(left + width, 4), round(top + height, 4)

    def _play_clip_card(self, key, *, candidate_number=None):
        row = self._clip_cards.get(key)
        if row is None or self.info is None:
            return
        member = candidate_number - 1 if candidate_number is not None else None
        if member not in row["members"]:
            member = None
        self._selected_clips = (key,) if self._card_is_selectable(row) else ()
        self._filmstrip_focus = key
        if self.stage != 1 and member is not None:
            if self._play_kind == "retime" and not row["accepted"]:
                self._set_play_mode(0)
            self._locate_review_member((member,))
            return
        if self.stage != 1 and row["index"] >= 0:
            self._review_candidate(row["index"])
            return
        if self.stage != 1:
            self.data["active"] = -1
            self._selected_interval_frame = row["start"]
            self._start_review_loop(key)
            self._refresh()
            self._remember_review_focus()
            return
        if self.stage == 1:
            self._return_to_source()
        else:
            self._pause_review()
        self._clip_preview_active = True
        self._filmstrip_focus = key
        active = row["index"] if member is None else member
        if active >= 0:
            self.data["active"] = active
            self._refresh_candidates()
        self.canvas.set_candidates([])
        padding = round(.25 * self.info.fps)
        start, end = row["start"], row["end"]
        lead = max(0, start - padding)
        if member is not None:
            from video_live_same_screen import retained_candidate_span

            candidate = self._rows()[member]
            start, end = retained_candidate_span(candidate, self._review_context()) or (
                candidate["frame"], candidate.get("last_frame", candidate["frame"]) + 1)
            self._selected_interval_frame = start
            preview_frame = candidate.get("thumbnail_frame")
            lead = max(start, min(end - 1, preview_frame if preview_frame is not None else start))
        self._review_end = min(self.info.frames - 1, end - 1 + padding)
        self.timeline.setValue(self._timeline_frame(lead))
        self._review_end = self._timeline_frame(self._review_end)
        self._timer.start(max(15, round(1000 / self.info.fps)))
        self._update_play_caption()
        self.refresh_filmstrip()
        self.window_api.show_status(
            f"正在播放原片流星片段 {_time(start, self.info.fps)}–{_time(end, self.info.fps)}",
            module=self)

    def filmstrip_menu(self, path, position):
        if path not in self._clip_cards:
            return super().filmstrip_menu(path, position)
        menu = QMenu(self)
        row = self._clip_cards[path]
        current = row["index"] == self._live_state()["base_index"]
        choices = self._card_live_tracks(row)
        if len(choices) > 1:
            backgrounds = menu.addMenu("设为底片")
            for index in choices:
                backgrounds.addAction(f"流星 #{index + 1}",
                                      lambda checked=False, index=index: self._set_card_as_live_base(path, index))
        elif choices:
            menu.addAction("查看当前底片设置" if current else "设为底片",
                           lambda: self._set_card_as_live_base(path))
        else:
            menu.addAction("无法设为底片 · 缺少轨迹位置").setEnabled(False)
        if not self._card_is_selectable(row):
            menu.addAction("恢复原判断 (Q)", lambda: self._judge_card(path, False))
            menu.addAction("入选片段 (E)", lambda: self._judge_card(path, True))
        menu.addSeparator()
        menu.addAction("播放原片段", lambda: self._play_clip_card(path))
        keys = self._selected_clips if path in self._selected_clips else (path,)
        self._add_clip_export_action(menu, keys)
        menu.addAction("打开原视频文件夹", lambda: show_folder(Path(self.current).parent))
        annotations = getattr(self.window_api, "add_filmstrip_annotations", None)
        if callable(annotations):
            annotations(menu, path)
        menu.exec(position)

    def _add_clip_export_action(self, menu, keys):
        keys = tuple(key for key in keys if not isinstance(key, str) or
                     key in self._clip_cards and self._card_is_selectable(self._clip_cards[key]))
        if not keys:
            return
        exports = menu.addMenu(f"导出所选 {len(keys)} 段")
        exports.setEnabled(self.source_ready())
        exports.addAction("分别导出 MP4", lambda: self.window_api.open_export(module=self, clip_keys=keys,
                                                                             output_kind="clips"))
        if len(keys) > 1:
            exports.addAction("导出为合集 MP4", lambda: self.window_api.open_export(module=self, clip_keys=keys,
                                                                                  output_kind="collection"))

    def selected_clip_keys(self):
        return tuple(key for key in self._selected_clips if key in self._clip_cards and
                     self._card_is_selectable(self._clip_cards[key]))

    @staticmethod
    def _card_is_selectable(row):
        return not row["members"] or row.get("excluded", 0) != len(row["members"])

    def _judge_card(self, path, keep):
        row = self._clip_cards.get(path)
        if row is not None and row["index"] >= 0:
            self._select_candidate(row["index"], locate=False)
            self._judge(keep)

    @staticmethod
    def _card_live_tracks(row):
        return row.get("live_track_indices", (row["index"],) if row["eligible"] else ())

    def _set_card_as_live_base(self, path, index=None):
        row = self._clip_cards.get(path)
        if row is None or not (choices := self._card_live_tracks(row)):
            return
        index = choices[0] if index is None else index
        if index not in choices:
            return
        if self.stage != 1:
            self._select_stage(1)
        self._switch_live_base(index)
        self.window_api.show_status(
            f"已设 #{index + 1} 为原片底片，可调整起止并生成预览"
            if index >= 0 else "已设手动片段为原片底片，可调整起止并生成预览",
            module=self)

    def _live_state(self):
        if self.data is None:
            return initial_live_composite()
        current = self.data.get("live")
        if not isinstance(current, dict):
            current = {}
        merged = {**initial_live_composite(), **current}
        if current.get("base_mode") not in ("auto", "manual"):
            merged["base_mode"] = "manual" if merged["base_index"] is not None else "auto"
        if merged["base_index"] is not None and merged["source_bounds"]:
            merged["base_mode"] = "manual"
        # The group is independent of which member currently supplies the
        # original background. Older projects only have active overlay_indices.
        if "overlay_group" not in current:
            merged["overlay_group"] = list(current.get("overlay_indices") or [])
        if "overlay_group_fingerprints" not in current:
            saved = current.get("fingerprints") or {}
            merged["overlay_group_fingerprints"] = {
                str(index): saved[str(index)] for index in merged["overlay_group"]
                if str(index) in saved}
        merged.setdefault("base_bounds_history", {})
        merged.setdefault("base_history_order", [])
        self.data["live"] = merged
        return merged

    def _live_project(self, state=None, path=None, info=None):
        state = state or self.data
        project = state["scan"]
        if not project.get("candidates") and not project.get("manual_ranges"):
            raise ValueError("请先筛选并入选流星")
        result = dict(project)
        result["video_path"] = str(path or self.current)
        info = info or self.info
        if info is not None and not result.get("info"):
            result["info"] = asdict(info)
        return result

    def _live_request(self, state=None, path=None, info=None):
        from video_live_same_screen import live_same_screen_timing

        state = state or self.data
        info = info or self.info
        live = {**initial_live_composite(), **state.get("live", {})}
        base = live["base_index"]
        overlays = list(live["overlay_indices"])
        if base is None:
            raise ValueError("请选择一颗作原片背景，再选择至少一颗叠加流星")
        indices = [base, *[index for index in overlays if index != base]]
        project = self._live_project(state, path, info)
        bounds = tuple(live["source_bounds"]) if live["source_bounds"] else None
        selected = self._snap_live_background(project, state, info, bounds) if bounds is not None else {}
        if not overlays and not selected.get("native_indices"):
            raise ValueError("请添加至少一颗叠加流星，或把另一颗入选流星包含进原片背景。")
        options = {"onset_min_seconds": float(live["onset_min"]),
                   "onset_max_seconds": float(live["onset_max"]),
                   "background_bounds": selected.get("source_bounds", bounds),
                   "native_indices": selected.get("native_indices", ()),
                   "manual_onsets": self._active_manual_onsets(live, project, overlays)}
        if live.get("density") is not None:
            options["onset_density"] = live["density"]
        timing = live_same_screen_timing(project, indices, base, info, **options)
        return project, indices, base, options, timing

    @staticmethod
    def _snap_live_background(project, state, info, bounds):
        from video_live_same_screen import snap_live_background_bounds

        return snap_live_background_bounds(project, state["live"]["base_index"], info, bounds,
                                           buffer_intervals=_intervals(state, info))

    @staticmethod
    def _active_manual_onsets(live, project, indices):
        from video_live_same_screen import list_selected_tracks

        records = live.get("manual_onsets") or {}
        selected = set(indices)
        result = {}
        if not isinstance(records, dict) or not records:
            return result
        for row in list_selected_tracks(project):
            index = row["index"]
            record = records.get(str(index))
            if (index not in selected or not row["overlay_eligible"] or not isinstance(record, dict) or
                    record.get("fingerprint") != _live_fingerprint(project, row)):
                continue
            seconds = record.get("seconds")
            if type(seconds) in (int, float) and isfinite(seconds):
                result[index] = float(seconds)
        return result

    def _live_track_fingerprints(self):
        from video_live_same_screen import list_selected_tracks

        project = self._live_project()
        rows = list_selected_tracks(project)
        fingerprints = {str(row["index"]): _live_fingerprint(project, row)
                        for row in rows if row["eligible"]}
        return rows, fingerprints

    @staticmethod
    def _remember_live_base(live, fingerprints):
        base = live.get("base_index")
        fingerprint = fingerprints.get(str(base))
        if base is None or fingerprint is None:
            return
        history = live.setdefault("base_bounds_history", {})
        history[str(base)] = {"fingerprint": fingerprint,
                              "source_bounds": deepcopy(live.get("source_bounds"))}
        order = live.setdefault("base_history_order", [])
        if base not in order:
            order.append(base)

    @history_edit("选择同屏底片段", scope="clip")
    def _switch_live_base(self, base):
        """One route for a clip-card action and the background combo box."""
        if not self.data:
            return
        live = self._live_state()
        mode = "manual" if base is not None else "auto"
        if ((base == live["base_index"] and live["base_mode"] == mode) or
                (base is None and live["base_mode"] == "auto")):
            return
        rows, fingerprints = self._live_track_fingerprints()
        valid = {row["index"] for row in rows if row["eligible"]}
        if base is not None and base not in valid:
            self.window_api.show_status("该片段没有可用的轨迹位置，不能作底片", module=self)
            return
        self._invalidate_live_prepare()
        self._checkpoint()
        if live["base_mode"] == "manual":
            self._remember_live_base(live, fingerprints)
        live["base_mode"] = mode
        live["base_index"] = base
        saved = (live.get("base_bounds_history") or {}).get(str(base))
        live["source_bounds"] = (deepcopy(saved.get("source_bounds")) if saved and
                                 saved.get("fingerprint") == fingerprints.get(str(base)) else None)
        if mode == "manual":
            self._remember_live_base(live, fingerprints)
        live["overlay_indices"] = [index for index in live["overlay_group"] if index != base]
        self._remember_export_setup("live_same")
        self._return_to_source()
        self._refresh()
        self.window_api.changed()

    def _live_base_changed(self, position):
        if self._binding or not self.data:
            return
        self._switch_live_base(self.live_base.itemData(position))

    def _selected_live_tracks(self):
        return tuple(dict.fromkeys(index for key in self._selected_clips if key in self._clip_cards
                                   for index in self._card_live_tracks(self._clip_cards[key])))

    def _selected_overlay_indices(self):
        eligible = {row["index"] for row in self._live_overlay_rows}
        return [index for index in self._selected_live_tracks() if index in eligible]

    def _update_overlay_actions(self):
        live = self._live_state()
        selected = self._selected_overlay_indices()
        self.overlay_add.setEnabled(bool(self.info and any(index not in live["overlay_indices"] for index in selected)))
        self.overlay_remove.setEnabled(bool(self.info and any(index in live["overlay_indices"] for index in selected)))
        self.manual_onset_button.setEnabled(bool(self.info and selected))

    def _toggle_overlay_manager(self, opened):
        if opened:
            self._sync_overlay_manager(self._live_state())

    def _sync_overlay_manager(self, live):
        if not self.manage_overlays.isChecked():
            return
        active = set(live["overlay_indices"])
        removed = live.get("overlay_removed") or {}
        base = live["base_index"]
        native = set(self._live_background_native)
        role = Qt.ItemDataRole.UserRole
        current = self.overlay_manager.currentItem()
        selected = current.data(0, role) if current is not None else None
        scroll = self.overlay_manager.verticalScrollBar()
        position = scroll.value()
        fps = self.info.fps if self.info else 1.
        with QSignalBlocker(self.overlay_manager):
            self.overlay_manager.clear()
            for row in self._live_rows:
                index = row["index"]
                if index == base:
                    state = "底片流星"
                elif index in native:
                    state = "原片原位"
                elif index in active:
                    state = "叠加中"
                elif str(index) in removed:
                    state = "已移出"
                else:
                    continue
                number = f"#{index + 1}" if index >= 0 else "手动底片"
                item = QTreeWidgetItem([f"{number} · {_time(row['start'], fps)}", state])
                item.setData(0, role, index)
                item.setToolTip(0, f"{number} · 原片 {_time(row['start'], fps)}–{_time(row['end'], fps)}")
                if index == base or index in native:
                    item.setToolTip(1, "已拍在底片画面中，不能通过移出叠加来去掉。")
                self.overlay_manager.addTopLevelItem(item)
                if index == selected:
                    self.overlay_manager.setCurrentItem(item)
            scroll.setValue(position)
        self._filter_overlay_manager()

    def _filter_overlay_manager(self, *_):
        query = self.overlay_manager_search.text().strip().lstrip("#＃").strip()
        number = (int(query) or None) if query.isdecimal() else None
        first_match = None
        shown = 0
        for i in range(self.overlay_manager.topLevelItemCount()):
            item = self.overlay_manager.topLevelItem(i)
            visible = not query or item.data(0, Qt.ItemDataRole.UserRole) + 1 == number
            item.setHidden(not visible)
            if visible:
                shown += 1
                if first_match is None:
                    first_match = item
        row_height = max(22, self.overlay_manager.sizeHintForRow(0))
        self.overlay_manager.setFixedHeight(max(32, min(142, shown * row_height + 6)))
        if query:
            self.overlay_manager.setCurrentItem(first_match)
        self._sync_overlay_manager_action()

    def _sync_overlay_manager_action(self, *_):
        item = self.overlay_manager.currentItem()
        state = item.text(1) if item is not None else ""
        editable = state in ("叠加中", "已移出")
        self.overlay_manager_action.setText("加回此颗叠加" if state == "已移出" else "移出此颗叠加")
        self.overlay_manager_action.setEnabled(editable and not self._operation and not self._prepare_pending)
        self.overlay_manager_action.setToolTip("" if editable or not state else item.toolTip(1))

    def _edit_managed_overlay(self):
        item = self.overlay_manager.currentItem()
        if item is None or item.isHidden():
            return
        index = item.data(0, Qt.ItemDataRole.UserRole)
        self._change_single_overlay(index, add=item.text(1) == "已移出", presentation=self._current_same_presentation())

    @history_edit("调整单颗同屏叠加", scope="clip")
    def _change_single_overlay(self, index, *, add, presentation=None):
        if not self.info or self._operation or self._prepare_pending:
            return
        if presentation is not None and presentation != self._current_same_presentation():
            return
        live = self._live_state()
        if index == live["base_index"] or index in self._live_background_native:
            return
        _, fingerprints = self._live_track_fingerprints()
        key = str(index)
        fingerprint = fingerprints.get(key)
        group = live["overlay_group"]
        removed = dict(live.get("overlay_removed") or {})
        if not fingerprint or (add and (index in group or removed.get(key) != fingerprint)) or (
                not add and index not in live["overlay_indices"]):
            return
        if add:
            removed.pop(key)
        else:
            removed[key] = fingerprint
        source_frame = self._same_source_start + presentation[1] if presentation is not None else None
        self._apply_overlay_members(live, [index], add, removed=removed)
        message = f"已{'加回' if add else '移出'}叠加流星 #{index + 1}"
        if source_frame is not None:
            if self._same_plan is not None:
                self._preview_live_same_screen(resume_frame=presentation[1])
            else:
                self.timeline.setValue(source_frame)
                if not live["overlay_indices"]:
                    message += " · 已无叠加，显示同一时刻的原片"
        self.window_api.show_status(message, module=self)

    def _choose_selected_onset(self):
        indices = self._selected_overlay_indices()
        if not indices or not self.info or self._prepare_pending:
            return
        if len(indices) == 1:
            self._open_manual_onset(indices[0])
            return
        menu = QMenu(self.manual_onset_button)
        for index in indices:
            menu.addAction(f"流星 #{index + 1}", lambda checked=False, index=index: self._open_manual_onset(index))
        menu.exec(self.manual_onset_button.mapToGlobal(self.manual_onset_button.rect().bottomLeft()))

    def _open_manual_onset(self, index):
        if self.info is None or not any(row["index"] == index for row in self._live_overlay_rows):
            return
        fps = self.info.fps
        if self._play_kind == "same":
            frame = self.timeline.value()
        elif self._live_background_view:
            frame = max(0, self._source_frame - self._live_background_view[1][0])
        else:
            frame = 0
        live = self._live_state()
        existing = (live.get("manual_onsets") or {}).get(str(index), {})
        seconds = float(existing.get("seconds", frame / fps))
        limit = max(ONSET_EDIT_LIMIT, abs(seconds))
        value, ok = QInputDialog.getDouble(self, f"设置流星 #{index + 1} 出场时间",
                                           "出场时间（成片秒数，可为负）", seconds, -limit, limit, 3)
        if ok:
            self._set_selected_onset(index, round(value * fps))

    @history_edit("设置流星出场时间", scope="clip")
    def _set_selected_onset(self, index, frame):
        if self.info is None or self._operation or self._prepare_pending:
            return
        live = self._live_state()
        rows, fingerprints = self._live_track_fingerprints()
        if index == live["base_index"] or not any(row["index"] == index and row["overlay_eligible"] for row in rows):
            return
        key = str(index)
        record = {"seconds": frame / self.info.fps, "fingerprint": fingerprints[key]}
        records = live.setdefault("manual_onsets", {})
        if records.get(key) == record and index in live["overlay_group"]:
            return
        self._invalidate_live_prepare()
        self._checkpoint()
        records[key] = record
        if index not in live["overlay_group"]:
            live["overlay_group"].append(index)
        live["overlay_group_fingerprints"][key] = fingerprints[key]
        self._remember_export_setup("live_same")
        self._refresh()
        self.window_api.changed()

    @history_edit("恢复流星随机出场", scope="clip")
    def _reset_selected_onset(self, index):
        if self._operation or self._prepare_pending:
            return
        live = self._live_state()
        records = live.get("manual_onsets") or {}
        key = str(index)
        if key not in records:
            return
        self._invalidate_live_prepare()
        self._checkpoint()
        records.pop(key)
        self._refresh()
        self.window_api.changed()

    @history_edit("选择同屏流星", scope="clip")
    def _edit_overlay_selection(self, add):
        if self._binding or not self.data:
            return
        live = self._live_state()
        overlays = live["overlay_indices"]
        selected_tracks = self._selected_overlay_indices()
        selected = [index for index in selected_tracks if (index in overlays) != add]
        if not selected or not self._confirm_clip_batch(len(selected), "添加同屏叠加" if add else "移出同屏叠加",
                                                         selected_count=len(selected_tracks)):
            return
        if add and any(row["index"] == live["base_index"] and row["overlay_eligible"] for row in self._live_rows):
            if live["base_index"] in self._selected_live_tracks():
                selected.append(live["base_index"])
        self._apply_overlay_members(live, selected, add)

    def _apply_overlay_members(self, live, selected, add, *, removed=None):
        self._invalidate_live_prepare()
        self._checkpoint()
        if removed is not None:
            live["overlay_removed"] = removed
        group = live["overlay_group"]
        live["overlay_group"] = list(dict.fromkeys([*group, *selected])) if add else [index for index in group if index not in selected]
        if not add and removed is None:
            records = live.get("manual_onsets") or {}
            for index in selected:
                records.pop(str(index), None)
        live["overlay_indices"] = [index for index in live["overlay_group"] if index != live["base_index"]]
        project = self._live_project()
        fingerprints = {str(row["index"]): _live_fingerprint(project, row)
                        for row in self._live_rows if row["eligible"]}
        live["overlay_group_fingerprints"] = {
            str(index): fingerprints[str(index)] for index in live["overlay_group"]
            if str(index) in fingerprints}
        self._remember_export_setup("live_same")
        self._return_to_source()
        self._refresh()
        self.window_api.changed()

    @history_edit("调整同屏起止时间", merge=lambda module, *_: ("live-time", module.current), scope="clip")
    def _live_time_changed(self, *_):
        if self._binding or not self.data:
            return
        live = self._live_state()
        first, last = self.live_first_onset.value(), self.live_last_onset.value()
        if (first, last) == (live["onset_min"], live["onset_max"]):
            return
        self._invalidate_live_prepare()
        self._checkpoint()
        live["onset_min"], live["onset_max"] = first, last
        self._remember_export_setup("live_same")
        self._refresh_live_plan()
        self.window_api.changed()

    @history_edit("切换同屏节奏", scope="clip")
    def _live_preset_changed(self, position):
        if self._binding or not self.data:
            return
        from video_live_same_screen import ONSET_DENSITY_PRESETS

        preset = self.live_density_preset.itemData(position)
        if preset == "custom":
            return
        live = self._live_state()
        self._invalidate_live_prepare()
        self._checkpoint()
        live["density_preset"] = preset
        live["density"] = None if preset == "original" else list(ONSET_DENSITY_PRESETS[preset])
        self._remember_export_setup("live_same")
        self._refresh_live_plan()
        self.window_api.changed()

    @history_edit("调整同屏流星密度", scope="clip")
    def _live_density_changed(self, points):
        if self._binding or not self.data or self._operation or self._prepare_pending:
            return
        from video_live_same_screen import onset_density_points

        points = onset_density_points(points)
        live = self._live_state()
        if live["density_preset"] == "custom" and points == onset_density_points(live["density"]):
            return
        self._invalidate_live_prepare()
        self._checkpoint()
        live["density_preset"] = "custom"
        live["density"] = [list(point) for point in points]
        self._remember_export_setup("live_same")
        with QSignalBlocker(self.live_density_preset):
            self.live_density_preset.setCurrentIndex(self.live_density_preset.findData("custom"))
        self._refresh_live_plan()
        self.window_api.changed()

    @history_edit("拖动同屏起点", scope="clip", merge=lambda module, *_: module.live_timeline.history_gesture)
    def _live_bounds_changed(self, bounds):
        if self._binding or not self.data or self.info is None or self._live_background_view is None:
            return
        live = self._live_state()
        base, current = self._live_background_view
        start, end = bounds
        if not 0 <= start <= base["start"] < base["end"] <= end <= self.info.frames:
            self._refresh_live_plan()
            self.live_hint.setText("背景范围须包含整颗底片流星，且在原片时间内。")
            self.live_hint.show()
            return
        try:
            selected = self._snap_live_background(self._live_project(), self.data, self.info, tuple(bounds))
        except (ValueError, TypeError) as error:
            self._refresh_live_plan()
            self.live_hint.setText(str(error))
            self.live_hint.show()
            return
        bounds = selected["source_bounds"]
        if tuple(bounds) == current:
            self._refresh_live_plan()
            return
        self._invalidate_live_prepare()
        self._checkpoint()
        live["source_bounds"] = list(bounds)
        live["base_mode"] = "manual"
        _, fingerprints = self._live_track_fingerprints()
        self._remember_live_base(live, fingerprints)
        self._remember_export_setup("live_same")
        self._refresh_live_tracks()
        self.window_api.changed()

    def _commit_live_background(self, _value):
        if self.info is not None:
            fps = self.info.fps
            self._live_bounds_changed((round(self.live_background_start.value() * fps),
                                       round(self.live_background_end.value() * fps)))

    def _sync_live_background_fields(self, bounds=None):
        fields = (self.live_background_start, self.live_background_end)
        fps = self.info.fps if self.info else 1.
        limit = self.info.frames / fps if self.info else 0.
        for field, frame in zip(fields, bounds or (0, 0)):
            with QSignalBlocker(field):
                field.setEnabled(bounds is not None)
                field.setRange(0., limit)
                field.setSingleStep(1. / fps)
                field.setValue(frame / fps)
        self.live_range_readout.setVisible(bounds is not None)
        if bounds is not None:
            note = f" · 原片保留 {len(self._live_background_native)} 颗" if self._live_background_native else ""
            self.live_range_readout.setText(f"背景时长 {(bounds[1] - bounds[0]) / fps:.2f} 秒{note}")

    def _sync_manual_onsets(self, live, timing=None):
        if self.info is None or not self._live_rows or not live.get("manual_onsets"):
            self.manual_onsets_panel.set_rows([], 1.)
            return
        fps = self.info.fps
        selected = self._active_manual_onsets(live, self._live_project(), live["overlay_group"])
        native = set(self._live_background_native) | {live.get("base_index")}
        warnings = timing.get("manual_onset_warnings", {}) if timing else {}
        rows = []
        for index, seconds in selected.items():
            frame = round(seconds * fps)
            if index in native:
                message = "已包含在底片内，按原位出场。移出底片后恢复此时间。"
            else:
                warning = warnings.get(index, {})
                parts = []
                for key, caption in (("before_seconds", "超出背景起点"),
                                     ("after_seconds", "超出背景终点")):
                    if amount := warning.get(key, 0):
                        parts.append(f"{caption} {amount:.3f} 秒")
                if parts:
                    parts.append("仅显示范围内部分" if warning["visible"] else "整颗在背景范围外，本次不可见")
                else:
                    for key, caption in (("outside_random_before_seconds", "早于随机区间"),
                                         ("outside_random_after_seconds", "晚于随机区间")):
                        if amount := warning.get(key, 0):
                            parts.append(f"{caption} {amount:.3f} 秒")
                message = "。".join(parts)
            rows.append({"index": index, "label": f"流星 #{index + 1}", "frame": frame,
                         "native": index in native, "message": message})
        self.manual_onsets_panel.set_rows(rows, fps)

    def _refresh_live_tracks(self, *, selection_changed=False, bind=True):
        from video_live_same_screen import list_selected_tracks

        live = self._live_state()
        project = self._live_project() if self.data and (self.data["scan"].get("candidates") or self.data["scan"].get("manual_ranges")) else None
        rows = list_selected_tracks(project) if project else []
        fingerprints = {str(row["index"]): _live_fingerprint(project, row) for row in rows if row["eligible"]}
        saved = live.get("fingerprints") or {}
        valid = {row["index"]: row for row in rows if row["eligible"]}
        original_history = live.get("base_bounds_history") or {}
        history = {str(index): deepcopy(profile) for key, profile in original_history.items()
                   if isinstance(profile, dict) and str(key).lstrip("-").isdigit()
                   for index in (int(key),) if index in valid and
                   profile.get("fingerprint") == fingerprints.get(str(index))}
        live["base_bounds_history"] = history
        order = [index for index in (live.get("base_history_order") or [])
                 if isinstance(index, int) and str(index) in history]
        order.extend(int(index) for index in history if int(index) not in order)
        live["base_history_order"] = order
        base = live["base_index"]
        chosen = self._selected_live_tracks()
        explicit = len(chosen) > 1 or len(self._selected_clips) > 1
        suggested = strongest_live_background(project, rows, chosen if explicit else ())
        usable = (base in valid and (str(base) not in saved or saved[str(base)] == fingerprints.get(str(base))) and
                  (str(base) not in original_history or str(base) in history))
        if not usable:
            live["base_mode"] = "auto"
            live["source_bounds"] = None
        if live["base_mode"] == "manual":
            self._remember_live_base(live, fingerprints)
        elif not usable or selection_changed or explicit:
            live["base_index"] = suggested
            live["source_bounds"] = None
        if ((live["base_index"] != base or (base is not None and not usable)) and
                (self._prepare_pending or self._play_kind == "same")):
            self._invalidate_live_prepare()
        group_fingerprints = live.get("overlay_group_fingerprints") or {}
        group = []
        for index in live.get("overlay_group") or []:
            if (not isinstance(index, int) or isinstance(index, bool) or index in group or
                    index not in valid or not valid[index]["overlay_eligible"]):
                continue
            expected = group_fingerprints.get(str(index), saved.get(str(index)))
            if expected is None or expected == fingerprints[str(index)]:
                group.append(index)
        live["overlay_group"] = group
        live["overlay_group_fingerprints"] = {str(index): fingerprints[str(index)] for index in group}
        live["overlay_indices"] = [index for index in group if index != live["base_index"]]
        removed = live.get("overlay_removed")
        if isinstance(removed, dict):
            live["overlay_removed"] = {key: fingerprint for key, fingerprint in removed.items()
                                       if fingerprints.get(key) == fingerprint and fingerprint}
        live["fingerprints"] = {str(index): fingerprints[str(index)] for index in
                                [live["base_index"], *live["overlay_indices"]] if index in valid}
        self._live_rows = rows
        self._live_overlay_rows = [row for row in rows if row["overlay_eligible"] and
                                   row["index"] != live["base_index"]]
        if not bind:
            return
        fps = self.info.fps if self.info else 1.
        def caption(row):
            if row["base_only"]:
                kind = "手动保留 · 仅背景"
            else:
                kind = "已调边界" if "已调边界" in row["label"] else "已入选"
                if len(row["members"]) > 1:
                    kind += f" · {len(row['members'])} 段"
            number = f"#{row['index'] + 1} · " if row["index"] >= 0 else ""
            return f"{number}{_time(row['start'], fps)} · {kind}"
        with QSignalBlocker(self.live_base), QSignalBlocker(self.live_first_onset), QSignalBlocker(self.live_last_onset), QSignalBlocker(self.live_density_preset):
            self.live_base.clear()
            automatic = live["base_index"] if live["base_mode"] == "auto" else suggested
            self.live_base.addItem(f"自动 · 表现最强（#{automatic + 1}）" if automatic is not None
                                   else "自动 · 表现最强", None)
            used = [valid[index] for index in live["base_history_order"] if index in valid]
            unused = [row for row in rows if row["eligible"] and row["index"] not in live["base_history_order"]]
            for title, choices in (("用过的底片", used), ("其他已入选流星", unused)):
                if not choices:
                    continue
                self.live_base.addItem(title, None)
                self.live_base.model().item(self.live_base.count() - 1).setEnabled(False)
                for row in choices:
                    self.live_base.addItem(caption(row), row["index"])
                    self.live_base.setItemData(self.live_base.count() - 1, row["label"], Qt.ItemDataRole.ToolTipRole)
            self.live_base.setCurrentIndex(max(0, self.live_base.findData(live["base_index"]))
                                           if live["base_mode"] == "manual" else 0)
            self.live_first_onset.setValue(float(live["onset_min"]))
            self.live_last_onset.setValue(float(live["onset_max"]))
            self.live_density_preset.setCurrentIndex(max(0, self.live_density_preset.findData(live["density_preset"])))
        base_row = valid.get(live["base_index"])
        self.live_base_detail.setText(f"流星本体 {_time(base_row['start'], fps)}–{_time(base_row['end'], fps)} · 1×"
                                      if base_row and self.info else "请选择背景流星；原视频将原速播放")
        self.live_count.setText(f"可叠加 {len(self._live_overlay_rows)} 条 · 已选 {len(live['overlay_indices'])} 条")
        self._update_overlay_actions()
        self._refresh_live_plan()

    def _refresh_live_plan(self):
        from video_live_same_screen import ONSET_DENSITY_PRESETS

        live = self._live_state()
        points = live["density"] if live["density"] is not None else ONSET_DENSITY_PRESETS["even"]
        try:
            self.live_density_editor.set_points(points, actual_onsets=())
            self.live_density_editor.set_time_range(live["onset_min"], live["onset_max"])
        except (TypeError, ValueError):
            pass
        self._same_plan = None
        self._live_background_view = None
        self._live_background_native = ()
        if self.info is None:
            self.live_hint.setText("正在读取原片信息…" if self.current else "先导入视频或筛选项目")
            self.live_hint.show()
            self.live_preview.setEnabled(False)
            self.live_preview.setToolTip(self.live_hint.text())
            self._refresh_same_timeline()
            self._sync_live_background_fields()
            self._sync_manual_onsets(live)
            self._sync_overlay_manager(live)
            return
        base = next((row for row in self._live_rows if row["index"] == live["base_index"]), None)
        if base is not None:
            fps = self.info.fps
            automatic = (max(0, base["start"] - round(.5 * fps)),
                         min(self.info.frames, max(base["end"], base["start"] + round(fps))))
            chosen = tuple(live["source_bounds"]) if live["source_bounds"] is not None else automatic
            if chosen != automatic or live["source_bounds"] is not None:
                try:
                    selected = self._snap_live_background(self._live_project(), self.data, self.info, chosen)
                    chosen = selected["source_bounds"]
                    self._live_background_native = selected["native_indices"]
                except (ValueError, TypeError):
                    chosen = automatic
            self._live_background_view = base, chosen
        self._sync_live_background_fields(self._live_background_view[1] if self._live_background_view else None)
        try:
            _, _, _, _, plan = self._live_request()
        except (ValueError, TypeError, KeyError) as exc:
            self.live_hint.setText(str(exc))
            self.live_hint.show()
            self.live_preview.setEnabled(False)
            self.live_preview.setToolTip(self.live_hint.text())
            self._refresh_same_timeline()
            self._sync_manual_onsets(live)
            self._sync_overlay_manager(live)
            return
        self._same_plan = (base, plan)
        self._live_background_view = (base, (plan["source_start"], plan["source_end"]))
        self._live_background_native = plan["native_indices"]
        manual = len(plan["manual_onsets"])
        random = len(plan["overlay_indices"]) - manual
        self.live_count.setText(f"原片保留 {len(self._live_background_native)} · 手动 {manual} · 随机 {random}")
        self._sync_live_background_fields(self._live_background_view[1])
        self._sync_manual_onsets(live, plan)
        self._sync_overlay_manager(live)
        self._refresh_same_timeline()
        first, last = live["onset_min"], live["onset_max"]
        starts = ((plan["onset"] + delay) / self.info.fps
                  for delay in plan.get("render_overlay_offsets", plan["overlay_offsets"]).values())
        actual = [(seconds - first) / max(.001, last - first) for seconds in starts if first <= seconds <= last]
        self.live_density_editor.set_points(points, actual_onsets=actual)
        self.live_hint.hide()
        self.live_preview.setEnabled(True)
        self.live_preview.setToolTip("")

    def _live_context_segments(self, base, bounds):
        from studio_qt.widgets.video_velocity_timeline import TimelineSegment

        padding = round(self.info.fps * 20)
        first, last = max(0, bounds[0] - padding), min(self.info.frames, bounds[1] + padding)
        spans = [(row["start"], row["end"], "meteor") for row in self._live_rows
                 if row["overlay_eligible"] or row["index"] == base["index"]]
        spans += [(item.start, item.end, "buffer") for item in _intervals(self.data, self.info)
                  if item.kind == "buffer"]
        return tuple(TimelineSegment(start, end, 1., kind, start, end, end - start, False)
                     for start, end, kind in sorted(spans, key=lambda span: (span[2] != "buffer", span[0], span[1]))
                     if start < last and first < end)

    def _refresh_same_timeline(self):
        from studio_qt.live_video_review import timeline_activity

        with QSignalBlocker(self.live_timeline):
            self.live_timeline.setEnabled(self.info is not None)
            maximum = self.live_timeline.maximum()
            if self.info:
                self.live_timeline.fps = self.info.fps
                self.live_timeline.setRange(0, max(0, self.info.frames - 1))
            else:
                self.live_timeline.setRange(0, 0)
            if self._live_background_view:
                base, bounds = self._live_background_view
                self.live_timeline.set_plan(fps=self.info.fps, frames=self.info.frames,
                                            base=(base["start"], base["end"]),
                                            bounds=bounds,
                                            required_end=base["end"],
                                            context_segments=self._live_context_segments(base, bounds),
                                            mode="compare" if self._play_kind == "same" else "source")
            else:
                self.live_timeline.clear_plan()
                if maximum != self.live_timeline.maximum():
                    self.live_timeline.reset_view()
            self.live_timeline.set_activity(timeline_activity(self.data) if self.data else ())
            self._sync_same_playhead(self.timeline.value())

    def _sync_same_playhead(self, frame):
        if self.stage == 1:
            source = self._same_source_start + frame if self._play_kind == "same" else frame
            with QSignalBlocker(self.live_timeline):
                self.live_timeline.setValue(source)

    def _seek_same_display(self, frame):
        if not self.info:
            return
        source_start = self._same_source_start if self._play_kind == "same" else 0
        self.timeline.setValue(frame - source_start)
        self._sync_same_playhead(self.timeline.value())

    @staticmethod
    def _live_cache_identity(project):
        source = Path(project["video_path"]).resolve(strict=True)
        stat = source.stat()
        media = project.get("info") or {}
        geometry = tuple(media.get(field) for field in ("width", "height", "fps", "frames"))
        return source, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, geometry

    def _live_cache_for(self, project):
        # Keep one namespace for the current source. The core validates the
        # individual track, reference frames, and extraction evidence.
        identity = self._live_cache_identity(project)
        saved_identity, cache = self._live_cache
        if identity != saved_identity:
            cache = {}
            self._live_cache = (identity, cache)
        return cache

    def _live_export_cache(self, project):
        identity = self._live_cache_identity(project)
        saved_identity, cache = self._live_cache
        if identity != saved_identity:
            return {}
        # The core publishes new layer dictionaries only on successful completion.
        # Export can reuse the preview layers without changing its cache.
        return dict(cache)

    def _invalidate_live_prepare(self):
        """Discard a plan when its source, base, or settings change."""
        if self._live_cancel_event is not None:
            self._live_cancel_event.set()
            self.window_api.finish_progress(module=self, phase="准备同屏预览")
        self._live_cancel_event = None
        self._live_request_token += 1
        self._live_ready_batch = None
        self._live_preview_requested = False
        self._live_preview_from_start = False
        self._live_preview_resume_frame = None
        self._clear_same_track()
        if self._prepare_pending and self._scan_dialog is not None and self._operation is None:
            self._close_scan_dialog()
        self._prepare_pending = False
        self.live_progress.hide()
        if self._play_kind == "same":
            self._return_to_source()

    def _cancel_live_preview(self):
        if not self._prepare_pending or self._live_cancel_event is None:
            return
        self._live_cancel_event.set()
        if self._scan_dialog is not None:
            self._scan_dialog.cancelling()

    def _live_prepare_progress(self, token, percent, message):
        if (token == self._live_request_token and self._prepare_pending and
                self._live_cancel_event is not None and not self._live_cancel_event.is_set()):
            # Layer preparation occupies the first quarter of a full export.
            value = max(0, min(100, round(percent * 4)))
            if self._scan_dialog is not None:
                self._scan_dialog.update_progress(value, message)
            self.window_api.show_progress(message, value, 100, module=self, phase="准备同屏预览")

    def _current_same_presentation(self):
        presented = self.canvas.presented_frame
        if (self.stage == 1 and self._play_kind == "same" and presented is not None and
                presented[0] is self._same_preview and not self._prepare_pending):
            return presented
        return None

    def _cancel_same_track_press(self):
        self._same_hit_press = None

    def _clear_same_track(self):
        self._cancel_same_track_press()
        if self._same_track_marker is not None and self._same_track_marker.hit is not None:
            self._same_track_marker.set_hit(None)
        if self._same_hit_menu is not None:
            self._same_hit_menu.close()

    def _press_same_track(self, point, button, modifiers):
        if button not in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton) or modifiers:
            return
        presented = self._current_same_presentation()
        if presented is None:
            return
        self._clear_same_track()
        width, height = self.canvas.image_size
        at = self.canvas.widget_point(point)
        if not width or not height or not self.canvas.viewport_rect().contains(at):
            return
        preview, frame = presented
        rect = self.canvas.display_rect()
        tolerance = max(.002, min(.02, 6 / max(1., min(rect.width(), rect.height()))))
        hits = preview.hit_tracks(frame, point.x() / width, point.y() / height, tolerance=tolerance)
        if not hits:
            return
        self._pause_review()
        if self.timeline.value() != frame:
            self.timeline.setValue(frame)
        self._same_hit_press = presented, at, button, hits

    def _release_same_track(self, point, button, _modifiers):
        press = self._same_hit_press
        self._cancel_same_track_press()
        if press is None:
            return
        presented, initial, pressed_button, hits = press
        at = self.canvas.widget_point(point)
        if button != pressed_button or (at - initial).manhattanLength() >= 5:
            return
        if presented != self._current_same_presentation():
            return
        self._same_track_marker.set_hit(hits[0], point)
        remove = button == Qt.MouseButton.RightButton
        if remove or len(hits) > 1:
            self._show_same_track_menu(presented, hits, remove, point, self.canvas.mapToGlobal(at.toPoint()))

    def _show_same_track_menu(self, presented, hits, remove, point, position):
        menu = QMenu(self.canvas)
        menu.setObjectName("livePreviewMeteorMenu")
        actions = {}
        for hit in hits:
            caption = _preview_track_caption(hit)
            if remove and hit.kind == "overlay":
                action = menu.addAction(f"移出叠加 {caption}", lambda checked=False, index=hit.index:
                                        self._change_single_overlay(index, add=False, presentation=presented))
                action.setObjectName(f"liveRemoveOverlay-{hit.index}")
            elif remove:
                action = menu.addAction(f"{caption} · 已在原片中，不能移出")
                action.setEnabled(False)
            else:
                action = menu.addAction(f"查看 {caption}", lambda checked=False, target=hit:
                                        self._mark_same_track(presented, target, point))
            actions[action] = hit
        menu.hovered.connect(lambda action: self._mark_same_track(presented, actions[action], point))

        def closed():
            if self._same_hit_menu is menu:
                self._same_hit_menu = None
            menu.deleteLater()

        menu.aboutToHide.connect(closed)
        self._same_hit_menu = menu
        menu.popup(position)

    def _mark_same_track(self, presented, hit, point):
        if presented == self._current_same_presentation():
            self._same_track_marker.set_hit(hit, point)

    def _show_live_batch(self, batch):
        _, source, _, info, clips, suppressed, timing, _, _ = batch
        from video_same_screen_preview import SameScreenPreview

        self._clear_same_track()
        continuing = self._play_kind == "same" and self._same_preview is not None
        frame = 0 if self._live_preview_from_start else self.timeline.value() if continuing else self._saved_cursor("same")
        playing = self._live_preview_from_start or (self._timer.isActive() if continuing else not self._resume_same_paused)
        if self._live_preview_resume_frame is not None:
            frame, playing = self._live_preview_resume_frame, False
        self._live_preview_resume_frame = None
        self._live_preview_from_start = False
        self._resume_same_paused = False
        self._same_timer.stop()
        if self._same_preview is not None:
            self._same_preview.close()
        self._serial += 1
        self._play_kind = "same"
        self.live_timeline.set_preview_mode(True)
        self._same_source_start = timing["source_start"]
        self._same_preview = SameScreenPreview(
            None, clips, info, False, Path(source), clips[0].start_frame, suppressed,
            overlay_offsets=timing.get("render_overlay_offsets", timing["overlay_offsets"]),
            base_source_bounds=(timing["source_start"], timing["source_end"]),
            composite_at_source_resolution=True, track_hits=True)
        self.canvas.set_candidates([])
        self._set_timeline(min(frame, self._same_preview.total - 1))
        if playing and not self._timer.isActive():
            self._timer.start(max(15, round(1000 / info.fps)))
        elif not playing:
            self._timer.stop()
        self._update_play_caption()

    def _live_job_is_current(self, token, source, state):
        return (token == self._live_request_token and source == self.current and self.stage == 1 and
                self.data is not None and state["live"] == self.data["live"] and
                state["scan"] == self.data["scan"])

    def _play_live_preview(self):
        self._resume_same_paused = False
        self._live_preview_from_start = True
        self._preview_live_same_screen()

    def _preview_live_same_screen(self, *, resume_frame=None):
        if self.stage != 1 or not self.info or self._operation is not None:
            return
        if self._prepare_pending:
            return
        if self._live_ready_batch is not None:
            self._live_preview_resume_frame = resume_frame
            self._live_preview_requested = True
            self._clip_preview_active = False
            self._show_live_batch(self._live_ready_batch)
            return
        from video_live_same_screen import prepare_live_same_screen, live_same_screen_timing

        state, source = deepcopy(self.data), self.current
        try:
            project, indices, base, options, _ = self._live_request(state)
            cache = self._live_cache_for(project)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.window_api.show_error(f"无法预览实拍同屏：{exc}", module=self)
            return
        self._return_to_source()
        self._live_preview_resume_frame = resume_frame
        self._live_request_token += 1
        token = self._live_request_token
        cancel_event = Event()
        self._live_cancel_event = cancel_event
        self._live_preview_requested = True
        self._prepare_pending = True
        self.live_progress.setText("正在生成同屏预览")
        self.live_progress.show()
        self._show_scan_dialog("生成同屏预览", "liveVideoPreview", cancel_text="取消生成预览",
                               cancelling_text="正在取消，等待预览生成停止…")
        self._refresh()
        self.window_api.show_progress("正在生成实拍同屏预览", 0, 100,
                                      module=self, phase="准备同屏预览")

        def update(percent, message):
            self.livePrepareProgress.emit(token, percent, message)

        def work():
            info, clips, _, suppressed = prepare_live_same_screen(
                project, indices, base, layer_cache=cache, cancel_event=cancel_event,
                progress=update, preview_track_hits=True, **options)
            timing = live_same_screen_timing(project, indices, base, info, **options)
            total = len(timing["overlay_indices"])
            return token, source, state, info, clips, suppressed, timing, total, total

        self._run(("live", token), work)

    def _select_stage(self, stage):
        if self.stage == stage or not self.source_ready() or self._operation is not None or self.has_modal_scan():
            self.stages.button(self.stage).setChecked(True)
            return
        scrollbar = self.inspector.verticalScrollBar()
        if self.stage == 2 or stage == 2:
            interval = self._selected_interval()
            if interval is not None and interval.kind == "nonmeteor":
                self._selected_interval_frame = None
            self._explicit_gap_curve = None
        self._inspector_scroll[self.stage] = scrollbar.value()
        if self.data:
            cursors = self.data.setdefault("video_cursors", {})
            cursors[f"mode_{self.stage}"] = self._play_kind
            cursors[self._cursor_key(self._play_kind)] = self.timeline.value()
        if self._prepare_pending:
            self._invalidate_live_prepare()
        self._stop_playback()
        self._clip_preview_active = False
        self._live_preview_requested = False
        self._play_kind = "source"
        self.stage = stage
        self.stage_pages.setCurrentIndex(stage)
        self.stage_pages.updateGeometry()
        if self.info:
            self._set_timeline(self._saved_cursor("source"))
        self._refresh()
        previous = (self.data or {}).get("video_cursors", {}).get(f"mode_{stage}")
        if self.info and stage == 2 and previous == "retime":
            self._set_play_mode(1)
        elif self.info and stage == 1 and previous == "same" and self.live_preview.isEnabled():
            self._resume_same_paused = True
            self._preview_live_same_screen()
        self._overlay(self._source_frame)
        self._show_workflow_status()
        self.window_api.changed()
        QTimer.singleShot(0, lambda: scrollbar.setValue(self._inspector_scroll.get(stage, 0)) if stage == self.stage else None)

    def _review_enabled(self):
        return True

    def select_photo(self, path, *, candidate_number=None):
        self._explicit_gap_curve = None
        if path in self._clip_cards:
            self._play_clip_card(path, candidate_number=candidate_number)
            return
        if path == self.current:
            if self._clip_preview_active:
                self._show_original_video()
            return
        self._invalidate_live_prepare()
        self._filmstrip_focus = path
        self._review_navigation = ("", ())
        self._clip_preview_active = False
        self._selected_clips = ()
        self._selected_interval_frame = None
        self._position_key = None
        super().select_photo(path)
        if self.data and 0 <= self._active() < len(self._rows()):
            self._selected_interval_frame = self._rows()[self._active()]["frame"]

    def _show_original_video(self):
        self._return_to_source()
        self.canvas.set_candidates([])
        self._refresh()
        self.window_api.show_status("已返回原视频，可播放完整原片", module=self)

    def _return_to_source(self):
        previous = self._play_kind
        self._live_preview_requested = False
        self._clip_preview_active = False
        self._stop_playback()
        self._play_kind = "source"
        self.live_timeline.set_preview_mode(False)
        if previous != "source" and self.info:
            self._serial += 1
            self._set_timeline(self._saved_cursor("source"))
        self._update_play_caption()

    def _card_trajectory_rows(self, members, *, frame=None, include_excluded=False):
        rows = self._rows()
        grouped = {}
        for member in members:
            row = rows[member]
            if len(members) > 1 and (row.get("decision") == "exclude" and not include_excluded and
                                    member not in self._review_loop_members or
                                    row.get("source_bridge_duplicate_of") is not None and
                                    row.get("decision", "auto") == "auto" and not row.get("accepted")):
                continue
            if frame is not None and not row["frame"] <= frame <= row.get("last_frame", row["frame"]):
                continue
            if not row.get("lines"):
                continue
            identity = self._review_trajectory_ids.get(member, ("row", member))
            grouped.setdefault(identity, []).append(member)
        return tuple(grouped.values())

    @staticmethod
    def _trajectory_outline(segments, width, height, nearby):
        lines = [((a * width, b * height), (c * width, d * height)) for a, b, c, d in segments]
        first, last = max(lines, key=lambda line: hypot(line[1][0] - line[0][0], line[1][1] - line[0][1]))
        length = hypot(last[0] - first[0], last[1] - first[1])
        if length < 1:
            return ()
        ux, uy = (last[0] - first[0]) / length, (last[1] - first[1]) / length
        points = [(x - first[0], y - first[1]) for line in lines for x, y in line]
        along = [x * ux + y * uy for x, y in points]
        across = [-x * uy + y * ux for x, y in points]
        margin = max(4, min(width, height) * (.009 if nearby else .018))
        along_min, along_max = min(along) - margin, max(along) + margin
        cross_min, cross_max = min(across) - margin, max(across) + margin
        corners = ((along_min, cross_min), (along_max, cross_min),
                   (along_max, cross_max), (along_min, cross_max), (along_min, cross_min))
        return tuple((max(0., min(width, first[0] + s * ux - t * uy)),
                      max(0., min(height, first[1] + s * uy + t * ux))) for s, t in corners)

    def _overlay(self, index):
        if not self.data or not self.data["locator"] or not self.info:
            self.canvas.set_candidates([])
            return
        active = self._active()
        if not 0 <= active < len(self._rows()) or self._play_kind == "same":
            self.canvas.set_candidates([])
            return
        width, height = self.info.width, self.info.height
        group = self._group_by_candidate.get(active)
        members = group["members"] if group else (active,)
        tracks = self._card_trajectory_rows(members, frame=index)
        rows = self._rows()
        context = self._review_context()
        guides = []
        for track in tracks:
            segments = [line[:4] for member in track for line in rows[member].get("lines", ()) if len(line) >= 4]
            if not segments:
                continue
            corners = self._trajectory_outline(segments, width, height, len(tracks) > 1)
            states = {self._review_state(rows[member], context) for member in track}
            style = ("focused_meteor" if active in track and len(tracks) > 1 else "meteor") if 2 in states else (
                "exclude" if states == {3} else "pending")
            guides.extend({"points": (a, b), "state": style} for a, b in zip(corners, corners[1:]))
        self.canvas.set_candidates(guides, direct=True)

    def _review_context(self):
        from video_live_same_screen import manual_candidate_spans

        return manual_candidate_spans(self.data["scan"].get("manual_ranges")) if self.data else []

    def _review_state(self, item, context=None):
        from video_live_same_screen import candidate_is_retained

        if item.get("decision") == "exclude":
            return 3
        spans = self._review_context() if context is None else context
        return 2 if candidate_is_retained(item, spans) else 1

    def _group_caption(self, group):
        if len(group["members"]) > 1:
            return f"{len(group['members'])} 条 · {group['accepted']} 入选"
        row = self._rows()[group["representative_index"]]
        if row.get("decision") == "edited" and group["accepted"]:
            return "已调边界"
        return ("入选" if group["accepted"] else "排除" if group["excluded"] else
                "待复核" if self._review_state(row) == 1 else "干扰")

    def _refresh_candidates(self):
        from video_metrics import resolved_trajectory_ids

        fps = self.info.fps if self.info else 25.
        width, height = (self.info.width, self.info.height) if self.info else (960, 540)
        self._review_trajectory_ids = resolved_trajectory_ids(self._rows(), width, height)
        scope = self.candidate_filter.checkedId()
        self._review_groups = review_groups(self.data, fps, scope) if self.data else []
        self._group_by_candidate = {member: group for group in self._review_groups for member in group["members"]}
        shown = sum(len(group["members"]) for group in self._review_groups)
        self.candidate_count.setText(f"{shown} 条候选" +
                                     (f" · {len(self._review_groups)} 组" if len(self._review_groups) != shown else ""))

    @staticmethod
    def _group_color(group):
        if group["accepted"]:
            return "#62b88a"
        if group["excluded"] == len(group["members"]):
            return "#b39093"
        return "#c7a368"

    def _mark_timeline(self):
        from studio_qt.live_video_review import timeline_activity
        from studio_qt.widgets.video_velocity_timeline import TimelineSegment
        from video_intervals import interval_output_frames

        self.timeline.marks = [] if not self.info or self.stage == 1 else [
            (self._timeline_frame(group["start"]), self._timeline_frame(group["end"] - 1),
             self._group_color(group), group["representative_index"], self._active() in group["members"])
            for group in self._review_groups]
        mode = "retime" if self._play_kind == "retime" else "source"
        self._timeline_intervals = tuple(_intervals(self.data, self.info)) if self.info and self.stage != 1 else ()
        segments = []
        selected = None
        output_start = 0
        for index, item in enumerate(self._timeline_intervals):
            frames = interval_output_frames(item, self.info.fps, self.data["transition"] / 10,
                                            self.data.get("transition_curve", "smooth"))
            output_end = output_start + frames
            start, end = (output_start, output_end) if mode == "retime" else (item.start, item.end)
            editable = item.kind == "meteor"
            if item.kind == "buffer":
                left = index > 0 and self._timeline_intervals[index - 1].kind != "meteor"
                right = index + 1 < len(self._timeline_intervals) and self._timeline_intervals[index + 1].kind != "meteor"
                editable = (left, right)
            segments.append(TimelineSegment(start, end, item.peak, item.kind, item.start, item.end, frames, editable))
            if self._selected_interval_frame is not None and item.start <= self._selected_interval_frame < item.end:
                selected = index
            output_start = output_end
        self._selected_segment = selected
        self.timeline.set_segments(segments, mode=mode, selected=selected)
        self.timeline.set_activity(timeline_activity(self.data) if self.data else (),
                                   mapper=self._timeline_frame if mode == "retime" else None)

    def _candidate_filter_changed(self):
        if self.data:
            self.data["candidate_filter"] = self.candidate_filter.checkedId()
            self._refresh()
            if self._active() not in self._group_by_candidate:
                self.data["active"] = -1
                self._update_selection_controls()
                self._overlay(self._source_frame)
            self.window_api.changed()

    def _set_candidate_sort(self, _):
        if self.data:
            key = self.candidate_sort.currentData()
            self.data.update(candidate_sort=key, candidate_descending=key != "time")
            self._refresh()
            self.window_api.changed()

    def _toggle_sort_order(self):
        if self.data:
            sort, descending = restore_sort_preference(self.data.get("candidate_sort"),
                                                       self.data.get("candidate_descending"))
            self.data.update(candidate_sort=sort, candidate_descending=not descending)
            self._refresh()
            self.window_api.changed()

    def _select_candidate(self, index, *, locate=True):
        if self._binding or not self.info or not 0 <= index < len(self._rows()):
            return
        self._clear_review_loop()
        self._pause_review()
        self._explicit_gap_curve = None
        self.data["active"] = index
        row = self._rows()[index]
        self._selected_interval_frame = row["frame"]
        group = self._group_by_candidate.get(index)
        self._filmstrip_focus = (f"meteor-clip:{self.current}:{group['representative_index']}"
                                if group else self.current)
        self._selected_clips = ((self._filmstrip_focus,) if group and self._card_is_selectable(group) else ())
        if locate:
            self.timeline.setValue(self._timeline_frame(row.get("thumbnail_frame", row["frame"])))
        self._overlay(self._source_frame)
        self._update_selection_controls()
        self._mark_timeline()
        self.refresh_filmstrip()
        self._remember_review_focus()
        self.window_api.remember_view()

    def _review_candidate(self, index):
        group = self._group_by_candidate.get(index)
        if not group or not self.info or self.stage == 1:
            return
        if self._play_kind == "retime" and not group["accepted"]:
            self._set_play_mode(0)
        self._select_candidate(index, locate=False)
        self._start_review_loop(self._filmstrip_focus)

    def _start_review_loop(self, key, members=(), *, play=True, locate=None):
        self._review_loop_key = key
        self._review_loop_members = tuple(members)
        self._clip_preview_active = True
        self._sync_review_loop()
        if self._review_loop_range is not None:
            lead, stop = self._review_loop_range
            self.timeline.setValue(lead if locate is None else min(stop, max(lead, self._timeline_frame(locate))))
            if play and stop > lead:
                self._timer.start(max(15, round(1000 / self.info.fps)))
        self._update_play_caption()

    def _sync_review_loop(self):
        if not self._review_loop_key:
            return
        card = self._clip_cards.get(self._review_loop_key)
        if card is None or self.stage == 1 or not self.info:
            self._clear_review_loop()
            self._pause_review()
            return
        start, end = card["start"], card["end"]
        if self._review_loop_members:
            from video_live_same_screen import retained_candidate_span

            context = self._review_context()
            rows = [self._rows()[index] for index in self._review_loop_members if index in card["members"]]
            bounds = [retained_candidate_span(row, context) or (row["frame"], row.get("last_frame", row["frame"]) + 1)
                      for row in rows]
            if bounds:
                start, end = min(left for left, _ in bounds), max(right for _, right in bounds)
        pad = round((.25 if card["index"] < 0 else self.data["transition"] / 10) * self.info.fps)
        neighbors = self._review_groups
        before = max((row["end"] for row in neighbors if row["end"] <= start), default=0)
        after = min((row["start"] - 1 for row in neighbors if row["start"] >= end),
                    default=self.info.frames - 1)
        lead, stop = max(before, start - pad), min(after, end - 1 + pad)
        self._review_loop_range = self._timeline_frame(lead), self._timeline_frame(stop)
        if not self._review_loop_range[0] <= self.timeline.value() <= self._review_loop_range[1]:
            self.timeline.setValue(self._review_loop_range[0])

    def _clear_review_loop(self):
        self._review_loop_key = ""
        self._review_loop_range = None
        self._review_loop_members = ()

    def _stop_playback(self):
        self._clear_same_track()
        self._clear_review_loop()
        if hasattr(self, "_manual_track_gesture"):
            self._cancel_manual_track()
        super()._stop_playback()

    def _toggle_play(self):
        bounds = self._review_loop_range
        if bounds is None or self._timer.isActive():
            super()._toggle_play()
            return
        lead, stop = bounds
        if not lead <= self.timeline.value() < stop:
            self.timeline.setValue(lead)
        if lead < stop:
            self._timer.start(max(15, round(1000 / self.info.fps)))
        self._update_play_caption()

    def _tick(self):
        if self._review_loop_range is None:
            super()._tick()
            return
        if not self._frame_pending and not self._same_timer.isActive():
            lead, stop = self._review_loop_range
            frame = self.timeline.value()
            self.timeline.setValue(frame + 1 if lead <= frame < stop else lead)

    def _pick_group_member(self, item, _column):
        self._locate_review_member(item.data(0, Qt.ItemDataRole.UserRole))

    def _locate_review_member(self, members, *, play=True):
        index = members[0]
        candidate = self._rows()[index]
        self._select_candidate(index, locate=False)
        self._start_review_loop(self._filmstrip_focus, members, play=play,
                                locate=candidate.get("thumbnail_frame", candidate["frame"]))
        self._overlay(self._source_frame)

    @history_edit(lambda module, keep, **options: module._judgment_caption(keep, **options),
                  label_from_args=True, scope="clip")
    def _judge(self, keep, *, individual=False, members=()):
        index = members[0] if members else self._active()
        if self._operation or not self.info or not 0 <= index < len(self._rows()):
            return
        if individual:
            groups = [tuple(members) or (index,)]
        else:
            groups = [tuple(member for member in self._clip_cards[key]["members"]
                            if self._rows()[member].get("decision") != "exclude")
                      for key in self.selected_clip_keys()]
            groups = [members for members in groups if members]
            if not groups:
                group = self._group_by_candidate.get(index)
                groups = [group["members"] if group else (index,)]
        if not self._confirm_clip_batch(len(groups), "入选流星片段" if keep else "调整排除状态",
                                       selected_count=1 if individual else len(self._selected_clips)):
            return
        self._checkpoint()
        previously_excluded = {member for members in groups for member in members
                               if self._rows()[member].get("decision") == "exclude"}
        for members in groups:
            self._judge_members(members, keep)
            for member in members:
                row = self._rows()[member]
                if row.get("decision") != "exclude":
                    row.pop("review_excluded_scope", None)
                elif member not in previously_excluded:
                    row["review_excluded_scope"] = self.candidate_filter.checkedId()
        was_playing = self._timer.isActive()
        group = self._group_by_candidate.get(index) if individual and not keep and self._active() in groups[0] else None
        self._after_review_edit()
        if group and self._rows()[self._active()].get("decision") == "exclude":
            context = self._review_context()
            alternate = next((tuple(track) for track in self._card_trajectory_rows(group["members"])
                              if any(self._review_state(self._rows()[member], context) == 2 for member in track)), None)
            if alternate:
                self._locate_review_member(alternate, play=was_playing)

    def _judge_members(self, members, keep):
        from video_workflow import apply_group_candidate_decision, set_candidate_decision

        focus = self.candidate_filter.checkedId() == 4
        if len(members) > 1:
            apply_group_candidate_decision(self._rows(), members, keep, [], focus)
        else:
            row = self._rows()[members[0]]
            parent_snapshot = row.pop("group_excluded_restore", None)
            if keep:
                set_candidate_decision(row, True)
                row.pop("focus_after_exclude", None)
            elif row.get("decision") == "exclude":
                prior = row.pop("excluded_restore", None) or parent_snapshot or {}
                previous = prior.get("excluded_restore")
                for key in ("decision", "accepted", "reason", "focus_after_exclude"):
                    row.pop(key, None)
                row.update({key: prior[key] for key in ("decision", "accepted", "reason", "focus_after_exclude")
                            if key in prior})
                row.setdefault("decision", "auto")
                row.setdefault("accepted", False)
                if previous:
                    row["excluded_restore"] = previous
            else:
                row["excluded_restore"] = {key: row[key] for key in
                                           ("decision", "accepted", "reason", "focus_after_exclude") if key in row}
                set_candidate_decision(row, False)
                row["focus_after_exclude"] = focus

    def _judgment_caption(self, keep, *, individual=False, members=()):
        if keep:
            return "确认实拍流星"
        index = members[0] if members else self._active()
        rows = self._rows()
        group = self._group_by_candidate.get(index)
        members = members or ((index,) if individual or not group else group["members"])
        if (0 <= index < len(rows) and all(rows[item].get("decision") == "exclude" and
                                          (len(members) == 1 or "group_excluded_restore" in rows[item])
                                          for item in members)):
            return "恢复实拍候选原判断"
        return "排除实拍流星"

    def _after_review_edit(self):
        resume_loop = self._review_loop_range is not None and self._timer.isActive()
        self._pause_review()
        if self.stage == 1:
            self._invalidate_live_prepare()
        self._position_key = None
        if self.info and self._play_kind == "retime":
            source_frame = self._source_frame
            self._positions = self._mapping()
            self._set_timeline(self._timeline_frame(source_frame))
        self._refresh()
        if self.stage != 1 and self.data and self.data.get("live", {}).get("base_index") is not None:
            self._refresh_live_tracks(bind=False)
        self._overlay(self._source_frame)
        if resume_loop and self._review_loop_range and not self._operation and not self._ground_dialog:
            self._toggle_play()
        self.window_api.changed()

    def _mapping(self):
        from video_intervals import source_positions

        if not self.info or not self.data:
            return ()
        key = (id(self.data), self.current, self.info.frames, self.info.fps)
        if key != self._position_key:
            self._render_positions = source_positions(_intervals(self.data, self.info), self.info.frames,
                                                      self.info.fps, self.data["transition"] / 10,
                                                      self.data.get("transition_curve", "smooth"))
            self._position_key = key
        return self._render_positions

    def _set_play_mode(self, index):
        if not self.info or self.stage != 2:
            return
        source = self._source_frame
        if index == 0:
            self._return_to_source()
        elif self._play_kind != "retime":
            self._clear_review_loop()
            self._pause_review()
            self._clip_preview_active = False
            self._positions = self._mapping()
            self._play_kind = "retime"
            self._set_timeline(self._saved_cursor("retime", self._timeline_frame(source)))
        self._update_play_caption()
        self._refresh()
        self.window_api.remember_view()

    def _toggle_preview_mode(self):
        if self._play_kind != "source":
            self._show_original_video()
        elif self.stage == 1:
            self._resume_same_paused = False
            self._preview_live_same_screen()
        else:
            self._set_play_mode(1)

    def _cursor_key(self, kind):
        return f"source_{self.stage}" if kind == "source" else kind

    def _saved_cursor(self, kind, default=None):
        if self.data is None:
            return 0
        if default is None:
            if kind == "source" and self.stage != 1:
                default = self.data.get("video_cursors", {}).get("source_0", self.data.get("frame", 0))
            else:
                default = 0
        return int(self.data.get("video_cursors", {}).get(self._cursor_key(kind), default))

    def _initial_source_frame(self):
        return self._saved_cursor("source")

    def _seek(self, frame):
        if self._play_kind == "same" and self.canvas.presented_frame != (self._same_preview, frame):
            self._clear_same_track()
        original = (self.data or {}).get("frame", 0)
        super()._seek(frame)
        if self.info:
            if self.stage != 0 or self._clip_preview_active:
                self.data["frame"] = original
            if not self._clip_preview_active:
                self.data.setdefault("video_cursors", {})[self._cursor_key(self._play_kind)] = frame
            self._update_dual_time(frame)
            self._sync_same_playhead(frame)

    def _pause_review(self):
        if self._review_loop_range is None:
            self._clip_preview_active = False
        super()._pause_review()

    def _update_dual_time(self, frame):
        fps = self.info.fps
        source = self._same_source_start + frame if self._play_kind == "same" else self._source_frame
        self.source_time.setText(f"原片  {_time(source, fps)} / {_time(self.info.frames, fps)}")
        if self.stage != 1:
            positions = self._mapping()
            total = len(positions)
            position = frame if self._play_kind == "retime" else min(max(0, total - 1), bisect_left(positions, source))
            caption = f"成片  {_time(position, fps)} / {_time(total, fps)}"
        elif self._play_kind == "same":
            caption = f"同屏  {_time(frame, fps)} / {_time(self._same_preview.total, fps)}"
        elif self._same_plan:
            _, plan = self._same_plan
            total = plan["output_frames"]
            position = min(total, max(0, source - plan["source_start"]))
            caption = f"同屏  {_time(position, fps)} / {_time(total, fps)}"
        else:
            caption = "同屏  — / —"
        self.output_time.setText(caption)
        self.preview_times.adjustSize()
        self.preview_times.raise_()

    def _step_frame(self, step):
        if self.info:
            self._pause_review()
            self.timeline.setValue(self.timeline.value() + step)
            self.window_api.remember_view()

    def _go_to_time(self):
        if self.info:
            caption = "成片位置（秒）" if self._play_kind != "source" else "原片位置（秒）"
            maximum = self.timeline.maximum() / self.info.fps
            seconds, ok = QInputDialog.getDouble(self, "跳至指定时间", caption,
                                                self.timeline.value() / self.info.fps, 0, maximum, 3)
            if ok:
                self._clear_review_loop()
                self._pause_review()
                self.timeline.setValue(round(seconds * self.info.fps))
                self.window_api.remember_view()

    def _remember_review_focus(self):
        if self._filmstrip_focus in self._clip_cards:
            self._review_navigation = self._filmstrip_focus, tuple(self._clip_cards)

    def _step_candidate(self, step):
        if not self._clip_cards or not self.info or self._play_kind == "same":
            return False
        keys = tuple(self._clip_cards)
        anchor, previous_order = self._review_navigation
        current = self._filmstrip_focus if self._filmstrip_focus in self._clip_cards else anchor
        if current in self._clip_cards:
            target = keys[min(len(keys) - 1, max(0, keys.index(current) + step))]
        elif anchor in previous_order:
            index = previous_order.index(anchor)
            neighbors = previous_order[index + 1:] if step > 0 else previous_order[:index][::-1]
            target = next((key for key in neighbors if key in self._clip_cards), None)
            if target is None:
                target = keys[min(len(keys) - 1, max(0, index - (step < 0)))]
        else:
            active = self._group_by_candidate.get(self._active())
            current = f"meteor-clip:{self.current}:{active['representative_index']}" if active else ""
            position = keys.index(current) + step if current in self._clip_cards else (0 if step > 0 else len(keys) - 1)
            target = keys[min(len(keys) - 1, max(0, position))]
        if target == current:
            return True
        self._play_clip_card(target)
        if self._filmstrip_focus in self.selected_clip_keys() and self.window_api.current_module == self.module_id:
            self.window_api.filmstrip.center_edge_selection(self._filmstrip_focus)
        return True

    def _display_boundary_to_source(self, frame):
        if self._play_kind != "retime":
            return frame
        if frame >= len(self._positions):
            return self.info.frames
        return self._source_frame_at(max(0, frame))

    def _select_timeline_segment(self, index):
        if self.stage == 1 or not 0 <= index < len(self._timeline_intervals):
            return
        self._clear_review_loop()
        self._pause_review()
        item = self._timeline_intervals[index]
        self._explicit_gap_curve = ((self.current, interval_identity(item))
                                    if self.stage == 2 and item.kind == "nonmeteor" else None)
        self._selected_interval_frame = item.start
        group = next((group for group in self._review_groups if item.kind == "meteor" and
                      group["start"] < item.end and item.start < group["end"]), None)
        if group:
            self._select_candidate(group["representative_index"], locate=False)
            return
        self.data["active"] = -1
        self._selected_clips = ()
        self._filmstrip_focus = ""
        self._refresh()
        self._overlay(self._source_frame)

    def _timeline_segment_menu(self, index, position):
        if self.stage == 1 or self._operation or not 0 <= index < len(self._timeline_intervals):
            return
        item = self._timeline_intervals[index]
        menu = QMenu(self)
        if item.kind == "nonmeteor":
            action = menu.addAction("编辑速度曲线", lambda: self._edit_timeline_curve(interval_identity(item)))
            action.setObjectName("editNonmeteorSpeedCurve")
        else:
            menu.addAction("输入区间速度…", lambda: self._ask_timeline_speed(item))
        if item.kind == "meteor":
            related = any(self._clip_cards[key]["start"] < item.end and item.start < self._clip_cards[key]["end"]
                          for key in self._selected_clips if key in self._clip_cards)
            keys = self._selected_clips if related and len(self._selected_clips) > 1 else ((item.start, item.end),)
            self._add_clip_export_action(menu, keys)
        if item.kind == "nonmeteor":
            frame = self._display_boundary_to_source(self.timeline._frame(self.timeline.mapFromGlobal(position).x()))
            menu.addAction("添加流星", lambda: self._add_timeline_range(frame, frame + round(self.info.fps)))
        menu.exec(position)

    def _edit_timeline_curve(self, identity):
        if self.stage == 0:
            self._select_stage(2)
        if self.stage != 2:
            return
        index = next((index for index, item in enumerate(self._timeline_intervals)
                      if interval_identity(item) == identity), None)
        if index is None:
            return
        self._select_timeline_segment(index)
        self._interval_settings_section.setChecked(True)

        def reveal():
            if self.stage == 2 and self.speed_curve.isVisible():
                self.inspector.ensureWidgetVisible(self.speed_curve)
                self.speed_curve.begin_edit()

        QTimer.singleShot(0, reveal)

    def _nonmeteor_intervals(self):
        return [item for item in _intervals(self.data, self.info) if item.kind == "nonmeteor"] if self.info else []

    def _single_gap_curve(self, selection=None):
        if self.stage != 2 or self._explicit_gap_curve is None:
            return None
        item = selection if selection is not None else self._selected_interval()
        if item is not None and self._explicit_gap_curve == (self.current, interval_identity(item)):
            return item
        return None

    def _return_to_unified_gap_curve(self):
        if self._single_gap_curve() is None:
            return
        self._explicit_gap_curve = None
        self._selected_interval_frame = None
        self._refresh()

    def _unified_gap_points(self, gaps):
        points = self.data.get("nonmeteor_curve")
        return normalize_speed_curve(points) if points is not None else default_shared_nonmeteor_curve(self.data, self.info, gaps)

    def _sync_gap_curve(self, selection, busy):
        target = self._single_gap_curve(selection)
        ready = not busy and not self._prepare_pending and self._ground_dialog is None
        self.speed_curve.setEnabled(ready)
        self.return_to_unified_gap_curve.setVisible(target is not None)
        self.return_to_unified_gap_curve.setEnabled(ready)
        self.apply_all_gap_curves.setVisible(target is not None)
        if target is not None:
            fps = self.info.fps
            self.gap_curve_caption.setText(f"单段曲线 · 原片 {_time(target.start, fps)} – {_time(target.end, fps)}")
            settings = interval_parameters(self.data, self.info, target)
            self.speed_curve.set_curve(settings["curve"], (target.end - target.start) / fps,
                                       default_points=settings["default_curve"])
            self.speed_curve.reset.setEnabled(ready)
            self.speed_curve.reset.setToolTip("恢复当前区间继承的速度曲线。")
            changed = bool(shared_nonmeteor_curve_updates(self.data, self.speed_curve.points))
            self.apply_all_gap_curves.setEnabled(ready and changed)
            self.apply_all_gap_curves.setToolTip("将这条曲线应用到当前视频的所有非流星段。" if changed else
                                                "当前视频的非流星段已统一使用这条曲线。")
            return
        self._explicit_gap_curve = None
        gaps = self._nonmeteor_intervals()
        if not gaps:
            self.gap_curve_caption.setText("当前没有非流星段")
            self.speed_curve.clear_curve()
            return
        self.gap_curve_caption.setText("统一曲线 · 当前视频所有非流星段")
        self.speed_curve.set_curve(self._unified_gap_points(gaps), None)
        self.speed_curve.reset.setEnabled(ready and bool(shared_nonmeteor_curve_updates(self.data, None)))
        self.speed_curve.reset.setToolTip("恢复当前视频的默认速度和过渡，清除非流星段的单段设置。")

    def _set_gap_curve(self, points):
        if self.stage != 2:
            return
        if self._single_gap_curve() is not None:
            self._set_retime_parameters({"curve": points}, caption="调整非流星段速度曲线")
        else:
            self._apply_shared_gap_curve(points)

    def _apply_all_gap_curves(self):
        if self._single_gap_curve() is not None:
            self._apply_shared_gap_curve(self.speed_curve.points)

    @history_edit("应用到所有非流星段", scope="clip")
    def _apply_shared_gap_curve(self, points):
        if (self.stage != 2 or not self.source_ready() or self._binding or self._operation or
                self._prepare_pending or self._ground_dialog is not None):
            return
        state = self.data
        updates = shared_nonmeteor_curve_updates(state, points)
        if not updates:
            return
        total, changed, overridden = shared_nonmeteor_curve_counts(state, self.info, points)
        if not total:
            return
        caption = "恢复默认曲线" if points is None else "应用到所有非流星段"
        result = "新增或拆分的非流星段也会继承视频默认速度。" if points is None else "新增或拆分的非流星段也会继承这条曲线。"
        dialog = QMessageBox(QMessageBox.Icon.Question, caption,
                             f"当前视频共有 {total} 个非流星段。本次更新 {changed} 个区间，"
                             f"覆盖其中 {overridden} 个已有单段设置。\n{result}",
                             parent=self)
        dialog.setObjectName("applyAllNonmeteorCurvesDialog")
        apply = dialog.addButton(caption, QMessageBox.ButtonRole.AcceptRole)
        apply.setObjectName("confirmApplyAllNonmeteorCurves")
        cancel = dialog.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(cancel)
        dialog.setEscapeButton(cancel)
        dialog.exec()
        if state is not self.data:
            return
        if dialog.clickedButton() is not apply:
            self._update_selection_controls()
            return
        self._checkpoint()
        state.update(updates)
        self._remember_export_setup("retime")
        self._after_review_edit()
        message = f"已恢复 {total} 个非流星段的默认速度" if points is None else f"已统一 {total} 个非流星段的速度曲线"
        self.window_api.show_status(message, module=self)

    @staticmethod
    def _speed_limits(item):
        return (.25, 1.)

    def _parse_segment_speed(self, item, value):
        low, high = self._speed_limits(item)
        try:
            speed = float(value)
        except ValueError:
            speed = None
        if speed is None or not low <= speed <= high:
            self.window_api.show_status(f"请输入 {low:g} 至 {high:g} 之间的速度，例如 {item.peak:g}", module=self)
            return None
        return speed

    def _ask_timeline_speed(self, item):
        low, high = self._speed_limits(item)
        value, accepted = QInputDialog.getText(self, "设置区间速度", f"速度（{low:g} 至 {high:g}）",
                                               text=f"{item.peak:g}")
        if accepted and (peak := self._parse_segment_speed(item, value)) is not None:
            if item not in self._selected_meteor_intervals():
                self._select_timeline_segment(self._timeline_intervals.index(item))
            self._set_local_speed(peak)

    def _commit_speed_editor(self):
        item = self._selected_interval()
        value = self.segment_speed.text().strip()
        if self._binding or not item or value == self._displayed_speed:
            return
        self._displayed_speed = value
        speed = self._parse_segment_speed(item, value)
        if speed is not None:
            self._set_local_speed(speed)
        self._update_selection_controls()

    def _selected_interval(self):
        if not self.info:
            return None
        selected = self._selected_meteor_intervals()
        if selected:
            return next((item for item in selected if self._selected_interval_frame is not None and
                         item.start <= self._selected_interval_frame < item.end), selected[0])
        if self._selected_interval_frame is None:
            return None
        if self._active() >= 0 and self._review_state(self._rows()[self._active()]) != 2:
            return None
        return next((item for item in _intervals(self.data, self.info)
                     if item.start <= self._selected_interval_frame < item.end), None)

    def _selected_meteor_intervals(self):
        from video_live_same_screen import retained_candidate_span

        keys = self.selected_clip_keys()
        if not self.info or not keys:
            return []
        context = self._review_context()
        rows = self._rows()
        ranges = []
        for key in keys:
            card = self._clip_cards[key]
            if not card["members"]:
                ranges.append((card["start"], card["end"]))
            else:
                ranges.extend(span for index in card["members"] if (span := retained_candidate_span(rows[index], context)))
        return [item for item in _intervals(self.data, self.info) if item.kind == "meteor" and
                any(start < item.end and item.start < end for start, end in ranges)]

    def _confirm_clip_batch(self, count, description, *, selected_count=0):
        selected_count = max(count, selected_count)
        if selected_count <= 1:
            return True
        dialog = QMessageBox(QMessageBox.Icon.Question, "应用到多个流星片段",
                             f"已选 {selected_count} 个流星片段。{description}将修改其中 {count} 个。", parent=self)
        apply = dialog.addButton("应用修改", QMessageBox.ButtonRole.AcceptRole)
        cancel = dialog.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(cancel)
        dialog.setEscapeButton(cancel)
        dialog.exec()
        return dialog.clickedButton() is apply

    def _zoom_selected(self):
        group = self._group_by_candidate.get(self._active())
        item = self._selected_interval()
        if group:
            start, end = group["start"], group["end"]
        elif item:
            start, end = item.start, item.end
        else:
            return
        self.timeline.fit_interval(self._timeline_frame(start), self._timeline_frame(end - 1))

    def _set_local_speed(self, peak):
        if peak is not None:
            self._set_retime_parameters({"peak": peak}, caption="调整区间速度")

    def _set_local_timing(self, key, value):
        if value >= 0:
            titles = {"buffer_before": "调整流星前缓冲", "buffer_after": "调整流星后缓冲",
                      "buffer_seconds": "调整缓冲时长"}
            self._set_retime_parameters({key: value}, caption=titles[key])

    @history_edit(lambda _module, _params, *, caption: caption, label_from_args=True, scope="clip")
    def _set_retime_parameters(self, params, *, caption):
        if self._binding or self._operation:
            return
        items = self._selected_retime_intervals()
        if not items:
            self.window_api.show_status("请先选择要修改的区间。", module=self)
            return
        snapshots, _ = selection_parameters(self.data, self.info, items, timeline=self._timeline_intervals or None)
        changed = [item for item, values in zip(items, snapshots)
                   if any(key in values and value != values[key] for key, value in params.items())]
        if not changed:
            return
        if not self._confirm_clip_batch(len(changed), caption, selected_count=len(items)):
            self._update_selection_controls()
            return
        self._checkpoint()
        if set_interval_parameters(self.data, self.info, changed, **params):
            self._remember_export_setup("retime")
            self._after_review_edit()
            if any(key.startswith("buffer_") for key in params):
                _, limited = selection_parameters(self.data, self.info, changed, timeline=self._timeline_intervals or None)
                clipped = sum(limited.get(key, 0) for key in params)
                note = f"。受相邻流星或视频边缘限制，{clipped} 处实际缓冲较短" if clipped else ""
                self.window_api.show_status(f"已保存缓冲时长{note}", module=self)
        else:
            self._update_selection_controls()

    @history_edit(video_setting_caption, label_from_args=True, scope="clip",
                  merge=lambda module, key, value: ("live-speed", module.current, key))
    def _set_value(self, key, value):
        if self._binding or not self.data or self.data[key] == value:
            return
        if key in ("quality", "before", "after", "ignore", "decode_mode", "refine_after_scan", "locator", "output_dir"):
            super()._set_value(key, value)
            if key == "locator":
                self._overlay(self._source_frame)
            return
        self._checkpoint()
        self.data[key] = value
        if key in {"background_speed", "meteor_speed", "transition", "transition_curve",
                   "buffer_seconds", "merge_nearby", "merge_gap"}:
            self._remember_export_setup("retime")
        if key == "background_speed":
            self.data["interval_speeds"] = [row for row in self.data["interval_speeds"] if row["kind"] != "nonmeteor"]
        if key == "sensitivity":
            from video_ground_review import is_ground_review_risk
            for row in self._rows():
                if row.get("decision", "auto") != "auto":
                    continue
                if row.get("ground_mask_excluded") or row.get("ground_auto_removed_restore"):
                    row["accepted"] = False
                elif not is_ground_review_risk(row):
                    row["accepted"] = bool(row.get("auto_eligible") and row.get("score", 0) >= value)
        self._after_review_edit()

    def _add_current_meteor(self):
        if self.info:
            start = self._source_frame
            self._add_timeline_range(start, start + round(self.info.fps))

    def _manual_track_selection(self):
        if not self.info or self.stage:
            return None
        card = self._clip_cards.get(self._filmstrip_focus)
        if card and card["index"] < 0:
            return card["start"], card["end"], None, True, None
        index = self._active()
        rows = self._rows()
        if not 0 <= index < len(rows):
            return None
        row = rows[index]
        lines = row.get("lines") or ()
        if not row.get("manual_track") and (lines or row.get("reason") != "手动添加流星"):
            return None
        return row["frame"], row.get("last_frame", row["frame"]) + 1, index, False, lines[0] if lines else None

    def _begin_manual_track(self):
        selection = self._manual_track_selection()
        if selection is None or self._operation or self._ground_dialog:
            return
        start, end, index, replace_range, previous_line = selection
        position = min(end - 1, max(start, self._source_frame))
        self._return_to_source()
        self._manual_track_target = (self.current, position, start, end, index, replace_range, previous_line)
        self.timeline.setValue(position)
        if not self._frame_pending:
            self._show_manual_track_gesture()

    def _place_frame(self, image, *, frame_identity=None):
        super()._place_frame(image, frame_identity=frame_identity)
        self._show_manual_track_gesture()

    def _place_same_frame(self, index, image):
        super()._place_frame(image, frame_identity=(self._same_preview, index))

    def _show_manual_track_gesture(self):
        target = self._manual_track_target
        if (target is None or self._manual_track_gesture.active or
                target[:2] != (self.current, self._source_frame) or self._play_kind != "source"):
            return
        if self._manual_track_gesture.start(previous_line=target[-1]):
            self.window_api.show_status("在原片上拖出流星的起点和终点，Esc 取消", module=self)

    def _cancel_manual_track(self):
        target, self._manual_track_target = self._manual_track_target, None
        if self._manual_track_gesture.active:
            self._manual_track_gesture.cancel()
        if target:
            self.window_api.show_status("已取消标记流星位置", module=self)

    @history_edit("标记实拍流星位置", scope="clip")
    def _commit_manual_track(self, line):
        from video_manual_tracks import set_manual_track

        target, self._manual_track_target = self._manual_track_target, None
        if target is None or self.stage or self._operation or target[0] != self.current:
            return
        _, _, start, end, index, replace_range, _ = target
        scan = self.data["scan"]
        try:
            updated, index = set_manual_track(scan, start, end, line, frame_count=self.info.frames,
                                              candidate_index=index, replace_range=replace_range)
        except ValueError as error:
            self.window_api.show_status(str(error), module=self)
            return
        if updated is scan:
            self.window_api.show_status("流星位置已标记", module=self)
            return
        self._checkpoint()
        self.data["scan"] = updated
        self.data["active"] = index
        self._selected_interval_frame = start
        self._after_review_edit()
        self._select_candidate(index, locate=False)
        self.window_api.show_status("已标记流星位置，可以加入同屏", module=self)

    @history_edit("添加流星区间", scope="clip")
    def _add_timeline_range(self, start, end):
        if not self.info or self.stage == 1 or self._operation:
            return
        start = max(0, min(int(start), self.info.frames - 1))
        end = max(start + 1, min(int(end), self.info.frames))
        self._selected_interval_frame = start
        key = f"meteor-clip:{self.current}:{len(self._rows())}"
        self._filmstrip_focus, self._selected_clips = key, (key,)
        self._add_manual({"frame": start, "last_frame": end - 1, "thumbnail_frame": start,
                          "lines": [], "score": 100, "reason": "手动添加流星"})
        self._after_review_edit()

    def _delete_meteor_range(self):
        self._edit_meteor_range(self._selected_interval(), None)

    def _apply_times(self):
        if not self.info or self._operation:
            return
        fps = self.info.fps
        self._edit_meteor_range(self._selected_interval(),
                                (round(self.start_seconds.value() * fps), round(self.end_seconds.value() * fps)))

    def _change_timeline_bounds(self, index, start, end):
        if not 0 <= index < len(self._timeline_intervals):
            return
        item = self._timeline_intervals[index]
        if item.kind == "meteor":
            self._edit_meteor_range(item, (start, end))
        elif item.kind == "buffer":
            self._edit_buffer_boundary(index, start, end)

    @history_edit("调整流星缓冲边界", scope="clip")
    def _edit_buffer_boundary(self, index, start, end):
        from studio_qt.live_video_review import set_buffer_boundary

        if self._operation:
            return
        self._checkpoint()
        if set_buffer_boundary(self.data, self._timeline_intervals, index, start, end):
            self._remember_export_setup("retime")
            self._after_review_edit()

    @history_edit("修改流星起止边界", scope="clip")
    def _edit_meteor_range(self, item, bounds):
        if item is None or item.kind != "meteor" or self._operation or bounds == (item.start, item.end):
            return
        items = self._selected_meteor_intervals()
        if item not in items:
            items = [item]
        if bounds:
            start_delta, end_delta = bounds[0] - item.start, bounds[1] - item.end
            replacements = [(interval.start + start_delta, interval.end + end_delta) for interval in items]
            if any(not 0 <= start < end <= self.info.frames for start, end in replacements):
                self.window_api.show_status("起止时间须在原片范围内，且结束晚于开始", module=self)
                self._update_selection_controls()
                return
            untouched = [(interval.start, interval.end) for interval in _intervals(self.data, self.info)
                         if interval.kind == "meteor" and interval not in items]
            ordered = sorted(replacements + untouched)
            if any(right[0] < left[1] for left, right in zip(ordered, ordered[1:])):
                self.window_api.show_status("修改后的流星片段会重叠，请调整起止时间", module=self)
                self._update_selection_controls()
                return
            description = "修改这些片段的起止时间"
        else:
            replacements = []
            description = "删除这些流星区间"
        if not self._confirm_clip_batch(len(items), description, selected_count=len(self._selected_clips)):
            self._update_selection_controls()
            return
        self._checkpoint()
        project = self.data["scan"]
        ranges = project.get("manual_ranges", [])
        project["manual_ranges"] = [(start, end) for start, end in ranges
                                    if not any(start < interval.end and interval.start < end for interval in items)]
        project["manual_ranges"].extend(replacements)
        for row in self._rows():
            if row.get("accepted") and any(row["frame"] < interval.end and
                                           row.get("last_frame", row["frame"]) >= interval.start for interval in items):
                row.update(accepted=False, decision="edited" if bounds else "exclude")
        if bounds:
            self._selected_interval_frame = bounds[0]
        else:
            self.data["active"] = -1
            self._selected_clips = ()
            self._filmstrip_focus = ""
        self._after_review_edit()

    def export_default_directory(self):
        return self.data["output_dir"] if self.data else ""

    def handle_key(self, event):
        if self._manual_track_target is not None and event.modifiers() == Qt.KeyboardModifier.NoModifier:
            if event.key() == Qt.Key.Key_Escape:
                self._cancel_manual_track()
                return True
            if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Left, Qt.Key.Key_Right):
                return True
        if event.modifiers() == Qt.KeyboardModifier.NoModifier:
            if event.key() == Qt.Key.Key_H and self.data:
                if not event.isAutoRepeat():
                    self._set_value("locator", not self.data["locator"])
                return True
            if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
                return self._step_candidate(-1 if event.key() == Qt.Key.Key_Left else 1) or super().handle_key(event)
            if self.stage != 1 and is_delete_key(event.key()) and self._selected_interval():
                if not event.isAutoRepeat():
                    self._delete_meteor_range()
                return True
        return super().handle_key(event)

    def status_message(self):
        if self._scan_pending:
            return "正在扫描流星候选…"
        if not self.paths:
            return "导入相机实拍视频或已筛项目"
        task = ("扫描流星或添加流星", "选择背景流星与叠加流星", "调整所选区间的变速")[self.stage]
        return f"已导入 {len(self.paths)} 段实拍视频 · {task}"

    def _refresh_bound(self):
        self._show_ready_controls()
        self.stages.button(self.stage).setChecked(True)
        self.stage_pages.setCurrentIndex(self.stage)
        self.timeline_pages.setCurrentIndex(int(self.stage == 1))
        self.source_switch.setVisible(len(self.paths) > 1)
        self.source_switch.setToolTip(self.current)
        state = self.data or initial_live_video()
        self.candidate_filter.button(state["candidate_filter"]).setChecked(True)
        self.play_mode.setEnabled(bool(self.info))
        for button in self._play_navigation:
            button.setEnabled(bool(self.info))
        if self.stage != 1:
            self._refresh_review()
            idle = self._operation is None
            for key in ("merge_gap", "sensitivity"):
                getattr(self, key).setValue(state[key])
            sort, descending = restore_sort_preference(state.get("candidate_sort"),
                                                       state.get("candidate_descending"))
            model_option = self.candidate_sort.findData("public_model")
            has_model_scores = any(row.get("public_track_review") for row in self._rows())
            if has_model_scores and model_option < 0:
                self.candidate_sort.addItem("模型复核分", "public_model")
            elif not has_model_scores and model_option >= 0:
                self.candidate_sort.removeItem(model_option)
            self.candidate_sort.setCurrentIndex(self.candidate_sort.findData(
                "score" if sort == "public_model" and not has_model_scores else sort))
            self.sort_order.setText("改为升序" if descending else "改为降序")
            self.merge_nearby.setChecked(state["merge_nearby"])
            self.merge_nearby.setEnabled(idle)
            self.merge_gap.setEnabled(idle and state["merge_nearby"])
            for control in (self.sensitivity, self.ignore, self.decode_mode, self.auto_refine):
                control.setEnabled(idle)
            self.locator.setChecked(state["locator"])
            self.decode_mode.setCurrentIndex(self.decode_mode.findData(state["decode_mode"]))
            self.auto_refine.setChecked(state["refine_after_scan"])
            can_review = bool(self._rows() and self.info and self._operation is None)
            self.refine_button.setEnabled(can_review)
            self.ground_review.setEnabled(can_review)
            self.public_model_review.setEnabled(can_review)
        else:
            self._refresh_live_tracks()
        self._refresh_ground_actions()
        self.result_button.setVisible(bool(state["result"]))
        self.footer.setVisible(bool(state["result"]))
        if self.info:
            self._update_dual_time(self.timeline.value())
        self._update_play_caption()
        super()._refresh_bound()

    def _update_selection_controls(self):
        super()._update_selection_controls()
        index = self._active()
        group = self._group_by_candidate.get(index)
        item = self._selected_interval()
        group_members = group["members"] if group else ()
        busy = self._operation is not None
        self._show_group_members(group_members, index, busy)
        excluded = index >= 0 and index < len(self._rows()) and self._rows()[index].get("decision") == "exclude"
        self.keep.setText("入选整组 (E)" if len(group_members) > 1 else "入选片段 (E)")
        if len(group_members) > 1:
            restore = all(self._rows()[member].get("group_excluded_restore") and
                          self._rows()[member].get("decision") == "exclude" for member in group_members)
            self.reject.setText("恢复整组 (Q)" if restore else "排除整组 (Q)")
        else:
            self.reject.setText("恢复候选 (Q)" if excluded else "排除候选 (Q)")
        self.keep.setEnabled(bool(self.info and group and not busy))
        self.reject.setEnabled(bool(self.info and group and not busy))
        self.add_meteor.setEnabled(bool(self.info and not busy))
        target = self._manual_track_selection()
        self.mark_track_position.setVisible(target is not None)
        self.mark_track_position.setEnabled(bool(target and not busy))
        self.mark_track_position.setText("重新标记流星位置" if target and target[-1] is not None else "标记流星位置")
        has_meteor = item is not None and item.kind == "meteor"
        has_gap = item is not None and item.kind == "nonmeteor"
        self.remove_meteor.setEnabled(has_meteor and not busy)
        self.boundaries.setVisible(has_meteor)
        self.boundaries.setEnabled(not busy)
        self.apply_times.setVisible(has_meteor)
        self.apply_times.setEnabled(has_meteor and not busy)
        self.speed_row.setVisible(bool(item and not has_gap))
        self.speed_row.setEnabled(not busy)
        targets = self._selected_retime_intervals()
        count = len(targets)
        caption = "流星片段" if has_meteor else "流星缓冲" if item and item.kind == "buffer" else "非流星段"
        self.interval_scope.setText(f"已选择 {count} 个流星片段" if count > 1 else caption if item
                                    else "请在时间线或胶片带选择区间")
        self.interval_scope.setVisible(item is not None or self.stage != 2)
        self.interval_duration.setVisible(bool(item))
        parameters, limited = selection_parameters(self.data, self.info, targets,
                                                   timeline=self._timeline_intervals or None)
        self.interval_scope.setToolTip("缓冲按设定值保存，实际长度以时间线里的缓冲色块为准。"
                                       if limited else "")
        for key, control in self._interval_timing_fields.items():
            values = {round(row[key], control.decimals()) for row in parameters if key in row}
            control.parentWidget().setVisible(bool(values))
            control.setEnabled(not busy)
            count_limited = limited.get(key, 0)
            control.setToolTip(f"已保存设定值。受相邻流星或视频边缘限制，{count_limited} 处实际缓冲较短。"
                               if count_limited else "设置变速时保留的缓冲时长。导出独立片段的前后保留可另行调整。")
            if values:
                with QSignalBlocker(control):
                    control.setValue(next(iter(values)) if len(values) == 1 else control.minimum())
        timing = interval_parameters(self.data, self.info, item) if item else {}
        transition = timing.get("transition_seconds", 0.)
        curve = timing.get("transition_curve", "smooth")
        if item:
            from video_intervals import interval_output_frames

            fps = self.info.fps
            output = interval_output_frames(item, fps, transition, curve)
            source_frames = item.end - item.start
            speed = f"最高 {item.peak:g}× · 平均 {source_frames / max(1, output):.2f}×" if has_gap else f"{item.peak:g}×"
            self.interval_duration.setText(
                f"速度 {speed}\n原时长 {source_frames / fps:.2f} 秒 · 变速后 {output / fps:.2f} 秒")
            if has_meteor:
                for field, frame in ((self.start_seconds, item.start), (self.end_seconds, item.end)):
                    with QSignalBlocker(field):
                        field.setRange(0, self.info.frames / fps)
                        field.setSingleStep(1 / fps)
                        field.setValue(frame / fps)
            peaks = {row["peak"] for row in parameters}
            self._displayed_speed = f"{item.peak:g}" if len(peaks) <= 1 else ""
            low, high = self._speed_limits(item)
            self.segment_speed.setToolTip(f"输入 {low:g} 至 {high:g} 之间的数字，按 Enter 应用")
            self.segment_speed.setPlaceholderText("混合速度" if len(peaks) > 1 else "输入速度")
            self.segment_speed.setText(self._displayed_speed)
        if self.stage == 2:
            self._sync_gap_curve(item, busy)

    def _show_group_members(self, members, active, busy):
        tracks = self._card_trajectory_rows(members, include_excluded=True)
        self.member_box.setVisible(len(tracks) > 1)
        table = self.group_members
        table.clear()
        if len(tracks) <= 1:
            return
        rows = self._rows()
        fps = self.info.fps if self.info else 25.
        context = self._review_context()
        for track in tracks:
            indices = tuple(track)
            number = indices[0]
            start = min(rows[index]["frame"] for index in indices)
            end = max(rows[index].get("last_frame", rows[index]["frame"]) + 1 for index in indices)
            states = {self._review_state(rows[index], context) for index in indices}
            excluded = states == {3}
            status = "已排除" if excluded else "已入选" if 2 in states else "待复核"
            item = QTreeWidgetItem([f"#{number + 1} · {_time(start, fps)} · {status}", ""])
            item.setData(0, Qt.ItemDataRole.UserRole, indices)
            item.setToolTip(0, f"流星 #{number + 1} · {_time(start, fps)}–{_time(end, fps)} · {status}")
            if excluded:
                item.setForeground(0, QColor("#87919d"))
            table.addTopLevelItem(item)
            actions = QWidget(table)
            layout = QHBoxLayout(actions)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(4)
            for text, keep, key in (("入选", True, "keep"), ("恢复" if excluded else "排除", False, "reject")):
                action = QToolButton(actions)
                action.setText(text)
                action.setObjectName(f"liveReviewMember-{key}-{number}")
                action.setAccessibleName(f"仅此条{text} #{number + 1}")
                action.setEnabled(not busy and (not keep or 2 not in states))
                action.clicked.connect(lambda checked=False, keep=keep, selected=indices:
                                       self._judge(keep, individual=True, members=selected))
                layout.addWidget(action)
            table.setItemWidget(item, 1, actions)
            if active in indices:
                table.setCurrentItem(item)
        table.setFixedHeight(min(len(tracks), 5) * max(27, table.sizeHintForRow(0)) + 3)

    def _clip_count(self):
        from video_clip_export import selected_clip_ranges

        if not self.info:
            return 0
        state = self.data
        return len(selected_clip_ranges(_ranges(state, self.info), self.info, state["before"], state["after"],
                                        state["merge_nearby"], state["merge_gap"]))

    def _manual_pending(self):
        return False

    def _clear_manual(self):
        pass

    def _source_frame_at(self, frame):
        if self._play_kind == "retime":
            return min(self.info.frames - 1, max(0, round(self._positions[frame])))
        return frame

    def _timeline_frame(self, frame):
        if self._play_kind == "retime":
            return min(len(self._positions) - 1, bisect_left(self._positions, frame))
        return frame

    def _range_max(self):
        if self._play_kind == "retime":
            return len(self._positions) - 1
        return super()._range_max()

    def _hide_return_action(self):
        pass

    def preview_effect(self):
        if self.stage == 1 or not self.can_export():
            return
        self._set_play_mode(1)
        if not self._timer.isActive():
            self._toggle_play()

    def _preview_result(self, kind, result):
        if not (isinstance(kind, tuple) and kind[0] == "live"):
            return
        token, source, state, info, clips, suppressed, timing, ready, total = result
        if token != self._live_request_token:
            return
        if self._live_preview_cancelled() or not self._live_job_is_current(token, source, state):
            self._finish_live_preparation("已取消生成同屏预览")
            return
        self._live_ready_batch = result
        stats = self._live_cache[1].get("stats")
        message = "实拍同屏预览已就绪"
        if stats:
            message += f" · 含底片，复用 {stats['reused_tracks']} 颗，提取 {stats['extracted_tracks']} 颗"
            if stats["decoded_frames"]:
                message += f" · 提取与底片处理读取 {stats['decoded_frames']} 帧"
        self._finish_live_preparation(message, completed=True)
        if self._live_preview_requested and not self._clip_preview_active:
            self._show_live_batch(result)

    def _live_preview_cancelled(self):
        return self._live_cancel_event is not None and self._live_cancel_event.is_set()

    def _finish_live_preparation(self, message, *, completed=False):
        self._prepare_pending = False
        self._live_cancel_event = None
        if not completed:
            self._live_ready_batch = None
            self._live_preview_requested = False
            self._live_preview_from_start = False
            self._live_preview_resume_frame = None
        self._close_scan_dialog()
        self.live_progress.setText(message)
        self.live_progress.show()
        self.window_api.finish_progress(message, module=self, phase="准备同屏预览")
        self._refresh()

    def _job_error(self, key, error, details):
        kind = key[1]
        if isinstance(kind, tuple) and kind[0] == "operation":
            return self._operation_error(key, error, details)
        if isinstance(kind, tuple) and kind[0] == "live":
            if key[0] != self._generation or kind[1] != self._live_request_token:
                return
            if self._live_preview_cancelled():
                self._finish_live_preparation("已取消生成同屏预览")
            else:
                self._finish_live_preparation(f"预览生成中断：{error}")
                self.window_api.show_error(f"实拍同屏预览未完成：{error}", details, module=self)
            return
        super()._job_error(key, error, details)

    def _remember_export_setup(self, kind):
        self.data.setdefault("export_setup", {})[kind] = True

    def _retime_is_configured(self):
        state = self.data
        defaults = initial_live_video()
        if state.get("export_setup", {}).get("retime", False):
            return True
        keys = ("background_speed", "meteor_speed", "transition", "transition_curve", "merge_nearby", "merge_gap")
        # Older projects inherited one second. Inheriting either default is not a speed edit.
        custom_buffer = state.get("buffer_seconds", DEFAULT_METEOR_BUFFER_SECONDS) not in (
            DEFAULT_METEOR_BUFFER_SECONDS, 1.)
        return (bool(state.get("buffer_overrides") or state.get("interval_speeds") or state.get("retime_profiles") or
                     state.get("nonmeteor_curve")) or
                custom_buffer or any(state.get(key, defaults[key]) != defaults[key] for key in keys))

    def video_export_status(self, output_kind):
        if not self.source_ready():
            return "请先导入视频并等首帧显示。", False
        if self._operation is not None:
            return "请等当前视频处理完成，再导出。", False
        if output_kind == "collection":
            return ("", False) if self.selected_clip_keys() else ("请先在胶片带选中要导出的片段。", False)
        if output_kind in ("retime", "clips"):
            if not _ranges(self.data, self.info):
                return "还没有入选的流星片段。请扫描并入选，或在时间线上添加片段。", False
            return "", output_kind == "retime" and not self._retime_is_configured()
        if output_kind == "live_same":
            if self._prepare_pending:
                return "同屏预览正在准备。请等待完成，或先取消准备。", False
            try:
                self._live_request()
            except (ValueError, TypeError, KeyError) as error:
                return str(error), False
            return "", False
        return "请选择支持的视频导出内容。", False

    def can_export(self, output_kind=None):
        kind = output_kind or ("live_same" if self.stage == 1 else "retime")
        failure, _ = self.video_export_status(kind)
        return not failure

    def export_outputs(self):
        return [("retime", "整体变速版本", True), ("collection", "片段合集版本", False),
                ("live_same", "流星同屏", False)]

    def export_description(self):
        if self.stage == 1:
            return "所选流星叠加到原片背景，背景和每颗流星均保持原速。可选底片原声。"
        return (f"整段变速使用非流星段快进和流星减速。预计 {self._clip_count()} 段独立片段。"
                "片段和合集按原速导出，原声可在导出时选择。")

    def export_summary(self):
        if self.stage == 1 and self.can_export():
            _, _, _, _, timing = self._live_request()
            count = 1 + len(timing["overlay_indices"]) + len(timing["native_indices"])
            return (f"实拍视频 · {count} 颗同屏流星 · "
                    f"{self.info.width} × {self.info.height} · {self.info.fps:.2f} 帧/秒")
        return super().export_summary()

    def export_snapshot(self, output_kind=None):
        kind = output_kind or ("live_same" if self.stage == 1 else "retime")
        failure, _ = self.video_export_status(kind)
        if failure:
            raise ValueError(failure)
        if kind == "collection":
            return self.export_clip_snapshot(self.selected_clip_keys())
        snapshot = {**super().export_snapshot(), "stage": int(kind == "live_same")}
        if kind == "live_same":
            *_, timing = self._live_request()
            snapshot["output_plan"] = {key: timing[key] for key in ("source_start", "source_end", "output_frames")}
        return snapshot

    def export_clip_snapshot(self, clip_keys):
        if not self.source_ready():
            raise ValueError("请先导入可播放的视频")
        ranges = []
        for key in dict.fromkeys(clip_keys):
            if isinstance(key, str) and key in self._clip_cards:
                row = self._clip_cards[key]
                if not self._card_is_selectable(row):
                    continue
                if row.get("excluded"):
                    from video_live_same_screen import retained_candidate_span

                    spans = self._review_context()
                    candidates = [self._rows()[index] for index in row["members"]
                                  if self._rows()[index].get("decision") != "exclude"]
                    bounds = [retained_candidate_span(item, spans) or
                              (item["frame"], item.get("last_frame", item["frame"]) + 1) for item in candidates]
                    ranges.append((min(start for start, _ in bounds), max(end for _, end in bounds)))
                else:
                    ranges.append((row["start"], row["end"]))
            elif not isinstance(key, str):
                ranges.append(tuple(key))
        if not ranges or any(not 0 <= start < end <= self.info.frames for start, end in ranges):
            raise ValueError("没有可导出的所选片段")
        return {**super().export_snapshot(), "stage": 0, "clip_ranges": tuple(ranges)}

    @staticmethod
    def export_copy_preview(snapshot):
        from video_clip_export import selected_clip_ranges
        from video_keyframes import plan_keyframe_cuts
        from video_meteor_core import VideoInfo, ffprobe_executable

        state, source = snapshot["state"], Path(snapshot["source"])
        info = VideoInfo(**snapshot["info"])
        ffprobe = ffprobe_executable()
        plans = {}
        for option, collection in (("clips", False), ("collection", True)):
            ranges = selected_clip_ranges(_ranges(state, info), info, state["before"], state["after"],
                                          state["merge_nearby"], state["merge_gap"], collection)
            plans[option], _ = plan_keyframe_cuts(ffprobe, source, ranges, info.fps, collection=collection)
        return plans

    def export(self, snapshot, directory, options, progress=None, cancel_event=None):
        from video_clip_export import export_ranges
        from video_export_names import video_output_names
        from video_meteor_core import render_video

        update = export_progress(progress, cancel_event)
        update(0, "正在准备实拍视频")
        state, path = snapshot["state"], Path(snapshot["source"])
        info = VideoInfo(**snapshot["info"])
        quality = self._quality_for(state, options)
        nvenc = bool(options.get("nvenc"))
        resolution = options.get("resolution")
        name_requested = "output_name" in options
        include_audio = bool(options.get("include_audio", False))
        destination = export_destination(directory, snapshot, options)
        with staged_video_export(destination, cancel_event) as working:
            if "clip_ranges" in snapshot:
                collection = bool(options.get("collection"))
                kind = "collection" if collection else "clips"
                export_ranges(path, working, info, [], update, quality,
                              float(options.get("clip_before", 0)), float(options.get("clip_after", 0)),
                              collection, cancel_event=cancel_event, source_ranges=snapshot["clip_ranges"],
                              merge_nearby=False, use_nvenc=nvenc, keep_separate=not collection,
                              resolution=resolution, include_audio=options.get("include_audio", True),
                              filenames=video_output_names(snapshot, kind, options) if name_requested else None)
            elif snapshot["stage"] == 1:
                from video_live_same_screen import render_selected_same_screen

                project, indices, base, live_options, timing = self._live_request(state, path, info)
                cache = self._live_export_cache(project)
                filename = video_output_names(snapshot, "live_same", options)[0] if name_requested else f"{path.stem}_实拍同屏.mp4"
                with video_audio_stage(working / filename, path, info, include_audio,
                                       source_start=timing["source_start"], source_end=timing["source_end"],
                                       cancel_event=cancel_event, progress=update) as target:
                    render_selected_same_screen(project, indices, base, target,
                                                progress=update, encoding_quality=quality,
                                                cancel_event=cancel_event, layer_cache=cache,
                                                use_nvenc=nvenc, resolution=resolution, **live_options)
            else:
                if options.get("retime"):
                    intervals = _intervals(state, info)
                    transition = state["transition"] / 10
                    curve = state.get("transition_curve", "smooth")
                    positions = None
                    if include_audio:
                        from video_export_audio import retime_audio_positions

                        positions = retime_audio_positions(intervals, info, transition, curve)
                    filename = video_output_names(snapshot, "retime", options)[0] if name_requested else f"{path.stem}_变速.mp4"
                    with video_audio_stage(working / filename, path, info, include_audio, positions=positions,
                                           cancel_event=cancel_event, progress=update) as target:
                        render_video(path, target, info, [], 1., False, update, quality, intervals=intervals,
                                     transition_seconds=transition, transition_curve=curve, cancel_event=cancel_event,
                                     use_nvenc=nvenc, resolution=resolution)
                for key, collection in (("clips", False), ("collection", True)):
                    if options.get(key):
                        export_ranges(path, working, info, [], update, quality,
                                      options.get("clip_before", state["before"]), options.get("clip_after", state["after"]),
                                      collection, cancel_event=cancel_event, source_ranges=_ranges(state, info),
                                      merge_nearby=state["merge_nearby"], merge_gap_seconds=state["merge_gap"],
                                      use_nvenc=nvenc, keyframe_copy=bool(options.get("keyframe_copy")),
                                      expected_cuts=options.get("keyframe_cuts", {}).get(key), resolution=resolution,
                                      include_audio=options.get("include_audio", True),
                                      filenames=video_output_names(snapshot, key, options) if name_requested else None)
        return destination

    def dump_state(self):
        return {**super().dump_state(), "stage": self.stage,
                "candidate_filter": self.candidate_filter.checkedId()}

    def load_state(self, state):
        if self.has_modal_scan():
            return False
        self._ground_prompted.clear()
        self._ground_confirmation = (None, None, None)
        self._invalidate_live_prepare()
        if self._operation is not None:
            self.cancel_operation()
            self._end_operation()
        self._position_key = None
        self._selected_interval_frame = None
        self._explicit_gap_curve = None
        self.stage = state["stage"] if type(state.get("stage")) is int and state["stage"] in (0, 1, 2) else 0
        state = deepcopy(state)
        for video in state.get("states", {}).values():
            video.setdefault("candidate_filter", state.get("candidate_filter", 4))
            video["candidate_sort"], video["candidate_descending"] = restore_sort_preference(
                video.get("candidate_sort"), video.get("candidate_descending"))
            video["same_screen_sort"], video["same_screen_descending"] = restore_sort_preference(
                video.get("same_screen_sort"), video.get("same_screen_descending"), "visual")
            cursors = video.setdefault("video_cursors", {})
            if cursors.get("mode_0") == "retime":
                cursors.setdefault("mode_2", "retime")
        self._live_cache = (None, {})
        self._clip_cards.clear()
        self._selected_clips = ()
        self._filmstrip_focus = ""
        self._clip_preview_active = False
        super().load_state(state)
        if self.data and 0 <= self._active() < len(self._rows()):
            self._selected_interval_frame = self._rows()[self._active()]["frame"]

    def restore_history_clip(self, state):
        if self.has_modal_scan():
            return False
        self._invalidate_live_prepare()
        if self._operation is not None:
            self.cancel_operation()
            self._end_operation()
        source, values = state
        rows = values.get("scan", {}).get("candidates", ()) if values else ()
        active = values.get("active", -1) if values else -1
        if 0 <= active < len(rows):
            self._selected_interval_frame = rows[active]["frame"]
        elif self.stage != 2 or source != self.current:
            self._selected_interval_frame = None
        super().restore_history_clip(state)

    def shutdown(self):
        self._ground_prompt_timer.stop()
        if self._ground_dialog is not None:
            self._ground_dialog.reject()
        self._invalidate_live_prepare()
        if self._operation is not None:
            self.cancel_operation()
        super().shutdown()
