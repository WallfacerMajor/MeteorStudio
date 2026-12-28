"""Source video review, variable speed editing and simultaneous meteor playback."""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from math import ceil
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, QThreadPool, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QAbstractItemView, QAbstractSpinBox, QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox,
                               QFileDialog, QGridLayout, QHBoxLayout, QListWidget, QListWidgetItem, QMenu,
                               QSlider, QSpinBox, QVBoxLayout, QWidget)

from output_paths import new_output_dir
from studio_qt.jobs import Job, JobSignals
from studio_qt.modules.workflow_widgets import WorkflowModule, button, discover_paths, filter_for, label, section, show_folder
from studio_qt.widgets.photo_canvas import photo_image
from studio_qt.widgets.video_live_timeline import LiveSourceTimeline
from video_meteor_core import ENCODING_QUALITIES, VIDEO_SUFFIXES, VideoInfo


def _time(frame, fps):
    seconds = frame / max(fps, 1)
    return f"{int(seconds) // 60:02}:{seconds % 60:05.2f}"


def _initial():
    return {"frame": 0, "active": [-1, -1], "scans": [{}, {}], "ignore": 0, "quality": 0,
            "background_speed": 8, "meteor_speed": 100, "transition": 10,
            "before": 2.0, "after": 2.0, "base_frame": None, "retain": False,
            "background": "clip", "clean": "", "result": ["", ""],
            "live": _initial_live()}


def _initial_live():
    return {"base_index": None, "overlay_indices": [], "source_bounds": None,
            "onset_min": 0.0, "onset_max": 1.2, "density": None,
            "density_preset": "original", "fingerprints": {}}


def _ranges(state, info):
    from video_candidate_scoring import candidate_meteor_ranges

    project = state["scans"][0]
    return candidate_meteor_ranges(project.get("candidates", []), project.get("manual_ranges", []), info)


def _intervals(state, info):
    from video_intervals import partition_intervals

    return partition_intervals(_ranges(state, info), info.frames, info.fps,
                               meteor_peak=state["meteor_speed"] / 100,
                               nonmeteor_peak=state["background_speed"])


def _imported_live_settings(project):
    """Carry the old review's exact choices into the Qt project copy."""
    live = _initial_live()
    base = project.get("same_screen_base_index")
    live["base_index"] = base if isinstance(base, int) and not isinstance(base, bool) else None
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


def _same_screen_inputs(path, state, update):
    from meteor_cli_video import _defaults
    from video_meteor_core import (VideoEvent, VideoStroke, fixed_video_background, prepare_layers,
                                   probe_video, suppressed_source_clips)

    project = state["scans"][1]
    defaults = _defaults(None)
    clean = Path(state["clean"]) if state["clean"] else None
    source_info = probe_video(path)
    if clean is not None:
        clean_info = probe_video(clean)
        if ((source_info.width, source_info.height, source_info.frames) !=
                (clean_info.width, clean_info.height, clean_info.frames)
                or abs(source_info.fps - clean_info.fps) > .01):
            raise ValueError("干净参考视频须与原片尺寸、帧率和帧数一致")
    events = []
    for row in project.get("candidates", []):
        anchor = row["frame"]
        span_end = min(source_info.frames - 1, row.get("last_frame", anchor))
        strokes = [VideoStroke([[x1, y1], [x2, y2]], defaults.mask_width, defaults.mask_feather,
                               frame_offset=frame - anchor)
                   for frame in range(anchor, span_end + 1) for x1, y1, x2, y2 in row.get("lines", [])]
        events.append(VideoEvent(anchor, row["score"], lines=row.get("lines", []), strokes=strokes,
                                 accepted=row.get("accepted", False), decision=row.get("decision", "auto")))
    info, clips = prepare_layers(path, clean, events, defaults, update)
    if not clips:
        raise ValueError("所选候选没有可播放的流星亮度，请换一条轨迹")
    if state["background"] == "fixed":
        return info, clips, fixed_video_background(path, clean, info, clips), None, []
    wanted = state["base_frame"]
    if wanted is None:
        base = clips[0]
    else:
        base = next((clip for clip in clips if clip.start_frame == wanted), None)
        if base is None:
            raise ValueError("选定的背景片段没有可用的流星亮度，请选择其他片段")
    suppressed = suppressed_source_clips(path, clean, events, defaults, info, base, clips, update)
    return info, clips, None, base.start_frame, suppressed


class VideoTimeline(QSlider):
    candidateClicked = Signal(int)
    seekStarted = Signal()
    zoomChanged = Signal(float)

    def __init__(self):
        super().__init__(Qt.Orientation.Horizontal)
        self.marks = []
        self.view_start = 0.0
        self.view_span = 1.0
        self.fps = 1.0
        self._press = None
        self._panning = False
        self.setMinimumHeight(27)
        self.setAccessibleName("视频时间线")
        self.setToolTip("滚轮在指针处缩放 · 拖动平移 · 点击定位或预演候选 · 右键恢复全长")
        self.rangeChanged.connect(self.reset_view)

    def reset_view(self, *_):
        self.view_start = 0.0
        self.view_span = max(1, self.maximum())
        self.zoomChanged.emit(1.)
        self.update()

    def _ratio(self, x):
        return min(1., max(0., (x - 9) / max(1, self.width() - 18)))

    def _frame(self, x):
        return self.view_start + self._ratio(x) * self.view_span

    def _x(self, frame):
        return 9 + round((frame - self.view_start) / self.view_span * (self.width() - 18))

    def _pan_to(self, start):
        self.view_start = max(0., min(start, self.maximum() - self.view_span))
        self.update()

    def follow(self, frame):
        if frame < self.view_start or frame > self.view_start + self.view_span:
            self._pan_to(frame - self.view_span * .25)

    def wheelEvent(self, event):
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if delta and self.maximum() > 1:
            x = event.position().x()
            anchor = self._frame(x)
            step = 120 if event.angleDelta().y() else 40
            self.view_span = min(self.maximum(), max(1., self.view_span * 2 ** (-delta / step / 2)))
            self._pan_to(anchor - self._ratio(x) * self.view_span)
            self.zoomChanged.emit(max(1., self.maximum() / self.view_span))
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton:
            self.reset_view()
        elif event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            self._press = (event.position().x(), self.view_start)
            self._panning = False
            self.setFocus(Qt.FocusReason.MouseFocusReason)
        event.accept()

    def mouseMoveEvent(self, event):
        if self._press is not None:
            x, start = self._press
            delta = event.position().x() - x
            if self._panning or abs(delta) >= QApplication.startDragDistance():
                self._panning = True
                self._pan_to(start - delta / max(1, self.width() - 18) * self.view_span)
        event.accept()

    def mouseReleaseEvent(self, event):
        if self._press is not None and not self._panning and event.button() == Qt.MouseButton.LeftButton:
            x, y = event.position().x(), event.position().y()
            hit = [((start + end) / 2, index) for start, end, _, index, _ in self.marks
                   if y < 14 and self._x(start) - 4 <= x <= self._x(end) + 4]
            if hit:
                self.candidateClicked.emit(min(hit, key=lambda row: abs(row[0] - self._frame(x)))[1])
            else:
                self.seekStarted.emit()
                self.setValue(round(self._frame(x)))
                self.sliderReleased.emit()
        self._press = None
        self._panning = False
        event.accept()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setClipRect(7, 0, max(1, self.width() - 14), self.height())
        painter.setPen(QPen(QColor("#465467"), 2))
        painter.drawLine(9, 13, self.width() - 9, 13)
        if self.isEnabled() and self.maximum():
            font = painter.font()
            font.setPixelSize(9)
            painter.setFont(font)
            duration = self.view_span / self.fps
            steps = (.04, .1, .2, .5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800, 3600)
            desired = duration / max(1, self.width() // 72)
            step = next((value for value in steps if value >= desired), max(3600., desired))
            first_tick = ceil(self.view_start / self.fps / step)
            last_tick = int((self.view_start + self.view_span) / self.fps / step)
            for tick in range(first_tick, last_tick + 1):
                seconds = tick * step
                x = self._x(seconds * self.fps)
                painter.setPen(QColor("#667587"))
                painter.drawLine(x, 12, x, 16)
                caption = _time(seconds, 1) if step < 1 else f"{int(seconds) // 60:02}:{int(seconds) % 60:02}"
                width = painter.fontMetrics().horizontalAdvance(caption)
                painter.setPen(QColor("#aab7c8"))
                painter.drawText(max(8, min(self.width() - width - 8, x - width // 2)), 25, caption)
        for start, end, color, _, selected in self.marks:
            x0, x1 = self._x(start), self._x(end)
            if x1 < 7 or x0 >= self.width() - 7:
                continue
            painter.setPen(QPen(QColor(color), 6 if selected else 4))
            painter.drawLine(x0, 8, max(x0 + 2, x1), 8)
        head = self._x(self.value())
        painter.setPen(QPen(QColor("#e2edf9" if self.isEnabled() else "#687280"), 2))
        painter.drawLine(head, 2, head, 16)


class VideoModule(WorkflowModule):
    def __init__(self, window):
        super().__init__(window)
        self.setObjectName("videoModule")
        self.paths = []
        self.current = ""
        self.mode = 0
        self.states = {}
        self.info = None
        self._binding = False
        self._scan_pending = False
        self._prepare_pending = False
        self._start_frame = None
        self._draw_track = False
        self._track_start = None
        self._history = deque(maxlen=40)
        self._redo = deque(maxlen=40)
        self._source_frame = 0
        self._serial = 0
        self._frame_pending = False
        self._frame_wanted = None
        self._play_kind = "source"
        self._review_end = None
        self._positions = ()
        self._same_preview = None
        self._live_open = False
        self._live_rows = []
        self._live_overlay_rows = []
        self._live_cache_key = None
        self._live_layer_cache = {}
        self._capture = None
        self._capture_path = ""
        self._capture_next = -1
        self._canvas_path = ""
        self._poster_frames = {}
        self._poster_pending = set()
        self._clip_cards = {}
        self._filmstrip_focus = ""
        self._clip_preview_active = False
        self._frame_pool = QThreadPool(self)
        self._frame_pool.setMaxThreadCount(1)
        self._frames = JobSignals(self)
        self._frames.result.connect(self._display_frame, Qt.ConnectionType.QueuedConnection)
        self._frames.error.connect(self._frame_error, Qt.ConnectionType.QueuedConnection)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._same_timer = QTimer(self)
        self._same_timer.setInterval(15)
        self._same_timer.timeout.connect(self._poll_same_screen)
        self._build_controls()
        self._refresh()

    @property
    def data(self):
        return self.states.get(self.current)

    def _build_controls(self):
        self.modes = self.add_modes(("视频流星剪辑", "延时流星同屏"), self._set_mode)
        self.open_live_same_screen = button("打开同屏", self._open_live_same_screen)
        self.open_live_same_screen.setObjectName("open_live_same_screen")
        self.open_live_same_screen.setToolTip("从已入选流星中选一颗作原片背景，再叠加其他流星")
        self.toolbar.addWidget(self.open_live_same_screen)
        self.live_back = button("返回筛选", self._close_live_same_screen)
        self.toolbar.addWidget(self.live_back)
        self.toolbar.addStretch()
        self.import_review = button("导入筛选项目", self._choose_review_project)
        self.import_review.setObjectName("import_review_project")
        self.toolbar.addWidget(self.import_review)
        self.toolbar.addWidget(button("导入视频", self._choose_files))
        self.toolbar.addWidget(button("导入文件夹", self._choose_folder))
        self.set_empty_action("导入视频", self._choose_files, "可以拖入视频或文件夹")
        self.canvas.imagePressed.connect(self._track_press)
        self.canvas.imageDragged.connect(self._track_drag)
        self.canvas.imageReleased.connect(self._track_release)
        self.canvas.gestureCancelled.connect(self._cancel_drawing)

        transport = QWidget()
        transport.setProperty("panel", True)
        controls = QHBoxLayout(transport)
        controls.setContentsMargins(8, 2, 8, 2)
        controls.setSpacing(6)
        self.play = button("播放原片", self._toggle_play)
        self.timeline = VideoTimeline()
        self.timeline.valueChanged.connect(self._seek)
        self.timeline.candidateClicked.connect(self._review_candidate)
        self.timeline.seekStarted.connect(self._pause_review)
        self.timeline.sliderReleased.connect(self.window_api.remember_view)
        self.timeline_scale = label("缩放 1×", muted=True)
        self.timeline_scale.setFixedWidth(64)
        self.timeline_scale.setToolTip(self.timeline.toolTip())
        self.timeline.zoomChanged.connect(lambda value: self.timeline_scale.setText(f"缩放 {value:.2g}×"))
        self.time = label("00:00.00 / 00:00.00", muted=True)
        self.time.setFixedWidth(150)
        controls.addWidget(self.play)
        controls.addWidget(self.timeline, 1)
        controls.addWidget(self.timeline_scale)
        controls.addWidget(self.time)
        self.display.addWidget(transport)

        self.summary = label("", wrap=True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.panel.addWidget(self.summary)
        self.scan_button = button("扫描流星", self.scan, primary=True)
        self.panel.addWidget(self.scan_button)
        filters = QGridLayout()
        filters.setSpacing(4)
        self.candidate_filter = QButtonGroup(self)
        for index, caption in enumerate(("全部", "待复核", "已入选", "已排除")):
            choice = button(caption, self._candidate_filter_changed)
            choice.setCheckable(True)
            choice.setObjectName("videoCandidateFilter")
            choice.setStyleSheet("QPushButton { border-radius:11px; padding:2px 7px; }")
            self.candidate_filter.addButton(choice, index)
            filters.addWidget(choice, index // 2, index % 2)
        self.candidate_filter.button(0).setChecked(True)
        self.panel.addLayout(filters)
        self.candidate_count = label("", muted=True)
        self.panel.addWidget(self.candidate_count)
        self.candidates = QListWidget()
        self.candidates.setMinimumHeight(78)
        self.candidates.setAccessibleName("流星候选复核")
        self.candidates.currentItemChanged.connect(self._select_candidate_item)
        self.candidates.itemClicked.connect(self._preview_candidate_item)
        self.candidates.itemActivated.connect(self._preview_candidate_item)
        self.panel.addWidget(self.candidates, 1)
        decisions = QHBoxLayout()
        self.keep = button("确认流星 (P)", lambda: self._judge(True))
        self.keep.setToolTip("P 或 1")
        self.reject = button("排除候选 (X)", lambda: self._judge(False))
        self.reject.setToolTip("X 或 2")
        decisions.addWidget(self.keep)
        decisions.addWidget(self.reject)
        self.panel.addLayout(decisions)
        self.manual = button("标记片段起点", self._manual)
        self.panel.addWidget(self.manual)
        self.details = label("", muted=True, wrap=True)
        self.panel.addWidget(self.details)
        self.boundaries = QWidget()
        bounds = QHBoxLayout(self.boundaries)
        bounds.setContentsMargins(0, 0, 0, 0)
        bounds.setSpacing(4)
        self.start_seconds = self._spin(bounds, "起点", 0, 0, 0, " 秒", None, decimals=2)
        self.end_seconds = self._spin(bounds, "终点", 0, 0, 0, " 秒", None, decimals=2)
        self.start_seconds.editingFinished.connect(lambda: self._edit_boundary(True))
        self.end_seconds.editingFinished.connect(lambda: self._edit_boundary(False))
        self.panel.addWidget(self.boundaries)

        self.playback_header, playback = section(self.panel, "变速设置", opened=True)
        self.background_speed = self._spin(playback, "无流星片段速度", 1, 60, 8, " ×", "background_speed")
        self.meteor_speed = self._spin(playback, "流星片段速度", 25, 100, 100, "%", "meteor_speed")
        self.use_base = button("选为背景片段", self._choose_base)
        playback.addWidget(self.use_base)
        self.retain = QCheckBox("保留已结束的流星轨迹")
        self.retain.toggled.connect(lambda checked: self._set_value("retain", checked))
        playback.addWidget(self.retain)
        self.preview = button("预览变速", self.preview_effect)
        playback.addWidget(self.preview)
        self.original = button("返回原片", self._return_to_source)
        playback.addWidget(self.original)

        self.advanced_header, advanced = section(self.panel, "高级 · 检测与导出")
        self.info_label = label("", muted=True, wrap=True)
        advanced.addWidget(self.info_label)
        self.ignore = self._spin(advanced, "忽略画面底部", 0, 80, 0, "%", "ignore")
        self.transition = self._spin(advanced, "速度过渡", 0, 10, 1., " 秒", "transition", decimals=1)
        self.transition.setSingleStep(.1)
        self.before = self._spin(advanced, "片段向前多保留", 0, 60, 2, " 秒", "before", decimals=1)
        self.after = self._spin(advanced, "片段向后多保留", 0, 60, 2, " 秒", "after", decimals=1)
        self.background = QComboBox()
        self.background.addItems(("使用原视频片段做背景", "使用固定背景"))
        self.background.currentIndexChanged.connect(lambda index: self._set_value(
            "background", ("clip", "fixed")[index]))
        advanced.addWidget(self.background)
        self.clean = button("选择干净参考视频", self._choose_clean)
        advanced.addWidget(self.clean)
        self.quality = QComboBox()
        self.quality.addItems(ENCODING_QUALITIES)
        self.quality.currentIndexChanged.connect(lambda index: self._set_value("quality", index))
        advanced.addWidget(self.quality)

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
        self.live_count = label("", muted=True)
        live.addWidget(self.live_count)
        self.live_overlays = QListWidget()
        self.live_overlays.setObjectName("live_overlays")
        self.live_overlays.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        self.live_overlays.setFixedHeight(64)
        self.live_overlays.itemSelectionChanged.connect(self._live_overlays_changed)
        live.addWidget(self.live_overlays)
        live.addWidget(label("拖动原片段两端", muted=True))
        self.live_timeline = LiveSourceTimeline()
        self.live_timeline.boundsChanged.connect(self._live_bounds_changed)
        live.addWidget(self.live_timeline)
        self.live_range_readout = label("", muted=True)
        live.addWidget(self.live_range_readout)
        live.addWidget(label("随机出场区间（成片秒数）"))
        onset_row = QHBoxLayout()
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
        from studio_qt.widgets.video_onset_density import OnsetDensityEditor
        self.live_density_editor = OnsetDensityEditor()
        self.live_density_editor.setObjectName("live_density_editor")
        self.live_density_editor.pointsChanged.connect(self._live_density_changed)
        live.addWidget(self.live_density_editor)
        self.live_hint = label("", muted=True, wrap=True)
        live.addWidget(self.live_hint)
        self.live_preview = button("预览同屏", self._preview_live_same_screen, primary=True)
        self.live_preview.setObjectName("live_preview")
        self.panel.addWidget(self.live_panel)
        self._normal_widgets = [self.scan_button, self.candidate_count, self.candidates,
                                self.keep, self.reject, self.manual, self.details, self.boundaries,
                                self.playback_header, playback.parentWidget(),
                                self.advanced_header, advanced.parentWidget(),
                                *self.candidate_filter.buttons()]
        self.export_button = button("导出视频", self._open_export, primary=True)
        self.footer.add_button(self.export_button, primary=True)
        self.footer.add_button(self.live_preview)
        self.result_button = button("打开结果文件夹", self._open_result)
        self.footer.add_button(self.result_button, row=1)
        self.footer.show()

    def _spin(self, layout, title, low, high, default, suffix, key, *, decimals=0):
        container = QWidget()
        row = QHBoxLayout(container)
        row.setContentsMargins(0, 0, 0, 0)
        caption = label(title)
        row.addWidget(caption, 1)
        field = QDoubleSpinBox() if decimals else QSpinBox()
        if decimals:
            field.setDecimals(decimals)
            field.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.PlusMinus)
        caption.setBuddy(field)
        field.setAccessibleName(title)
        field.setRange(low, high)
        field.setValue(default)
        field.setSuffix(suffix)
        if key == "transition":
            field.valueChanged.connect(lambda value: self._set_value(key, round(value * 10)))
        elif key is not None:
            field.valueChanged.connect(lambda value: self._set_value(key, value))
        row.addWidget(field)
        layout.addWidget(container)
        return field

    def _choose_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "导入视频", "", filter_for(VIDEO_SUFFIXES, "视频"))
        if paths:
            self.import_paths(paths)

    def _choose_folder(self):
        picked = QFileDialog.getExistingDirectory(self, "导入视频文件夹")
        if picked:
            self.import_paths([picked])

    def _choose_clean(self):
        picked, _ = QFileDialog.getOpenFileName(self, "选择干净参考视频", "", filter_for(VIDEO_SUFFIXES, "视频"))
        if picked and str(Path(picked).resolve()) == self.current:
            self.window_api.show_error("请选择与源视频同尺寸和帧率的干净参考视频")
        elif picked:
            self._set_value("clean", str(Path(picked).resolve()))
            self.clean.setToolTip(picked)

    def import_paths(self, paths):
        try:
            selected = discover_paths(paths, VIDEO_SUFFIXES)
            if not selected:
                raise ValueError("未找到可导入的视频")
        except (OSError, ValueError) as exc:
            self.window_api.show_error(f"无法导入视频：{exc}")
            return
        self.paths = list(dict.fromkeys([*self.paths, *selected]))
        for path in selected:
            self.states.setdefault(path, _initial())
        if not self.current:
            self.select_photo(selected[0])
        self._queue_posters()
        self._refresh()
        self._show_workflow_status()
        self.window_api.changed()

    def select_photo(self, path):
        if path in self._clip_cards:
            self._play_clip_card(path)
            return
        if path == self.current:
            if self._clip_preview_active:
                self._clip_preview_active = False
                self._filmstrip_focus = path
                self._return_to_source()
                self.canvas.set_candidates([])
                self.refresh_filmstrip()
                self.window_api.show_status("已返回原视频，可播放完整原片", module=self)
            return
        if path not in self.states:
            return
        self._stop_playback()
        self._serial += 1
        self._frame_wanted = None
        self._start_frame = None
        self._cancel_drawing()
        self.current = path
        self._filmstrip_focus = path
        self._clip_preview_active = False
        self.info = None
        self.canvas.set_image(None)
        self._canvas_path = ""
        self._play_kind = "source"
        self.timeline.reset_view()
        self._refresh()
        self._probe()
        self.window_api.remember_view()

    def refresh_filmstrip(self):
        items = [
            {"path": path, "kind": "video", "thumbnail": self._poster_frames.get(path),
             "title": "原视频" if path == self.current else Path(path).stem,
             "badge": "原片", "tooltip": f"播放完整原视频：{path}"} for path in self.paths]
        self._clip_cards = {}
        if (self.mode == 0 and self.data and
                (self.data["scans"][0].get("candidates") or self.data["scans"][0].get("manual_ranges"))):
            from video_live_same_screen import list_selected_tracks

            project = self._live_project()
            rows = list_selected_tracks(project)
            fps = self.info.fps if self.info else float((project.get("info") or {}).get("fps") or 25)
            live = self._live_state()
            base = live["base_index"]
            overlays = set(live["overlay_indices"])
            rows = sorted(rows, key=lambda row: (0 if row["index"] == base else
                                                 1 if len(row["members"]) > 1 or "已调边界" in row["label"] else
                                                 2 if row["index"] in overlays else 3,
                                                 row["start"], row["index"]))
            for row in rows:
                key = f"meteor-clip:{self.current}:{row['index']}"
                self._clip_cards[key] = row
                members = [project["candidates"][index] for index in row["members"]]
                thumb = max(members, key=lambda item: item.get("score", 0)).get("thumbnail_frame") if members else None
                frame = max(row["start"], min(row["end"] - 1,
                            int(thumb) if thumb is not None else (row["start"] + row["end"] - 1) // 2))
                badge = ("底片" if row["index"] == base else "叠加" if row["index"] in overlays else
                         "已合并" if len(row["members"]) > 1 else "手调" if "已调边界" in row["label"] else "入选")
                items.append({"path": key, "kind": "video_clip", "video_clip_source": self.current,
                              "video_clip_frame": frame, "video_clip_crop": self._clip_thumbnail_crop(members),
                              "title": f"#{row['index'] + 1} · {_time(row['start'], fps)}" if row["index"] >= 0 else
                                       f"手动 · {_time(row['start'], fps)}",
                              "badge": badge, "state": "keep",
                              "tooltip": f"点击播放原片 {_time(row['start'], fps)}–{_time(row['end'], fps)} · {row['label']}"})
        focus = self._filmstrip_focus if self._filmstrip_focus in {item["path"] for item in items} else self.current
        self.window_api.set_filmstrip(self, items, focus, preserve_scroll=True)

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

    def _play_clip_card(self, key):
        row = self._clip_cards.get(key)
        if row is None or self.info is None or self.mode != 0:
            return
        self._return_to_source()
        self._clip_preview_active = True
        self._filmstrip_focus = key
        if row["index"] >= 0:
            self.data["active"][0] = row["index"]
            self._refresh_candidates()
        self.canvas.set_candidates([])
        padding = round(.25 * self.info.fps)
        lead = max(0, row["start"] - padding)
        self._review_end = min(self.info.frames - 1, row["end"] - 1 + padding)
        self.timeline.setValue(lead)
        self._timer.start(max(15, round(1000 / self.info.fps)))
        self._update_play_caption()
        self.refresh_filmstrip()
        self.window_api.show_status(
            f"正在播放原片流星片段 {_time(row['start'], self.info.fps)}–{_time(row['end'], self.info.fps)}",
            module=self)

    def filmstrip_menu(self, path, position):
        if path not in self._clip_cards:
            return super().filmstrip_menu(path, position)
        menu = QMenu(self)
        menu.addAction("播放原片段", lambda: self._play_clip_card(path))
        menu.addAction("打开原视频文件夹", lambda: show_folder(Path(self.current).parent))
        menu.exec(position)

    def _probe(self):
        if not self.current:
            return
        path = self.current
        from video_meteor_core import probe_video

        self._run("probe", lambda: (path, probe_video(Path(path))))

    def _queue_posters(self):
        from video_meteor_core import read_video_frame

        def read(path):
            import cv2

            frame = read_video_frame(Path(path), 0)
            factor = min(1., 192 / frame.shape[1], 134 / frame.shape[0])
            if factor < 1.:
                frame = cv2.resize(frame, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
            return path, photo_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        for path in self.paths:
            if path != self.current and path not in self._poster_frames and path not in self._poster_pending:
                self._poster_pending.add(path)
                self._jobs.start(Job((self._generation, ("poster", path)),
                                     lambda item=path: read(item), self._signals), -1)

    def _rows(self):
        return self.data["scans"][self.mode].get("candidates", []) if self.data else []

    def _active(self):
        return self.data["active"][self.mode] if self.data else -1

    def _review_state(self, item, spans=None):
        if item.get("decision") == "exclude":
            return 3
        if self.mode == 0 and self.data:
            from video_live_same_screen import candidate_is_retained, manual_candidate_spans

            if spans is None:
                spans = manual_candidate_spans(self.data["scans"][0].get("manual_ranges"))
            return 2 if candidate_is_retained(item, spans) else 1
        return 2 if item.get("accepted") else 1

    def _refresh_candidates(self):
        rows = self._rows()
        scope = self.candidate_filter.checkedId()
        fps = self.info.fps if self.info else 1
        from studio_qt.theme import STATE_COLORS
        from video_live_same_screen import manual_candidate_spans

        spans = manual_candidate_spans(self.data["scans"][0].get("manual_ranges")) if self.data and self.mode == 0 else []

        captions = {1: ("待复核", "review"), 2: ("已入选", "keep"), 3: ("已排除", "reject")}
        totals = dict.fromkeys(captions, 0)
        scroll = self.candidates.verticalScrollBar().value()
        with QSignalBlocker(self.candidates):
            self.candidates.clear()
            for index, item in enumerate(rows):
                state = self._review_state(item, spans)
                totals[state] += 1
                if scope and state != scope:
                    continue
                caption, color = captions[state]
                moment = item.get("thumbnail_frame", item["frame"])
                row = QListWidgetItem(f"{caption} · {_time(moment, fps)}", self.candidates)
                row.setData(Qt.ItemDataRole.UserRole, index)
                row.setForeground(QColor(STATE_COLORS[color]))
                row.setToolTip(item.get("reason", "") or f"第 {moment} 帧")
                if index == self._active():
                    self.candidates.setCurrentItem(row)
            self.candidates.verticalScrollBar().setValue(scroll)
        self.candidate_count.setText(f"待复核 {totals[1]} · 入选 {totals[2]} · 排除 {totals[3]}")

    def _candidate_filter_changed(self):
        self._refresh_candidates()
        self._mark_timeline()
        self.window_api.changed()

    def _choose_review_project(self):
        picked, _ = QFileDialog.getOpenFileName(self, "导入已筛选的视频项目", "", "流星视频筛选项目 (*.json)")
        if picked:
            try:
                self.import_interval_project(Path(picked))
            except (OSError, ValueError, TypeError, KeyError) as exc:
                self.window_api.show_error(f"无法导入筛选项目：{exc}", module=self)

    def import_interval_project(self, source):
        """Read an established interval JSON; Qt owns only an in-memory copy."""
        project = json.loads(Path(source).read_text(encoding="utf-8"))
        if not isinstance(project, dict) or project.get("workflow") != "meteor_intervals":
            raise ValueError("请选择视频流星剪辑保存的区间项目 JSON")
        if not isinstance(project.get("candidates"), list):
            raise ValueError("项目缺少流星筛选结果")
        video = Path(project.get("video_path") or "").expanduser().resolve()
        if not video.is_file():
            raise ValueError(f"原视频不存在：{video}")
        path = str(video)
        imported = deepcopy(project)
        imported["video_path"] = path
        state = _initial()
        state["scans"][0] = imported
        state["live"] = _imported_live_settings(imported)
        state["ignore"] = int(imported.get("ignore_bottom", 0))
        state["before"] = float(imported.get("before_seconds", 2))
        state["after"] = float(imported.get("after_seconds", 2))
        state["transition"] = round(float(imported.get("transition_seconds", 1)) * 10)
        if imported.get("quality") in ENCODING_QUALITIES:
            state["quality"] = ENCODING_QUALITIES.index(imported["quality"])
        active = imported.get("selected_candidate_index", -1)
        if isinstance(active, int) and 0 <= active < len(imported["candidates"]):
            state["active"][0] = active
        self.paths = list(dict.fromkeys([*self.paths, path]))
        self.states[path] = state
        self._live_cache_key = None
        self._live_layer_cache = {}
        self._live_open = False
        self.candidate_filter.button(2).setChecked(True)
        if self.current == path:
            self._return_to_source()
            self._refresh()
            self._probe()
        else:
            self.select_photo(path)
        self.mode = 0
        self._refresh()
        self._queue_posters()
        self.window_api.changed()
        self.window_api.show_status(f"已导入 {len(imported['candidates'])} 条筛选结果，可打开同屏", module=self)

    def _live_state(self):
        if self.data is None:
            return _initial_live()
        current = self.data.get("live")
        if not isinstance(current, dict):
            current = {}
        merged = {**_initial_live(), **current}
        self.data["live"] = merged
        return merged

    def _live_project(self, state=None, path=None):
        state = state or self.data
        project = state["scans"][0]
        if not project.get("candidates") and not project.get("manual_ranges"):
            raise ValueError("请先筛选并入选流星")
        result = dict(project)
        result["video_path"] = str(path or self.current)
        if self.info is not None and not result.get("info"):
            result["info"] = asdict(self.info)
        return result

    def _live_request(self, state=None, path=None, info=None):
        from video_live_same_screen import live_same_screen_timing

        state = state or self.data
        live = {**_initial_live(), **state.get("live", {})}
        base = live["base_index"]
        overlays = list(live["overlay_indices"])
        if base is None or not overlays:
            raise ValueError("请选择一颗作原片背景，再选择至少一颗叠加流星")
        indices = [base, *[index for index in overlays if index != base]]
        project = self._live_project(state, path)
        options = {"onset_min_seconds": float(live["onset_min"]),
                   "onset_max_seconds": float(live["onset_max"]),
                   "background_bounds": tuple(live["source_bounds"]) if live["source_bounds"] else None}
        if live.get("density") is not None:
            options["onset_density"] = live["density"]
        timing = live_same_screen_timing(project, indices, base, info or self.info, **options)
        return project, indices, base, options, timing

    def _open_live_same_screen(self):
        if not self.data or self.mode != 0:
            return
        self._return_to_source()
        self._live_open = True
        self._refresh()
        self.window_api.show_status("选择原片背景与叠加流星，拖动片段两端后预览", module=self)

    def _close_live_same_screen(self):
        self._return_to_source()
        self._live_open = False
        self._refresh()

    def _live_base_changed(self, position):
        if self._binding or not self.data:
            return
        live = self._live_state()
        base = self.live_base.itemData(position)
        if base == live["base_index"]:
            return
        self._checkpoint()
        live["base_index"] = base
        live["source_bounds"] = None
        live["overlay_indices"] = [index for index in live["overlay_indices"] if index != base]
        self._return_to_source()
        self._refresh()
        self.window_api.changed()

    def _live_overlays_changed(self):
        if self._binding or not self.data:
            return
        selected = [item.data(Qt.ItemDataRole.UserRole) for item in self.live_overlays.selectedItems()]
        live = self._live_state()
        if selected == live["overlay_indices"]:
            return
        self._checkpoint()
        live["overlay_indices"] = selected
        self._return_to_source()
        self._refresh()
        self.window_api.changed()

    def _live_time_changed(self, *_):
        if self._binding or not self.data:
            return
        live = self._live_state()
        first, last = self.live_first_onset.value(), self.live_last_onset.value()
        if (first, last) == (live["onset_min"], live["onset_max"]):
            return
        live["onset_min"], live["onset_max"] = first, last
        self._refresh_live_plan()
        self.window_api.changed()

    def _live_preset_changed(self, position):
        if self._binding or not self.data:
            return
        from video_live_same_screen import ONSET_DENSITY_PRESETS

        preset = self.live_density_preset.itemData(position)
        if preset == "custom":
            return
        live = self._live_state()
        live["density_preset"] = preset
        live["density"] = None if preset == "original" else list(ONSET_DENSITY_PRESETS[preset])
        self._refresh_live_plan()
        self.window_api.changed()

    def _live_density_changed(self, points):
        if self._binding or not self.data:
            return
        live = self._live_state()
        live["density_preset"] = "custom"
        live["density"] = list(points)
        with QSignalBlocker(self.live_density_preset):
            self.live_density_preset.setCurrentIndex(self.live_density_preset.findData("custom"))
        self._refresh_live_plan()
        self.window_api.changed()

    def _live_bounds_changed(self, bounds):
        if self._binding or not self.data:
            return
        live = self._live_state()
        prior = live["source_bounds"]
        live["source_bounds"] = list(bounds)
        try:
            self._live_request()
        except (ValueError, TypeError) as exc:
            live["source_bounds"] = prior
            self._refresh_live_plan()
            self.live_hint.setText(str(exc))
            self.live_hint.show()
            return
        self._refresh_live_plan()
        self.window_api.changed()

    def _refresh_live_panel(self):
        active = bool(self._live_open and self.mode == 0)
        self.open_live_same_screen.setVisible(self.mode == 0 and not active)
        self.live_back.setVisible(active)
        self.import_review.setVisible(self.mode == 0 and not active)
        self.live_panel.setVisible(active)
        self.live_preview.setVisible(active)
        for index, widget in enumerate(self._normal_widgets):
            if index not in (9, 11):
                widget.setVisible(not active)
        # Section bodies retain their expanded/collapsed state when returning.
        self._normal_widgets[9].setVisible(not active and self.playback_header.isChecked())
        self._normal_widgets[11].setVisible(not active and self.advanced_header.isChecked())
        if not active:
            self._update_selection_controls()
            self.export_button.setText("导出视频")
            return
        self.summary.setText(f"实拍流星同屏 · {Path(self.current).name if self.current else '等待导入视频'}")
        self.export_button.setText("导出所选同屏")
        self._refresh_live_tracks()

    def _refresh_live_tracks(self):
        from video_live_same_screen import list_selected_tracks

        live = self._live_state()
        project = self._live_project() if self.data and self.data["scans"][0].get("candidates") else None
        rows = list_selected_tracks(project) if project else []
        fingerprints = {str(row["index"]): _live_fingerprint(project, row) for row in rows if row["eligible"]}
        saved = live.get("fingerprints") or {}
        valid = {row["index"]: row for row in rows if row["eligible"]}
        base = live["base_index"]
        if base not in valid or (str(base) in saved and saved[str(base)] != fingerprints.get(str(base))):
            live["base_index"] = None
            live["source_bounds"] = None
        live["overlay_indices"] = [index for index in live["overlay_indices"]
                                   if index in valid and valid[index]["overlay_eligible"] and
                                   (str(index) not in saved or saved[str(index)] == fingerprints[str(index)]) and
                                   index != live["base_index"]]
        live["fingerprints"] = {str(index): fingerprints[str(index)] for index in
                                [live["base_index"], *live["overlay_indices"]] if index in valid}
        self._live_rows = rows
        self._live_overlay_rows = [row for row in rows if row["overlay_eligible"] and
                                   row["index"] != live["base_index"]]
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
        with QSignalBlocker(self.live_base), QSignalBlocker(self.live_overlays), QSignalBlocker(self.live_first_onset), QSignalBlocker(self.live_last_onset), QSignalBlocker(self.live_density_preset):
            self.live_base.clear()
            self.live_base.addItem("选择一颗原片流星…", None)
            for row in rows:
                if row["eligible"]:
                    self.live_base.addItem(caption(row), row["index"])
                    self.live_base.setItemData(self.live_base.count() - 1, row["label"], Qt.ItemDataRole.ToolTipRole)
            self.live_base.setCurrentIndex(max(0, self.live_base.findData(live["base_index"])))
            self.live_overlays.clear()
            for row in self._live_overlay_rows:
                item = QListWidgetItem(caption(row))
                item.setData(Qt.ItemDataRole.UserRole, row["index"])
                item.setToolTip(row["label"])
                self.live_overlays.addItem(item)
                item.setSelected(row["index"] in live["overlay_indices"])
            self.live_first_onset.setValue(float(live["onset_min"]))
            self.live_last_onset.setValue(float(live["onset_max"]))
            self.live_density_preset.setCurrentIndex(max(0, self.live_density_preset.findData(live["density_preset"])))
        base_row = valid.get(live["base_index"])
        self.live_base_detail.setText(f"原片 {_time(base_row['start'], fps)}–{_time(base_row['end'], fps)} · 1×"
                                      if base_row and self.info else "请选择背景流星；原视频将原速播放")
        self.live_count.setText(f"可叠加 {len(self._live_overlay_rows)} 条 · 已选 {len(live['overlay_indices'])} 条")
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
        if self.info is None:
            self.live_hint.setText("正在读取原片信息…" if self.current else "先导入视频或筛选项目")
            self.live_hint.show()
            self.live_preview.setEnabled(False)
            self.export_button.setEnabled(False)
            self.live_timeline.hide()
            self.live_range_readout.hide()
            return
        try:
            _, _, _, _, plan = self._live_request()
        except (ValueError, TypeError, KeyError) as exc:
            self.live_hint.setText(str(exc))
            self.live_hint.show()
            self.live_preview.setEnabled(False)
            self.export_button.setEnabled(False)
            self.live_timeline.hide()
            self.live_range_readout.hide()
            return
        self.live_timeline.show()
        self.live_range_readout.show()
        base = next(row for row in self._live_rows if row["index"] == live["base_index"])
        self.live_timeline.set_plan(fps=self.info.fps, frames=self.info.frames,
                                    base=(base["start"], base["end"]),
                                    bounds=(plan["source_start"], plan["source_end"]),
                                    required_end=plan["required_source_end"])
        self.live_range_readout.setText(f"原片 {_time(plan['source_start'], self.info.fps)}–{_time(plan['source_end'], self.info.fps)} · {(plan['output_frames'] / self.info.fps):.2f} 秒")
        first, last = live["onset_min"], live["onset_max"]
        actual = [max(0., min(1., ((plan["onset"] + delay) / self.info.fps - first) / max(.001, last - first)))
                  for delay in plan["overlay_offsets"].values()]
        self.live_density_editor.set_points(points, actual_onsets=actual)
        self.live_hint.hide()
        self.live_preview.setEnabled(not self._prepare_pending)
        self.export_button.setEnabled(not self._prepare_pending)

    def _set_mode(self, mode):
        if self.mode != mode:
            self._live_open = False
            self.mode = mode
            self._start_frame = None
            self._cancel_drawing()
            self._return_to_source()
            self._refresh()
            self._show_workflow_status()
            self.window_api.changed()

    def status_message(self):
        if self._scan_pending:
            return "正在扫描流星候选…"
        if self.paths:
            task = "复核候选或尝试同屏预览" if self.mode else "扫描流星或标记流星片段"
            return f"已导入 {len(self.paths)} 段视频 · {task}"
        return "导入要处理的实拍视频或延时视频"

    def hideEvent(self, event):
        super().hideEvent(event)
        self._pause_review()

    def _set_value(self, key, value):
        if not self.data or self._binding or self.data[key] == value:
            return
        self._checkpoint()
        self.data[key] = value
        if key in {"background_speed", "meteor_speed", "transition", "background", "retain", "clean"}:
            self._return_to_source()
        self._refresh()
        self.window_api.changed()

    def _refresh(self):
        self._binding = True
        try:
            self._refresh_bound()
        finally:
            self._binding = False

    def _refresh_bound(self):
        self.modes.button(self.mode).setChecked(True)
        rows = self._rows()
        name = Path(self.current).name if self.current else "等待导入视频"
        contents = "可以扫描流星或手动标记" if self.info and not rows else ""
        self.summary.setText(name + (f"\n{contents}" if contents else ""))
        self._refresh_candidates()
        self._update_selection_controls()
        self.scan_button.setEnabled(self.info is not None and not self._scan_pending)
        self.manual.setEnabled(self.info is not None and self._play_kind == "source")
        self.manual.setText("描画流星轨迹" if self.mode else
                            "标记片段终点" if self._start_frame is not None else "标记片段起点")
        self.play.setEnabled(self.info is not None)
        self.timeline.setEnabled(self.info is not None)
        self.export_button.setEnabled(self.can_export())
        self.export_button.setToolTip("" if self.can_export() else "请先确认至少一个流星候选")
        self.preview.setEnabled(self.can_export() and not self._prepare_pending)
        self.preview.setText("预览同屏" if self.mode else "预览变速")
        self.original.setVisible(self._play_kind != "source")
        self.playback_header.setText("同屏设置" if self.mode else "变速设置")
        self.use_base.setVisible(bool(self.mode))
        self.retain.setVisible(bool(self.mode))
        self.background.setVisible(bool(self.mode))
        self.clean.setVisible(bool(self.mode))
        for field in (self.background_speed, self.meteor_speed, self.transition, self.before, self.after):
            field.parentWidget().setVisible(not self.mode)
        self.result_button.setVisible(bool(self.data and self.data["result"][self.mode]))
        self.info_label.setText(f"{self.info.width} × {self.info.height} · {self.info.fps:.2f} 帧/秒\n"
                                f"源码率 {self.info.bitrate / 1e6:.2f} Mbps" if self.info else "")
        if self.data:
            for key in ("meteor_speed", "background_speed", "before", "after", "ignore"):
                getattr(self, key).setValue(self.data[key])
            self.transition.setValue(self.data["transition"] / 10)
            self.retain.setChecked(self.data["retain"])
            self.background.setCurrentIndex(0 if self.data["background"] == "clip" else 1)
            self.quality.setCurrentIndex(self.data["quality"])
            self.clean.setToolTip(self.data["clean"])
        self._refresh_live_panel()
        self._mark_timeline()
        self.refresh_filmstrip()

    def _update_selection_controls(self):
        rows, active = self._rows(), self._active()
        selected = bool(self.info and 0 <= active < len(rows))
        self.keep.setEnabled(selected)
        self.reject.setEnabled(selected)
        self.use_base.setEnabled(selected and rows[active].get("accepted", False))
        self.details.setText(self._candidate_details())
        self.details.setVisible(bool(self.details.text()))
        self.boundaries.setVisible(selected)
        if selected:
            row = rows[active]
            fps = self.info.fps
            for field, frame in ((self.start_seconds, row["frame"]),
                                 (self.end_seconds, row.get("last_frame", row["frame"]))):
                with QSignalBlocker(field):
                    field.setRange(0., (self.info.frames - 1) / fps)
                    field.setSingleStep(1. / fps)
                    field.setValue(frame / fps)

    def _edit_boundary(self, start):
        active = self._active()
        if self._binding or not self.info or not 0 <= active < len(self._rows()):
            return
        row = self._rows()[active]
        lo, hi = row["frame"], row.get("last_frame", row["frame"])
        old = lo, hi
        if start:
            lo = min(hi, round(self.start_seconds.value() * self.info.fps))
        else:
            hi = max(lo, round(self.end_seconds.value() * self.info.fps))
        lo, hi = max(0, lo), min(self.info.frames - 1, hi)
        if (lo, hi) != old:
            self._checkpoint()
            if self.mode and self.data["base_frame"] == row["frame"]:
                self.data["base_frame"] = lo
            row.update(frame=lo, last_frame=hi, thumbnail_frame=max(lo, min(hi, row.get("thumbnail_frame", lo))))
            self._return_to_source()
            self.timeline.setValue(lo if start else hi)
            self._overlay(self._source_frame)
            self._refresh_candidates()
            self._mark_timeline()
            self.window_api.changed()
        self._update_selection_controls()

    def _candidate_details(self):
        rows = self._rows()
        if not 0 <= self._active() < len(rows):
            return ""
        item = rows[self._active()]
        if self.mode and self.data["base_frame"] == item["frame"]:
            return "已选为同屏背景片段"
        if item.get("ground_review_risk") not in (None, "", "clear"):
            return "请检查候选是否来自地景或灯光"
        return ""

    def _mark_timeline(self):
        if self.info is None or self._play_kind == "same":
            self.timeline.marks = []
        else:
            from bisect import bisect_left
            from video_live_same_screen import manual_candidate_spans

            spans = manual_candidate_spans(self.data["scans"][0].get("manual_ranges")) if self.mode == 0 else []

            def output_frame(frame):
                return bisect_left(self._positions, frame) if self._play_kind == "retime" else frame

            scope = self.candidate_filter.checkedId()
            self.timeline.marks = [
                (output_frame(row["frame"]), output_frame(row.get("last_frame", row["frame"])),
                 {1: "#c7a368", 2: "#62b88a", 3: "#92777a"}[state], index,
                 index == self._active()) for index, row in enumerate(self._rows())
                if (state := self._review_state(row, spans)) == scope or scope == 0]
        self.timeline.update()

    def _select_candidate_item(self, item, _previous):
        if item is not None:
            self._select_candidate(item.data(Qt.ItemDataRole.UserRole))

    def _preview_candidate_item(self, item):
        self._review_candidate(item.data(Qt.ItemDataRole.UserRole))

    def _select_candidate(self, index, *, locate=True):
        if self._binding or not self.info or not 0 <= index < len(self._rows()):
            return
        self.data["active"][self.mode] = index
        self._return_to_source()
        item = self._rows()[index]
        if locate:
            self.timeline.setValue(item.get("thumbnail_frame", item["frame"]))
        self._overlay(self._source_frame)
        self._update_selection_controls()
        self._mark_timeline()
        self.window_api.remember_view()

    def _review_candidate(self, index):
        if not self.info or not 0 <= index < len(self._rows()):
            return
        item = self._rows()[index]
        scope = self.candidate_filter.checkedId()
        if scope and scope != self._review_state(item):
            self.candidate_filter.button(0).setChecked(True)
        self._select_candidate(index, locate=False)
        with QSignalBlocker(self.candidates):
            for visible in range(self.candidates.count()):
                candidate = self.candidates.item(visible)
                if candidate.data(Qt.ItemDataRole.UserRole) == index:
                    self.candidates.setCurrentItem(candidate)
                    break
            else:
                self._refresh_candidates()
        start, end = item["frame"], item.get("last_frame", item["frame"])
        transition = min(1., self.data["transition"] / 10) if not self.mode else .5
        padding = round(transition * self.info.fps)
        before = max((row.get("last_frame", row["frame"]) + 1 for row in self._rows()
                      if row.get("last_frame", row["frame"]) < start), default=0)
        after = min((row["frame"] - 1 for row in self._rows() if row["frame"] > end),
                    default=self.info.frames - 1)
        lead, stop = max(before, start - padding), min(after, end + padding)
        self.timeline.setValue(lead)
        if stop > lead:
            self._review_end = stop
            self._timer.start(max(15, round(1000 / self.info.fps)))
            self._update_play_caption()

    def _overlay(self, index):
        active = self._active()
        rows = self._rows()
        if (self._clip_preview_active or self.info is None or self._play_kind != "source" or
                not 0 <= active < len(rows)):
            self.canvas.set_candidates([])
            return
        row = rows[active]
        start_marker = row["frame"]
        end_marker = max(row.get("last_frame", start_marker), row.get("thumbnail_frame", start_marker))
        if not start_marker <= index <= end_marker:
            self.canvas.set_candidates([])
            return
        width, height = self.info.width, self.info.height
        guides = [{"points": ((x1 * width, y1 * height), (x2 * width, y2 * height)),
                   "state": "meteor" if self._review_state(row) == 2 else "pending"}
                  for x1, y1, x2, y2 in row.get("lines", [])]
        self.canvas.set_candidates(guides)

    def _judge(self, keep):
        active = self._active()
        if not 0 <= active < len(self._rows()):
            return
        from video_workflow import set_candidate_decision

        self._checkpoint()
        if self.mode:
            row = self._rows()[active]
            row.update(accepted=keep, decision="meteor" if keep else "exclude")
            if not keep and self.data["base_frame"] == row["frame"]:
                self.data["base_frame"] = None
        else:
            set_candidate_decision(self._rows()[active], keep)
        self._return_to_source()
        self._refresh()
        self._overlay(self._source_frame)
        self.window_api.changed()

    def _choose_base(self):
        active = self._active()
        if 0 <= active < len(self._rows()) and self._rows()[active].get("accepted"):
            self._checkpoint()
            self.data["base_frame"] = self._rows()[active]["frame"]
            self.data["background"] = "clip"
            self._return_to_source()
            self._refresh()
            self.window_api.changed()

    def _manual(self):
        if not self.info:
            return
        if self.mode:
            self._draw_track = True
            self.canvas.setCursor(Qt.CursorShape.CrossCursor)
            self.window_api.show_status("在当前帧沿流星从一端拖到另一端")
        elif self._start_frame is None:
            self._start_frame = self._source_frame
            self.manual.setText("标记片段终点")
            self.window_api.show_status("移动时间线，标出流星片段的终点")
        else:
            start, end = sorted((self._start_frame, self._source_frame))
            self._start_frame = None
            self._add_manual({"frame": start, "last_frame": end, "thumbnail_frame": start,
                              "lines": [], "score": 100, "reason": "手动标记片段"})

    def _track_press(self, point, mouse_button, _modifiers):
        if self._draw_track and mouse_button == Qt.MouseButton.LeftButton:
            self._track_start = point

    def _track_drag(self, point, _mouse_button, _modifiers):
        if self._track_start is not None:
            self.canvas.set_ink([self._track_start, point], 2)

    def _track_release(self, point, _mouse_button, _modifiers):
        first = self._track_start
        if first is None:
            return
        self._cancel_drawing()
        if (first - point).manhattanLength() < 3 or not self.info:
            return
        width, height = self.info.width, self.info.height
        segment = [max(0., min(1., coordinate)) for coordinate in
                   (first.x() / width, first.y() / height, point.x() / width, point.y() / height)]
        self._add_manual({"frame": self._source_frame, "score": 100, "lines": [segment]})

    def _cancel_drawing(self):
        self._draw_track = False
        self._track_start = None
        self.canvas.unsetCursor()
        self.canvas.set_ink([])

    def _add_manual(self, item):
        self._checkpoint()
        project = self.data["scans"][self.mode]
        rows = project.setdefault("candidates", [])
        item.update(accepted=True, decision="meteor")
        rows.append(item)
        self.data["active"][self.mode] = len(rows) - 1
        self._refresh()
        self._overlay(self._source_frame)
        self.window_api.changed()

    def scan(self):
        if self._scan_pending or not self.info:
            return
        source, mode, generation = self.current, self.mode, self._generation
        state = deepcopy(self.data)
        self._scan_pending = True
        self._refresh()
        self.window_api.show_progress("正在扫描流星候选…", 0, 0)

        def update(value, message):
            self._signals.progress.emit((generation, value, 100, message))

        def work():
            from video_workflow import initial_interval_project, scan_review

            path = Path(source)
            info, events, risks, _ = scan_review(path, state["ignore"], "auto", update)
            project = initial_interval_project(path, info, events, risks, 50, state["ignore"], "auto")
            return source, mode, project

        self._run("scan", work)

    def _range_max(self):
        if self._play_kind == "same" and self._same_preview:
            return self._same_preview.total - 1
        if self._play_kind == "retime":
            return len(self._positions) - 1
        return self.info.frames - 1 if self.info else 0

    def _set_timeline(self, frame):
        self.timeline.fps = self.info.fps if self.info else 1.0
        maximum = max(0, self._range_max())
        changed_range = self.timeline.maximum() != maximum
        self.timeline.blockSignals(True)
        self.timeline.setRange(0, maximum)
        self.timeline.setValue(frame)
        self.timeline.blockSignals(False)
        if changed_range:
            self.timeline.reset_view()
        self._seek(self.timeline.value())
        self._mark_timeline()

    def _seek(self, frame):
        if not self.info:
            return
        self.timeline.follow(frame)
        fps = self.info.fps
        self.time.setText(f"{_time(frame, fps)} / {_time(self._range_max() + 1, fps)}")
        if self._play_kind == "same":
            self._same_preview.request(frame)
            self._same_timer.start()
            return
        if self._play_kind == "retime":
            frame = min(self.info.frames - 1, max(0, round(self._positions[frame])))
        self._source_frame = frame
        if self._play_kind == "source":
            self.data["frame"] = frame
        self._frame_wanted = (self._serial, self.current, frame)
        self._request_frame()

    def _request_frame(self):
        if self._frame_pending or not self._frame_wanted:
            return
        serial, source, index = self._frame_wanted
        self._frame_wanted = None
        self._frame_pending = True

        def work():
            import cv2

            if source != self._capture_path:
                if self._capture is not None:
                    self._capture.release()
                self._capture = cv2.VideoCapture(source)
                self._capture_path = source
                self._capture_next = 0
            if index != self._capture_next:
                self._capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = self._capture.read()
            if not ok:
                self._capture_next = -1
                raise ValueError(f"无法读取第 {index} 帧")
            self._capture_next = index + 1
            factor = min(1., 1440 / max(frame.shape[:2]))
            if factor < 1.:
                frame = cv2.resize(frame, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
            return photo_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        self._frame_pool.start(Job((serial, source, index), work, self._frames))

    def _display_frame(self, key, image):
        self._frame_pending = False
        serial, source, index = key
        if source in self.states and source not in self._poster_frames:
            self._poster_frames[source] = image.scaled(192, 134, Qt.AspectRatioMode.KeepAspectRatio,
                                                       Qt.TransformationMode.SmoothTransformation)
            self.refresh_filmstrip()
        if (serial, source, index) == (self._serial, self.current, self._source_frame) and self.info:
            self._place_frame(image)
            self._overlay(index)
        self._request_frame()

    def _frame_error(self, key, error, details):
        self._frame_pending = False
        if key[0] == self._serial:
            self.window_api.show_error(f"无法播放视频：{error}", details, module=self)
            self._timer.stop()
            self._update_play_caption()
        self._request_frame()

    def _place_frame(self, image):
        self.canvas.set_image(image, self._canvas_path == self.current,
                              native_size=(self.info.width, self.info.height))
        self._canvas_path = self.current
        self.window_api.set_image_info(self, self.info.width, self.info.height)

    def _toggle_play(self):
        if not self.info:
            return
        if self._timer.isActive():
            self._pause_review()
        else:
            if self.timeline.value() >= self.timeline.maximum():
                self.timeline.setValue(0)
            self._timer.start(max(15, round(1000 / self.info.fps)))
        self._update_play_caption()

    def _update_play_caption(self):
        self.play.setText("暂停播放" if self._timer.isActive() else
                          "播放原片" if self._play_kind == "source" else "播放预览")

    def _tick(self):
        if self._frame_pending or self._same_timer.isActive():
            return
        end = self.timeline.maximum() if self._review_end is None else self._review_end
        if self.timeline.value() < end:
            self.timeline.setValue(self.timeline.value() + 1)
        else:
            self._pause_review()

    def _poll_same_screen(self):
        if self._same_preview is None:
            self._same_timer.stop()
            return
        if self._same_preview.error is not None:
            self.window_api.show_error(f"同屏预览失败：{self._same_preview.error}", module=self)
            self._return_to_source()
            return
        pixels = self._same_preview.get(self.timeline.value())
        if pixels is not None:
            import cv2

            self._same_timer.stop()
            self._place_frame(photo_image(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)))

    def _stop_playback(self):
        self._timer.stop()
        self._review_end = None
        self._same_timer.stop()
        if self._same_preview is not None:
            self._same_preview.close()
            self._same_preview = None

    def _pause_review(self):
        self._timer.stop()
        self._review_end = None
        self._update_play_caption()

    def _return_to_source(self):
        previous = self._play_kind
        self._stop_playback()
        self._play_kind = "source"
        if previous != "source" and self.info:
            self._serial += 1
            self._set_timeline(self.data["frame"])
        self.original.hide()
        self._update_play_caption()

    def preview_effect(self):
        if not self.can_export() or self._prepare_pending:
            return
        self._return_to_source()
        if self.mode:
            state, source = deepcopy(self.data), self.current
            self._prepare_pending = True
            self._refresh()
            self.window_api.show_status("正在提取流星并生成同屏预览…")
            self._run("same", lambda: (source, state, _same_screen_inputs(Path(source), state, lambda *_: None)))
        else:
            from video_intervals import source_positions

            self._positions = source_positions(_intervals(self.data, self.info), self.info.frames,
                                               self.info.fps, self.data["transition"] / 10)
            self._play_kind = "retime"
            self._set_timeline(0)
            self._refresh()
            self._toggle_play()

    def _live_cache_for(self, project, indices, base):
        source = Path(project["video_path"])
        stat = source.stat()
        identity = hashlib.sha256(json.dumps(
            [str(source), stat.st_size, stat.st_mtime_ns, project.get("info"),
             project.get("candidates"), project.get("manual_ranges"), indices, base],
            sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()
        if identity != self._live_cache_key:
            self._live_cache_key = identity
            self._live_layer_cache = {}
        return self._live_layer_cache

    def _preview_live_same_screen(self):
        if self._prepare_pending or not self._live_open or not self.info:
            return
        from video_live_same_screen import prepare_live_same_screen, live_same_screen_timing

        try:
            project, indices, base, options, _ = self._live_request()
        except (ValueError, TypeError, KeyError) as exc:
            self.window_api.show_error(f"无法预览实拍同屏：{exc}", module=self)
            return
        self._return_to_source()
        state, source = deepcopy(self.data), self.current
        cache = self._live_cache_for(project, indices, base)
        self._prepare_pending = True
        self._refresh()
        self.window_api.show_status("正在准备已选流星的原片画面…", module=self)

        def work():
            info, clips, _, suppressed = prepare_live_same_screen(
                project, indices, base, layer_cache=cache, **options)
            timing = live_same_screen_timing(project, indices, base, info, **options)
            return source, state, info, clips, suppressed, timing

        self._run("live", work)

    def _job_result(self, key, result):
        if key[0] != self._generation:
            return
        if isinstance(key[1], tuple) and key[1][0] == "poster":
            path, image = result
            self._poster_pending.discard(path)
            self._poster_frames[path] = image
            self.refresh_filmstrip()
        elif key[1] == "probe":
            source, info = result
            if source == self.current:
                self.info = info
                self._refresh()
                self._set_timeline(min(self.data["frame"], info.frames - 1))
        elif key[1] == "scan":
            source, mode, project = result
            self._scan_pending = False
            if source in self.states:
                before = self.states[source]["scans"][mode].get("candidates", [])
                kept = {(row["frame"], tuple(map(tuple, row.get("lines", [])))): row
                        for row in before if row.get("decision", "auto") != "auto"}
                for row in project["candidates"]:
                    identity = (row["frame"], tuple(map(tuple, row.get("lines", []))))
                    previous = kept.pop(identity, None)
                    if previous:
                        row.update(accepted=previous["accepted"], decision=previous["decision"])
                project["candidates"].extend(kept.values())
                self.states[source]["scans"][mode] = project
                self.states[source]["active"][mode] = -1
                self.window_api.changed()
            self._refresh()
            self.window_api.show_status(f"扫描完成 · {len(project['candidates'])} 个候选", module=self)
            self._overlay(self._source_frame)
        elif key[1] == "same":
            self._prepare_pending = False
            source, state, (info, clips, background, base, suppressed) = result
            compare_keys = ("scans", "clean", "base_frame", "background", "retain")
            if source == self.current and self.mode and all(state[k] == self.data[k] for k in compare_keys):
                from video_same_screen_preview import SameScreenPreview

                self._serial += 1
                self._play_kind = "same"
                self._same_preview = SameScreenPreview(background, clips, info, state["retain"],
                                                       Path(source), base, suppressed)
                self.canvas.set_candidates([])
                self._set_timeline(0)
                self._toggle_play()
                self.window_api.show_status("同屏预览已就绪", module=self)
            self._refresh()
        elif key[1] == "live":
            self._prepare_pending = False
            source, state, info, clips, suppressed, timing = result
            if (source == self.current and self.mode == 0 and self._live_open and
                    not self._clip_preview_active and
                    state.get("live") == self.data.get("live") and
                    state["scans"][0] == self.data["scans"][0]):
                from video_same_screen_preview import SameScreenPreview

                self._serial += 1
                self._play_kind = "same"
                self._same_preview = SameScreenPreview(
                    None, clips, info, False, Path(source), clips[0].start_frame, suppressed,
                    overlay_offsets=timing["overlay_offsets"],
                    base_source_bounds=(timing["source_start"], timing["source_end"]))
                self.canvas.set_candidates([])
                self._set_timeline(0)
                self._toggle_play()
                self.window_api.show_status("实拍同屏预览已就绪", module=self)
            self._refresh()

    def _job_error(self, key, error, details):
        if key[0] != self._generation:
            return
        if isinstance(key[1], tuple) and key[1][0] == "poster":
            self._poster_pending.discard(key[1][1])
            return
        if key[1] == "scan":
            self._scan_pending = False
        if key[1] in ("same", "live"):
            self._prepare_pending = False
        self._refresh()
        self.window_api.show_error(f"视频处理未完成：{error}", details, module=self)

    def _checkpoint(self):
        if self.data:
            self._history.append((self.current, deepcopy(self.data)))
            self._redo.clear()

    def can_undo(self):
        return bool(self._history)

    def can_redo(self):
        return bool(self._redo)

    def _restore_edit(self, previous, future):
        if previous:
            source, settings = previous.pop()
            future.append((source, deepcopy(self.states[source])))
            self.states[source] = settings
            if source != self.current:
                self.select_photo(source)
            else:
                self._return_to_source()
                self._refresh()
                self._overlay(self._source_frame)
            self.window_api.changed()

    def undo(self):
        self._restore_edit(self._history, self._redo)

    def redo(self):
        self._restore_edit(self._redo, self._history)

    def handle_key(self, event):
        if event.modifiers() != Qt.KeyboardModifier.NoModifier:
            return False
        key = event.key()
        if key == Qt.Key.Key_Space and self.info:
            if not event.isAutoRepeat():
                self._toggle_play()
            return True
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right) and self.info:
            if not self._timer.isActive():
                self.timeline.setValue(self.timeline.value() + (-1 if key == Qt.Key.Key_Left else 1))
                if not event.isAutoRepeat():
                    self.window_api.remember_view()
            return True
        if key == Qt.Key.Key_Escape and (self._draw_track or self._start_frame is not None):
            self._start_frame = None
            self._cancel_drawing()
            self._refresh()
            return True
        if key in (Qt.Key.Key_1, Qt.Key.Key_2, Qt.Key.Key_P, Qt.Key.Key_X) and 0 <= self._active() < len(self._rows()):
            if not event.isAutoRepeat():
                self._judge(key in (Qt.Key.Key_1, Qt.Key.Key_P))
            return True
        if key == Qt.Key.Key_N and self.info:
            if not event.isAutoRepeat():
                rows = self._rows()
                for offset in range(1, len(rows) + 1):
                    index = (self._active() + offset) % len(rows)
                    if self._review_state(rows[index]) == 1:
                        self._review_candidate(index)
                        break
                else:
                    self.window_api.show_status("没有待复核的候选", module=self)
            return True
        return False

    def can_export(self):
        if self._live_open and self.mode == 0:
            if self.info is None or self._prepare_pending:
                return False
            try:
                self._live_request()
                return True
            except (ValueError, TypeError, KeyError):
                return False
        return self.info is not None and any(self._review_state(row) == 2 for row in self._rows())

    def _open_export(self):
        self.window_api.open_export()

    def _open_result(self):
        if self.data and self.data["result"][self.mode]:
            show_folder(Path(self.data["result"][self.mode]))

    def export_outputs(self):
        if self._live_open and self.mode == 0:
            return [("live_same", "实拍流星同屏 MP4", True)]
        if self.mode:
            return [("same", "流星同屏 MP4", True)]
        return [("retime", "完整变速 MP4", True),
                ("clips", "单独流星片段 MP4", False), ("collection", "流星片段合集 MP4", False)]

    def export_description(self):
        if self._live_open and self.mode == 0:
            return "所选流星叠加到原片背景；背景和每颗流星均保持原速飞行。"
        return ("在同一画幅播放已入选流星，保留源视频画幅与帧率。" if self.mode else
                "按所选速度处理完整视频，也可导出入选流星的独立片段或合集。")

    def export_snapshot(self):
        from video_meteor_core import ffmpeg_executable

        if ffmpeg_executable() is None:
            self.window_api.open_settings()
            raise ValueError("请先在软件设置中选择 FFmpeg")
        if self._live_open and self.mode == 0:
            self._live_request()
        state = deepcopy(self.data)
        return {"mode": self.mode, "source": self.current, "info": asdict(self.info),
                "state": state, "live_open": bool(self._live_open and self.mode == 0),
                "inputs": [self.current] + ([state["clean"]] if self.mode and state["clean"] else [])}

    def export(self, snapshot, directory, options, progress=None):
        from video_clip_export import export_ranges
        from video_meteor_core import render_video

        progress = progress or (lambda *_: None)

        def update(value, message):
            progress(value, 100, message)

        state = snapshot["state"]
        path = Path(snapshot["source"])
        info = VideoInfo(**snapshot["info"])
        quality = ENCODING_QUALITIES[state["quality"]]
        destination = new_output_dir(str(directory), snapshot["inputs"], "流星视频")
        if snapshot.get("live_open"):
            from video_live_same_screen import render_selected_same_screen

            project, indices, base, live_options, _ = self._live_request(state, path, info)
            cache = self._live_cache_for(project, indices, base)
            render_selected_same_screen(project, indices, base,
                                        destination / f"{path.stem}_实拍同屏.mp4",
                                        progress=update, encoding_quality=quality,
                                        layer_cache=cache, **live_options)
        elif snapshot["mode"]:
            prepared_info, clips, background, base, suppressed = _same_screen_inputs(path, state, update)
            render_video(path, destination / f"{path.stem}_同屏.mp4", prepared_info, clips,
                         1., False, update, quality, same_screen=True, fixed_background=background,
                         retain_finished=state["retain"], base_clip_frame=base, suppressed_clips=suppressed)
        else:
            if options.get("retime"):
                render_video(path, destination / f"{path.stem}_变速.mp4", info, [], 1., False, update,
                             quality, intervals=_intervals(state, info), transition_seconds=state["transition"] / 10)
            for key, collection in (("clips", False), ("collection", True)):
                if options.get(key):
                    export_ranges(path, destination, info, [], update, quality,
                                  state["before"], state["after"], collection,
                                  source_ranges=_ranges(state, info))
        return destination

    def export_completed(self, directory, snapshot=None):
        if snapshot is None:
            snapshot = self.export_snapshot()
        source = snapshot["source"]
        if source in self.states:
            self.states[source]["result"][snapshot["mode"]] = str(directory)
            self._refresh()
            self.window_api.changed()

    def dump_state(self):
        return {"paths": self.paths, "current": self.current, "mode": self.mode,
                "live_open": self._live_open, "candidate_filter": self.candidate_filter.checkedId(),
                "states": self.states}

    def load_state(self, state):
        self._generation += 1
        self._serial += 1
        self._frame_wanted = None
        self._stop_playback()
        self._play_kind = "source"
        self.info = None
        self._scan_pending = self._prepare_pending = False
        self._start_frame = None
        self._cancel_drawing()
        self._history.clear()
        self._redo.clear()
        self.paths = list(state.get("paths", []))
        self.current = state.get("current", "")
        self.mode = state.get("mode", 0)
        self.states = {key: {**_initial(), **deepcopy(value)} for key, value in state.get("states", {}).items()}
        for value in self.states.values():
            value["live"] = {**_initial_live(), **(value.get("live") or {})}
        self._live_open = bool(state.get("live_open", False) and self.mode == 0)
        self._live_cache_key = None
        self._live_layer_cache = {}
        self._clip_preview_active = False
        self._filmstrip_focus = self.current
        if "candidate_filter" in state:
            scope = state["candidate_filter"]
        elif self.mode == 0 and self.data and any(row.get("accepted") or row.get("decision") == "edited"
                                                      for row in self._rows()):
            scope = 2
        else:
            scope = 0
        self.candidate_filter.button(scope if scope in (0, 1, 2, 3) else 0).setChecked(True)
        self._poster_frames = {key: value for key, value in self._poster_frames.items() if key in self.states}
        self._poster_pending.clear()
        self.canvas.set_image(None)
        self._canvas_path = ""
        self._refresh()
        self._probe()
        self._queue_posters()

    def shutdown(self):
        super().shutdown()
        self._stop_playback()
        self._serial += 1
        self._frame_wanted = None
        self._frame_pool.waitForDone(1000)
        if self._capture is not None and self._frame_pool.activeThreadCount() == 0:
            self._capture.release()
            self._capture = None
            self._capture_path = ""
