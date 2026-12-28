"""Transport, decoding and candidate review shared by the two video workflows."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

from studio_qt.history import history_edit

from PySide6.QtCore import QSignalBlocker, QThreadPool, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QButtonGroup, QComboBox, QDoubleSpinBox,
                               QFileDialog, QGridLayout, QHBoxLayout, QListWidget, QListWidgetItem,
                               QSlider, QSpinBox, QVBoxLayout, QWidget)

from output_paths import new_output_dir
from studio_qt.jobs import Job, JobSignals
from studio_qt.modules.workflow_widgets import WorkflowModule, button, discover_paths, filter_for, label, section, show_folder
from studio_qt.widgets.photo_canvas import photo_image
from video_meteor_core import ENCODING_QUALITIES, VIDEO_SUFFIXES


def video_setting_caption(_module, key, value):
    return {
        "background_speed": "调整背景播放速度", "meteor_speed": "调整流星播放速度",
        "transition": "调整速度过渡时间", "before": "调整片段前保留时间", "after": "调整片段后保留时间",
        "merge_nearby": "切换相邻片段合并", "merge_gap": "调整片段合并间隔",
        "ignore": "调整画面底部忽略范围", "sensitivity": "调整自动入选分数",
        "locator": "切换流星位置标记", "decode_mode": "切换视频解码方式",
        "refine_after_scan": "切换自动精修轨迹", "quality": "调整视频导出画质",
        "output_dir": "更换视频输出文件夹", "background": "切换视频背景方式",
        "retain": "切换尾迹驻留", "input_mode": "切换延时素材来源",
        "brush_width": "调整画笔宽度", "eraser_width": "调整橡皮宽度", "brush_feather": "调整笔画羽化",
    }.get(key, "调整视频设置")


def export_progress(progress, cancel_event):
    def update(value, message):
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("任务已取消")
        if progress:
            progress(value, 100, message)
    return update


def export_destination(directory, snapshot, options):
    if options.get("exact_directory"):
        return Path(directory)
    return new_output_dir(str(directory), snapshot["inputs"], "流星视频")


@contextmanager
def staged_video_export(destination, cancel_event):
    # Publish only completed output sets. The temporary folder is owned by this job.
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".video-", dir=destination) as temporary:
        staged = Path(temporary)
        yield staged
        export_progress(None, cancel_event)(100, "")
        for output in staged.iterdir():
            output.rename(destination / output.name)


def _time(frame, fps):
    seconds = frame / max(fps, 1)
    return f"{int(seconds) // 60:02}:{seconds % 60:05.2f}"

class VideoTimeline(QSlider):
    candidateClicked = Signal(int)
    frameClicked = Signal(int)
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

    def center_on(self, frame):
        self._pan_to(frame - self.view_span / 2)

    def fit_interval(self, start, end):
        padding = max(2., (end - start) * .2)
        self.view_span = max(1., min(self.maximum(), end - start + 2 * padding))
        self.center_on((start + end) / 2)
        self.zoomChanged.emit(max(1., self.maximum() / self.view_span))

    def zoom_by(self, factor, x=None):
        if self.maximum() < 2:
            return
        x = self._x(self.value()) if x is None else x
        anchor = self._frame(x)
        self.view_span = min(self.maximum(), max(1., self.view_span * factor))
        self._pan_to(anchor - self._ratio(x) * self.view_span)
        self.zoomChanged.emit(max(1., self.maximum() / self.view_span))

    def wheelEvent(self, event):
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if delta and self.maximum() > 1:
            x = event.position().x()
            step = 120 if event.angleDelta().y() else 40
            self.zoom_by(2 ** (-delta / step / 2), x)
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
                self.frameClicked.emit(self.value())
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
        for start, end, color, _, selected in sorted(self.marks, key=lambda item: item[4]):
            x0, x1 = self._x(start), self._x(end)
            if x1 < 7 or x0 >= self.width() - 7:
                continue
            painter.setPen(QPen(QColor(color), 6 if selected else 4))
            painter.drawLine(x0, 8, max(x0 + 2, x1), 8)
        head = self._x(self.value())
        painter.setPen(QPen(QColor("#e2edf9" if self.isEnabled() else "#687280"), 2))
        painter.drawLine(head, 2, head, 16)


class VideoBase(WorkflowModule):
    exportQualityChanged = Signal()
    preview_parameters = frozenset()

    def __init__(self, window):
        super().__init__(window)
        self.setObjectName(f"{self.module_id}Module")
        self.paths = []
        self.current = ""
        self.states = {}
        self.info = None
        self._binding = False
        self._scan_pending = False
        self._prepare_pending = False
        self._history = deque(maxlen=40)
        self._redo = deque(maxlen=40)
        self._source_frame = 0
        self._serial = 0
        self._frame_pending = False
        self._frame_wanted = None
        self._play_kind = "source"
        self._review_end = None
        self._same_preview = None
        self._capture = None
        self._capture_path = ""
        self._capture_next = -1
        self._canvas_path = ""
        self._poster_frames = {}
        self._poster_pending = set()
        self._frame_pool = QThreadPool(self)
        self._frame_pool.setMaxThreadCount(1)
        self._track_jobs = 0
        self._track_pool = QThreadPool(self)
        self._track_pool.setMaxThreadCount(1)
        self._track_signals = JobSignals(self)
        self._track_signals.result.connect(self._track_learning_done, Qt.ConnectionType.QueuedConnection)
        self._track_signals.error.connect(self._track_learning_error, Qt.ConnectionType.QueuedConnection)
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

    def _build_transport(self):
        transport = QWidget()
        transport.setProperty("panel", True)
        controls = QHBoxLayout(transport)
        self._transport = controls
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

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "_transport"):
            height = self.window().height()
            short = height < 480
            margins = 0 if short else 2 if height < 610 else 5
            self.toolbar.setContentsMargins(9, margins, 9, margins)
            self._transport.setContentsMargins(8, 0 if short else 2, 8, 0 if short else 2)
            self.play.setStyleSheet("QPushButton { min-height:21px; padding:1px 7px; }" if short else "")

    def _build_review(self, layout, scan_caption, manual_caption, *, filters=None, default_filter=0):
        self.summary = label("", wrap=True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.summary)
        self.scan_button = button(scan_caption, self.scan, primary=True)
        layout.addWidget(self.scan_button)
        filter_grid = QGridLayout()
        filter_grid.setSpacing(4)
        self.candidate_filter = QButtonGroup(self)
        if filters is None:
            filters = enumerate(("全部", "待复核", "已入选", "已排除"))
        for position, (index, caption) in enumerate(filters):
            choice = button(caption, self._candidate_filter_changed)
            choice.setCheckable(True)
            choice.setObjectName("videoCandidateFilter")
            choice.setStyleSheet("QPushButton { border-radius:11px; padding:2px 7px; }")
            self.candidate_filter.addButton(choice, index)
            filter_grid.addWidget(choice, position // 2, position % 2)
        self.candidate_filter.button(default_filter).setChecked(True)
        layout.addLayout(filter_grid)
        self.candidate_count = label("", muted=True)
        layout.addWidget(self.candidate_count)
        self.candidates = QListWidget()
        self.candidates.setMinimumHeight(78)
        self.candidates.setAccessibleName("流星候选复核")
        self.candidates.currentItemChanged.connect(self._select_candidate_item)
        self.candidates.itemClicked.connect(self._preview_candidate_item)
        self.candidates.itemActivated.connect(self._preview_candidate_item)
        layout.addWidget(self.candidates, 1)
        decisions = QHBoxLayout()
        self.keep = button("入选片段 (P)", lambda: self._judge(True))
        self.keep.setToolTip("P 或 1。将候选用于剪辑和导出。")
        self.reject = button("排除候选 (X)", lambda: self._judge(False))
        self.reject.setToolTip("X 或 2。将候选移出剪辑和导出。")
        decisions.addWidget(self.keep)
        decisions.addWidget(self.reject)
        layout.addLayout(decisions)
        self.manual = button(manual_caption, self._manual)
        layout.addWidget(self.manual)
        self.details = label("", muted=True, wrap=True)
        layout.addWidget(self.details)
        self.boundaries = QWidget()
        bounds = QVBoxLayout(self.boundaries)
        bounds.setContentsMargins(0, 0, 0, 0)
        bounds.setSpacing(4)
        self.start_seconds = self._spin(bounds, "起点", 0, 0, 0, " 秒", None, decimals=2)
        self.end_seconds = self._spin(bounds, "终点", 0, 0, 0, " 秒", None, decimals=2)
        self.start_seconds.editingFinished.connect(lambda: self._edit_boundary(True))
        self.end_seconds.editingFinished.connect(lambda: self._edit_boundary(False))
        layout.addWidget(self.boundaries)
        self._build_track_learning(layout)

    def _build_track_learning(self, layout):
        self.track_learning_section, controls = section(layout, "轨迹学习")
        self.track_learning_section.setToolTip("单条轨迹的标记只用于训练个人模型。")
        self.track_learning_section.toggled.connect(lambda _opened: self._overlay(self._source_frame))
        self.track_line = QComboBox()
        self.track_line.setAccessibleName("选择要标记的单条轨迹")
        self.track_line.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.track_line.activated.connect(self._show_learning_track)
        self.track_line.currentIndexChanged.connect(lambda index: self.track_line.setToolTip(
            self.track_line.itemData(index, Qt.ItemDataRole.ToolTipRole) or ""))
        controls.addWidget(self.track_line)
        self.track_is_meteor = button("标记这条是流星", lambda: self._label_track("meteor"))
        self.track_not_meteor = button("标记这条不是流星", lambda: self._label_track("not_meteor"))
        self.train_tracks = button("训练个人模型", self._train_tracks)
        for control in (self.track_is_meteor, self.track_not_meteor):
            control.setToolTip("只将所选轨迹作为学习样本。")
        for control in (self.track_is_meteor, self.track_not_meteor, self.train_tracks):
            controls.addWidget(control)
        self.train_tracks.setToolTip("每类至少 8 条轨迹，来自共至少 3 个视频")
        self.track_learning_summary = label("", muted=True, wrap=True)
        controls.addWidget(self.track_learning_summary)
        self._track_key = None

    def _show_learning_track(self, index):
        choices = self._track_choices()
        if not 0 <= index < len(choices):
            return
        self._pause_review()
        self._return_to_source()
        first, last, _line, _evidence = choices[index]
        if not first <= self._source_frame <= last:
            self.timeline.setValue(first)
        self._overlay(self._source_frame)

    def _show_learning_guide(self, frame):
        if not hasattr(self, "track_line") or not self.track_learning_section.isChecked() or self._play_kind != "source":
            return False
        self._refresh_track_learning()
        choice = self.track_line.currentIndex()
        choices = self._track_choices()
        if not 0 <= choice < len(choices):
            return False
        first, last, line, _ = choices[choice]
        if not first <= frame <= last:
            return False
        width, height = self.info.width, self.info.height
        x1, y1, x2, y2 = (v * limit for v, limit in zip(line, (width, height, width, height)))
        self.canvas.set_candidates([{"points": ((x1, y1), (x2, y2)), "state": "meteor"}], active=0)
        return True

    def _track_mode(self):
        return "timelapse" if self.module_id == "timelapse_video" else "live"

    def _track_review_row(self):
        active = self._active()
        rows = self._rows()
        return rows[active] if 0 <= active < len(rows) else None

    def _track_choices(self):
        row = self._track_review_row()
        if row is None or self.info is None:
            return []
        frame, lines = row["frame"], row.get("lines") or []
        evidence = row.get("track_evidence") or []
        if lines:
            return [(frame, row.get("last_frame", frame), tuple(line),
                     (evidence[index] if index < len(evidence) and evidence[index].get("vector")
                      else row.get("ground_review_evidence") if index == 0 else None))
                    for index, line in enumerate(lines)]
        if self._track_mode() == "timelapse":
            return [(frame + stroke.get("frame_offset", 0), frame + stroke.get("frame_offset", 0),
                     (*stroke["points"][0], *stroke["points"][-1]), None)
                    for stroke in row.get("strokes", ()) if not stroke.get("erase") and len(stroke["points"]) >= 2]
        return []

    def _refresh_track_learning(self):
        if not hasattr(self, "track_line"):
            return
        choices = self._track_choices()
        key = (self.current, tuple((frame, last, line) for frame, last, line, _ in choices))
        if key != self._track_key:
            self._track_key = key
            self.track_line.clear()
            for index, (frame, _last, line, _) in enumerate(choices):
                x1, y1, x2, y2 = (round(pos * dim) for pos, dim in zip(line, (self.info.width, self.info.height) * 2))
                self.track_line.addItem(f"第 {frame} 帧 · 轨迹 {index + 1}/{len(choices)}")
                coordinates = f"({x1}, {y1}) → ({x2}, {y2})"
                self.track_line.setItemData(index, coordinates, Qt.ItemDataRole.ToolTipRole)
                if index == self.track_line.currentIndex():
                    self.track_line.setToolTip(coordinates)
        ready = bool(choices and self._review_enabled() and self._track_jobs == 0 and not self._scan_pending)
        self.track_line.setEnabled(ready)
        self.track_is_meteor.setEnabled(ready)
        self.track_not_meteor.setEnabled(ready)
        self.train_tracks.setEnabled(self._track_jobs == 0 and not self._scan_pending)

    def _track_clean_path(self):
        return None

    def _label_track(self, mark):
        choices = self._track_choices()
        index = self.track_line.currentIndex()
        if 0 <= index < len(choices):
            frame, last, line, evidence = choices[index]
            self._queue_track_label(frame, last, line, mark, evidence=evidence)

    def _queue_track_label(self, frame, last, line, mark, *, evidence=None, manual=False):
        from video_track_learning import record_label

        path, mode = Path(self.current), self._track_mode()
        clean = self._track_clean_path()
        self._submit_track_work("label", lambda: record_label(path, mode, frame, line, mark, last_frame=last,
                                                             evidence=evidence if evidence and evidence.get("vector") else None,
                                                             clean_path=clean, manual=manual))

    def _train_tracks(self):
        from video_track_learning import train_feedback

        mode = self._track_mode()
        self._submit_track_work("train", lambda: train_feedback(mode))

    def _submit_track_work(self, action, work):
        self._track_jobs += 1
        self._refresh_track_learning()
        self.track_learning_summary.setText("正在读取轨迹" if action == "label" else "正在验证个人模型")
        self._track_pool.start(Job(action, work, self._track_signals))

    def _track_learning_done(self, action, result):
        self._track_jobs -= 1
        if action == "train":
            score = f"{result['validation']['recall']:.0%}"
            headline = f"模型已更新 · 留出召回 {score}" if result["installed"] else f"验证未通过 · 留出召回 {score}"
        else:
            headline = "已标记流星轨迹" if result["label"] == "meteor" else "已标记非流星轨迹"
        self.track_learning_summary.setText(f"{headline} · 流星 {result['positive']} · 非流星 {result['negative']}")
        self._refresh_track_learning()

    def _track_learning_error(self, _action, message, details):
        self._track_jobs -= 1
        self.track_learning_summary.setText(message)
        self.track_learning_summary.setToolTip(details)
        self._refresh_track_learning()

    def _build_video_info(self, layout):
        self.info_label = label("", muted=True, wrap=True)
        layout.addWidget(self.info_label)
        self.ignore = self._spin(layout, "忽略画面底部", 0, 80, 0, "%", "ignore")
        self._build_quality(layout)

    def _build_quality(self, layout):
        self.quality = QComboBox()
        self.quality.setAccessibleName("编码画质")
        self.quality.addItems(ENCODING_QUALITIES)
        self.quality.currentIndexChanged.connect(self.set_export_quality)
        layout.addWidget(label("编码画质"))
        layout.addWidget(self.quality)

    def export_quality_options(self):
        return [(caption, index) for index, caption in enumerate(ENCODING_QUALITIES)]

    def export_quality(self):
        return self.data["quality"] if self.data else 0

    def set_export_quality(self, value):
        if isinstance(value, int) and 0 <= value < len(ENCODING_QUALITIES):
            self._set_value("quality", value)
            with QSignalBlocker(self.quality):
                self.quality.setCurrentIndex(self.export_quality())

    def _quality_for(self, state, options):
        value = options.get("quality", state["quality"])
        return ENCODING_QUALITIES[value]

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
        paths, _ = QFileDialog.getOpenFileNames(self, self.import_caption, "", filter_for(VIDEO_SUFFIXES, "视频"))
        if paths:
            self.import_paths(paths)

    def _choose_folder(self):
        picked = QFileDialog.getExistingDirectory(self, "导入视频文件夹")
        if picked:
            self.import_paths([picked])

    @history_edit("导入视频")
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
            self.states.setdefault(path, self.initial_state())
        if not self.current:
            self.select_photo(selected[0])
        self._queue_posters()
        self._refresh()
        self._show_workflow_status()
        self.window_api.changed()

    def select_photo(self, path):
        if path == self.current or path not in self.states or not Path(path).is_file():
            return
        self._stop_playback()
        self._serial += 1
        self._frame_wanted = None
        self._clear_manual()
        self.current = path
        self.info = None
        self.canvas.set_image(None)
        self._canvas_path = ""
        self._play_kind = "source"
        self.timeline.reset_view()
        self._refresh()
        self._probe()
        self.window_api.remember_view()

    def _source_cards(self):
        return [
            {"path": path, "kind": "video", "thumbnail": self._poster_frames.get(path),
             "title": "原视频" if path == self.current else Path(path).stem,
             "badge": "原片", "tooltip": f"播放完整原视频：{path}"} for path in self.paths]

    def refresh_filmstrip(self):
        self.window_api.set_filmstrip(self, self._source_cards(), self.current, preserve_scroll=True)

    def _probe(self):
        if not self.current:
            return
        path = self.current
        from video_meteor_core import probe_video

        self._run("probe", lambda: (path, probe_video(Path(path))))

    def _queue_posters(self):
        # The filmstrip requests visible video cards lazily. Current playback
        # frames still populate _poster_frames and are reused for that source.
        pass

    def _rows(self):
        return self.data["scan"].get("candidates", []) if self.data else []

    def _active(self):
        return self.data["active"] if self.data else -1

    def _review_state(self, item, context=None):
        return 3 if item.get("decision") == "exclude" else 2 if item.get("accepted") else 1

    def _review_context(self):
        return None

    def _refresh_candidates(self):
        rows = self._rows()
        scope = self.candidate_filter.checkedId()
        fps = self.info.fps if self.info else 1
        from studio_qt.theme import STATE_COLORS
        spans = self._review_context()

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

    def hideEvent(self, event):
        super().hideEvent(event)
        self._pause_review()

    @history_edit(video_setting_caption, label_from_args=True, scope="clip",
                  merge=lambda module, key, value: ("video-parameter", module.current, key))
    def _set_value(self, key, value):
        if not self.data or self._binding or self.data[key] == value:
            return
        self._checkpoint()
        self.data[key] = value
        if key in self.preview_parameters:
            self._return_to_source()
        self._refresh()
        if key == "quality":
            self.exportQualityChanged.emit()
        self.window_api.changed()

    def _refresh(self):
        self._binding = True
        try:
            self._refresh_bound()
        finally:
            self._binding = False

    def _refresh_bound(self):
        self.play.setEnabled(self.info is not None)
        self.timeline.setEnabled(self.info is not None)
        self._mark_timeline()
        self.refresh_filmstrip()
        self._refresh_track_learning()
        self.window_api.update_export_action()

    def _refresh_review(self):
        name = Path(self.current).name if self.current else f"等待导入{self.module_caption}"
        self.summary.setText(name)
        self._refresh_candidates()
        self._update_selection_controls()
        self.scan_button.setEnabled(self.info is not None and not self._scan_pending)
        self.manual.setEnabled(self.info is not None and self._play_kind == "source")
        self.info_label.setText(f"{self.info.width} × {self.info.height} · {self.info.fps:.2f} 帧/秒\n"
                                f"源码率 {self.info.bitrate / 1e6:.2f} Mbps" if self.info else "")
        self.ignore.setValue(self.data["ignore"] if self.data else 0)
        with QSignalBlocker(self.quality):
            self.quality.setCurrentIndex(self.export_quality())

    def _refresh_export_actions(self, export_button, preview, original, result):
        ready = self.can_export()
        export_button.setEnabled(ready)
        export_button.setToolTip("" if ready else "请先确认要使用的流星")
        preview.setEnabled(ready and not self._prepare_pending)
        original.setVisible(self._play_kind != "source")
        result.setVisible(bool(self.data and self.data["result"]))

    def _review_enabled(self):
        return True

    def _update_selection_controls(self):
        self._refresh_track_learning()
        rows, active = self._rows(), self._active()
        selected = bool(self.info and 0 <= active < len(rows))
        self.keep.setEnabled(selected)
        self.reject.setEnabled(selected)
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

    @history_edit("修改导出边界", scope="clip")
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
            self._update_boundary_state(row, lo)
            row.update(frame=lo, last_frame=hi, thumbnail_frame=max(lo, min(hi, row.get("thumbnail_frame", lo))))
            self._return_to_source()
            self.timeline.setValue(lo if start else hi)
            self._overlay(self._source_frame)
            self._refresh_candidates()
            self._mark_timeline()
            self.window_api.changed()
        self._update_selection_controls()

    def _update_boundary_state(self, row, start):
        pass

    def _candidate_details(self):
        rows = self._rows()
        if not 0 <= self._active() < len(rows):
            return ""
        item = rows[self._active()]
        if item.get("ground_review_risk") not in (None, "", "clear"):
            return "请检查候选是否来自地景或灯光"
        return ""

    def _mark_timeline(self):
        if self.info is None or self._play_kind == "same" or not self._review_enabled():
            self.timeline.marks = []
        else:
            spans = self._review_context()
            scope = self.candidate_filter.checkedId()
            scope = self.candidate_filter.checkedId()
            self.timeline.marks = [
                (self._timeline_frame(row["frame"]), self._timeline_frame(row.get("last_frame", row["frame"])),
                 {1: "#c7a368", 2: "#62b88a", 3: "#92777a"}[state], index,
                 index == self._active()) for index, row in enumerate(self._rows())
                if (state := self._review_state(row, spans)) == scope or scope == 0]
        self.timeline.update()

    def _timeline_frame(self, frame):
        return frame

    def _select_candidate_item(self, item, _previous):
        if item is not None:
            self._select_candidate(item.data(Qt.ItemDataRole.UserRole))

    def _preview_candidate_item(self, item):
        self._review_candidate(item.data(Qt.ItemDataRole.UserRole))

    def _select_candidate(self, index, *, locate=True):
        if self._binding or not self.info or not 0 <= index < len(self._rows()):
            return
        self.data["active"] = index
        self._return_to_source()
        item = self._rows()[index]
        if locate:
            self.timeline.setValue(item.get("thumbnail_frame", item["frame"]))
        self._overlay(self._source_frame)
        self._update_selection_controls()
        self._mark_timeline()
        self.window_api.remember_view()

    def _review_candidate(self, index):
        if not self._review_enabled() or not self.info or not 0 <= index < len(self._rows()):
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
        padding = round(self._review_padding() * self.info.fps)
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
        if self._show_learning_guide(index):
            return
        active = self._active()
        rows = self._rows()
        if (not self._review_enabled() or self.info is None or self._play_kind != "source" or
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

    @history_edit(lambda _, keep: "确认候选流星" if keep else "排除候选流星", label_from_args=True, scope="clip")
    def _judge(self, keep):
        active = self._active()
        if not self._review_enabled() or not 0 <= active < len(self._rows()):
            return
        self._checkpoint()
        self._set_decision(self._rows()[active], keep)
        self._return_to_source()
        self._refresh()
        self._overlay(self._source_frame)
        self.window_api.changed()

    @history_edit("添加流星片段", scope="clip")
    def _add_manual(self, item):
        self._checkpoint()
        project = self.data["scan"]
        rows = project.setdefault("candidates", [])
        item.update(accepted=True, decision="meteor")
        rows.append(item)
        self.data["active"] = len(rows) - 1
        self._refresh()
        self._overlay(self._source_frame)
        self.window_api.changed()

    def scan(self):
        if not self._review_enabled() or self._scan_pending or not self.info:
            return
        source, generation = self.current, self._generation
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
            return source, project

        self._run("scan", work)

    def _range_max(self):
        if self._play_kind == "same" and self._same_preview:
            return self._same_preview.total - 1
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
        frame = self._source_frame_at(frame)
        self._source_frame = frame
        if self._play_kind == "source":
            self.data["frame"] = frame
        self._frame_wanted = (self._serial, self.current, frame)
        self._request_frame()

    def _source_frame_at(self, frame):
        return frame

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
        self._hide_return_action()
        self._update_play_caption()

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
            source, project = result
            self._scan_pending = False
            if source in self.states:
                before = self.states[source]["scan"].get("candidates", [])
                kept = {(row["frame"], tuple(map(tuple, row.get("lines", [])))): row
                        for row in before if row.get("decision", "auto") != "auto"}
                for row in project["candidates"]:
                    identity = (row["frame"], tuple(map(tuple, row.get("lines", []))))
                    previous = kept.pop(identity, None)
                    if previous:
                        row.update(accepted=previous["accepted"], decision=previous["decision"])
                project["candidates"].extend(kept.values())
                self.states[source]["scan"] = project
                self.states[source]["active"] = -1
                self.window_api.changed()
            self._refresh()
            self.window_api.show_status(f"扫描完成 · {len(project['candidates'])} 个候选", module=self)
            self._overlay(self._source_frame)
        else:
            self._preview_result(key[1], result)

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

    def history_clip_state(self):
        return self.current, self.data

    def restore_history_clip(self, state):
        source, values = state
        if not source:
            return
        self._generation += 1
        self._serial += 1
        self._scan_pending = self._prepare_pending = False
        self._poster_pending.clear()
        self._clear_manual()
        self.states[source] = values
        if source != self.current:
            self.select_photo(source)
        else:
            self._return_to_source()
            self._refresh()
            if self.info:
                self._set_timeline(self.data["frame"])
                self._overlay(self._source_frame)
            else:
                self._probe()
        self._queue_posters()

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
        if key == Qt.Key.Key_Escape and self._manual_pending():
            self._clear_manual()
            self._refresh()
            return True
        if not self._review_enabled():
            return key in (Qt.Key.Key_1, Qt.Key.Key_2, Qt.Key.Key_P, Qt.Key.Key_X, Qt.Key.Key_N)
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
        return self.info is not None and any(row.get("accepted") for row in self._rows())

    def _open_export(self):
        self.window_api.open_export()

    def _open_result(self):
        if self.data and self.data["result"]:
            show_folder(Path(self.data["result"]))

    def export_snapshot(self):
        from video_meteor_core import ffmpeg_executable

        if ffmpeg_executable() is None:
            text = "导出视频需要 FFmpeg。可在功能与组件中检查视频编码。"
            self.window_api.open_settings(components=("video",), message=text)
            raise ValueError(text)
        return {"source": self.current, "info": asdict(self.info),
                "state": deepcopy(self.data), "inputs": [self.current]}

    def export_summary(self):
        context = self._review_context()
        count = sum(self._review_state(row, context) == 2 for row in self._rows())
        size = f"{self.info.width} × {self.info.height} · {self.info.fps:.2f} 帧/秒" if self.info else ""
        return f"{self.module_caption} · {count} 颗已入选流星 · {size}"

    def export_completed(self, directory, snapshot=None):
        if snapshot is None:
            snapshot = self.export_snapshot()
        source = snapshot["source"]
        if source in self.states:
            self.states[source]["result"] = str(directory)
            self._refresh()
            self.window_api.changed()

    def dump_state(self):
        return {"paths": self.paths, "current": self.current, "states": self.states}

    def load_state(self, state):
        self._generation += 1
        self._serial += 1
        self._frame_wanted = None
        self._stop_playback()
        self._play_kind = "source"
        self.info = None
        self._scan_pending = self._prepare_pending = False
        self._clear_manual()
        self._history.clear()
        self._redo.clear()
        self.paths = list(state.get("paths", []))
        self.states = {path: {**self.initial_state(), **deepcopy(value)}
                       for path, value in state.get("states", {}).items()}
        for path in self.paths:
            self.states.setdefault(path, self.initial_state())
        current = state.get("current", "")
        available = [path for path in self.paths if Path(path).is_file()]
        self.current = current if current in available else next(iter(available), "")
        self._poster_frames = {key: value for key, value in self._poster_frames.items() if key in self.states}
        self._poster_pending.clear()
        self.canvas.set_image(None)
        self._canvas_path = ""
        self.timeline.reset_view()
        self._refresh()
        self._probe()
        self._queue_posters()

    def shutdown(self):
        super().shutdown()
        self._stop_playback()
        self._serial += 1
        self._frame_wanted = None
        self._frame_pool.waitForDone(1000)
        self._track_pool.waitForDone(1000)
        if self._capture is not None and self._frame_pool.activeThreadCount() == 0:
            self._capture.release()
            self._capture = None
            self._capture_path = ""
