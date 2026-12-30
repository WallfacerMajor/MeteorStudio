"""Transport, decoding and candidate review shared by the two video workflows."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from math import ceil
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from studio_qt.history import history_edit

from PySide6.QtCore import QFileSystemWatcher, QSignalBlocker, QThreadPool, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QButtonGroup, QComboBox, QDoubleSpinBox,
                               QFileDialog, QGridLayout, QHBoxLayout, QListWidget, QListWidgetItem,
                               QSlider, QSpinBox, QVBoxLayout, QWidget)

from output_paths import new_output_dir
from studio_qt.jobs import Job, JobSignals
from studio_qt.modules.workflow_widgets import WorkflowModule, button, discover_paths, filter_for, label, show_folder
from studio_qt.video_display_frames import DisplayFrameCache, DisplayFrameDecoder, video_source_version
from studio_qt.widgets.photo_canvas import photo_image
from video_meteor_core import ENCODING_QUALITIES, VIDEO_SUFFIXES


_QUALITY_LABELS = ("沿用原片码率", "保留更多细节，文件较大", "优先压缩体积")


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
        published = []
        try:
            for output in staged.iterdir():
                target = destination / output.name
                if os.name == "nt":
                    output.rename(target)
                    published.append(target)
                    continue
                try:
                    target.hardlink_to(output)
                except FileExistsError:
                    raise
                except OSError:
                    with output.open("rb") as reader, target.open("xb") as writer:
                        published.append(target)
                        while chunk := reader.read(1024 * 1024):
                            export_progress(None, cancel_event)(100, "")
                            writer.write(chunk)
                    continue
                published.append(target)
        except BaseException:
            for path in published:
                path.unlink(missing_ok=True)
            raise


@contextmanager
def video_audio_stage(target, source, info, enabled, *, source_start=0, source_end=None,
                      positions=None, cancel_event=None, progress=None):
    """Encode video once, then attach audio to its unchanged video stream."""
    if not enabled:
        yield target
        return
    silent_path = target.with_name(f".silent-{target.name}")
    yield silent_path
    from video_export_audio import mux_video_audio

    mux_video_audio(source, silent_path, target, info, source_start=source_start, source_end=source_end,
                    positions=positions, cancel_event=cancel_event, progress=progress)
    silent_path.unlink()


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
    judgment_keys = {Qt.Key.Key_1: True, Qt.Key.Key_2: False, Qt.Key.Key_P: True, Qt.Key.Key_X: False}
    judgment_labels = ("P", "X")
    exportQualityChanged = Signal()
    sourceLoadFinished = Signal(bool)
    preview_parameters = frozenset()

    def __init__(self, window):
        super().__init__(window)
        self.setObjectName(f"{self.module_id}Module")
        self.paths = []
        self.current = ""
        self.states = {}
        self.info = None
        self.quality = None
        self._binding = False
        self._scan_pending = False
        self._scan_dialog = None
        self._prepare_pending = False
        self._history = deque(maxlen=40)
        self._redo = deque(maxlen=40)
        self._source_frame = 0
        self._serial = 0
        self._frame_pending = False
        self._frame_wanted = None
        self._frame_job = None
        self._frame_version = None
        self._probe_request = 0
        self._watch_display_source = self.module_id == "live_video"
        self._display_frames = DisplayFrameCache(self._watch_display_source)
        self._frame_decoder = DisplayFrameDecoder()
        self._play_kind = "source"
        self._review_end = None
        self._same_preview = None
        self._canvas_path = ""
        self._poster_frames = {}
        self._poster_pending = set()
        self._frame_pool = QThreadPool(self)
        self._frame_pool.setMaxThreadCount(1)
        self._frames = JobSignals(self)
        self._frames.result.connect(self._display_frame, Qt.ConnectionType.QueuedConnection)
        self._frames.error.connect(self._frame_error, Qt.ConnectionType.QueuedConnection)
        self._frame_idle = QTimer(self, singleShot=True, interval=1600)
        self._frame_idle.timeout.connect(self._release_idle_frame_decoder)
        self._frame_prefetch = QTimer(self, singleShot=True, interval=8)
        self._frame_prefetch.timeout.connect(self._prefetch_review_frame)
        self._frame_watch = QFileSystemWatcher(self)
        self._frame_watch.fileChanged.connect(self._display_source_changed)
        self._frame_watch.directoryChanged.connect(self._display_source_changed)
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

    def source_ready(self):
        return self.info is not None and bool(self.current) and self._canvas_path == self.current

    def _build_transport(self):
        transport = QWidget()
        transport.setProperty("panel", True)
        controls = QHBoxLayout(transport)
        self._transport = controls
        controls.setContentsMargins(8, 2, 8, 2)
        controls.setSpacing(6)
        self.play = button("播放原片", self._toggle_play)
        self.timeline = self._create_timeline()
        self.timeline.valueChanged.connect(self._seek)
        self.timeline.candidateClicked.connect(self._review_candidate)
        self.timeline.seekStarted.connect(self._pause_review)
        self.timeline.sliderReleased.connect(self._retry_unshown_frame)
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

    def _create_timeline(self):
        return VideoTimeline()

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
        if manual_caption:
            self.candidates = QListWidget()
            self.candidates.setMinimumHeight(78)
            self.candidates.setAccessibleName("流星候选复核")
            self.candidates.currentItemChanged.connect(self._select_candidate_item)
            self.candidates.itemClicked.connect(self._preview_candidate_item)
            self.candidates.itemActivated.connect(self._preview_candidate_item)
            layout.addWidget(self.candidates, 1)
        decisions = QHBoxLayout()
        keep_key, reject_key = self.judgment_labels
        self.keep = button(f"入选片段 ({keep_key})", lambda: self._judge(True))
        self.keep.setToolTip("P 或 1。将候选用于剪辑和导出。")
        self.reject = button(f"排除候选 ({reject_key})", lambda: self._judge(False))
        self.reject.setToolTip("X 或 2。将候选移出剪辑和导出。")
        decisions.addWidget(self.keep)
        decisions.addWidget(self.reject)
        layout.addLayout(decisions)
        self.manual = button(manual_caption, self._manual) if manual_caption else None
        if self.manual is not None:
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

    def _build_video_info(self, layout):
        self.info_label = label("", muted=True, wrap=True)
        layout.addWidget(self.info_label)
        self.ignore = self._spin(layout, "忽略画面底部", 0, 80, 0, "%", "ignore")
        self._build_quality(layout)

    def _build_quality(self, layout):
        self.quality = QComboBox()
        self.quality.setAccessibleName("编码画质")
        self.quality.addItems(_QUALITY_LABELS)
        self.quality.currentIndexChanged.connect(self.set_export_quality)
        layout.addWidget(label("编码画质"))
        layout.addWidget(self.quality)

    def export_quality_options(self):
        return [(caption, index) for index, caption in enumerate(_QUALITY_LABELS)]

    def export_quality(self):
        return self.data["quality"] if self.data else 0

    def set_export_quality(self, value):
        if isinstance(value, int) and 0 <= value < len(ENCODING_QUALITIES):
            self._set_value("quality", value)
            self._sync_export_quality()

    def _sync_export_quality(self):
        if self.quality is not None:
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
        if not self.source_ready():
            if selected[0] == self.current:
                self._probe()
            else:
                self.select_photo(selected[0])
        self._queue_posters()
        self._refresh()
        self._show_workflow_status()
        self.window_api.changed()

    def select_photo(self, path):
        if path == self.current or path not in self.states or not Path(path).is_file():
            return
        self._stop_playback()
        self._clear_manual()
        self.current = path
        self._reset_display_source(self._observe_display_source())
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
        from video_meteor_core import probe_video

        version = self._observe_display_source()
        if version != self._frame_version:
            self._reset_display_source(version)
        self._probe_request += 1
        if version is not None:
            self._run(("probe", self._probe_request, version), lambda: probe_video(Path(version.path)))

    def _observe_display_source(self):
        return video_source_version(self.current, check_file=self._watch_display_source)

    def _watch_source_paths(self):
        watched = set(self._frame_watch.files() + self._frame_watch.directories())
        desired = set()
        if self._watch_display_source and self.current:
            parent = Path(self.current).parent
            if parent.is_dir():
                desired.add(str(parent))
            if self._frame_version is not None:
                desired.add(self.current)
        if watched - desired:
            self._frame_watch.removePaths(sorted(watched - desired))
        if desired - watched:
            self._frame_watch.addPaths(sorted(desired - watched))

    def _reset_display_source(self, version):
        self._serial += 1
        self._frame_wanted = None
        self._frame_pending = False
        self._frame_version = version
        self._display_frames.clear()
        self._frame_idle.stop()
        self._frame_prefetch.stop()
        self._frame_pool.start(self._frame_decoder.release)
        self._watch_source_paths()

    def _display_source_changed(self, _path=None):
        if self._frame_decoder.closed.is_set() or self._play_kind == "same":
            return
        version = self._observe_display_source()
        if version == self._frame_version:
            self._watch_source_paths()
            return
        self._stop_playback()
        self._clear_manual()
        self._reset_display_source(version)
        self._play_kind = "source"
        self.info = None
        self._canvas_path = ""
        self._poster_frames.pop(self.current, None)
        self.canvas.set_image(None)
        self._refresh()
        if version is not None:
            self._probe()
        else:
            self.sourceLoadFinished.emit(False)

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
        self.window_api.update_export_action()
        refresh_layout = getattr(self.window_api, "refresh_video_layout", None)
        if refresh_layout is not None:
            refresh_layout(self)

    def _refresh_review(self):
        name = Path(self.current).name if self.current else f"等待导入{self.module_caption}"
        self.summary.setText(name)
        self._refresh_candidates()
        self._update_selection_controls()
        self.scan_button.setEnabled(self.info is not None and not self._scan_pending)
        if self.manual is not None:
            self.manual.setEnabled(self.info is not None and self._play_kind == "source")
        self.info_label.setText(f"{self.info.width} × {self.info.height} · {self.info.fps:.2f} 帧/秒\n"
                                f"源码率 {self.info.bitrate / 1e6:.2f} Mbps" if self.info else "")
        self.ignore.setValue(self.data["ignore"] if self.data else 0)
        self._sync_export_quality()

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

    def _initial_source_frame(self):
        return self.data["frame"]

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
        if self._watch_display_source and self._observe_display_source() != self._frame_version:
            self._display_source_changed()
            return
        if self._frame_version is None:
            return
        frame = self._source_frame_at(frame)
        self._source_frame = frame
        if self._play_kind == "source":
            self.data["frame"] = frame
        self._frame_wanted = (self._serial, self._frame_version, frame)
        self._frame_prefetch.stop()
        self._request_frame()

    def _source_frame_at(self, frame):
        return frame

    def _request_frame(self):
        key = self._frame_wanted
        if key is None or self._play_kind == "same":
            self._frame_pending = False
            return
        if key[:2] != (self._serial, self._frame_version):
            self._frame_wanted = None
            self._frame_pending = False
            return
        self._display_frames.check_limit()
        image = self._display_frames.get(key[2], count=self._frame_job is None)
        if image is not None:
            self._present_source_frame(key, image)
            return
        self._frame_pending = True
        if self._frame_job is None:
            self._start_frame_job(key)

    def _start_frame_job(self, key, *, speculative=False):
        self._frame_job = key, speculative
        self._frame_idle.stop()
        self._frame_pool.start(Job(key, lambda: self._frame_decoder.read(*key[1:]), self._frames))

    def _display_frame(self, key, image):
        self._frame_job = None
        if self._frame_decoder.closed.is_set():
            return
        self._frame_idle.start()
        _, version, index = key
        if version == self._frame_version and self.info and self._play_kind != "same":
            if self._observe_display_source() != version:
                self._display_source_changed()
                return
            loop = self._review_source_bounds()
            short = self._display_frames.short_loop(loop, self.info.fps)
            self._display_frames.put(index, image, protect=loop if short else None,
                                     streaming=bool(loop and not short))
            if key == self._frame_wanted:
                self._present_source_frame(key, image)
                return
        self._request_frame()

    def _frame_error(self, key, error, details):
        job, self._frame_job = self._frame_job, None
        if self._frame_decoder.closed.is_set():
            return
        if self._play_kind != "same" and self._observe_display_source() != self._frame_version:
            self._display_source_changed()
            return
        if (self._play_kind != "same" and key == self._frame_wanted and
                key[:2] == (self._serial, self._frame_version) and job is not None and not job[1]):
            self._frame_wanted = None
            self._frame_pending = False
            self.window_api.show_error(f"无法播放视频：{error}", details, module=self)
            self._timer.stop()
            self._update_play_caption()
            if not self.source_ready():
                self.sourceLoadFinished.emit(False)
        self._request_frame()

    def _retry_unshown_frame(self):
        if (self.info is not None and self._play_kind != "same" and not self._frame_pending
                and self.canvas._frame_identity != (self._frame_version, self._source_frame)):
            self._seek(self.timeline.value())

    def _present_source_frame(self, key, image):
        self._frame_wanted = None
        self._frame_pending = False
        _, version, index = key
        if self.current not in self._poster_frames:
            self._poster_frames[self.current] = image.scaled(192, 134, Qt.AspectRatioMode.KeepAspectRatio,
                                                            Qt.TransformationMode.SmoothTransformation)
            self.refresh_filmstrip()
        self._place_frame(image, frame_identity=(version, index))
        self._overlay(index)
        if self._timer.isActive() and self._review_source_bounds():
            self._frame_prefetch.start()

    def _review_source_bounds(self):
        bounds = getattr(self, "_review_loop_range", None)
        if bounds is None:
            return None
        return self._source_frame_at(bounds[0]), self._source_frame_at(bounds[1]) + 1

    def _prefetch_review_frame(self):
        if (self._frame_job is not None or self._frame_wanted is not None or self._frame_version is None
                or self._play_kind == "same" or not self.info or not self._timer.isActive()
                or self.timeline.isSliderDown()):
            return
        bounds = self._review_source_bounds()
        if not self._display_frames.short_loop(bounds, self.info.fps):
            return
        first, last = self._review_loop_range
        frame = first if self.timeline.value() >= last else self.timeline.value() + 1
        index = self._source_frame_at(frame)
        if not self._display_frames.contains(index):
            self._start_frame_job((self._serial, self._frame_version, index), speculative=True)

    def _release_idle_frame_decoder(self):
        if self._frame_job is None:
            self._frame_pool.start(self._frame_decoder.release)

    def _place_frame(self, image, *, frame_identity=None):
        first_frame = self._canvas_path != self.current
        self.canvas.set_image(image, self._canvas_path == self.current,
                              native_size=(self.info.width, self.info.height), frame_identity=frame_identity)
        self._canvas_path = self.current
        self.window_api.set_image_info(self, self.info.width, self.info.height)
        if first_frame:
            self._refresh()
            self.sourceLoadFinished.emit(True)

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
        index = self.timeline.value()
        pixels = self._same_preview.get(index)
        if pixels is not None:
            import cv2

            self._same_timer.stop()
            self._place_same_frame(index, photo_image(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)))

    def _place_same_frame(self, _index, image):
        self._place_frame(image)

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
            self._set_timeline(self._initial_source_frame())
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
        elif isinstance(key[1], tuple) and key[1][0] == "probe":
            if self._accept_probe(key[1]):
                self.info = result
                self._refresh()
                self._set_timeline(min(self._initial_source_frame(), result.frames - 1))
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
        probe = isinstance(key[1], tuple) and key[1][0] == "probe"
        if probe and not self._accept_probe(key[1]):
            return
        if key[1] == "scan":
            self._scan_pending = False
        if key[1] in ("same", "live"):
            self._prepare_pending = False
        self._refresh()
        self.window_api.show_error(f"视频处理未完成：{error}", details, module=self)
        if probe and not self.source_ready():
            self.sourceLoadFinished.emit(False)

    def _accept_probe(self, key):
        if key[1:] != (self._probe_request, self._frame_version):
            return False
        if self._observe_display_source() != self._frame_version:
            self._display_source_changed()
            return False
        return True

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
                self._set_timeline(self._initial_source_frame())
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
            return key == Qt.Key.Key_N or key in self.judgment_keys
        if key in self.judgment_keys and 0 <= self._active() < len(self._rows()):
            if not event.isAutoRepeat():
                self._judge(self.judgment_keys[key])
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
        self._reset_display_source(self._observe_display_source())
        self._poster_frames = {key: value for key, value in self._poster_frames.items() if key in self.states}
        self._poster_pending.clear()
        self.canvas.set_image(None)
        self._canvas_path = ""
        self.timeline.reset_view()
        self._refresh()
        self._probe()
        self._queue_posters()

    def has_modal_scan(self):
        return self._scan_dialog is not None

    def _show_scan_dialog(self, title, prefix, **labels):
        from studio_qt.widgets.video_scan_dialog import VideoScanDialog

        self._stop_playback()
        self._scan_dialog = VideoScanDialog(self.window(), title, prefix, **labels)
        self._scan_dialog.cancelRequested.connect(self.cancel_operation)
        self._scan_dialog.show()

    def _close_scan_dialog(self):
        dialog, self._scan_dialog = self._scan_dialog, None
        if dialog is not None:
            dialog.hide()
            dialog.deleteLater()

    def shutdown(self):
        self._close_scan_dialog()
        super().shutdown()
        self._stop_playback()
        self._serial += 1
        self._frame_wanted = None
        self._frame_idle.stop()
        self._frame_prefetch.stop()
        self._frame_decoder.closed.set()
        self._display_frames.clear()
        self._frame_pool.start(self._frame_decoder.release)
        self._frame_pool.waitForDone(1000)
