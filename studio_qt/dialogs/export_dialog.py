"""Export settings, safe destination reservation and asynchronous results."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event
import traceback

from PySide6.QtCore import QEvent, QSignalBlocker, QThreadPool, QTimer, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFrame,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QPlainTextEdit, QProgressBar,
                               QPushButton, QRadioButton, QScrollArea, QSizePolicy, QSlider, QSpinBox, QVBoxLayout,
                               QWidget)

from background_tasks import TaskCancelledError
from output_paths import named_output_path, sanitize_output_prefix, validate_output_parent
from studio_qt.jobs import Job, JobSignals


_MODULES = {"screening": "筛片", "alignment": "对齐", "composite": "合成", "darkroom": "暗房",
            "live_video": "实拍视频", "timelapse_video": "延时视频"}
_PREFIXES = {"screening": "筛片原片", "alignment": "星空对齐", "composite": "流星合成", "darkroom": "暗房精修",
             "live_video": "实拍视频", "timelapse_video": "延时视频"}
_PHOTO_SUFFIXES = {".tif", ".tiff", ".jpg", ".jpeg", ".png"}
_VIDEO_TYPES = {"retime": "整体变速视频", "clips": "独立流星片段", "collection": "片段合集",
                "live_same": "流星同屏", "same": "延时流星同屏", "dynamic": "延时动态视频"}
_VIDEO_QUALITIES = {0: "沿用原片码率", 1: "保留更多细节，文件较大", 2: "优先压缩体积"}


def _label(text="", *, muted=False, wrap=False):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(wrap)
    widget.setProperty("muted", muted)
    if wrap:
        policy = QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        policy.setHeightForWidth(True)
        widget.setSizePolicy(policy)
    return widget


def _button(text, action, *, primary=False):
    widget = QPushButton(text)
    widget.setProperty("primary", primary)
    widget.clicked.connect(action)
    return widget


def _section(layout, title):
    heading = _label(title)
    heading.setProperty("heading", True)
    layout.addWidget(heading)


def _size_caption(size):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} B" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024


def _result_files(directory):
    files = []
    for item in directory.rglob("*"):
        relative = item.relative_to(directory)
        if any(part.casefold() == "cache" or part.startswith(".") for part in relative.parts):
            continue
        if item.is_file() and not item.is_symlink():
            try:
                files.append((relative, item.stat().st_size))
            except OSError:
                continue
    return sorted(files, key=lambda pair: (len(pair[0].parts), str(pair[0]).casefold()))


def _clear_cancelled_results(directory, parent):
    # The directory came from an exclusive mkdir in this job. Do not follow a replacement link.
    if directory is None or not directory.exists():
        return
    if (directory.parent != parent or directory.is_symlink()
            or getattr(directory, "is_junction", lambda: False)()
            or directory.resolve() != directory):
        raise OSError(f"结果目录位置已变化：{directory}")
    shutil.rmtree(directory)


class ExportDialog(QDialog):
    def __init__(self, window, module, mode, *, clip_keys=None, output_kind=None):
        super().__init__(window)
        self.window_api = window
        self.module = module
        self.mode = mode
        self.clip_keys = clip_keys
        self.output_kind = output_kind
        self._source_media = {}
        self._source_media_checked = False
        self._audio_preference = output_kind in ("clips", "collection")
        self._quality_samples = {}
        self._quality_sample_job = None
        self.snapshot = deepcopy(self._take_snapshot())
        self._source_media = self.snapshot.get("source_media") or {}
        self._panorama_sources = self._panorama_protected_dirs(self.snapshot)
        self.running = False
        self.result_path = None
        self.finish_paths = ()
        self.primary_file = None
        self._cancel_event = Event()
        self._timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._progress_value = 0
        self.output_checks = {}
        self._required_outputs = set()
        self.setObjectName("exportDialog")
        title = f"导出{_VIDEO_TYPES[output_kind]}" if output_kind else f"导出中心 · {_MODULES[mode]}"
        if clip_keys:
            title += f"（已选 {len(self.snapshot['clip_ranges'])} 段）"
        self.setWindowTitle(title)
        self.setModal(False)
        self.setMinimumWidth(580)
        self.resize(620, 480)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._signals = JobSignals(self)
        self._signals.result.connect(self._completed, Qt.ConnectionType.QueuedConnection)
        self._signals.error.connect(self._failed, Qt.ConnectionType.QueuedConnection)
        self._signals.progress.connect(self._progress, Qt.ConnectionType.QueuedConnection)
        self._video_signals = JobSignals(self)
        self._video_signals.result.connect(self._video_probe_result, Qt.ConnectionType.QueuedConnection)
        self._video_signals.error.connect(self._video_probe_error, Qt.ConnectionType.QueuedConnection)
        self._nvenc_available = False
        self._copy_plans = None
        self._copy_probe_started = False
        self._copy_probe_error = ""
        self._copy_probe_generation = 0
        self.nvenc_option = None
        self.keyframe_mode = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 15, 18, 15)
        layout.setSpacing(8)
        banner = QFrame()
        banner.setObjectName("exportSummaryBanner")
        banner.setProperty("panel", True)
        top = QVBoxLayout(banner)
        top.setContentsMargins(13, 9, 13, 9)
        top.setSpacing(4)
        self.summary = _label(wrap=True)
        self.summary.setObjectName("exportSummary")
        self.summary.setProperty("heading", True)
        top.addWidget(self.summary)
        self.description = _label(wrap=True, muted=True)
        caption = "" if self.output_kind else getattr(self.module, "export_description", lambda: "")()
        if self.mode == "composite" and self.snapshot.get("mode") == "panorama":
            caption += " 另附融合预览和来源标注 JPG。"
        self.description.setText(caption)
        self.description.setVisible(bool(caption))
        top.addWidget(self.description)
        self.media_summary = _label(muted=True, wrap=True)
        self.media_summary.setObjectName("exportVideoEstimate")
        self.media_summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.media_summary.setVisible(bool(self.output_kind))
        top.addWidget(self.media_summary)
        layout.addWidget(banner)

        self.configuration = QWidget()
        form = QVBoxLayout(self.configuration)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(7)
        self._build_content(form)
        self._build_location(form)
        if self.output_kind:
            self._build_media_details(form)
        if self.mode in {"live_video", "timelapse_video"}:
            self.configuration_frame = QScrollArea()
            self.configuration_frame.setObjectName("videoExportSettings")
            self.configuration_frame.setFrameShape(QFrame.Shape.NoFrame)
            self.configuration_frame.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self.configuration_frame.setWidgetResizable(True)
            self.configuration_frame.setWidget(self.configuration)
            form.addStretch(1)
            layout.addWidget(self.configuration_frame, 1)
            self.resize(620, min(650, window.height() - 44))
            window.installEventFilter(self)
        else:
            self.configuration_frame = self.configuration
            layout.addWidget(self.configuration)

        self.status_text = _label(wrap=True, muted=True)
        self.status_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.status_text.hide()
        layout.addWidget(self.status_text)
        self.progress = QProgressBar()
        self.progress.setObjectName("exportProgress")
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(8)
        self.progress.hide()
        layout.addWidget(self.progress)
        self.files = QListWidget()
        self.files.setObjectName("exportResultFiles")
        self.files.setAccessibleName("导出文件")
        self.files.itemDoubleClicked.connect(self._locate_item)
        self.files.hide()
        layout.addWidget(self.files, 1)
        if self.configuration_frame is self.configuration:
            layout.addStretch()
        self._build_actions(layout)
        if self.output_kind and self._source_media:
            self._video_probe_result("source_media", self._source_media)
        elif self.output_kind:
            from video_export_summary import probe_video_export_source

            source = self.snapshot["source"]
            QThreadPool.globalInstance().start(Job("source_media", lambda: probe_video_export_source(source),
                                                   self._video_signals))
        self._update_action()

    def showEvent(self, event):
        super().showEvent(event)
        if self.configuration_frame is not self.configuration:
            self._fit_video_dialog()

    def eventFilter(self, watched, event):
        if watched is self.parentWidget() and event.type() == QEvent.Type.Resize and self.isVisible():
            QTimer.singleShot(0, self._fit_video_dialog)
        return super().eventFilter(watched, event)

    def _fit_video_dialog(self):
        parent = self.parentWidget()
        if not self.isVisible() or parent is None:
            return
        bounds = parent.frameGeometry().intersected(self.screen().availableGeometry()).adjusted(8, 8, -8, -8)
        if bounds.isEmpty():
            return
        self.setMaximumHeight(max(self.minimumSizeHint().height(), bounds.height() - 32))
        self.setMaximumWidth(max(self.minimumWidth(), bounds.width() - 12))
        frame = self.frameGeometry()
        self.move(max(bounds.left(), min(frame.left(), bounds.right() - frame.width() + 1)),
                  max(bounds.top(), min(frame.top(), bounds.bottom() - frame.height() + 1)))

    def _build_content(self, layout):
        _section(layout, "视频选项" if self.output_kind else "导出内容")
        if self.output_kind:
            choices = ()
        elif self.mode == "screening":
            choices = (("originals", "复制已保留原片", True, True),
                       ("report", "筛片报告和已确认的流星轨迹", True, True))
        else:
            choices = self.module.export_outputs()
        radios = self.mode == "darkroom" and any(choice[0] == "batch" for choice in choices)
        if radios:
            self._output_group = QButtonGroup(self)
        rows = QVBoxLayout()
        rows.setSpacing(2)
        for key, title, selected, *required in choices:
            if self.mode == "composite" and self.snapshot.get("mode") == "panorama" and key == "meteor_layer":
                title = "16 位黑底流星层 TIFF"
            option = (QRadioButton if radios else QCheckBox)(title)
            option.setObjectName("exportOption_" + key)
            if radios:
                self._output_group.addButton(option)
            if required and required[0]:
                self._required_outputs.add(key)
                option.setEnabled(False)
            option.setChecked(selected)
            rows.addWidget(option, alignment=Qt.AlignmentFlag.AlignLeft)
            option.toggled.connect(self._update_action)
            self.output_checks[key] = option
            if self.mode == "composite":
                setattr(self, key, option)
        layout.addLayout(rows)
        if self.output_kind in ("clips", "collection"):
            for key, title in (("before", "片段向前保留"), ("after", "片段向后保留")):
                row = QHBoxLayout()
                caption = _label(title)
                seconds = QDoubleSpinBox()
                seconds.setObjectName(f"exportClip{key.title()}")
                seconds.setAccessibleName(title)
                seconds.setDecimals(2)
                seconds.setRange(0, 60)
                seconds.setSingleStep(.25)
                seconds.setSuffix(" 秒")
                seconds.setValue(0 if self.clip_keys else self.snapshot["state"][key])
                seconds.valueChanged.connect(self._clip_padding_changed)
                caption.setBuddy(seconds)
                row.addWidget(caption, 1)
                row.addWidget(seconds)
                layout.addLayout(row)
                setattr(self, f"clip_{key}", seconds)
        self.jpg_row = None
        self.encoding_quality = None
        self.quality_group = None
        if "jpg" in self.output_checks:
            self.jpg_row = QWidget()
            row = QHBoxLayout(self.jpg_row)
            row.setContentsMargins(0, 0, 0, 0)
            caption = _label("JPG 画质")
            row.addWidget(caption)
            self.jpg_slider = QSlider(Qt.Orientation.Horizontal)
            self.jpg_slider.setRange(80, 100)
            self.jpg_slider.setValue(95)
            self.jpg_slider.setAccessibleName("JPG 画质")
            row.addWidget(self.jpg_slider, 1)
            self.jpg_quality = QSpinBox()
            self.jpg_quality.setObjectName("exportJpgQuality")
            self.jpg_quality.setRange(80, 100)
            self.jpg_quality.setValue(95)
            caption.setBuddy(self.jpg_quality)
            self.jpg_quality.valueChanged.connect(self.jpg_slider.setValue)
            self.jpg_slider.valueChanged.connect(self.jpg_quality.setValue)
            row.addWidget(self.jpg_quality)
            layout.addWidget(self.jpg_row)
        if hasattr(self.module, "export_quality_options"):
            if self.output_kind:
                self._build_quality_choices(layout)
            else:
                row = QHBoxLayout()
                caption = _label("编码画质")
                row.addWidget(caption)
                self.encoding_quality = QComboBox()
                self.encoding_quality.setObjectName("exportEncodingQuality")
                for title, value in self.module.export_quality_options():
                    self.encoding_quality.addItem(title, value)
                self.encoding_quality.setCurrentIndex(max(0, self.encoding_quality.findData(self.module.export_quality())))
                self.encoding_quality.currentIndexChanged.connect(self._quality_changed)
                self.module.exportQualityChanged.connect(self._sync_quality)
                caption.setBuddy(self.encoding_quality)
                row.addWidget(self.encoding_quality, 1)
                layout.addLayout(row)
            self.nvenc_option = QCheckBox("GPU 硬件编码（NVENC）")
            self.nvenc_option.setObjectName("exportNvenc")
            self.nvenc_option.setEnabled(False)
            self.nvenc_option.setToolTip("正在试编码，检查显卡是否支持当前画幅")
            self.nvenc_option.toggled.connect(self._update_action)
            layout.addWidget(self.nvenc_option)
            from video_encoding import supports_nvenc
            from video_meteor_core import ffmpeg_executable

            info = self.snapshot["info"]
            QThreadPool.globalInstance().start(Job(
                "nvenc", lambda: supports_nvenc(ffmpeg_executable(), info["width"], info["height"]),
                self._video_signals))
        if self.output_kind:
            self._build_video_picture_sound(layout)
        if (("clips" in self.output_checks or self.output_kind in ("clips", "collection")) and not self.clip_keys):
            self.keyframe_mode = QComboBox()
            self.keyframe_mode.setObjectName("exportKeyframeMode")
            self.keyframe_mode.setAccessibleName("流星片段和合集的剪切方式")
            self.keyframe_mode.addItem("逐帧精确导出", False)
            self.keyframe_mode.addItem("关键帧边界极速直切（不重编码）", True)
            self.keyframe_mode.currentIndexChanged.connect(self._update_copy_mode)
            layout.addWidget(self.keyframe_mode)
            self.keyframe_preview = QPlainTextEdit()
            self.keyframe_preview.setObjectName("exportKeyframePreview")
            self.keyframe_preview.setAccessibleName("原片实际切出时间")
            self.keyframe_preview.setReadOnly(True)
            self.keyframe_preview.setFixedHeight(83)
            layout.addWidget(self.keyframe_preview)

    def _build_quality_choices(self, layout):
        self.encoding_quality = QWidget()
        self.encoding_quality.setObjectName("exportEncodingQuality")
        self.encoding_quality.setAccessibleName("画质档位对比")
        comparison = QVBoxLayout(self.encoding_quality)
        comparison.setContentsMargins(0, 0, 0, 0)
        comparison.setSpacing(2)
        comparison.addWidget(_label("画质"))
        self.quality_group = QButtonGroup(self)
        self.quality_details = {}
        for value, title in _VIDEO_QUALITIES.items():
            option = QRadioButton(title)
            option.setObjectName(f"exportQuality{value}")
            self.quality_group.addButton(option, value)
            comparison.addWidget(option)
            detail = _label(muted=True, wrap=True)
            detail.setContentsMargins(20, 0, 0, 2)
            detail.setObjectName(f"exportQualityDetail{value}")
            comparison.addWidget(detail)
            self.quality_details[value] = detail
        active = self.quality_group.button(self.module.export_quality()) or self.quality_group.button(0)
        active.setChecked(True)
        self.quality_group.idToggled.connect(lambda _, checked: self._update_action() if checked else None)
        self.quality_sample_button = QPushButton("取样估算文件大小")
        self.quality_sample_button.setObjectName("exportQualitySampleButton")
        self.quality_sample_button.setToolTip("仅编码短片段比较画质，不导出成片。")
        self.quality_sample_button.clicked.connect(self._sample_quality)
        comparison.addWidget(self.quality_sample_button, 0, Qt.AlignmentFlag.AlignLeft)
        self.quality_sample_status = _label(muted=True, wrap=True)
        self.quality_sample_status.hide()
        comparison.addWidget(self.quality_sample_status)
        layout.addWidget(self.encoding_quality)

    @staticmethod
    def _sample_key(options):
        return (options.get("resolution"), options.get("nvenc"), options.get("clip_before"), options.get("clip_after"))

    def _sample_quality(self):
        if self._quality_sample_job is not None:
            self._quality_sample_job[2].set()
            self.quality_sample_button.setEnabled(False)
            return
        from video_export_summary import sample_video_export_quality

        snapshot = {**self.snapshot, "source_media": self._source_media}
        options = self._video_configuration()
        key = self._sample_key(options)
        cancel = Event()
        tag = ("quality_sample", key, cancel)
        self._quality_sample_job = tag
        self.quality_sample_button.setText("停止画质取样")
        self.quality_sample_status.setText("正在编码短样本以比较三档画质…")
        self.quality_sample_status.show()
        QThreadPool.globalInstance().start(Job(tag, lambda: sample_video_export_quality(
            snapshot, self.output_kind, options, cancel_event=cancel), self._video_signals))

    def _finish_quality_sample(self, tag, result):
        if self._quality_sample_job != tag:
            return
        self._quality_sample_job = None
        key, cancel = tag[1:]
        if result and not cancel.is_set():
            self._quality_samples[key] = result
        self.quality_sample_button.setText("取样估算文件大小")
        self.quality_sample_button.setEnabled(True)
        self.quality_sample_status.setText("已停止取样" if cancel.is_set() else
                                          "已按短样本估算，完整视频的内容变化会影响实际大小。" if result else
                                          "未能完成画质取样，仍可导出。")
        self._update_action()

    def closeEvent(self, event):
        if self._quality_sample_job is not None:
            self._quality_sample_job[2].set()
        super().closeEvent(event)

    def _build_video_picture_sound(self, layout):
        row = QHBoxLayout()
        label = _label("分辨率")
        row.addWidget(label)
        self.resolution = QComboBox()
        self.resolution.setObjectName("exportResolution")
        info = self.snapshot["info"]
        self.resolution.addItem(f"原片尺寸（{info['width']} × {info['height']}）", None)
        for text, short_edge in (("4K", 2160), ("1440p", 1440), ("1080p", 1080), ("720p", 720), ("自定义短边", -1)):
            self.resolution.addItem(text, short_edge)
        label.setBuddy(self.resolution)
        self.resolution.setToolTip("以短边指定尺寸，保持原片宽高比，不裁切、不拉伸。")
        row.addWidget(self.resolution, 1)
        self.custom_resolution = QSpinBox()
        self.custom_resolution.setObjectName("exportCustomResolution")
        self.custom_resolution.setAccessibleName("自定义短边像素")
        self.custom_resolution.setRange(64, 8192)
        self.custom_resolution.setValue(min(info["width"], info["height"]))
        self.custom_resolution.setSuffix(" px")
        self.custom_resolution.hide()
        self.custom_resolution.valueChanged.connect(self._update_action)
        row.addWidget(self.custom_resolution)
        layout.addLayout(row)
        self.resolution.currentIndexChanged.connect(self._resolution_changed)
        audio_row = QHBoxLayout()
        self.include_audio = QCheckBox("导出音频")
        self.include_audio.setObjectName("exportIncludeAudio")
        self.include_audio.setEnabled(False)
        self.include_audio.toggled.connect(self._audio_changed)
        audio_row.addWidget(self.include_audio)
        self.audio_status = _label("正在读取原片音轨…", muted=True)
        self.audio_status.setObjectName("exportAudioStatus")
        audio_row.addWidget(self.audio_status, 1)
        layout.addLayout(audio_row)

    def _audio_changed(self, checked):
        audio = self._source_media.get("has_audio")
        if audio is True:
            note = {"retime": "声音随画面变速，音调也会变化。",
                    "dynamic": "声音随画面变速，音调也会变化。",
                    "live_same": "只取背景片段原声。", "same": "只取背景片段原声。"}
            self.audio_status.setText(note.get(self.output_kind, "") if checked else "")
            self.audio_status.setWordWrap(True)
        self._update_action()

    def _resolution_changed(self, *_):
        resolution = self.resolution.currentData()
        self.custom_resolution.setVisible(resolution == -1)
        if self.keyframe_mode is not None:
            if resolution is not None:
                self.keyframe_mode.setCurrentIndex(0)
            self.keyframe_mode.setEnabled(resolution is None)
            self.keyframe_mode.setToolTip("改变分辨率时须重新编码，逐帧精确导出。" if resolution is not None else "直切仅支持原片尺寸。")
        self._update_action()

    def _update_copy_mode(self):
        self._update_action()
        if self.keyframe_preview.isVisible():
            self.configuration_frame.ensureWidgetVisible(self.keyframe_preview, 8, 8)

    def _clip_padding_changed(self, *_):
        self._copy_plans = None
        self._copy_probe_started = False
        self._copy_probe_error = ""
        self._copy_probe_generation += 1
        self._update_action()

    def _video_probe_result(self, result_type, result):
        if isinstance(result_type, tuple) and result_type[0] == "quality_sample":
            self._finish_quality_sample(result_type, result)
            return
        if isinstance(result_type, tuple) and result_type == ("keyframes", self._copy_probe_generation):
            self._copy_plans = result
            self._update_action()
            return
        if result_type == "nvenc":
            self._nvenc_available = result
            self.nvenc_option.setToolTip("编码失败时会按原设置用 CPU 重试" if result else
                                        "当前画幅无法完成硬件试编码，将使用 CPU")
        elif result_type == "source_media":
            self._source_media_checked = True
            self._source_media = result
            audio = result.get("has_audio")
            self.include_audio.setEnabled(audio is True)
            self.include_audio.setChecked(audio is True and self._audio_preference)
            if audio is True:
                self._audio_changed(self.include_audio.isChecked())
            else:
                self.audio_status.setText("原片没有音轨" if audio is False else "无法确认原片音轨")
        self._update_action()

    def _video_probe_error(self, result_type, error, _details):
        if isinstance(result_type, tuple) and result_type[0] == "quality_sample":
            self._finish_quality_sample(result_type, None)
            return
        if isinstance(result_type, tuple) and result_type == ("keyframes", self._copy_probe_generation):
            self._copy_probe_error = error
            self._update_action()
            return
        if result_type == "nvenc":
            self.nvenc_option.setToolTip("无法完成硬件试编码，将使用 CPU")
        elif result_type == "source_media":
            self._source_media_checked = True
            self.audio_status.setText("无法读取原片音轨")
        self._update_action()

    def _video_options_ready(self, options):
        if self.nvenc_option is None:
            return True
        selected_clips = [key for key in ("clips", "collection") if options.get(key)]
        copying = bool(self.keyframe_mode is not None and selected_clips and self.keyframe_mode.currentData())
        encoding = any(checked and (not copying or key not in selected_clips) for key, checked in options.items())
        self.nvenc_option.setEnabled(encoding and self._nvenc_available)
        self.encoding_quality.setEnabled(encoding)
        if self.output_kind:
            self.nvenc_option.setVisible(encoding)
            self.encoding_quality.setVisible(encoding)
        if self.keyframe_mode is None:
            return True
        self.keyframe_mode.setVisible(bool(selected_clips))
        self.keyframe_preview.setVisible(copying)
        if not copying:
            return True
        if self._copy_plans is None:
            self.keyframe_preview.setPlainText(self._copy_probe_error or "正在读取关键帧，计算实际切出时间…")
            if not self._copy_probe_started:
                self._copy_probe_started = True
                snapshot = self.snapshot
                if self.output_kind:
                    state = {**snapshot["state"], "before": self.clip_before.value(), "after": self.clip_after.value()}
                    snapshot = {**snapshot, "state": state}
                prepare = self.module.export_copy_preview
                tag = ("keyframes", self._copy_probe_generation)
                QThreadPool.globalInstance().start(Job(tag, lambda: prepare(snapshot), self._video_signals))
            return False

        def timeline(seconds):
            minutes, seconds = divmod(seconds, 60.)
            return f"{int(minutes):02d}:{seconds:06.3f}"

        rows = ["原片实际切出范围"]
        for key in selected_clips:
            title = "独立片段" if key == "clips" else "合集"
            rows.extend(f"{title} {index}   {timeline(cut.start)} — {timeline(cut.end)}"
                        for index, cut in enumerate(self._copy_plans[key], 1))
        caption = "\n".join(rows)
        if caption != self.keyframe_preview.toPlainText():
            self.keyframe_preview.setPlainText(caption)
        return True

    def _build_location(self, layout):
        prefs = self.window_api.export_preferences
        _section(layout, "导出位置和命名")
        folder_label = _label("目标文件夹")
        row = QHBoxLayout()
        row.addWidget(folder_label)
        self.destinations = QComboBox()
        self.destinations.setObjectName("recentExportDirectories")
        self.destinations.setEditable(True)
        self.destinations.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.destinations.addItems(self.window_api.recent_export_dirs())
        self.destination = self.destinations.lineEdit()
        self.destination.setObjectName("exportDestination")
        self.destination.setPlaceholderText("输入路径或选择最近的导出目录")
        preferred = getattr(self.module, "export_default_directory", lambda: "")()
        self.destination.setText(str(preferred or self.window_api.export_parent()))
        folder_label.setBuddy(self.destination)
        self.destination.textChanged.connect(self.destination.setToolTip)
        self.destination.textChanged.connect(self._update_action)
        self.choose_button = _button("选择文件夹…", self._choose)
        row.addWidget(self.destinations, 1)
        row.addWidget(self.choose_button)
        layout.addLayout(row)

        prefix_row = QHBoxLayout()
        prefix_controls = QWidget()
        prefix_controls.setLayout(prefix_row)
        prefix_row.setContentsMargins(0, 0, 0, 0)
        prefix_label = _label("子文件夹前缀")
        prefix_row.addWidget(prefix_label)
        self.prefix = QLineEdit()
        self.prefix.setObjectName("exportFolderPrefix")
        project = self.window_api.project_name
        fallback = "快速出图" if self.mode == "darkroom" and self.snapshot.get("mode") == 5 else _PREFIXES[self.mode]
        default = f"{project}_{fallback}" if project and project not in {"未命名", "未命名项目"} else fallback
        self.prefix.setText(sanitize_output_prefix(prefs.get("subfolder_prefix") or default) or fallback)
        prefix_label.setBuddy(self.prefix)
        self.prefix.textChanged.connect(self._update_action)
        prefix_row.addWidget(self.prefix, 1)
        self.append_timestamp = QCheckBox("附加时间后缀")
        self.append_timestamp.setObjectName("exportTimestamp")
        self.append_timestamp.setChecked(bool(self.output_kind) or bool(prefs.get("append_timestamp", True)))
        self.append_timestamp.toggled.connect(self._update_action)
        prefix_row.addWidget(self.append_timestamp)
        layout.addWidget(prefix_controls)
        prefix_controls.setVisible(not self.output_kind)

        if self.output_kind:
            name_row = QHBoxLayout()
            self.output_name_label = _label("文件名")
            self.output_name = QLineEdit(Path(self.snapshot["source"]).stem)
            self.output_name.setObjectName("exportVideoFileName")
            self.output_name_label.setBuddy(self.output_name)
            self.output_name.textChanged.connect(self._update_action)
            name_row.addWidget(self.output_name_label)
            name_row.addWidget(self.output_name, 1)
            name_row.addWidget(_label(".mp4", muted=True))
            layout.addLayout(name_row)
            self.file_name_preview = _label(muted=True, wrap=True)
            self.file_name_preview.setObjectName("exportVideoFileNamePreview")
            layout.addWidget(self.file_name_preview)

        self.path_preview = _label(wrap=True, muted=True)
        self.path_preview.setObjectName("exportPathPreview")
        self.path_preview.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.path_preview)
        self.path_error = _label(wrap=True)
        self.path_error.setObjectName("exportPathError")
        self.path_error.setStyleSheet("color:#edab9a;")
        layout.addWidget(self.path_error)
        self.open_after_export = QCheckBox("完成后打开结果文件夹")
        self.open_after_export.setObjectName("exportOpenAfter")
        self.open_after_export.setChecked(bool(prefs.get("open_after_export", False)))
        layout.addWidget(self.open_after_export)

    def _build_actions(self, layout):
        results = QHBoxLayout()
        self.open_result = _button("打开结果文件夹", self._open_result)
        self.locate_primary = _button("定位主文件", self._locate_primary)
        self.send_darkroom = _button("送入「暗房」继续精修 →", self._send_darkroom, primary=True)
        self.send_darkroom.setObjectName("sendToDarkroom")
        self.send_composite = _button("设为「合成」干净底图 →", self._send_composite, primary=True)
        self.send_composite.setObjectName("sendToComposite")
        for action in (self.open_result, self.locate_primary, self.send_darkroom, self.send_composite):
            action.hide()
            results.addWidget(action)
        results.addStretch()
        layout.addLayout(results)

        actions = QHBoxLayout()
        actions.addStretch()
        self.cancel_button = _button("取消导出", self.cancel_export)
        self.cancel_button.setObjectName("cancelExport")
        self.cancel_button.hide()
        actions.addWidget(self.cancel_button)
        self.repeat_button = _button("再次导出", self._show_form)
        self.repeat_button.hide()
        actions.addWidget(self.repeat_button)
        self.close_button = _button("关闭", self.close)
        actions.addWidget(self.close_button)
        self.start_button = _button("开始导出", self.start_export, primary=True)
        self.start_button.setObjectName("startExport")
        actions.addWidget(self.start_button)
        layout.addLayout(actions)

    def _choose(self):
        folder = QFileDialog.getExistingDirectory(self, "选择导出位置", self.destination.text())
        if folder:
            self.destination.setText(folder)

    def _quality_changed(self, *_):
        if not self.output_kind:
            self.module.set_export_quality(self.encoding_quality.currentData())
        self._update_action()

    def _sync_quality(self):
        if self.encoding_quality is not None and not self.output_kind:
            with QSignalBlocker(self.encoding_quality):
                selected = self.encoding_quality.findData(self.module.export_quality())
                self.encoding_quality.setCurrentIndex(max(0, selected))

    def _options(self):
        if self.output_kind:
            return {self.output_kind: True}
        return {key: key in self._required_outputs or option.isChecked()
                for key, option in self.output_checks.items()}

    def form_values(self):
        values = {"destination": self.destination.text(), "prefix": self.prefix.text(),
                  "timestamp": self.append_timestamp.isChecked(), "open_after": self.open_after_export.isChecked(),
                  "choices": self._options(),
                  "use_nvenc": bool(self.nvenc_option is not None and self.nvenc_option.isChecked()),
                  "keyframe_copy": bool(self.keyframe_mode is not None and self.keyframe_mode.currentData()),
                  "jpg_quality": self.jpg_quality.value() if self.jpg_row is not None else None}
        if self.output_kind:
            values.update(self._video_configuration())
            values["custom_resolution"] = self.resolution.currentData() == -1
            values["include_audio"] = self.include_audio.isChecked() if self._source_media else self._audio_preference
        return values

    def restore_form_values(self, values):
        self.destination.setText(values["destination"])
        self.prefix.setText(values["prefix"])
        self.append_timestamp.setChecked(values["timestamp"])
        self.open_after_export.setChecked(values["open_after"])
        for key, selected in values["choices"].items():
            if key in self.output_checks and key not in self._required_outputs:
                self.output_checks[key].setChecked(selected)
        if self.jpg_row is not None and values["jpg_quality"] is not None:
            self.jpg_quality.setValue(values["jpg_quality"])
        if self.nvenc_option is not None:
            self.nvenc_option.setChecked(values.get("use_nvenc", False))
        if self.keyframe_mode is not None:
            self.keyframe_mode.setCurrentIndex(int(values.get("keyframe_copy", False)))
        if self.output_kind in ("clips", "collection"):
            self.clip_before.setValue(values["clip_before"])
            self.clip_after.setValue(values["clip_after"])
        if self.output_kind:
            self.output_name.setText(values["output_name"])
            quality = self.quality_group.button(values["quality"])
            if quality is not None:
                quality.setChecked(True)
            self._audio_preference = values["include_audio"]
            if self._source_media.get("has_audio"):
                self.include_audio.setChecked(self._audio_preference)
            resolution = values["resolution"]
            self.resolution.setCurrentIndex(max(0, self.resolution.findData(-1 if values["custom_resolution"] else resolution)))
            if values["custom_resolution"]:
                self.custom_resolution.setValue(resolution)
        self._sync_quality()
        self._update_action()

    def _summary(self, options):
        state = self.snapshot
        if self.output_kind:
            scope = f"已选 {len(state['clip_ranges'])} 段" if self.clip_keys else ""
            return " · ".join(filter(None, [_VIDEO_TYPES[self.output_kind], scope, "MP4"]))
        if self.mode == "screening":
            report = state["report"]
            return (f"筛片 · {report['selected_count']} 张原片 · "
                    f"{report.get('confirmed_meteor_track_count', 0)} 条已确认轨迹")
        if self.mode == "alignment":
            if state["mode"]:
                return f"对齐 · 整组控制点 · {len(state['images'])} 张照片 · PTGui 工程"
            formats = " · 16 位 TIFF" if options.get("layers") else ""
            return f"对齐 · {len(state['sources'])} 张待对齐照片 · PTGui 工程{formats}"
        if self.mode == "composite":
            count = state.get("count", 0)
            if state.get("mode") == "panorama":
                height, width, *channels = state["panorama_shape"]
                color = "RGBA" if channels == [4] else "RGB"
                formats = [f"16 位 {color} TIFF"]
                if options.get("meteor_layer"):
                    formats.append("黑底流星层")
                if options.get("photoshop_layers"):
                    formats.append("Photoshop PSB")
                return f"银拱全景合成 · {count} 颗流星 · {width} × {height} · " + "、".join(formats)
            size = self._image_size(getattr(getattr(self.module, "canvas", None), "image_size", ()))
            formats = " · ".join(label for enabled, label in (
                (options.get("tiff"), "16 位无损 TIFF"), (options.get("jpg") or options.get("annotated"), "8 位 JPG"))
                                 if enabled)
            return f"合成 · {count} 颗流星{size}" + (f" · {formats}" if formats else "")
        if self.mode == "darkroom":
            mode = state["mode"]
            if mode == 5:
                count = len(state["state"]["sources"])
                layers = "、Photoshop PSD/PSB" if options.get("photoshop_layers") else ""
                return f"快速出图 · {count} 张照片 · 16 位 TIFF{layers}"
            count = len(state["inputs"]) if mode >= 3 or options.get("batch") else 1
            size = "" if options.get("batch") else self._image_size(state.get("image_size", ()))
            output = "画质体检 CSV" if mode == 4 else "16 位 TIFF · sRGB" if mode < 2 else "16 位 TIFF"
            return f"暗房 · {count} 张照片{size} · {output}"
        return self.module.export_summary() + " · MP4"

    @staticmethod
    def _image_size(size):
        return f" · {size[0]} × {size[1]}" if len(size) >= 2 and all(size[:2]) else ""

    def _panorama_protected_dirs(self, snapshot):
        if self.mode != "composite" or snapshot.get("mode") != "panorama":
            return ()
        placed = snapshot.get("panorama_tracks", {})
        originals = snapshot.get("originals", {})
        sources = [*snapshot.get("base_paths", ())[:1], snapshot.get("panorama_pts"),
                   *(track["source_raw"] for track in placed.values()),
                   *(originals.get(layer["source"], layer["source"])
                     for layer in snapshot.get("layers", ()) if layer["id"] not in placed)]
        return frozenset(Path(path).resolve().parent for path in sources if path)

    def _validate_panorama_folder(self, folder):
        if any(folder.is_relative_to(source) for source in self._panorama_sources):
            raise ValueError("银拱合成的导出目录须放在输入底图、原片和 PTGui 工程所在文件夹之外。")

    def _update_action(self, *_):
        if not hasattr(self, "start_button"):
            return
        options = self._options()
        if self.jpg_row is not None:
            self.jpg_row.setVisible(bool(options.get("jpg") or options.get("annotated")))
        self.summary.setText(self._summary(options))
        valid = False
        if not self.running and self.configuration.isEnabled():
            try:
                parent = validate_output_parent(self.destination.text().strip(), self.snapshot["inputs"])
                target = named_output_path(parent, self.prefix.text(),
                                           self._timestamp if self.append_timestamp.isChecked() else None)
                self._validate_panorama_folder(target)
                if self.output_kind:
                    from video_export_names import video_output_names

                    names = video_output_names(self.snapshot, self.output_kind, self._video_configuration())
                    count = len(names)
                    if not count:
                        raise ValueError("当前选择没有可导出的片段。")
                    self.output_name_label.setText("文件名前缀" if count > 1 else "文件名")
                    prefix = f"已选 {len(self.snapshot['clip_ranges'])} 段 · " if self.clip_keys else ""
                    self.file_name_preview.setText(prefix + "、".join(names[:2]) + (f" 等 {count} 个文件" if count > 2 else ""))
            except (OSError, RuntimeError, ValueError) as error:
                self.path_preview.clear()
                if self.output_kind:
                    self.file_name_preview.clear()
                self.path_error.setText(str(error))
                self.path_error.show()
            else:
                self.path_preview.setText(f"将导出到 {target}")
                self.path_error.hide()
                valid = True
        video_ready = self._video_options_ready(options)
        if self.output_kind and not self.running and not self.result_path:
            self._update_video_estimate()
        media_ready = not self.output_kind or self._source_media_checked
        self.start_button.setEnabled(video_ready and media_ready and valid and (not self.output_checks or any(options.values())))

    def _video_configuration(self):
        resolution = self.resolution.currentData()
        options = {**self._options(), "output_kind": self.output_kind, "output_name": self.output_name.text().strip(),
                   "quality": self.quality_group.checkedId(),
                   "resolution": self.custom_resolution.value() if resolution == -1 else resolution,
                   "include_audio": self.include_audio.isEnabled() and self.include_audio.isChecked(),
                   "nvenc": self.nvenc_option.isEnabled() and self.nvenc_option.isChecked(),
                   "keyframe_copy": bool(self.keyframe_mode and self.keyframe_mode.currentData()),
                   "keyframe_cuts": self._copy_plans or {}}
        if self.output_kind in ("clips", "collection"):
            options.update(clip_before=self.clip_before.value(), clip_after=self.clip_after.value())
        options["sample_bitrates"] = self._quality_samples.get(self._sample_key(options), {})
        return options

    def _build_media_details(self, layout):
        self.media_details_button = QPushButton("查看逐段明细")
        self.media_details_button.setObjectName("exportVideoDetailsButton")
        self.media_details_button.setCheckable(True)
        layout.addWidget(self.media_details_button, 0, Qt.AlignmentFlag.AlignLeft)
        self.media_details = QPlainTextEdit()
        self.media_details.setObjectName("exportVideoSegmentDetails")
        self.media_details.setAccessibleName("逐段文件名、时长和大小")
        self.media_details.setFixedHeight(90)
        self.media_details.setReadOnly(True)
        self.media_details.hide()
        self.media_details_button.toggled.connect(self.media_details.setVisible)
        layout.addWidget(self.media_details)

    @staticmethod
    def _media_values(entry):
        duration = entry.get("duration_seconds")
        size = entry.get("size_bytes")
        bitrate = entry.get("video_bitrate")
        return (f"{duration:.2f} 秒" if duration is not None else "时长待确认",
                _size_caption(size) if size is not None else "大小待确认",
                f"视频 {bitrate / 1e6:.2f} Mbps" if bitrate is not None else "视频码率待确认")

    def _show_media_info(self, media, *, actual=False):
        duration, size, rate = self._media_values(media)
        width, height, fps = (media.get(key) for key in ("width", "height", "fps"))
        video = f"{width} × {height}" if width and height else "尺寸待确认"
        source = self.snapshot["info"]
        if not actual and width and height:
            video = (f"原片 {source['width']} × {source['height']} → 输出 {video}" if
                     (width, height) != (source["width"], source["height"]) else f"原片尺寸 {video}")
        codec = media.get("video_codec")
        codec = {"h264": "H.264", "hevc": "H.265"}.get(codec, codec)
        audio = media.get("audio")
        encoder = media.get("encoder")
        lines = [f"{'实际' if actual else '预计'} · {duration} · {size} · {rate}",
                 " · ".join(filter(None, [video, f"{fps:g} 帧/秒" if fps else None, codec, encoder, audio]))]
        if media.get("note"):
            lines.append(media["note"])
        self.media_summary.setText("\n".join(lines))
        rows = media.get("segments") or ()
        self.media_details_button.setVisible(len(rows) > 1)
        self.media_details.setVisible(len(rows) > 1 and self.media_details_button.isChecked())
        if len(rows) > 1:
            self.media_details.setPlainText("\n".join(" · ".join([row.get("name") or str(index), *self._media_values(row)])
                                                       for index, row in enumerate(rows, 1)))

    def _update_video_estimate(self):
        from video_export_summary import estimate_video_export

        snapshot = {**self.snapshot, "source_media": self._source_media}
        options = self._video_configuration()
        if self._quality_sample_job is None:
            sampled = bool(options["sample_bitrates"])
            if sampled:
                self.quality_sample_status.setText("已按短样本估算，完整视频的内容变化会影响实际大小。")
            self.quality_sample_status.setVisible(sampled or self.quality_sample_status.text().startswith(("未能", "已停止")))
        bitrate = self._source_media.get("video_bitrate")
        control = "CQ" if options["nvenc"] else "CRF"
        descriptions = {0: f"原片视频 {bitrate / 1e6:.2f} Mbps" if bitrate else "原片视频码率未知时以高画质编码",
                        1: f"自动分配码率，优先保留暗部和微弱流星（{control} 12）",
                        2: f"比上一档压缩更多，暗部和微弱流星细节可能减少（{control} 18）"}
        try:
            media = estimate_video_export(snapshot, self.output_kind, options)
        except (OSError, RuntimeError, TypeError, ValueError):
            media = {"note": "当前选项暂无法估算，可检查文件名和导出设置。"}
        self._show_media_info(media)
        for value, detail in self.quality_details.items():
            if options["keyframe_copy"]:
                detail.setText("关键帧直切沿用原片画质和码率")
                continue
            try:
                estimate = media if value == options["quality"] else estimate_video_export(
                    snapshot, self.output_kind, {**options, "quality": value})
            except (OSError, RuntimeError, TypeError, ValueError):
                estimate = {}
            _, size, rate = self._media_values(estimate)
            if value == 0 and estimate.get("video_bitrate") is not None:
                rate = f"编码目标 {estimate['video_bitrate'] / 1e6:.2f} Mbps"
            detail.setText(f"{descriptions[value]} · {rate} · 预计 {size}")

    def _take_snapshot(self):
        if self.clip_keys:
            return self.module.export_clip_snapshot(self.clip_keys)
        if self.output_kind and self.mode == "live_video":
            return self.module.export_snapshot(output_kind=self.output_kind)
        return self.module.export_snapshot()

    def start_export(self):
        if (self.running or self is not self.window_api._export_dialog
                or self.mode != self.window_api.current_module):
            return
        self._update_action()
        if not self.start_button.isEnabled():
            return
        try:
            current = self._take_snapshot() if self.mode == "live_video" or self.module.can_export() else None
        except (OSError, ValueError) as error:
            self._set_status(str(error))
            self.window_api.show_error(str(error), traceback.format_exc(), module=self.mode)
            return
        if self._export_content(current) != self._export_content(self.snapshot):
            self.window_api.refresh_export_dialog(self)
            return
        self._sync_quality()
        snapshot = self.snapshot = deepcopy(current)
        options = {**self._options(), "exact_directory": True}
        if self.output_kind:
            options.update(self._video_configuration())
        if self.jpg_row is not None:
            options["jpg_quality"] = self.jpg_quality.value()
        if self.encoding_quality is not None and not self.output_kind:
            options["quality"] = self.encoding_quality.currentData()
            options["nvenc"] = self.nvenc_option.isEnabled() and self.nvenc_option.isChecked()
        if self.keyframe_mode is not None and self.keyframe_mode.currentData() and (
                options.get("clips") or options.get("collection")):
            options["keyframe_copy"] = True
            options["keyframe_cuts"] = self._copy_plans
        parent = self.destination.text().strip()
        prefix = self.prefix.text()
        with_timestamp = self.append_timestamp.isChecked()
        timestamp = self._timestamp if with_timestamp else None
        self.window_api.remember_export_preferences({
            "export_dir": parent, "subfolder_prefix": prefix,
            "append_timestamp": with_timestamp, "open_after_export": self.open_after_export.isChecked(),
        })
        self._cancel_event = Event()
        cancel_event = self._cancel_event
        run_export = self.module.export
        self._progress_value = 0
        self._set_running(True)
        self._set_status("正在准备导出…")
        self.progress.setRange(0, 0)
        self.progress.show()
        self.window_api.show_progress("正在准备导出…", 0, 100, module=self.mode,
                                      phase="导出", cancel=self.cancel_export)

        def work():
            location = validate_output_parent(parent, snapshot["inputs"])
            directory = None
            try:
                if cancel_event.is_set():
                    raise TaskCancelledError()
                self._validate_panorama_folder(location)
                directory = named_output_path(location, prefix, timestamp, create=True)

                def update(done, total, message):
                    if cancel_event.is_set():
                        raise TaskCancelledError()
                    self._signals.progress.emit((done, total, message))

                result = run_export(snapshot, directory, options, update, cancel_event)
                if cancel_event.is_set() and not (isinstance(result, dict) and result.get("committed")):
                    raise TaskCancelledError()
                value = result.get("directory") if isinstance(result, dict) else result
                result_dir = Path(value).resolve() if value else directory
                if not result_dir.is_relative_to(directory) or not result_dir.is_dir():
                    raise ValueError("未在本次指定的结果目录中找到导出文件。")
                entries = _result_files(result_dir)
                actual = None
                if self.output_kind:
                    from video_export_summary import actual_video_outputs

                    try:
                        actual = actual_video_outputs(result_dir / rel for rel, _ in entries if rel.suffix.lower() == ".mp4")
                    except (OSError, RuntimeError, ValueError):
                        actual = {"size_bytes": sum(size for _, size in entries), "note": "无法读取导出文件的视频详情。"}
                return result_dir, result, entries, actual
            except Exception as error:
                if cancel_event.is_set() or isinstance(error, TaskCancelledError):
                    _clear_cancelled_results(directory, location)
                    return None
                if directory is None:
                    raise
                if self.mode == "darkroom" and snapshot.get("mode") == 5:
                    try:
                        directory.rmdir()
                    except OSError:
                        pass
                raise RuntimeError(f"{error}\n结果目录：{directory}") from error

        self._pool.start(Job("export", work, self._signals))

    def _export_content(self, snapshot):
        if snapshot is None:
            return None
        if self.encoding_quality is not None:
            video_settings = {key: value for key, value in snapshot["state"].items()
                              if key not in {"quality", "frame", "active", "result"}}
            return {**snapshot, "state": video_settings}
        if self.mode != "composite":
            return snapshot
        return {key: value for key, value in snapshot.items()
                if key not in {"current", "current_path", "current_photo", "view", "tool", "selected",
                               "active_layer", "brush_width", "eraser_width", "feather", "threshold",
                               "batch_threshold", "proposals"}}

    def _set_running(self, running):
        self.running = running
        self.configuration.setEnabled(not running)
        self.cancel_button.setVisible(running)
        self.cancel_button.setEnabled(running)
        self.close_button.setText("后台运行" if running else "关闭")
        self._update_action()
        self.window_api.update_export_action()

    def _set_status(self, text):
        self.status_text.setText(text)
        self.status_text.show()

    def cancel_export(self):
        if self.running:
            self._cancel_event.set()
            self.cancel_button.setEnabled(False)
            self._set_status("正在取消导出并清理本次文件…")
            self.window_api.show_progress("正在取消导出并清理本次文件…", self._progress_value,
                                          1000, module=self.mode, phase="导出", cancel=self.cancel_export)

    def _progress(self, event):
        if not self.running or self._cancel_event.is_set():
            return
        done, total, message = event
        maximum = 1000 if total or self._progress_value else 0
        if total:
            self._progress_value = max(self._progress_value, round(1000 * max(0., min(1., done / total))))
        self.progress.setRange(0, maximum)
        self.progress.setValue(self._progress_value)
        self._set_status(message)
        self.window_api.show_progress(message, self._progress_value, maximum, module=self.mode,
                                      phase="导出", cancel=self.cancel_export)

    def _completed(self, _, outcome):
        self._set_running(False)
        if outcome is None:
            self.progress.hide()
            self._set_status("已取消导出")
            self.window_api.finish_progress("已取消导出", module=self.mode, phase="导出")
            return
        directory, result, entries, actual = outcome
        self.result_path = directory
        self.configuration_frame.hide()
        self.start_button.hide()
        self.repeat_button.show()
        self.progress.setRange(0, 100)
        self.progress.setValue(100)
        completion = result.get("completion_message") if isinstance(result, dict) else None
        caption = completion or f"导出完成 · {len(entries)} 个文件"
        self._set_status(f"{caption}\n{directory}")
        if self.output_kind and actual is not None:
            self._show_media_info(actual, actual=True)
        self.files.clear()
        media_rows = {row.get("name"): row for row in (actual or {}).get("segments", ())}
        for relative, size in entries:
            row = media_rows.get(relative.name)
            detail = " · ".join(self._media_values(row)) if row else _size_caption(size)
            item = QListWidgetItem(f"{relative} · {detail}", self.files)
            item.setData(Qt.ItemDataRole.UserRole, str(directory / relative))
            item.setToolTip(str(directory / relative))
        self.files.show()
        self.open_result.show()
        if self.mode == "composite" and isinstance(result, dict):
            tiffs = tuple(Path(path) for path in result.get("tiff", ()) if Path(path).is_file())
            jpgs = tuple(Path(path) for path in result.get("jpg", ()) if Path(path).is_file())
            self.finish_paths = tiffs or jpgs
            self.send_darkroom.setVisible(bool(self.finish_paths))
        if self.mode == "darkroom":
            if self.snapshot.get("mode") == 5:
                image = directory / "result.tif"
                files = [image] if image.is_file() else []
            else:
                files = [directory / rel for rel, _ in entries if rel.suffix.lower() in {".tif", ".tiff"}]
            if len(files) == 1:
                self.finish_paths = tuple(files)
                self.send_composite.show()
        preferred = [directory / rel for rel, _ in entries if rel.suffix.lower() in
                     (_PHOTO_SUFFIXES | {".mp4", ".pts", ".csv"})]
        self.primary_file = next(iter(self.finish_paths or preferred), directory / entries[0][0] if entries else None)
        self.locate_primary.setVisible(self.primary_file is not None)
        self.window_api.finish_progress(completion or f"导出完成 · {directory.name}", module=self.mode, phase="导出")
        completed = getattr(self.module, "export_completed", None)
        if completed is not None:
            try:
                completed(directory, self.snapshot)
            except Exception as error:
                self.window_api.show_error(f"已导出，读取结果失败：{error}", traceback.format_exc(), module=self.mode)
        if self.open_after_export.isChecked():
            self._open_result()

    def _failed(self, _, message, details):
        self._set_running(False)
        self.progress.hide()
        self._set_status(message)
        self.window_api.finish_progress(module=self.mode, phase="导出")
        self.window_api.show_error(f"导出失败：{message}", details, module=self.mode)

    def _show_form(self):
        self.result_path = None
        self.finish_paths = ()
        self.primary_file = None
        self._timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        for widget in (self.send_darkroom, self.send_composite, self.open_result, self.locate_primary,
                       self.repeat_button, self.progress, self.files, self.status_text):
            widget.hide()
        self.configuration_frame.show()
        self.start_button.show()
        self._sync_quality()
        self._update_action()

    def _open_result(self):
        if self.result_path is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.result_path)))

    def _locate(self, path):
        if path is None or not path.is_file():
            return
        if sys.platform == "win32":
            command = ["explorer.exe", f"/select,{path}"]
        elif sys.platform == "darwin":
            command = ["open", "-R", str(path)]
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent)))
            return
        try:
            subprocess.Popen(command)
        except OSError:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent)))

    def _locate_primary(self):
        self._locate(self.primary_file)

    def _locate_item(self, item):
        self._locate(Path(item.data(Qt.ItemDataRole.UserRole)))

    def _send_darkroom(self):
        if self.finish_paths and self is self.window_api._export_dialog:
            self.window_api.import_darkroom(self.finish_paths)

    def _send_composite(self):
        if self.finish_paths and self is self.window_api._export_dialog:
            self.window_api.set_composite_base(self.finish_paths[0])
