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
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDialog, QFileDialog, QFrame,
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
    def __init__(self, window, module, mode):
        super().__init__(window)
        self.window_api = window
        self.module = module
        self.mode = mode
        self.snapshot = deepcopy(module.export_snapshot())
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
        self.setWindowTitle(f"导出中心 · {_MODULES[mode]}")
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
        caption = getattr(self.module, "export_description", lambda: "")()
        if self.mode == "composite" and self.snapshot.get("mode") == "panorama":
            caption += " 另附融合预览和来源标注 JPG。"
        self.description.setText(caption)
        self.description.setVisible(bool(caption))
        top.addWidget(self.description)
        layout.addWidget(banner)

        self.configuration = QWidget()
        form = QVBoxLayout(self.configuration)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(7)
        self._build_content(form)
        self._build_location(form)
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
        _section(layout, "导出内容")
        if self.mode == "screening":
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
        self.jpg_row = None
        self.encoding_quality = None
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
            layout.addWidget(self.nvenc_option)
            from video_encoding import supports_nvenc
            from video_meteor_core import ffmpeg_executable

            info = self.snapshot["info"]
            QThreadPool.globalInstance().start(Job(
                "nvenc", lambda: supports_nvenc(ffmpeg_executable(), info["width"], info["height"]),
                self._video_signals))
        if "clips" in self.output_checks:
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

    def _update_copy_mode(self):
        self._update_action()
        if self.keyframe_preview.isVisible():
            self.configuration_frame.ensureWidgetVisible(self.keyframe_preview, 8, 8)

    def _video_probe_result(self, result_type, result):
        if result_type == "nvenc":
            self._nvenc_available = result
            self.nvenc_option.setToolTip("编码失败时会按原设置用 CPU 重试" if result else
                                        "当前画幅无法完成硬件试编码，将使用 CPU")
        else:
            self._copy_plans = result
        self._update_action()

    def _video_probe_error(self, result_type, error, _details):
        if result_type == "nvenc":
            self.nvenc_option.setToolTip("无法完成硬件试编码，将使用 CPU")
        else:
            self._copy_probe_error = error
        self._update_action()

    def _video_options_ready(self, options):
        if self.nvenc_option is None:
            return True
        selected_clips = [key for key in ("clips", "collection") if options.get(key)]
        copying = bool(self.keyframe_mode is not None and selected_clips and self.keyframe_mode.currentData())
        encoding = any(checked and (not copying or key not in selected_clips) for key, checked in options.items())
        self.nvenc_option.setEnabled(encoding and self._nvenc_available)
        self.encoding_quality.setEnabled(encoding)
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
                prepare = self.module.export_copy_preview
                QThreadPool.globalInstance().start(Job("keyframes", lambda: prepare(snapshot), self._video_signals))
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
        self.append_timestamp.setChecked(bool(prefs.get("append_timestamp", True)))
        self.append_timestamp.toggled.connect(self._update_action)
        prefix_row.addWidget(self.append_timestamp)
        layout.addLayout(prefix_row)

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
        self.module.set_export_quality(self.encoding_quality.currentData())
        self._update_action()

    def _sync_quality(self):
        if self.encoding_quality is not None:
            with QSignalBlocker(self.encoding_quality):
                selected = self.encoding_quality.findData(self.module.export_quality())
                self.encoding_quality.setCurrentIndex(max(0, selected))

    def _options(self):
        return {key: key in self._required_outputs or option.isChecked()
                for key, option in self.output_checks.items()}

    def form_values(self):
        return {"destination": self.destination.text(), "prefix": self.prefix.text(),
                "timestamp": self.append_timestamp.isChecked(), "open_after": self.open_after_export.isChecked(),
                "choices": self._options(),
                "use_nvenc": bool(self.nvenc_option is not None and self.nvenc_option.isChecked()),
                "keyframe_copy": bool(self.keyframe_mode is not None and self.keyframe_mode.currentData()),
                "jpg_quality": self.jpg_quality.value() if self.jpg_row is not None else None}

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
        self._sync_quality()
        self._update_action()

    def _summary(self, options):
        state = self.snapshot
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
            except (OSError, RuntimeError, ValueError) as error:
                self.path_preview.clear()
                self.path_error.setText(str(error))
                self.path_error.show()
            else:
                self.path_preview.setText(f"将导出到 {target}")
                self.path_error.hide()
                valid = True
        video_ready = self._video_options_ready(options)
        self.start_button.setEnabled(video_ready and valid and (not self.output_checks or any(options.values())))

    def start_export(self):
        if (self.running or self is not self.window_api._export_dialog
                or self.mode != self.window_api.current_module):
            return
        self._update_action()
        if not self.start_button.isEnabled():
            return
        try:
            current = self.module.export_snapshot() if self.module.can_export() else None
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
        if self.jpg_row is not None:
            options["jpg_quality"] = self.jpg_quality.value()
        if self.encoding_quality is not None:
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
                if cancel_event.is_set():
                    raise TaskCancelledError()
                value = result.get("directory") if isinstance(result, dict) else result
                result_dir = Path(value).resolve() if value else directory
                if not result_dir.is_relative_to(directory) or not result_dir.is_dir():
                    raise ValueError("未在本次指定的结果目录中找到导出文件。")
                return result_dir, result, _result_files(result_dir)
            except Exception as error:
                if cancel_event.is_set() or isinstance(error, TaskCancelledError):
                    _clear_cancelled_results(directory, location)
                    return None
                if directory is None:
                    raise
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
        directory, result, entries = outcome
        self.result_path = directory
        self.configuration_frame.hide()
        self.start_button.hide()
        self.repeat_button.show()
        self.progress.setRange(0, 100)
        self.progress.setValue(100)
        completion = result.get("completion_message") if isinstance(result, dict) else None
        caption = completion or f"导出完成 · {len(entries)} 个文件"
        self._set_status(f"{caption}\n{directory}")
        self.files.clear()
        for relative, size in entries:
            item = QListWidgetItem(f"{relative} · {_size_caption(size)}", self.files)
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
