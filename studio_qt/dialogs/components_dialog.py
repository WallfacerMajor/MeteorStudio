"""Modeless task-oriented discovery and compatibility checks."""
from __future__ import annotations

import json
import sys
from copy import copy
from pathlib import Path

from PySide6.QtCore import QThreadPool, QTimer, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QApplication, QDialog, QFileDialog, QFrame, QHBoxLayout,
                               QLineEdit, QScrollArea, QVBoxLayout, QWidget)

from component_checks import diagnostic_report, inspect_components
from studio_qt.jobs import Job, JobSignals
from studio_qt.modules.workflow_widgets import button, label, section


TASKS = {
    "raw": ("打开 RAW 照片", "读取相机原片，供筛片、合成和暗房使用。"),
    "screening": ("自动筛选流星", "查找连续照片中的流星候选。"),
    "composite": ("合成与导出 16 位图", "预览流星融合并导出 16 位 TIFF。"),
    "video": ("预览与导出视频", "视频编码用 FFmpeg，部分素材的帧时间读取用 FFprobe。"),
    "siril": ("Siril · 找星点与 RAW 叠加", "为已有工程补配控制点、为冬季银河叠加多张 RAW 时使用。"),
    "ptgui": ("PTGui · 对齐与全景渲染", "逐张对齐同时需要 Siril。新建整组工程或从工程生成底图需要 PTGui。"),
    "starnet": ("StarNet · 自动分离星点", "暗房分离星点使用 Siril 和 StarNet 命令行版。已有无星图可直接导入。"),
}

DOWNLOADS = {
    "siril": ("下载 Siril", "https://siril.org/download/"),
    "ptgui": ("下载 PTGui", "https://www.ptgui.com/app/download"),
    "starnet": ("下载 StarNet 命令行版", "https://starnetastro.com/cli-tools/starnet/"),
}


class ComponentsDialog(QDialog):
    def __init__(self, window, registry):
        super().__init__(window)
        self.setObjectName("componentsDialog")
        self.setWindowTitle("功能与组件")
        self.setMinimumSize(520, 360)
        self.resize(626, 580)
        self.registry = registry
        self._discovery = ()
        self._results = ()
        self._checking = False
        self._operation = None
        self._pending_detection = None
        self._choosing_file = False
        self._target = None
        self._signals = JobSignals(self)
        self._signals.result.connect(self._finished, Qt.ConnectionType.QueuedConnection)
        self._signals.error.connect(self._failed, Qt.ConnectionType.QueuedConnection)

        root = QVBoxLayout(self)
        root.setContentsMargins(17, 14, 17, 13)
        root.setSpacing(8)
        self.context = label(wrap=True)
        self.context.setObjectName("componentTaskContext")
        self.context.setProperty("warning", True)
        self.context.hide()
        root.addWidget(self.context)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setWidget(QWidget())
        content = QVBoxLayout(self.scroll.widget())
        content.setContentsMargins(10, 3, 10, 5)
        content.setSpacing(0)
        root.addWidget(self.scroll, 1)
        self.rows = {}
        self.download_buttons = {}
        for key, (title, description) in TASKS.items():
            if key in ("raw", "siril"):
                category = label("日常处理" if key == "raw" else "按需安装")
                category.setProperty("heading", True)
                content.addSpacing(7)
                content.addWidget(category)
            self._add_row(content, key, title, description)

        self.advanced, fields = section(content, "高级 · 手动指定程序位置")
        self.advanced.setObjectName("componentAdvanced")
        fields.addWidget(label("手动位置优先。选择程序或恢复自动后，点击“保存程序位置”。", muted=True, wrap=True))
        self.fields = {}
        for key, spec in self.registry.specs.items():
            row = QHBoxLayout()
            caption = label(spec.title)
            caption.setMinimumWidth(78)
            row.addWidget(caption)
            field = QLineEdit(self.registry.paths.get(key, ""))
            field.setObjectName(f"componentPath_{key}")
            field.setPlaceholderText("自动查找")
            caption.setBuddy(field)
            row.addWidget(field, 1)
            choose = button("选择程序…", lambda checked=False, key=key: self._browse(key))
            row.addWidget(choose)
            automatic = button("恢复自动", field.clear)
            automatic.setObjectName(f"componentAuto_{key}")
            row.addWidget(automatic)
            self.fields[key] = field
            fields.addLayout(row)
        self.path_status = label(wrap=True)
        self.path_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.path_status.hide()
        fields.addWidget(self.path_status)
        save = button("保存程序位置", self._save)
        save.setObjectName("componentSavePaths")
        fields.addWidget(save, alignment=Qt.AlignmentFlag.AlignRight)
        content.addStretch(1)

        self.status = label("正在自动查找组件…", muted=True, wrap=True)
        self.status.setObjectName("componentProgress")
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(self.status)
        actions = QHBoxLayout()
        actions.setSpacing(6)
        self.redetect = button("重新检测", self.detect)
        self.redetect.setObjectName("componentRedetect")
        actions.addWidget(self.redetect)
        self.check = button("检查兼容性", self.run_check, primary=True)
        self.check.setObjectName("componentCheck")
        actions.addWidget(self.check)
        self.report = button("导出诊断…", self._export)
        self.report.setObjectName("componentExportReport")
        self.report.setToolTip("保存组件状态与检查结果。报告省略本机路径、项目和素材信息。")
        self.report.setEnabled(False)
        actions.addWidget(self.report)
        actions.addStretch(1)
        actions.addWidget(button("关闭", self.close))
        root.addLayout(actions)
        QApplication.instance().applicationStateChanged.connect(self._application_state_changed)

    def _add_row(self, parent, key, title, description):
        frame = QFrame()
        frame.setProperty("componentRow", True)
        frame.setObjectName(f"componentRow_{key}")
        row = QHBoxLayout(frame)
        row.setContentsMargins(0, 5, 0, 6)
        row.setSpacing(10)
        copy = QVBoxLayout()
        copy.setSpacing(1)
        heading = label(title)
        heading.setProperty("heading", True)
        copy.addWidget(heading)
        copy.addWidget(label(description, muted=True, wrap=True))
        details = label(muted=True, wrap=True)
        details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        details.hide()
        copy.addWidget(details)
        row.addLayout(copy, 1)
        controls = QVBoxLayout()
        controls.setSpacing(2)
        state = label("自动查找中", muted=True)
        state.setObjectName(f"componentState_{key}")
        controls.addWidget(state, alignment=Qt.AlignmentFlag.AlignRight)
        if key in DOWNLOADS:
            title, url = DOWNLOADS[key]
            download = button(title, lambda: self._download(url))
            download.setObjectName(f"componentDownload_{key}")
            download.setToolTip("在浏览器中打开官方网站")
            download.hide()
            controls.addWidget(download, alignment=Qt.AlignmentFlag.AlignRight)
            self.download_buttons[key] = download
        row.addLayout(controls)
        parent.addWidget(frame)
        self.rows[key] = frame, state, details

    def present(self, keys=(), message=""):
        self.context.setText(message)
        self.context.setVisible(bool(message))
        if not self.isVisible():
            screen = self.parent().screen()
            available = screen.availableGeometry()
            self.resize(min(626, available.width() - 24),
                        min(580, max(360, self.parent().height() - 40), available.height() - 48))
            self.show()
        self.raise_()
        self.activateWindow()
        self.detect()
        widget = self.rows[keys[0]][0] if keys and keys[0] in self.rows else None
        self._target = widget
        if widget is None:
            self.scroll.verticalScrollBar().setValue(0)
        else:
            QTimer.singleShot(0, lambda: self.scroll.ensureWidgetVisible(widget, 0, 8))

    def _application_state_changed(self, state):
        if state == Qt.ApplicationState.ApplicationActive and self.isVisible() and not self._choosing_file:
            self._queue_detection(feedback=False)

    def _download(self, url):
        if QDesktopServices.openUrl(QUrl(url)):
            self.status.setText("已打开官网。安装完成后返回此窗口，或点击“重新检测”。")
        else:
            self.status.setText(f"无法载入浏览器。可在浏览器中打开 {url}")

    def detect(self):
        self._queue_detection(feedback=True)

    def _queue_detection(self, *, feedback):
        if self._operation is not None:
            self._pending_detection = bool(self._pending_detection or feedback)
            return
        self._start(False, feedback=feedback)

    def run_check(self):
        if self._operation is None:
            self._start(True)

    def _start(self, check, *, feedback=True):
        self._operation = object()
        self._checking = check
        self._operation_feedback = feedback
        if feedback:
            self.status.setText("正在检查兼容性，可继续使用工作台。" if check else "正在自动查找组件…")
        self.check.setEnabled(False)
        self.redetect.setEnabled(False)
        self.report.setEnabled(False)
        registry = copy(self.registry)

        def work():
            discovery = inspect_components(registry)
            result = inspect_components(registry, check=True) if check else discovery
            return discovery, result

        QThreadPool.globalInstance().start(Job(self._operation, work, self._signals))

    def _finished(self, key, result):
        if key is not self._operation:
            return
        discovery, results = result
        changed = discovery != self._discovery
        if self._checking or changed:
            self._results = results
        self._discovery = discovery
        for result in self._results:
            self._show_result(result)
        if self._target is not None:
            self.scroll.ensureWidgetVisible(self._target, 0, 8)
            self._target = None
        if self._operation_feedback or changed:
            self.status.setText("兼容性检查完成。可导出诊断。" if self._checking else "已完成自动查找。可运行兼容性检查。")
        self._idle()

    def _failed(self, key, error, details):
        if key is not self._operation:
            return
        self.status.setText("组件检查暂未完成，请重新检测。")
        from runtime_log import append_runtime_log

        append_runtime_log("组件检查未完成", details)
        self._idle()

    def _idle(self):
        self._operation = None
        self._checking = False
        self.redetect.setEnabled(True)
        self.check.setEnabled(True)
        self.report.setEnabled(bool(self._results))
        if self._pending_detection is not None:
            feedback, self._pending_detection = self._pending_detection, None
            self._queue_detection(feedback=feedback)

    def _show_result(self, result):
        _, badge, details = self.rows[result.key]
        missing = result.status == "needs_attention" and result.source == "missing"
        if missing and result.key in DOWNLOADS:
            text = "可选 · 未安装" if result.key == "starnet" else "需安装"
        else:
            text = {"found": "已找到", "passed": "已就绪", "unverified": "待验证",
                    "needs_attention": "需检查"}.get(result.status, "待验证")
        badge.setText(text)
        color = "#edb578" if result.status == "needs_attention" and text != "可选 · 未安装" else (
            "#8bc7a8" if result.status == "passed" else "#96a3b0")
        badge.setStyleSheet(f"color:{color};")
        if result.key in self.download_buttons:
            self.download_buttons[result.key].setVisible(result.status == "needs_attention")
        detail = result.detail if result.status in ("needs_attention", "unverified") else ""
        if result.key == "ptgui":
            detail = "PTGui 需单独授权。" + (detail if not missing else "")
        elif result.key == "video" and result.status in ("needs_attention", "unverified"):
            detail = "\n".join(f"{item.title} · {item.detail}" for item in result.checks
                               if item.status in ("needs_attention", "unverified"))
        elif result.key == "screening" and result.status == "needs_attention":
            detail = "\n".join(f"{item.title} · {item.detail}" for item in result.checks if item.status == "needs_attention")
        elif missing and result.key in DOWNLOADS:
            detail = ""
        badge.setToolTip("\n".join(f"{item.title} · {item.detail}" + (f" 版本 {item.version}" if item.version else "")
                                   for item in result.checks))
        details.setText(detail)
        details.setVisible(bool(detail))
        for check in result.checks:
            if check.key in self.fields:
                self.fields[check.key].setPlaceholderText(str(check.path) if check.path else "自动查找 · 未找到")
        if result.key in self.fields:
            self.fields[result.key].setPlaceholderText(str(result.path) if result.path else "自动查找 · 未找到")

    def _browse(self, key):
        field = self.fields[key]
        filters = "程序文件 (*.exe);;所有文件 (*)" if sys.platform == "win32" else "所有文件 (*)"
        path, _ = self._choose_file(QFileDialog.getOpenFileName, "选择程序文件", field.text(), filters)
        if path:
            field.setText(path)

    def _choose_file(self, picker, caption, path, filters):
        self._choosing_file = True
        try:
            return picker(self, caption, path, filters)
        finally:
            self._choosing_file = False

    def _save(self):
        changed = {key: field.text().strip() for key, field in self.fields.items()
                   if field.text().strip() != self.registry.paths.get(key, "")}
        try:
            if changed:
                self.registry.save_many(changed)
        except (OSError, ValueError) as error:
            self.path_status.setText(f"无法保存程序位置：{error}")
            self.path_status.show()
            return
        self.path_status.setText("已保存程序位置。")
        self.path_status.show()
        self.detect()

    def _export(self):
        path, _ = self._choose_file(QFileDialog.getSaveFileName, "导出组件诊断",
                                    "MeteorStudio-组件诊断.json", "JSON 文件 (*.json)")
        if not path:
            return
        try:
            payload = diagnostic_report(self._results)
            Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except OSError as error:
            self.status.setText(f"无法保存诊断：{error}")
            return
        self.status.setText("已保存组件诊断。")
