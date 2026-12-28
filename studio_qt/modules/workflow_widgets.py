"""Shared viewport, responsive inspector and background jobs for Qt workflows."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QThreadPool, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QButtonGroup, QFrame, QHBoxLayout, QLabel, QMenu, QPushButton,
                               QScrollArea, QSizePolicy, QToolButton, QVBoxLayout, QWidget)

from studio_qt.jobs import Job, JobSignals
from studio_qt.widgets.photo_canvas import PhotoCanvas, photo_image


def label(text="", *, muted=False, wrap=False):
    result = QLabel(text)
    result.setTextFormat(Qt.TextFormat.PlainText)
    result.setProperty("muted", muted)
    result.setWordWrap(wrap)
    return result


def button(text, action, *, primary=False):
    result = QPushButton(text)
    result.setProperty("primary", primary)
    result.clicked.connect(action)
    return result


class InspectorFooter(QWidget):
    """Keep workflow actions below the inspector's scrollable controls."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("inspectorFooter")
        self.setProperty("panel", True)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(10, 0, 10, 8)
        self._layout.setSpacing(5)
        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        self._layout.addWidget(divider)
        self._rows = []

    def add_button(self, action, *, primary=False, row=0):
        while len(self._rows) <= row:
            controls = QHBoxLayout()
            controls.setSpacing(5)
            self._layout.addLayout(controls)
            self._rows.append(controls)
        action.setProperty("primary", primary)
        self._rows[row].addWidget(action, 1)


def section(layout, title, *, opened=False):
    header = QToolButton()
    header.setText(title)
    header.setProperty("section", True)
    header.setCheckable(True)
    header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    content = QWidget()
    body = QVBoxLayout(content)
    body.setContentsMargins(2, 1, 2, 7)
    body.setSpacing(6)
    layout.addWidget(header)
    layout.addWidget(content)

    def toggle(visible):
        content.setVisible(visible)
        header.setArrowType(Qt.ArrowType.DownArrow if visible else Qt.ArrowType.RightArrow)

    header.toggled.connect(toggle)
    header.setChecked(opened)
    toggle(opened)
    return header, body


def discover_paths(paths, suffixes):
    found = {}
    for value in paths:
        path = Path(value).expanduser()
        options = sorted(path.iterdir(), key=lambda item: item.name.casefold()) if path.is_dir() else [path]
        for item in options:
            if item.suffix.lower() in suffixes and item.is_file():
                canonical = item.resolve()
                found[canonical] = str(canonical)
    return list(found.values())


def filter_for(suffixes, title="照片"):
    return f"{title} ({' '.join('*' + suffix for suffix in sorted(suffixes))})"


def show_folder(path):
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


@dataclass(frozen=True)
class PhotoPreview:
    image: object
    width: int
    height: int
    depth: int | None
    native_detail: tuple | None = None


def read_photo(path):
    import numpy as np
    from meteor_composer_core import RAW_SUFFIXES, TIFF_SUFFIXES, image_info
    from meteor_raw_io import RAW_SUFFIXES as SUPPORTED_RAW_SUFFIXES, read_rgb
    from meteor_screening_core import read_screening_display_image

    source = Path(path)
    if source.suffix.lower() in SUPPORTED_RAW_SUFFIXES - RAW_SUFFIXES:
        rgb = read_rgb(source)
        height, width = rgb.shape[:2]
        return PhotoPreview(photo_image(rgb), width, height, 16)
    width, height, dtype, _ = image_info(source)
    if source.suffix.lower() in RAW_SUFFIXES | TIFF_SUFFIXES:
        depth = np.dtype(dtype).itemsize * 8
    elif dtype.startswith("I;16"):
        depth = 16
    else:
        depth = {"1": 1, "I": 32, "F": 32}.get(dtype, 8)
    return PhotoPreview(photo_image(read_screening_display_image(source)), width, height, depth)


class WorkflowModule(QWidget):
    PREVIEW_CACHE_ITEMS = 5
    PREVIEW_CACHE_BYTES = 384 * 1024 * 1024

    def __init__(self, window):
        super().__init__(window)
        self.window_api = window
        self.setAcceptDrops(True)
        self._generation = 0
        self._jobs = QThreadPool(self)
        self._jobs.setMaxThreadCount(1)
        self._signals = JobSignals(self)
        self._signals.result.connect(self._job_result, Qt.ConnectionType.QueuedConnection)
        self._signals.error.connect(self._job_error, Qt.ConnectionType.QueuedConnection)
        self._signals.progress.connect(self._job_progress, Qt.ConnectionType.QueuedConnection)
        self._preview_token = 0
        self._shown_path = ""
        self._preview_cache = OrderedDict()
        self._preview_cache_bytes = 0
        self._build_view()

    def _build_view(self):
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(1)
        display = QWidget()
        self.display = QVBoxLayout(display)
        self.display.setContentsMargins(0, 0, 0, 0)
        self.display.setSpacing(0)
        bar = QWidget()
        bar.setProperty("panel", True)
        self.toolbar = QHBoxLayout(bar)
        self.toolbar.setContentsMargins(9, 5, 9, 5)
        self.toolbar.setSpacing(5)
        self.display.addWidget(bar)
        self.canvas = PhotoCanvas()
        self.display.addWidget(self.canvas, 1)
        row.addWidget(display, 1)
        self.inspector = QScrollArea()
        self.inspector.setProperty("panel", True)
        self.inspector.setWidgetResizable(True)
        self.inspector.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.inspector_shell = QWidget()
        self.inspector_shell.setFixedWidth(285)
        inspector_layout = QVBoxLayout(self.inspector_shell)
        inspector_layout.setContentsMargins(0, 0, 0, 0)
        inspector_layout.setSpacing(0)
        panel = QWidget()
        panel.setProperty("panel", True)
        self.panel = QVBoxLayout(panel)
        self.panel.setContentsMargins(10, 9, 10, 9)
        self.panel.setSpacing(6)
        self.inspector.setWidget(panel)
        inspector_layout.addWidget(self.inspector, 1)
        self.footer = InspectorFooter()
        self.footer.hide()
        inspector_layout.addWidget(self.footer)
        row.addWidget(self.inspector_shell)

    def add_modes(self, captions, select):
        group = QButtonGroup(self)
        for index, caption in enumerate(captions):
            choice = button(caption, lambda checked=False, i=index: select(i))
            choice.setCheckable(True)
            group.addButton(choice, index)
            self.toolbar.addWidget(choice)
        group.button(0).setChecked(True)
        return group

    def set_empty_action(self, action_text, action, hint=""):
        empty = QWidget()
        empty_layout = QVBoxLayout(empty)
        empty_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.addWidget(button(action_text, action, primary=True),
                               alignment=Qt.AlignmentFlag.AlignHCenter)
        if hint:
            empty_layout.addWidget(label(hint, muted=True), alignment=Qt.AlignmentFlag.AlignHCenter)
        if self.canvas._empty is not None:
            self.canvas._empty.hide()
            self.canvas._empty.deleteLater()
        self.canvas.set_empty_widget(empty)

    def showEvent(self, event):
        super().showEvent(event)
        self._show_workflow_status()

    def _show_workflow_status(self):
        status = self.status_message()
        if status and self.window_api.current_module == self.objectName().removesuffix("Module"):
            self.window_api.show_status(status)

    def status_message(self):
        return ""

    def can_undo(self):
        return False

    def can_redo(self):
        return False

    def undo(self):
        pass

    def redo(self):
        pass

    def handle_key(self, event):
        return False

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and any(url.isLocalFile() for url in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            self.import_paths(paths)
            event.acceptProposedAction()

    def filmstrip_menu(self, path, position):
        menu = QMenu(self)
        menu.addAction("打开所在文件夹", lambda: show_folder(Path(path).parent))
        annotations = getattr(self.window_api, "add_filmstrip_annotations", None)
        if callable(annotations):
            annotations(menu, path)
        menu.exec(position)

    def _run(self, kind, work):
        self._jobs.start(Job((self._generation, kind), work, self._signals))

    def _read_preview(self, path):
        # All requests share the single preview worker. Keep the file stat and
        # decoding there so the dispatcher never waits on removable storage.
        stat = Path(path).stat()
        key = (path, stat.st_size, stat.st_mtime_ns)
        cached = self._preview_cache.get(key)
        if cached is not None:
            self._preview_cache.move_to_end(key)
            return cached
        preview = read_photo(path)
        size = preview.image.sizeInBytes()
        if size <= self.PREVIEW_CACHE_BYTES:
            for obsolete in list(self._preview_cache):
                if obsolete[0] == path:
                    self._preview_cache_bytes -= self._preview_cache.pop(obsolete).image.sizeInBytes()
            self._preview_cache[key] = preview
            self._preview_cache_bytes += size
            while (len(self._preview_cache) > self.PREVIEW_CACHE_ITEMS or
                   self._preview_cache_bytes > self.PREVIEW_CACHE_BYTES):
                _, removed = self._preview_cache.popitem(last=False)
                self._preview_cache_bytes -= removed.image.sizeInBytes()
        return preview

    def _show_photo(self, source, processed="", *, comparison=None, work=None):
        self._preview_token += 1
        token = self._preview_token
        self._jobs.clear()
        if not source:
            self.canvas.set_image(None)
            self._shown_path = ""
            return

        def prepare():
            if work:
                return token, source, work()
            changed = self._read_preview(processed or source)
            compare = source if comparison is None else comparison
            original = self._read_preview(compare) if compare and compare != (processed or source) else changed
            return token, source, (changed, original)

        self._run(("preview", token), prepare)

    def _job_result(self, key, result):
        generation, kind = key
        if generation != self._generation:
            return
        if kind != ("preview", self._preview_token):
            return
        token, source, (preview, original) = result
        if token != self._preview_token:
            return
        preserve = source == self._shown_path
        self._shown_path = source
        self.canvas.set_image(preview.image, preserve, original=original.image,
                              native_size=(preview.width, preview.height), native_detail=preview.native_detail)
        self.window_api.set_image_info(self, preview.width, preview.height, preview.depth)

    def _job_error(self, key, error, details):
        generation, kind = key
        if generation == self._generation and kind == ("preview", self._preview_token):
            self.window_api.show_error(f"无法显示照片：{error}", details, module=self)

    def _job_progress(self, data):
        generation, done, total, message = data
        if generation == self._generation:
            maximum = 1000 if total else 0
            self.window_api.show_progress(message, round(maximum * done / total) if total else 0,
                                          maximum, module=self)

    def shutdown(self):
        self._generation += 1
        self._jobs.clear()
