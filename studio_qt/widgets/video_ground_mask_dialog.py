"""Confirm the source-video exclusion mask before scanning."""
import sys
from threading import Event

import numpy as np
from PySide6.QtCore import QEvent, Qt, QThreadPool
from PySide6.QtGui import QImage, QKeySequence, QShortcut
from PySide6.QtWidgets import QButtonGroup, QDialog, QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout

from studio_qt.jobs import Job, JobSignals
from studio_qt.widgets.photo_canvas import PhotoCanvas
from video_ground_mask import decode_mask, encode_mask, paint_mask, suggest_mask


class VideoGroundMaskDialog(QDialog):
    def __init__(self, parent, source, frame, pixels, size, mask):
        super().__init__(parent)
        self.setObjectName("liveGroundMaskDialog")
        self.setWindowTitle("确认地景蒙版")
        self.resize(max(580, min(940, parent.width() - 44)), max(370, min(650, parent.height() - 52)))
        self._width, self._height = size
        scale_width = min(960, self._width)
        self._mask_size = (scale_width, max(2, round(self._height * scale_width / self._width / 2) * 2))
        self._mask = mask
        self._undo = []
        self._points = []
        self._erase = False
        self._resize_stroke = None
        self._suggest_cancel = Event()
        self._signals = JobSignals(self)
        self._signals.result.connect(self._suggested, Qt.ConnectionType.QueuedConnection)
        self._signals.error.connect(self._suggest_failed, Qt.ConnectionType.QueuedConnection)
        self.finished.connect(lambda _: self._suggest_cancel.set())
        self.result_mask = mask

        layout = QVBoxLayout(self)
        self.status = QLabel("红色区域将在扫描和自动精修时跳过。")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.canvas = PhotoCanvas()
        self.canvas.setObjectName("liveGroundMaskCanvas")
        self.canvas.set_image(pixels, native_size=size)
        self.canvas.imagePressed.connect(self._press)
        self.canvas.imageDragged.connect(self._drag)
        self.canvas.imageReleased.connect(self._release)
        self.canvas.gestureCancelled.connect(self._end_stroke)
        self.canvas.installEventFilter(self)
        body = QHBoxLayout()
        tools = QVBoxLayout()
        body.addLayout(tools)
        body.addWidget(self.canvas, 1)
        layout.addLayout(body, 1)

        actions = QHBoxLayout()
        self.tools = QButtonGroup(self)
        self.brush = self._button("补画", "liveGroundMaskBrush", lambda: self._tool(False))
        eraser = self._button("擦除", "liveGroundMaskEraser", lambda: self._tool(True))
        for tool in (self.brush, eraser):
            tool.setCheckable(True)
            self.tools.addButton(tool)
            tools.addWidget(tool)
        self.brush.setChecked(True)
        self.brush.setToolTip("画笔（B），按住 Alt / Option 临时切为橡皮擦")
        eraser.setToolTip("橡皮擦（E），按住 Alt / Option 临时切为画笔")
        shortcuts = (("B", self.brush.click), ("E", eraser.click), ("Ctrl+Z", self._undo_once))
        for keys, action in shortcuts:
            QShortcut(QKeySequence(keys), self).activated.connect(action)
        self.undo = self._button("撤销一笔", "liveGroundMaskUndo", self._undo_once)
        tools.addWidget(self.undo)
        tools.addWidget(self._button("清空蒙版", "liveGroundMaskClear", self._clear))
        self.brush_size = self._size_control("画笔大小", "liveGroundBrushSize", tools)
        self.eraser_size = self._size_control("橡皮擦大小", "liveGroundEraserSize", tools)
        tools.addStretch()
        actions.addStretch()
        actions.addWidget(self._button("取消", "liveGroundMaskCancel", self.reject))
        actions.addWidget(self._button("不排除地景", "liveGroundMaskSkip", self._skip))
        self.confirm = self._button("确认蒙版", "liveGroundMaskConfirm", self._confirm)
        self.confirm.setProperty("primary", True)
        actions.addWidget(self.confirm)
        layout.addLayout(actions)
        self._tool(False)
        self._redraw()
        if self._mask is None:
            self.status.setText("正在识别建议地景。可补画、擦除，或选择不排除地景。")
            self.confirm.setEnabled(False)
            cancel = self._suggest_cancel
            QThreadPool.globalInstance().start(Job(source, lambda: suggest_mask(source, frame, cancel), self._signals))

    def _button(self, text, name, callback):
        button = QPushButton(text)
        button.setObjectName(name)
        button.setAutoDefault(False)
        button.clicked.connect(callback)
        return button

    def _tool(self, erase):
        self._erase = erase
        self.canvas.set_tool("erase" if erase else "paint", brush=self.brush_size.value(),
                             eraser=self.eraser_size.value())

    def _size_control(self, title, name, layout):
        size = QSpinBox()
        size.setObjectName(name)
        size.setAccessibleName(title)
        size.setRange(2, max(2, min(800, self._width)))
        size.setValue(64)
        size.setSuffix(" px")
        size.valueChanged.connect(lambda _: self._tool(self._erase))
        size.setToolTip("按 Control+Option 左拖调节" if sys.platform == "darwin" else "按 Alt+右键左右拖动调节")
        layout.addWidget(QLabel(title))
        layout.addWidget(size)
        return size

    def _press(self, point, mouse_button, modifiers):
        alt = Qt.KeyboardModifier.AltModifier
        keys = alt | Qt.KeyboardModifier.MetaModifier if sys.platform == "darwin" else alt
        allowed = (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton) if sys.platform == "darwin" else (Qt.MouseButton.RightButton,)
        if mouse_button in allowed and modifiers & keys == keys:
            size = self.eraser_size if self._erase else self.brush_size
            anchor = self.canvas.widget_point(point)
            self._resize_stroke = (anchor, size, size.value(), keys)
            self.canvas.set_fixed_cursor(anchor)
            return
        if mouse_button == Qt.MouseButton.LeftButton:
            self._suggest_cancel.set()
            self._stroke_erase = self._erase != bool(modifiers & alt)
            self._points = [point]

    def _drag(self, point, _button, modifiers):
        if self._resize_stroke is not None:
            anchor, size, original, keys = self._resize_stroke
            if modifiers & keys != keys:
                self.canvas.cancel_gesture()
                return
            dx = self.canvas.widget_point(point).x() - anchor.x()
            size.setValue(round(original + dx / max(.25, self.canvas.zoom)))
            return
        if self._points:
            self._points.append(point)
            size = self.eraser_size if self._stroke_erase else self.brush_size
            self.canvas.set_ink(self._points, size.value(), self._stroke_erase)

    def _release(self, point, *_):
        if self._resize_stroke is not None:
            self._resize_stroke = None
            self.canvas.set_fixed_cursor()
            return
        if self._points:
            points = [(p.x() / self._width, p.y() / self._height) for p in [*self._points, point]]
            self._end_stroke()
            size = self.eraser_size if self._stroke_erase else self.brush_size
            self._set_mask(paint_mask(self._mask, points, self._width, self._height, size.value(), self._stroke_erase))

    def _end_stroke(self):
        if self._resize_stroke is not None:
            _, size, original, _ = self._resize_stroke
            self._resize_stroke = None
            size.setValue(original)
        self._points = []
        self.canvas.set_ink([])

    def eventFilter(self, watched, event):
        pressed = event.type() == QEvent.Type.KeyPress
        if watched is self.canvas and (pressed or event.type() == QEvent.Type.KeyRelease):
            if event.key() != Qt.Key.Key_Escape or self._resize_stroke is not None:
                if self.canvas.handle_key(event, pressed):
                    return True
        return super().eventFilter(watched, event)

    def _empty(self):
        width, height = self._mask_size
        return encode_mask(np.zeros((height, width), np.uint8))

    def _clear(self):
        self._set_mask(self._empty())

    def _set_mask(self, mask):
        self._suggest_cancel.set()
        self._undo.append(self._mask)
        self._mask = mask
        self._redraw()

    def _undo_once(self):
        if self._undo:
            self._mask = self._undo.pop()
            self._redraw()

    def _redraw(self):
        width, height = self._mask_size
        try:
            mask = decode_mask(self._mask, width, height)
        except (ValueError, TypeError, KeyError, OverflowError):
            self._mask = None
            mask = np.zeros((height, width), np.uint8)
        self.canvas.set_mask_tiles([])
        if mask.any():
            pixels = np.zeros((height, width, 4), np.uint8)
            pixels[:, :, :3] = (255, 55, 72)
            pixels[:, :, 3] = np.where(mask, 105, 0)
            image = QImage(pixels.data, width, height, pixels.strides[0], QImage.Format.Format_RGBA8888).copy()
            self.canvas.set_mask_tiles([((0, 0, self._width, self._height), image)])
            self.status.setText("确认后立即过滤红色区域内的自动入选。扫描和精修将跳过这些区域。")
        else:
            self.status.setText("当前没有地景遮罩。可以补画，或确认不排除地景。")
        self.undo.setEnabled(bool(self._undo))
        self.confirm.setEnabled(self._mask is not None)

    def _suggested(self, _key, result):
        if not self._suggest_cancel.is_set():
            self._mask, message = result
            self._redraw()
            self.status.setText(message)

    def _suggest_failed(self, *_):
        if not self._suggest_cancel.is_set():
            self.status.setText("未能自动识别地景。请补画，或确认不排除地景。")

    def _confirm(self):
        self.result_mask = self._mask or self._empty()
        self.accept()

    def _skip(self):
        self.result_mask = self._empty()
        self.accept()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Z and event.modifiers() == Qt.KeyboardModifier.ControlModifier:
            self._undo_once()
            return
        super().keyPressEvent(event)
