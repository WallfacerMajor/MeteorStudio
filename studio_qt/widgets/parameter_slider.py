"""Integer sliders with a persistent, editable readout in user-facing units."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QFontDatabase, QFontMetrics, QPalette
from PySide6.QtWidgets import QApplication, QInputDialog, QLabel, QSlider


class ParameterSlider(QSlider):
    editStarted = Signal()
    editFinished = Signal()

    def __init__(self, low, high, default, *, suffix="", scale=1, decimals=0, signed=False, parent=None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setRange(low, high)
        palette = self.palette()
        palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight, QColor("#495360"))
        self.setPalette(palette)
        self.default = default
        self.scale = scale
        self.decimals = decimals
        self.suffix = suffix
        self.format_spec = f"{'+' if signed else ''}.{decimals}f"
        self.readout = QLabel()
        self.readout.setStyleSheet("QLabel:disabled { color: #687581; }")
        self.readout.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.readout.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        metrics = QFontMetrics(self.readout.font())
        measure = (self._formatted(low), self._formatted(high), "不同")
        self.readout.setFixedWidth(max(metrics.horizontalAdvance(value) for value in measure) + 3)
        self.readout.setCursor(Qt.CursorShape.PointingHandCursor)
        self.readout.setToolTip("点击输入数值 · 双击恢复默认值")
        self.readout.installEventFilter(self)
        self._labels = set()
        self._skip_release = False
        self._skip_slider_release = False
        self._mouse_edit = False
        self._nudge_edit = QTimer(self)
        self._nudge_edit.setSingleShot(True)
        self._nudge_edit.setInterval(250)
        self._nudge_edit.timeout.connect(self.editFinished)
        self._dialog = None
        self._click = QTimer(self)
        self._click.setSingleShot(True)
        self._click.timeout.connect(self._edit_number)
        self.valueChanged.connect(self.refresh_readout)
        self.setValue(default)
        self.refresh_readout()

    def _formatted(self, value):
        return f"{value / self.scale:{self.format_spec}}{self.suffix}"

    def refresh_readout(self):
        self.readout.setText(self._formatted(self.value()))
        self.readout.setEnabled(self.isEnabled())

    def set_reset_label(self, label):
        self._labels.add(label)
        label.installEventFilter(self)
        label.setToolTip("双击恢复默认值")

    def reset(self):
        self._set_edited_value(self.default)

    def _set_edited_value(self, value):
        self.finish_edit()
        if self.isEnabled() and (value != self.value() or self.readout.text() != self._formatted(value)):
            self.editStarted.emit()
            if value == self.value():
                self.valueChanged.emit(value)
            else:
                self.setValue(value)
            self.editFinished.emit()

    def mousePressEvent(self, event):
        if self.isEnabled() and event.button() == Qt.MouseButton.LeftButton:
            self.finish_edit()
            self._skip_slider_release = False
            self._mouse_edit = True
            self.editStarted.emit()
        super().mousePressEvent(event)

    def _finish_mouse_edit(self):
        if self._mouse_edit:
            self._mouse_edit = False
            self.editFinished.emit()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._skip_slider_release = True
            if self.isSliderDown():
                self.setSliderDown(False)
            self._finish_mouse_edit()
            self.reset()
            event.accept()
        else:
            super().mouseDoubleClickEvent(event)

    def mouseReleaseEvent(self, event):
        if self._skip_slider_release and event.button() == Qt.MouseButton.LeftButton:
            self._skip_slider_release = False
            event.accept()
        else:
            super().mouseReleaseEvent(event)
        if event.button() == Qt.MouseButton.LeftButton:
            self._finish_mouse_edit()

    def focusOutEvent(self, event):
        self.finish_edit()
        super().focusOutEvent(event)

    def hideEvent(self, event):
        self.finish_edit()
        super().hideEvent(event)

    def finish_edit(self):
        if self._nudge_edit.isActive():
            self._nudge_edit.stop()
            self.editFinished.emit()
        if self._mouse_edit and self.isSliderDown():
            self.setSliderDown(False)
        self._finish_mouse_edit()

    def _begin_nudge(self):
        if self.isEnabled() and not self._mouse_edit:
            started = self._nudge_edit.isActive()
            self._nudge_edit.start()
            if not started:
                self.editStarted.emit()

    def wheelEvent(self, event):
        if not event.angleDelta().isNull():
            self._begin_nudge()
        super().wheelEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down,
                            Qt.Key.Key_PageUp, Qt.Key.Key_PageDown, Qt.Key.Key_Home, Qt.Key.Key_End):
            self._begin_nudge()
        super().keyPressEvent(event)

    def eventFilter(self, watched, event):
        if watched is self.readout or watched in self._labels:
            if event.type() == QEvent.Type.MouseButtonPress:
                self.finish_edit()
            if event.type() == QEvent.Type.MouseButtonDblClick and event.button() == Qt.MouseButton.LeftButton:
                self._click.stop()
                self._skip_release = watched is self.readout
                self.reset()
                return True
            if (watched is self.readout and event.type() == QEvent.Type.MouseButtonRelease
                    and event.button() == Qt.MouseButton.LeftButton):
                if self._skip_release:
                    self._skip_release = False
                elif self.isEnabled():
                    self._click.start(QApplication.doubleClickInterval())
                return True
        return super().eventFilter(watched, event)

    def _edit_number(self):
        if self._dialog is not None or not self.isEnabled():
            return
        dialog = QInputDialog(self)
        dialog.setWindowTitle("输入参数")
        dialog.setLabelText(self.accessibleName() or "数值")
        dialog.setInputMode(QInputDialog.InputMode.DoubleInput)
        dialog.setDoubleDecimals(self.decimals)
        dialog.setDoubleRange(self.minimum() / self.scale, self.maximum() / self.scale)
        dialog.setDoubleStep(1 / self.scale)
        dialog.setDoubleValue(self.value() / self.scale)
        dialog.setOkButtonText("应用数值")
        dialog.setCancelButtonText("取消")
        dialog.doubleValueSelected.connect(lambda value: self._set_edited_value(round(value * self.scale)))
        dialog.finished.connect(lambda: setattr(self, "_dialog", None))
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._dialog = dialog
        dialog.open()
