"""Local, frame-accurate source in/out handles for real-video same-screen."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

from studio_qt.history import HistoryGesture


class LiveSourceTimeline(QWidget):
    boundsChanged = Signal(tuple)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("live_timeline")
        self.setFixedHeight(64)
        self.setMouseTracking(True)
        self.setToolTip("拖动左右端点，调整原片背景的起止；整颗背景流星和叠加轨迹会保留")
        self.fps = 25.0
        self.frames = 1
        self.base = (0, 1)
        self.bounds = (0, 1)
        self.required_end = 1
        self.view = (0, 1)
        self._drag = None
        self.history_gesture = None

    def set_plan(self, *, fps, frames, base, bounds, required_end):
        self.fps = max(.01, float(fps))
        self.frames = max(1, int(frames))
        self.base = tuple(base)
        self.bounds = tuple(bounds)
        self.required_end = int(required_end)
        if self._drag is None or not self.view[0] <= bounds[0] < bounds[1] <= self.view[1]:
            width = max(round(20 * self.fps), round((bounds[1] - bounds[0]) * 1.5))
            width = min(self.frames, max(1, width))
            center = (bounds[0] + bounds[1]) / 2
            start = max(0, min(round(center - width / 2), self.frames - width))
            self.view = (start, start + width)
        self.update()

    def _x(self, frame):
        return 12 + round((frame - self.view[0]) / max(1, self.view[1] - self.view[0]) *
                          max(1, self.width() - 24))

    def _frame(self, x):
        fraction = max(0., min(1., (x - 12) / max(1, self.width() - 24)))
        return round(self.view[0] + fraction * (self.view[1] - self.view[0]))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            x = event.position().x()
            distances = [(abs(x - self._x(self.bounds[0])), "left"),
                         (abs(x - self._x(self.bounds[1])), "right")]
            distance, handle = min(distances)
            if distance <= 14:
                self._drag = handle
                self.history_gesture = HistoryGesture()
                self.setCursor(Qt.CursorShape.SizeHorCursor)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag:
            frame = self._frame(event.position().x())
            start, end = self.bounds
            if self._drag == "left":
                start = max(0, min(frame, self.base[0], end - 1))
            else:
                end = min(self.frames, max(frame, self.base[1], self.required_end, start + 1))
            if (start, end) != self.bounds:
                self.bounds = (start, end)
                self.boundsChanged.emit(self.bounds)
                self.update()
            event.accept()
            return
        near = min(abs(event.position().x() - self._x(frame)) for frame in self.bounds) <= 14
        self.setCursor(Qt.CursorShape.SizeHorCursor if near else Qt.CursorShape.ArrowCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._drag = None
        self.history_gesture = None
        self.unsetCursor()
        super().mouseReleaseEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        left, right = self._x(self.view[0]), self._x(self.view[1])
        painter.setPen(QPen(QColor("#4c5969"), 2))
        painter.drawLine(left, 25, right, 25)
        painter.setPen(QPen(QColor("#4688c4"), 7))
        painter.drawLine(self._x(self.bounds[0]), 25, self._x(self.bounds[1]), 25)
        painter.setPen(QPen(QColor("#56b386"), 5))
        painter.drawLine(self._x(self.base[0]), 25, self._x(self.base[1]), 25)
        painter.setPen(QPen(QColor("#eef3f8"), 3))
        for frame in self.bounds:
            x = self._x(frame)
            painter.drawLine(x, 14, x, 36)
        painter.setPen(QColor("#9daab7"))
        painter.drawText(12, 54, f"{self.bounds[0] / self.fps:.2f}s")
        caption = f"{self.bounds[1] / self.fps:.2f}s"
        painter.drawText(self.width() - 12 - painter.fontMetrics().horizontalAdvance(caption), 54, caption)
