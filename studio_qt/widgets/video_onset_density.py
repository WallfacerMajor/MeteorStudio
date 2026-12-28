"""Compact five-point onset-density curve for real-footage same-screen video."""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from studio_qt.history import HistoryGesture
from studio_qt.theme import ACCENT, CANVAS, LINE, MUTED, STATE_COLORS, TEXT


class OnsetDensityEditor(QWidget):
    pointsChanged = Signal(tuple)

    _DEFAULT_POINTS = (1.0,) * 5
    _BIN_COUNT = 16
    _HIT_RADIUS = 10

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("videoOnsetDensity")
        self.setAccessibleName("流星出场密度曲线")
        self.setAccessibleDescription("左右键选择圆点，上下键调整密度。点越高，流星出场越密。")
        self.setToolTip("拖动圆点调整出场密度。点越高，流星出场越密。柱条表示实际安排的流星数量。")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(108)
        self._points = self._DEFAULT_POINTS
        self._bins = (0,) * self._BIN_COUNT
        self._time_range = (0.0, 0.0)
        self._active = 0
        self._hover = None
        self._drag_offset = None
        self.history_gesture = None

    def set_points(self, points, *, actual_onsets=()) -> None:
        """Set five heights and normalized positions of the scheduled onsets."""
        values = self._DEFAULT_POINTS if points is None else tuple(float(value) for value in points)
        if len(values) == 5 and all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in values) and any(values):
            self._points = values
        bins = [0] * self._BIN_COUNT
        for fraction in actual_onsets:
            if math.isfinite(fraction):
                index = max(0, min(self._BIN_COUNT - 1, int(fraction * self._BIN_COUNT)))
                bins[index] += 1
        self._bins = tuple(bins)
        self.update()

    def set_time_range(self, first: float, last: float) -> None:
        self._time_range = float(first), float(last)
        self.update()

    def _plot(self) -> QRectF:
        return QRectF(12, 10, max(1, self.width() - 24), self.height() - 46)

    def _point_position(self, index: int) -> QPointF:
        plot = self._plot()
        return QPointF(plot.left() + index * plot.width() / 4,
                       plot.bottom() - self._points[index] * plot.height())

    def _hit_point(self, position: QPointF) -> int | None:
        distance, index = min(((position - self._point_position(index)).manhattanLength(), index)
                              for index in range(5))
        return index if distance <= self._HIT_RADIUS else None

    def _set_height(self, value: float) -> None:
        points = list(self._points)
        points[self._active] = round(max(0.0, min(1.0, value)), 2)
        changed = tuple(points)
        if any(changed) and changed != self._points:
            self._points = changed
            self.pointsChanged.emit(changed)
            self.update()

    def _drag_to(self, position: QPointF) -> None:
        plot = self._plot()
        self._set_height((plot.bottom() - position.y() + self._drag_offset) / plot.height())

    def mousePressEvent(self, event):
        index = self._hit_point(event.position())
        if event.button() != Qt.MouseButton.LeftButton or index is None:
            super().mousePressEvent(event)
            return
        self._active = index
        self.history_gesture = HistoryGesture()
        self._drag_offset = event.position().y() - self._point_position(index).y()
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self.setCursor(Qt.CursorShape.SizeVerCursor)
        self.update()
        event.accept()

    def mouseMoveEvent(self, event):
        if self._drag_offset is not None:
            self._drag_to(event.position())
            event.accept()
            return
        self._hover = self._hit_point(event.position())
        self.setCursor(Qt.CursorShape.SizeVerCursor if self._hover is not None else Qt.CursorShape.ArrowCursor)
        self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._drag_offset is not None:
            self._drag_to(event.position())
            self._drag_offset = None
            self.history_gesture = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event):
        self._hover = None
        if self._drag_offset is None:
            self.unsetCursor()
        self.update()
        super().leaveEvent(event)

    def focusOutEvent(self, event):
        self._drag_offset = None
        self.history_gesture = None
        self.unsetCursor()
        self.update()
        super().focusOutEvent(event)

    def keyPressEvent(self, event):
        key = event.key()
        QtKey = Qt.Key
        if key in (QtKey.Key_Left, QtKey.Key_Right):
            self._active = max(0, min(4, self._active + (1 if key == QtKey.Key_Right else -1)))
            self.update()
        elif key in (QtKey.Key_Up, QtKey.Key_Down):
            step = .01 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else .05
            self._set_height(self._points[self._active] + (step if key == QtKey.Key_Up else -step))
        else:
            super().keyPressEvent(event)
            return
        event.accept()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        plot = self._plot()
        painter.setPen(QPen(QColor(LINE), 1))
        painter.setBrush(QColor(CANVAS))
        painter.drawRoundedRect(plot.adjusted(-5, -5, 5, 1), 4, 4)

        peak = max(self._bins)
        if peak:
            bar_width = plot.width() / self._BIN_COUNT
            bar = QColor(MUTED)
            bar.setAlpha(58)
            for index, count in enumerate(self._bins):
                height = (plot.height() - 4) * count / peak
                painter.fillRect(QRectF(plot.left() + index * bar_width + .5, plot.bottom() - height,
                                        max(0.0, bar_width - 1), height), bar)

        points = [self._point_position(index) for index in range(5)]
        fill = QColor(ACCENT)
        fill.setAlpha(35)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fill)
        painter.drawPolygon(QPolygonF([plot.bottomLeft(), *points, plot.bottomRight()]))
        accent = QColor(STATE_COLORS["selected"] if self.isEnabled() else MUTED)
        painter.setPen(QPen(accent, 1.6))
        painter.drawPolyline(QPolygonF(points))
        for index, point in enumerate(points):
            active = index == self._hover or (self.hasFocus() and index == self._active)
            painter.setPen(QPen(QColor(TEXT) if active else accent, 1.5))
            painter.setBrush(accent if active else QColor(CANVAS))
            size = 4.5 if active else 3.5
            painter.drawEllipse(point, size, size)

        painter.setPen(QColor(MUTED))
        caption = "点越高，出场越密 · 柱条为实际出场"
        width = max(1, self.width() - 24)
        first, last = self._time_range
        ticks = QRectF(plot.left(), plot.bottom() + 4, width, 15)
        if first == last:
            painter.drawText(ticks, Qt.AlignmentFlag.AlignCenter, f"{first:g} 秒")
        else:
            painter.drawText(ticks, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"{first:g} 秒")
            painter.drawText(ticks, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{last:g} 秒")
        label = painter.fontMetrics().elidedText(caption, Qt.TextElideMode.ElideRight, width)
        painter.drawText(QRectF(plot.left(), self.height() - 16, width, 15), Qt.AlignmentFlag.AlignCenter, label)
