"""Editable onset-density curve for real-footage same-screen video."""
from __future__ import annotations

import math

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF

from studio_qt.theme import ACCENT, CANVAS, LINE, MUTED, STATE_COLORS, TEXT
from studio_qt.widgets.video_curve_points import CurvePointEditor
from video_live_same_screen import onset_density_points


class OnsetDensityEditor(CurvePointEditor):
    pointsChanged = Signal(tuple)
    _DEFAULT_POINTS = tuple((index / 4, 1.) for index in range(5))
    _BIN_COUNT = 16

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("videoOnsetDensity")
        self.setAccessibleName("流星出场密度曲线")
        self.setAccessibleDescription("左右键选择节点，上下键调整密度。点越高，流星出场越密。")
        self.setToolTip("点击加点，拖动调整。右键或 Delete 删除中间点，Esc 取消拖动。柱条表示实际安排的流星数量。")
        self.set_control_points(self._DEFAULT_POINTS)
        self._bins = (0,) * self._BIN_COUNT
        self._time_range = (0.0, 0.0)
        self.pointsEdited.connect(self.pointsChanged)

    def set_points(self, points, *, actual_onsets=()) -> None:
        """Set the curve and the normalized positions of the scheduled onsets."""
        try:
            values = onset_density_points(points)
        except (TypeError, ValueError):
            values = self.points
        self.set_control_points(values or self._DEFAULT_POINTS)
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
        return QRectF(14, 13, max(1, self.width() - 28), self.height() - 44)

    _curve_rect = _plot

    def _valid_points(self, points):
        return any(height for _, height in points)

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

        points = [self._point_position(index) for index in range(len(self.points))]
        fill = QColor(ACCENT)
        fill.setAlpha(35)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fill)
        painter.drawPolygon(QPolygonF([plot.bottomLeft(), *points, plot.bottomRight()]))
        accent = QColor(STATE_COLORS["selected"] if self.isEnabled() else MUTED)
        painter.setPen(QPen(accent, 2.))
        painter.drawPolyline(QPolygonF(points))
        for index, point in enumerate(points):
            active = self._point_is_highlighted(index)
            painter.setPen(QPen(QColor(TEXT) if active else accent, 1.5))
            painter.setBrush(accent if active else QColor(CANVAS))
            size = 6.5 if active else 5.5
            painter.drawEllipse(point, size, size)

        painter.setPen(QColor(MUTED))
        caption = "点越高，出场越密 · 柱条为实际出场"
        width = plot.width()
        first, last = self._time_range
        ticks = QRectF(plot.left(), plot.bottom() + 4, width, 15)
        if first == last:
            painter.drawText(ticks, Qt.AlignmentFlag.AlignCenter, f"{first:g} 秒")
        else:
            painter.drawText(ticks, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"{first:g} 秒")
            painter.drawText(ticks, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{last:g} 秒")
        label = painter.fontMetrics().elidedText(caption, Qt.TextElideMode.ElideRight, width)
        painter.drawText(QRectF(plot.left(), self.height() - 16, width, 15), Qt.AlignmentFlag.AlignCenter, label)
