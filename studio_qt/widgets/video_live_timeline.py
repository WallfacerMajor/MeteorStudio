"""The shared video ruler with same-screen source in/out handles."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen

from studio_qt.widgets.video_velocity_timeline import TIMELINE_COLORS, TimelineSegment, VelocityTimeline


class LiveSourceTimeline(VelocityTimeline):
    boundsChanged = Signal(tuple)
    _allows_speed_edits = False

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("live_timeline")
        self.setAccessibleName("同屏原片起止时间线")
        self.setToolTip("拖动白色手柄调整背景范围。色块标记流星和缓冲。拖动蓝色播放头定位。")
        self.fps = 25.
        self.frames = 1
        self.base = (0, 1)
        self.bounds = (0, 1)
        self.required_end = 1
        self._mode = "compare"

    def set_plan(self, *, fps, frames, base, bounds, required_end, mode="compare", context_segments=()):
        base, bounds = tuple(base), tuple(bounds)
        changed_context = (self.fps, self.frames, self.base) != (fps, frames, base)
        self.fps = max(.01, float(fps))
        self.frames = max(1, int(frames))
        self.base = base
        self.bounds = bounds
        self.required_end = int(required_end)
        with QSignalBlocker(self):
            self.setRange(0, self.frames - 1)
        self._range_overlay = bounds
        self._range_limits = base[0], max(base[1], self.required_end)
        segments = list(context_segments)
        if not any(item.kind == "meteor" and (item.start, item.end) == base for item in segments):
            start, end = base
            segments.append(TimelineSegment(start, end, 1., "meteor", start, end, end - start))
        self.set_segments(sorted(segments, key=lambda item: (item.start, item.end)), mode=mode)
        if changed_context:
            width = min(self.frames, max(round(20 * self.fps), round((bounds[1] - bounds[0]) * 1.5)))
            self.view_span = max(1., width)
            self.center_on(sum(bounds) / 2)
        self.update()

    def clear_plan(self):
        self._range_overlay = None
        self._range_limits = None
        self.set_segments((), mode="compare")

    def set_preview_mode(self, enabled):
        mode = "compare" if enabled else "source"
        if self._mode != mode:
            self._mode = mode
            self.update()

    def _terminal_caption(self):
        return f"原片 {super()._terminal_caption()}"

    def _track_rect(self):
        return QRectF(self._left, self._track_top, max(1, self.width() - 2 * self._left),
                      self._track_bottom - self._track_top)

    def _paint_background_range(self, painter, track, *, handles=False):
        if self._range_overlay is None:
            return
        bounds = self._edit[3:] if self._edit and self._edit[0] == "range" else self._range_overlay
        start, end = map(self._x, bounds)
        if not handles:
            span = QRectF(start, track.top(), max(1, end - start), track.height())
            painter.fillRect(span, QColor(255, 255, 255, 22))
            painter.setPen(QPen(QColor(255, 255, 255, 128), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(span.adjusted(0, .5, 0, -.5))
            return
        center = track.center().y()
        half_grip = min(7., (track.height() - 4.) / 2.)
        painter.setPen(QPen(QColor("#f4f5f7"), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for x in (start, end):
            painter.drawLine(QPointF(x, center - half_grip), QPointF(x, center + half_grip))

    def _paint_source_blocks(self, painter, track):
        start = self.view_start
        end = start + self.view_span
        narrow = []
        visible = [item for item in self._segments
                   if item.kind in ("meteor", "buffer") and item.start < end and item.end > start]
        for item in sorted(visible, key=lambda item: item.kind != "buffer"):
            first, last = self._x(item.start), self._x(item.end)
            width = last - first
            fill, edge = map(QColor, TIMELINE_COLORS[item.kind])
            if width < 3.:
                narrow.append(((first + last) / 2., edge, item.kind, False))
                continue
            rect = QRectF(first, track.top() + .5, width, track.height() - 1)
            painter.fillRect(rect, fill)
            if item.kind == "buffer" and width > 5 and rect.height() >= 6:
                self._buffer_pattern(painter, rect, edge)
            painter.setPen(QPen(edge, 2))
            painter.drawLine(rect.topLeft(), rect.topRight())
        return narrow

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        track = self._track_rect()
        left, right = self._left, self.width() - self._left
        painter.setPen(QPen(QColor("#3a4654"), 1))
        painter.setBrush(QColor(TIMELINE_COLORS["nonmeteor"][0]))
        painter.drawRoundedRect(track, 2, 2)
        if not self.isEnabled():
            return
        self._paint_ruler(painter, left, right)
        painter.save()
        painter.setClipRect(track)
        self._paint_background_range(painter, track)
        narrow = self._paint_source_blocks(painter, track)
        painter.setPen(QPen(QColor(186, 193, 202, 190), 1.))
        center = track.bottom() - (3 if track.height() < 23 else 9)
        for x, height in self._activity_columns():
            painter.drawLine(QPointF(x, center - min(height, center - track.top() - 2)),
                             QPointF(x, min(center + 4, track.bottom() - 1)))
        self._paint_compact_segments(painter, narrow, track.top(), track.bottom())
        self._paint_background_range(painter, track, handles=True)
        painter.restore()
        self._paint_marks_and_head(painter, left, right, self._track_bottom)

    def _move_edit(self, x):
        if self._edit and self._edit[0] == "range":
            self._edit_offset = 0.
        super()._move_edit(x)

    @property
    def view(self):
        return self.view_start, self.view_start + self.view_span

    def _commit_range(self, start, end):
        if (start, end) != self.bounds:
            self.bounds = start, end
            self._range_overlay = self.bounds
            self.boundsChanged.emit(self.bounds)
