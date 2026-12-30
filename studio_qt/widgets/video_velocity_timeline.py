"""Source activity, protected spans and the video playhead on one frame ruler."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from math import ceil, floor

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QApplication, QMenu, QToolTip

from studio_qt.history import HistoryGesture
from studio_qt.modules.video_base import VideoTimeline


@dataclass(frozen=True)
class TimelineSegment:
    start: int
    end: int
    speed: float
    kind: str
    source_start: int
    source_end: int
    output_frames: int
    editable_bounds: bool | tuple[bool, bool] = False


_KIND = {"meteor": "流星", "buffer": "缓冲", "nonmeteor": "非流星段"}
TIMELINE_COLORS = {
    "meteor": ("#247e70", "#93f5dc"),
    "buffer": ("#865927", "#ffd18b"),
    "nonmeteor": ("#29384b", "#566b84"),
}
_MAJOR_STEPS = (.01, .02, .04, .1, .2, .5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800, 3600)


def _timestamp(frames, fps, precision=2):
    scale = 10 ** precision
    ticks = round(frames / fps * scale)
    seconds, fraction = divmod(ticks, scale)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    value = f"{hours:d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"
    return f"{value}.{fraction:0{precision}d}" if precision else value


class VelocityTimeline(VideoTimeline):
    """A frame ruler retaining the transport slider's original public interface."""

    segment_selected = Signal(int)
    segment_speed_requested = Signal(int, object)
    segment_added = Signal(int, int)
    segment_bounds_changed = Signal(int, int, int)

    _left = 12
    _track_top = 24
    _track_bottom = 63
    _allows_speed_edits = True

    def __init__(self, parent=None):
        super().__init__()
        if parent is not None:
            self.setParent(parent)
        self.setFixedHeight(71)
        self.setMouseTracking(True)
        self.setAccessibleName("视频活动与速度时间线")
        self.setToolTip("拖动播放头或标尺定位 · 中键或拖动区间平移 · 滚轮缩放 · Shift 拖动添加流星区间")
        self._segments = ()
        self._starts = ()
        self._activity = ()
        self._activity_mapper = None
        self._projected_points = None
        self._activity_cache = None
        self._source_mapper = None
        self._mode = "source"
        self._selected = None
        self._range_overlay = None
        self._range_limits = None
        self._edit = None
        self._edit_anchor = None
        self._edit_offset = 0.
        self._edit_moved = False
        self._scrub_offset = 0.
        self._scrub_click = None
        self._head_hover = False
        self._pending_marker = None
        self._menu = None
        self.history_gesture = None

    def set_segments(self, segments, *, mode="source", selected=None):
        segments = tuple(segments)
        if segments != self._segments or mode != self._mode or mode == "retime":
            self._projected_points = None
        self._segments = segments
        self._starts = tuple(segment.start for segment in segments)
        self._mode = mode
        self._selected = selected
        self.update()

    def set_activity(self, activity, *, mapper=None):
        points = tuple(activity)
        if points != self._activity or mapper != self._activity_mapper:
            self._activity = points
            self._activity_mapper = mapper
            self._projected_points = None
            self.update()

    def set_source_mapper(self, mapper=None):
        self._source_mapper = mapper

    def set_compact_height(self, height):
        height = max(42, min(71, int(height)))
        self._track_top = 24 if height >= 55 else 22
        self._track_bottom = height - (8 if height >= 55 else 4)
        if self.height() != height or self.minimumHeight() != height:
            self.setFixedHeight(height)

    def _end_frame(self):
        return self.maximum() + 1

    def reset_view(self, *_):
        self.view_start = 0.
        self.view_span = self._end_frame()
        self.zoomChanged.emit(1.)
        self.update()

    def _ratio(self, x):
        return min(1., max(0., (x - self._left) / max(1, self.width() - 2 * self._left)))

    def _x(self, frame):
        return self._left + round((frame - self.view_start) / self.view_span *
                                  max(1, self.width() - 2 * self._left))

    def _pan_to(self, start):
        self.view_start = max(0., min(start, self._end_frame() - self.view_span))
        self.update()

    def fit_interval(self, start, end):
        padding = max(2., (end - start) * .2)
        self.view_span = max(1., min(self._end_frame(), end - start + 2 * padding))
        self.center_on((start + end) / 2)
        self.zoomChanged.emit(self._end_frame() / self.view_span)

    def zoom_by(self, factor, x=None):
        if self.maximum() < 1:
            return
        x = self._x(self.value()) if x is None else x
        anchor = self._frame(x)
        self.view_span = min(self._end_frame(), max(1., self.view_span * factor))
        self._pan_to(anchor - self._ratio(x) * self.view_span)
        self.zoomChanged.emit(self._end_frame() / self.view_span)

    def _visible_segments(self):
        first = max(0, bisect_right(self._starts, self.view_start) - 1)
        stop = bisect_left(self._starts, self.view_start + self.view_span)
        return range(first, stop)

    def _segment_at(self, display):
        index = bisect_right(self._starts, display) - 1
        if index >= 0 and display < self._segments[index].end:
            return index
        return None

    def _block_at(self, x):
        display = self._frame(x)
        index = self._segment_at(display)
        # A very short event can have a visible stripe even when its full
        # interval is narrower than a screen pixel.
        first = max(0, bisect_right(self._starts, self._frame(x - 1.5)) - 1)
        stop = bisect_right(self._starts, self._frame(x + 1.5))
        narrow = []
        for candidate in range(first, stop):
            item = self._segments[candidate]
            left, right = self._x(item.start), self._x(item.end)
            if item.kind != "nonmeteor" and right - left < 3 and left - .5 <= x <= right + .5:
                narrow.append((abs(x - (left + right) / 2), item.kind != "meteor", candidate))
        return min(narrow)[2] if narrow else index

    @staticmethod
    def _editable_edges(item):
        edges = item.editable_bounds
        return edges if isinstance(edges, tuple) else (edges, edges)

    def _edge_at(self, x, y):
        if not self._track_top <= y <= self._track_bottom:
            return None
        if self._range_overlay is not None:
            distance, side = min((abs(self._x(frame) - x), side)
                                 for side, frame in enumerate(self._range_overlay))
            return (-1, side) if distance <= 8 else None
        first = max(0, bisect_right(self._starts, self._frame(x - 7)) - 1)
        stop = bisect_right(self._starts, self._frame(x + 7))
        hits = []
        for index in range(first, stop):
            item = self._segments[index]
            allowed = self._editable_edges(item)
            width = self._x(item.end) - self._x(item.start)
            radius = min(7, max(1, (width - 1) // 3))
            for side, frame in enumerate((item.start, item.end)):
                distance = abs(x - self._x(frame))
                if allowed[side] and distance <= radius:
                    hits.append((distance, index != self._selected, index, side))
        return min(hits)[2:] if hits else None

    def _over_head(self, x, y):
        head = self._x(self.value())
        if not self._left <= head <= self.width() - self._left:
            return False
        if 9 <= y < self._track_top:
            return abs(x - head) <= 10
        return self._track_top <= y <= self._track_bottom + 3 and abs(x - head) <= 4

    def _marker_at(self, x):
        hits = [((start + end) / 2, index) for start, end, _, index, _ in self.marks
                if self._x(start) - 4 <= x <= self._x(end) + 4]
        return min(hits, key=lambda row: abs(row[0] - self._frame(x)))[1] if hits else None

    def _start_scrub(self, x, *, from_head=False, narrow_block=None):
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self._scrub_offset = self.value() - self._frame(x) if from_head else 0.
        self._scrub_click = (x, narrow_block) if narrow_block is not None else None
        self.setSliderDown(True)
        self.seekStarted.emit()
        self.setCursor(Qt.CursorShape.ClosedHandCursor)
        self._scrub_to(x)

    def _scrub_to(self, x):
        if self._scrub_click is not None and abs(x - self._scrub_click[0]) >= 2:
            self._scrub_click = None
        offset = self._scrub_offset if self._left < x < self.width() - self._left else 0.
        self.setValue(round(self._frame(x) + offset))

    def _end_scrub(self):
        self._scrub_offset = 0.
        self._scrub_click = None
        self.setSliderDown(False)
        self.update()

    def _update_hover(self, x, y):
        edge = self._edge_at(x, y)
        on_head = self._over_head(x, y) and (y < self._track_top or edge is None)
        if on_head != self._head_hover:
            self._head_hover = on_head
            self.update()
        if on_head:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        elif edge is not None:
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        else:
            self.unsetCursor()

    def _to_source(self, display, *, end=False):
        if not self._segments:
            return max(0, min(self._end_frame(), round(display)))
        if display >= self._end_frame():
            return self._segments[-1].source_end
        if self._source_mapper is None:
            return round(display)
        if end and display <= 0:
            return 0
        return int(self._source_mapper(min(self.maximum(), max(0, round(display)))))

    def _move_edit(self, x):
        kind, index, side, a, b = self._edit
        frame = self._frame(x) + self._edit_offset
        if kind == "add":
            self._edit = (kind, index, side, a, frame)
        elif side == 0:
            limit = self._range_limits[0] if kind == "range" else b - 1
            self._edit = (kind, index, side, min(limit, frame), b)
        else:
            limit = self._range_limits[1] if kind == "range" else a + 1
            self._edit = (kind, index, side, a, max(limit, frame))
        self.update()

    def mousePressEvent(self, event):
        x, y = event.position().x(), event.position().y()
        if self.isSliderDown():
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton and y >= self._track_top:
            self._open_menu(x, event.globalPosition().toPoint())
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled() and self.maximum():
            frame = self._frame(x)
            if (self._allows_speed_edits and y >= self._track_top and
                    event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
                self._edit = ("add", None, None, frame, frame)
            elif (edge := self._edge_at(x, y)) is not None:
                index, side = edge
                if index == -1:
                    self._edit = ("range", index, side, *self._range_overlay)
                else:
                    item = self._segments[index]
                    self._edit = ("block", index, side, item.start, item.end)
                self.setCursor(Qt.CursorShape.SizeHorCursor)
            if self._edit:
                self._edit_anchor = x
                side = self._edit[2]
                self._edit_offset = self._edit[side + 3] - frame if side is not None else 0.
                self._edit_moved = False
                self.history_gesture = HistoryGesture()
                self.setFocus(Qt.FocusReason.MouseFocusReason)
                event.accept()
                return
            if self._over_head(x, y):
                index = self._block_at(x) if y >= self._track_top and self._allows_speed_edits else None
                narrow_block = None
                if index is not None:
                    item = self._segments[index]
                    if self._x(item.end) - self._x(item.start) <= 10:
                        narrow_block = index
                self._start_scrub(x, from_head=True, narrow_block=narrow_block)
            elif y < self._track_top:
                marker = self._marker_at(x)
                if marker is None:
                    self._start_scrub(x)
                else:
                    self._pending_marker = (x, marker)
            elif self._block_at(x) is None:
                self._start_scrub(x)
            else:
                super().mousePressEvent(event)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        x, y = event.position().x(), event.position().y()
        if self.isSliderDown():
            if event.buttons() & Qt.MouseButton.LeftButton:
                self._scrub_to(x)
            else:
                self._end_scrub()
                self._update_hover(x, y)
            event.accept()
            return
        if self._pending_marker is not None:
            if abs(x - self._pending_marker[0]) >= QApplication.startDragDistance():
                self._pending_marker = None
                self._start_scrub(x)
            event.accept()
            return
        if self._edit:
            if self._edit_moved or abs(x - self._edit_anchor) >= 3:
                self._edit_moved = True
                self._move_edit(x)
            event.accept()
            return
        self._update_hover(x, y)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        x, y = event.position().x(), event.position().y()
        if self.isSliderDown() and event.button() == Qt.MouseButton.LeftButton:
            self._scrub_to(x)
            clicked = self._scrub_click
            self._end_scrub()
            if clicked is not None:
                self._select_block(clicked[1], event.globalPosition().toPoint())
            self._update_hover(x, y)
            event.accept()
            return
        if self._pending_marker is not None and event.button() == Qt.MouseButton.LeftButton:
            _, marker = self._pending_marker
            self._pending_marker = None
            self.candidateClicked.emit(marker)
            event.accept()
            return
        if self._edit and event.button() == Qt.MouseButton.LeftButton:
            moved = self._edit_moved or abs(x - self._edit_anchor) >= 3
            if moved:
                self._move_edit(x)
            kind, index, side, a, b = self._edit
            self._edit = None
            self._edit_anchor = None
            if not moved and kind != "add":
                self._click_timeline(x, event.globalPosition().toPoint())
            elif kind == "range":
                self._commit_range(round(a), round(b))
            elif kind == "block":
                item = self._segments[index]
                a = item.source_start if side else min(item.source_end - 1, self._to_source(a))
                b = max(item.source_start + 1, self._to_source(b, end=True)) if side else item.source_end
                if (a, b) != (item.source_start, item.source_end):
                    self.segment_bounds_changed.emit(index, a, b)
            elif abs(self._x(b) - self._x(a)) >= QApplication.startDragDistance():
                self._add_span(min(a, b), max(a, b))
            self.history_gesture = None
            self._update_hover(x, y)
            self.update()
            event.accept()
            return
        if self._press is not None and not self._panning and event.button() == Qt.MouseButton.LeftButton:
            self._press = None
            self._click_timeline(x, event.globalPosition().toPoint())
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _click_timeline(self, x, position):
        index = self._block_at(x)
        target = round(self._frame(x))
        if index is not None:
            segment = self._segments[index]
            target = max(segment.start, min(segment.end - 1, target))
        self.seekStarted.emit()
        self.setValue(target)
        self.frameClicked.emit(self.value())
        self.sliderReleased.emit()
        if index is not None and self._allows_speed_edits:
            self._select_block(index, position)

    def _select_block(self, index, position):
        self.segment_selected.emit(index)
        if index < len(self._segments):
            QToolTip.showText(position, self._segment_caption(index), self)

    def keyPressEvent(self, event):
        if self.isSliderDown() and event.key() == Qt.Key.Key_Escape:
            self._end_scrub()
            self.unsetCursor()
            event.accept()
            return
        if self._edit and event.key() == Qt.Key.Key_Escape:
            self._edit = None
            self._edit_anchor = None
            self.history_gesture = None
            self.unsetCursor()
            self.update()
            event.accept()
            return
        super().keyPressEvent(event)

    def _commit_range(self, start, end):
        """Implemented by the same-screen source ruler."""

    def event(self, event):
        if event.type() in (QEvent.Type.UngrabMouse, QEvent.Type.Hide, QEvent.Type.WindowDeactivate):
            if self.isSliderDown():
                self._end_scrub()
            self._pending_marker = None
            self._head_hover = False
            self.unsetCursor()
        if event.type() == QEvent.Type.ToolTip and self._allows_speed_edits:
            x, y = event.pos().x(), event.pos().y()
            index = self._block_at(x) if y >= self._track_top and not self.isSliderDown() else None
            if index is not None:
                QToolTip.showText(event.globalPos(), self._segment_caption(index), self)
                return True
        return super().event(event)

    def _add_span(self, left, right):
        start, end = self._to_source(left), self._to_source(right, end=True)
        if end > start:
            self.segment_added.emit(start, end)

    def _add_at(self, display):
        start = self._to_source(display)
        limit = self._segments[-1].source_end if self._segments else self._end_frame()
        start = min(start, limit - 1)
        self.segment_added.emit(start, min(limit, start + max(1, round(self.fps))))

    def _open_menu(self, x, position):
        display = min(self.maximum(), self._frame(x))
        index = self._segment_at(display)
        if index is not None and self._allows_speed_edits:
            self.segment_speed_requested.emit(index, position)
            return
        menu = QMenu(self)
        if self._allows_speed_edits:
            menu.addAction("添加流星区间", lambda: self._add_at(display))
            menu.addSeparator()
        menu.addAction("显示完整时间线", self.reset_view)
        menu.aboutToHide.connect(menu.deleteLater)
        self._menu = menu
        menu.popup(position)

    def _segment_caption(self, index):
        item = self._segments[index]
        source = (item.source_end - item.source_start) / self.fps
        output = item.output_frames / self.fps
        peak = "最高 " if item.kind == "nonmeteor" else ""
        return f"{_KIND[item.kind]} · {peak}{item.speed:g}×\n原长 {source:.2f} 秒 · 变速后 {output:.2f} 秒"

    def _activity_columns(self):
        if self._projected_points is None:
            mapper = self._activity_mapper
            points = [(mapper(frame) if mapper is not None else frame, value)
                      for frame, value in self._activity]
            self._projected_points = tuple(sorted(points))
            self._activity_cache = None
        key = self.width(), self.view_start, self.view_span
        if self._activity_cache is not None and self._activity_cache[0] == key:
            return self._activity_cache[1]
        points = self._projected_points
        first = bisect_left(points, (self.view_start, 0))
        last = bisect_right(points, (self.view_start + self.view_span, float("inf")))
        columns = {}
        for frame, value in points[first:last]:
            x = self._x(frame) // 2 * 2
            columns[x] = max(value, columns.get(x, 0.))
        segments = []
        for x, value in sorted(columns.items()):
            height = 2 + round(10 * value / (value + 14))
            segments.append((x, height))
        self._activity_cache = key, segments
        return segments

    def _terminal_caption(self):
        return _timestamp(self._end_frame(), self.fps)

    def _paint_ruler(self, painter, left, right):
        font = painter.font()
        font.setPixelSize(10)
        painter.setFont(font)
        painter.setPen(QColor("#3c4552"))
        painter.drawLine(left, 19, right, 19)
        duration = self.view_span / self.fps
        desired = duration / max(1, (right - left) // 90)
        step = next((candidate for candidate in _MAJOR_STEPS if candidate >= desired), max(3600., desired))
        unit = step / 4
        first_tick = ceil(self.view_start / self.fps / unit)
        last_tick = int((self.view_start + self.view_span) / self.fps / unit)
        at_end = self.view_start + self.view_span >= self._end_frame() - .0001
        full_time = self._terminal_caption()
        metrics = painter.fontMetrics()
        terminal_left = right - metrics.horizontalAdvance(full_time)
        for tick in range(first_tick, last_tick + 1):
            major = tick % 4 == 0
            frame = tick * unit * self.fps
            x = self._x(frame)
            painter.setPen(QColor("#677483" if major else "#414b58"))
            painter.drawLine(x, 14 if major else 16, x, 19)
            if major:
                caption = _timestamp(frame, self.fps, 2 if step < 1 else 0)
                if at_end and x + max(51, metrics.horizontalAdvance(caption) + 10) > terminal_left:
                    continue
                painter.setPen(QColor("#acbac9"))
                painter.drawText(QPointF(x + 2, 11), caption)
        if at_end:
            painter.setPen(QColor("#dfe8f3"))
            painter.drawText(QPointF(terminal_left, 11), full_time)
            painter.drawLine(right, 12, right, 20)

    @staticmethod
    def _buffer_pattern(painter, rect, accent):
        painter.save()
        painter.setClipRect(rect, Qt.ClipOperation.IntersectClip)
        stripe = QColor(accent)
        stripe.setAlpha(108)
        painter.setPen(QPen(stripe, 1.))
        height = rect.height()
        for x in range(floor(rect.left() - height), ceil(rect.right()), 7):
            painter.drawLine(QPointF(x, rect.bottom()), QPointF(x + height, rect.top()))
        painter.restore()

    def _paint_blocks(self, painter, left, right, top, bottom, compact):
        narrow, handles = [], []
        font = painter.font()
        font.setPixelSize(10 if compact else 11)
        font.setBold(True)
        painter.setFont(font)
        for index in self._visible_segments():
            item = self._segments[index]
            start, end = item.start, item.end
            if self._edit and self._edit[0] == "block" and self._edit[1] == index:
                start, end = self._edit[3:]
            first, last = self._x(start), self._x(end)
            x0, x1 = max(left, first), min(right, last)
            fill, edge = map(QColor, TIMELINE_COLORS[item.kind])
            selected = index == self._selected
            if x1 - x0 < 3:
                if item.kind != "nonmeteor" and left <= (first + last) / 2 <= right:
                    narrow.append(((first + last) / 2, edge, item.kind, selected))
            else:
                rect = QRectF(x0 + .5, top + .5, x1 - x0 - 1., bottom - top - 1.)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(fill.lighter(118) if selected else fill)
                painter.drawRoundedRect(rect, 2, 2)
                if item.kind == "buffer":
                    self._buffer_pattern(painter, rect, edge)
                painter.setPen(QPen(edge, 2 if item.kind != "nonmeteor" else 1.))
                painter.drawLine(QPointF(rect.left() + 1., top + 1.), QPointF(rect.right() - 1., top + 1.))
                if selected:
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(QPen(edge.lighter(115), 1.5))
                    painter.drawRoundedRect(rect, 2, 2)
                caption = f"{item.speed:g}×"
                width = painter.fontMetrics().horizontalAdvance(caption)
                if x1 - x0 >= width + 11:
                    label_x = x0 + (x1 - x0 - width) / 2
                    if item.kind == "buffer":
                        painter.fillRect(QRectF(label_x - 3, top + 3, width + 6, 12 if compact else 14),
                                         QColor("#ce20252c"))
                    painter.setPen(QColor("#f6f8fc"))
                    painter.drawText(QPointF(label_x, top + (12 if compact else 15)), caption)
            if selected:
                for side, (shown, x) in enumerate(zip(self._editable_edges(item), (first, last))):
                    if shown and left <= x <= right:
                        handles.append((side, x, edge.lighter(115), last - first))
        return handles, narrow

    @staticmethod
    def _paint_compact_segments(painter, narrow, top, bottom):
        for center, color, kind, selected in sorted(narrow, key=lambda item: item[2] == "meteor"):
            # At full-video scale several tracks can share a column. Keep
            # meteor marks above the activity and amber strips below them.
            painter.setPen(QPen(color.lighter(115) if selected else color, 3. if selected else 2.4))
            first_y, last_y = ((top + 6, bottom - 2) if kind == "buffer" else
                               (top + 2, top + max(4., (bottom - top) * .60)))
            painter.drawLine(QPointF(center, first_y), QPointF(center, max(first_y, last_y)))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        left, right = self._left, self.width() - self._left
        top, bottom = self._track_top, self._track_bottom
        visible = QRectF(left, top, max(1, right - left), bottom - top)
        painter.setPen(QPen(QColor("#333c48")))
        painter.setBrush(QColor("#1b2028"))
        painter.drawRoundedRect(visible, 3, 3)
        if not self.isEnabled():
            return
        self._paint_ruler(painter, left, right)
        painter.save()
        painter.setClipRect(visible)
        compact = bottom - top < 30
        handles, narrow = self._paint_blocks(painter, left, right, top, bottom, compact)
        center = bottom - (3 if compact else 9)
        painter.setPen(QColor("#606c7b"))
        painter.drawLine(left, center, right, center)
        painter.setPen(QPen(QColor("#b9c9dc"), 1.3))
        for x, height in self._activity_columns():
            upward = min(max(2, (bottom - top) - 15), height) if compact else height
            painter.drawLine(x, center - upward, x, center + min(3 if compact else 7, height))
        if self._range_overlay is not None:
            bounds = self._edit[3:] if self._edit and self._edit[0] == "range" else self._range_overlay
            x0, x1 = self._x(bounds[0]), self._x(bounds[1])
            painter.fillRect(QRectF(x0, top, max(1, x1 - x0), bottom - top), QColor("#4278b9ff"))
            painter.setPen(QPen(QColor("#8bbcf3"), 2.))
            painter.drawLine(x0, top + 2, x1, top + 2)
            for pos in (x0, x1):
                painter.drawLine(pos, top + 1, pos, bottom - 1)
        if self._edit and self._edit[0] == "add":
            x0, x1 = sorted(map(self._x, self._edit[3:]))
            painter.fillRect(QRectF(x0, top + 1, max(1, x1 - x0), bottom - top - 2), QColor("#657fd4a9"))
        self._paint_compact_segments(painter, narrow, top, bottom)
        for side, x, edge, width in handles:
            direction = 1 if side == 0 else -1
            tip = (top + bottom) / 2
            painter.setPen(QPen(edge, 2., Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(QPointF(x, tip - 5), QPointF(x, tip + 5))
            extension = 4 if width >= 9 else -4
            painter.drawLine(QPointF(x, tip), QPointF(x + extension * direction, tip))
        painter.restore()
        self._paint_marks_and_head(painter, left, right, bottom)

    def _paint_marks_and_head(self, painter, left, right, bottom):
        painter.save()
        painter.setClipRect(QRectF(left - 11, 0, right - left + 22, self.height()))
        # Candidate markers stay separate from the speed blocks and remain
        # clickable in the ruler without intercepting segment editing.
        for start, end, color, _, selected in sorted(self.marks, key=lambda item: item[4]):
            x0, x1 = self._x(start), self._x(end)
            if x1 < left - 3 or x0 > right + 3:
                continue
            clip_color = QColor("#adadad" if self._mode == "source" else color)
            painter.setPen(QPen(clip_color, 3 if selected else 2))
            painter.drawLine(x0, 21, max(x0 + 2, x1), 21)
        head = self._x(self.value())
        if left <= head <= right:
            accent = QColor("#d4f7ff" if self._head_hover or self.isSliderDown() else "#8bdeff")
            painter.setPen(QPen(QColor("#253849"), 3.5))
            painter.drawLine(head, 20, head, bottom + 3)
            painter.setPen(QPen(accent, 1.6))
            painter.drawLine(head, 20, head, bottom + 3)
            painter.setPen(QPen(QColor("#172331"), 1.2))
            painter.setBrush(accent)
            painter.drawPolygon(QPolygonF([QPointF(head - 8, 12), QPointF(head + 8, 12),
                                            QPointF(head + 8, 17), QPointF(head, self._track_top - 1),
                                            QPointF(head - 8, 17)]))
        painter.restore()
