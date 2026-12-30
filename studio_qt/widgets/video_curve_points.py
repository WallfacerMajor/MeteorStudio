"""Shared point gestures for the two video curve editors."""
from bisect import bisect_left

from PySide6.QtCore import QPointF, QSize, Qt, Signal
from PySide6.QtWidgets import QSizePolicy, QWidget

from studio_qt.history import HistoryGesture


class CurvePointEditor(QWidget):
    pointsEdited = Signal(tuple)
    _MIN_HEIGHT = 244
    _MAX_POINTS = 32

    def __init__(self, parent=None):
        super().__init__(parent)
        policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self.setMinimumHeight(self._MIN_HEIGHT)
        self.setMaximumHeight(396)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.points = ()
        self._active = 0
        self._hover = None
        self._press = None
        self._offset = QPointF()
        self._before = ()
        self._previous_active = 0
        self._pressed_point = ()
        self._drag_moved = False
        self.history_gesture = None

    def sizeHint(self):
        return QSize(self._MIN_HEIGHT, self._MIN_HEIGHT)

    def heightForWidth(self, width):
        return max(self.minimumHeight(), min(self.maximumHeight(), width))

    def set_control_points(self, points):
        if self._press is not None and points == self._before:
            return
        self.cancel_drag()
        self.points = points
        self._active = min(self._active, max(0, len(points) - 1))
        self._hover = None
        self.update()

    def _normalized_value(self, value):
        return value

    def _point_value(self, normalized):
        return round(normalized, 3)

    def _valid_points(self, points):
        return True

    def _point_position(self, index):
        rect = self._curve_rect()
        x, y = self.points[index]
        return QPointF(rect.left() + rect.width() * x, rect.bottom() - rect.height() * self._normalized_value(y))

    def _point_at(self, position):
        distances = ((position - self._point_position(i)).manhattanLength()
                     for i in range(len(self.points)))
        distance, index = min(((distance, index) for index, distance in enumerate(distances)),
                              default=(float("inf"), None))
        return index if distance <= 15 else None

    def _point_is_highlighted(self, index):
        return index == self._hover or (self.hasFocus() and index == self._active)

    def _value_at(self, position):
        rect = self._curve_rect()
        x = (position.x() - rect.left()) / rect.width()
        y = (rect.bottom() - position.y()) / rect.height()
        return x, self._point_value(max(0., min(1., y)))

    @staticmethod
    def _between(x, previous, following):
        gap = min(.002, (following - previous) / 4)
        return max(previous + gap, min(following - gap, x))

    def _insert(self, position):
        x, y = self._value_at(position)
        index = max(1, min(len(self.points) - 1, bisect_left([point[0] for point in self.points], x)))
        x = self._between(x, self.points[index - 1][0], self.points[index][0])
        self.points = (*self.points[:index], (x, y), *self.points[index:])
        return index

    def _replace(self, index, point):
        points = (*self.points[:index], point, *self.points[index + 1:])
        if self._valid_points(points):
            self.points = points
            self.update()

    def _move(self, position):
        index = self._active
        if (position - self._press).manhattanLength() >= 3:
            self._drag_moved = True
        if not self._drag_moved:
            return
        if position == self._press:
            point = self._pressed_point
        else:
            x, y = self._value_at(position - self._offset)
            if index == 0 or index == len(self.points) - 1:
                x = self._pressed_point[0]
            else:
                x = self._between(x, self.points[index - 1][0], self.points[index + 1][0])
            point = x, y
        self._replace(index, point)

    def _commit(self, before):
        if self.points != before:
            self.history_gesture = HistoryGesture()
            try:
                self.pointsEdited.emit(self.points)
            finally:
                self.history_gesture = None

    def _remove(self, index):
        if index is None or not 0 < index < len(self.points) - 1:
            return
        before = self.points
        points = (*before[:index], *before[index + 1:])
        if self._valid_points(points):
            self.points = points
            self._active = min(index, len(points) - 1)
            self._hover = None
            self.update()
            self._commit(before)

    def mousePressEvent(self, event):
        position = event.position()
        button = event.button()
        index = self._point_at(position)
        if button == Qt.MouseButton.RightButton and index is not None and self._press is None:
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self._remove(index)
            event.accept()
        elif button == Qt.MouseButton.LeftButton and self.points and (index is not None or (
                len(self.points) < self._MAX_POINTS and self._curve_rect().contains(position))):
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self._before = self.points
            self._previous_active = self._active
            self._press = position
            self._offset = QPointF() if index is None else position - self._point_position(index)
            self._active = self._insert(position) if index is None else index
            self._pressed_point = self.points[self._active]
            self._drag_moved = False
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self.update()
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        position = event.position()
        if self._press is not None:
            self._move(position)
            event.accept()
            return
        hover = self._point_at(position)
        if hover != self._hover:
            self._hover = hover
            self.update()
        self.setCursor(Qt.CursorShape.OpenHandCursor if hover is not None else Qt.CursorShape.ArrowCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._press is not None and event.button() == Qt.MouseButton.LeftButton:
            self._move(event.position())
            before = self._before
            self._end_drag()
            self._commit(before)
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def _end_drag(self):
        self._press = None
        self._before = ()
        self._hover = None
        self.unsetCursor()
        self.update()

    def cancel_drag(self):
        if self._press is not None:
            self.points = self._before
            self._active = self._previous_active
            self._end_drag()

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key.Key_Escape and self._press is not None:
            self.cancel_drag()
        elif key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if self._press is None and not event.isAutoRepeat():
                self._remove(self._active)
        elif self.points and key in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down):
            if self._press is None and key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
                step = 1 if key == Qt.Key.Key_Right else -1
                self._active = max(0, min(len(self.points) - 1, self._active + step))
                self.update()
            elif self._press is None:
                before = self.points
                x, value = before[self._active]
                step = .01 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else .05
                y = self._normalized_value(value) + (step if key == Qt.Key.Key_Up else -step)
                self._replace(self._active, (x, self._point_value(max(0., min(1., y)))))
                self._commit(before)
        else:
            super().keyPressEvent(event)
            return
        event.accept()

    def leaveEvent(self, event):
        self._hover = None
        if self._press is None:
            self.unsetCursor()
        self.update()
        super().leaveEvent(event)

    def focusOutEvent(self, event):
        self.cancel_drag()
        self.update()
        super().focusOutEvent(event)

    def hideEvent(self, event):
        self.cancel_drag()
        super().hideEvent(event)
