"""Draw a manual meteor trajectory over the actual video canvas."""
from __future__ import annotations

import math

from PySide6.QtCore import QEvent, QObject, QPointF, Qt, Signal


class ManualTrackGesture(QObject):
    committed = Signal(tuple)
    cancelled = Signal()

    def __init__(self, canvas):
        super().__init__(canvas)
        self.canvas = canvas
        self.active = False
        self._origin = None
        self._screen_origin = None
        self._cursor = None
        canvas.installEventFilter(self)

    def start(self, previous_line=None):
        if not all(self.canvas.image_size):
            return False
        if not self.active:
            self._cursor = self.canvas.cursor()
        self.active = True
        self._origin = self._screen_origin = None
        self.canvas.setFocus(Qt.FocusReason.OtherFocusReason)
        self.canvas.setCursor(Qt.CursorShape.CrossCursor)
        if previous_line is not None:
            x0, y0, x1, y1 = previous_line
            width, height = self.canvas.image_size
            self.canvas.set_gradient_guides((QPointF(x0 * (width - 1), y0 * (height - 1)),
                                             QPointF(x1 * (width - 1), y1 * (height - 1))))
        return True

    def _finish(self):
        self.active = False
        self._origin = self._screen_origin = None
        self.canvas.set_gradient_guides()
        self.canvas.setCursor(self._cursor)
        self._cursor = None

    def cancel(self):
        if self.active:
            self._finish()
            self.cancelled.emit()

    def _pixel(self, position):
        image = self.canvas.image_point(position)
        width, height = self.canvas.image_size
        return QPointF(min(width - 1, max(0., image.x())), min(height - 1, max(0., image.y())))

    def eventFilter(self, target, event):
        if not self.active:
            return False
        kind = event.type()
        if kind in (QEvent.Type.FocusOut, QEvent.Type.Hide, QEvent.Type.WindowDeactivate):
            self.cancel()
            return False
        if kind in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress) and (
                event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Space)):
            event.accept()
            if kind == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Escape:
                self.cancel()
            return True
        if kind == QEvent.Type.MouseMove:
            if self._origin is not None:
                self.canvas.set_gradient_guides((self._origin, self._pixel(event.position())))
                return True
            return False
        if kind not in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease, QEvent.Type.MouseButtonDblClick):
            return False
        if event.button() != Qt.MouseButton.LeftButton:
            return False
        position = event.position()
        if kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick):
            if self.canvas.viewport_rect().contains(position) and self.canvas.display_rect().contains(position):
                self._origin = self._pixel(position)
                self._screen_origin = position
            return True
        if self._origin is not None:
            start, end = self._origin, self._pixel(position)
            shown = math.hypot(position.x() - self._screen_origin.x(), position.y() - self._screen_origin.y())
            self._origin = self._screen_origin = None
            self.canvas.set_gradient_guides()
            width, height = self.canvas.image_size
            sx, sy = max(1, width - 1), max(1, height - 1)
            line = start.x() / sx, start.y() / sy, end.x() / sx, end.y() / sy
            if shown >= 4 and math.hypot(line[2] - line[0], line[3] - line[1]) >= .001:
                self._finish()
                self.committed.emit(line)
        return True
