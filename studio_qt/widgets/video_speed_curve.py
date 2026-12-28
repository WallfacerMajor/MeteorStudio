"""Speed of the selected source interval, in original time."""
from PySide6.QtCore import QPointF
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from video_intervals import speed_at


class VideoSpeedCurve(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(42)
        self.setAccessibleName("选中区间速度曲线")
        self.values = ()
        self.peak = 1.

    def set_interval(self, interval, fps, transition):
        self.values = ()
        if interval is not None:
            fraction = transition * fps / (interval.end - interval.start)
            self.peak = interval.peak
            self.values = ([speed_at(i / 48, interval.peak, fraction) for i in range(49)]
                           if interval.kind == "nonmeteor" else [interval.peak] * 49)
        self.setVisible(bool(self.values))
        self.update()

    def paintEvent(self, event):
        if not self.values:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        width, height = self.width(), self.height()
        left, right = 38., width - 6.
        top, bottom = 5., height - 8.
        maximum = max(1.2, self.peak)
        y = lambda speed: bottom - (bottom - top) * speed / maximum
        painter.setPen(QPen(QColor("#475360"), 1))
        painter.drawLine(QPointF(left, y(1.)), QPointF(right, y(1.)))
        painter.setPen(QColor("#aab7c8"))
        painter.drawText(QPointF(1, y(1.) + 4), "1×")
        painter.setPen(QPen(QColor("#6cafed"), 2))
        painter.drawPolyline(QPolygonF([QPointF(left + (right - left) * i / 48, y(speed))
                                        for i, speed in enumerate(self.values)]))
