"""Interactive speed curve for one selected non-meteor interval."""
from math import log

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QPushButton, QVBoxLayout, QWidget


from studio_qt.widgets.video_curve_points import CurvePointEditor


_PRESETS = (
    ("original", "原速"),
    ("smooth_fast", "平缓快进"),
    ("quick_fast", "快速提速"),
    ("slow_fast", "前慢后快"),
    ("fast_slow", "前快后慢"),
    ("smooth_fast_40", "平滑 40×"),
    ("quick_fast_40", "快速 40×"),
    ("slow_fast_40", "前慢后快 40×"),
    ("fast_slow_40", "前快后慢 40×"),
)
_SPEED_LIMIT = 64


def _point(bounds, point):
    position, speed = point
    return QPointF(bounds.left() + bounds.width() * position,
                   bounds.bottom() - bounds.height() * log(speed, _SPEED_LIMIT))


def _polyline(bounds, points):
    # Playback interpolates speed linearly in source time. Sample in speed space
    # before mapping onto the logarithmic vertical axis.
    nodes = [_point(bounds, points[0])]
    for (start, slow), (end, fast) in zip(points, points[1:]):
        steps = max(1, min(16, round(bounds.width() * (end - start) / 5)))
        for i in range(1, steps + 1):
            weight = i / steps
            nodes.append(_point(bounds, (start + weight * (end - start), slow + weight * (fast - slow))))
    return QPolygonF(nodes)


def _preset_icon(points):
    preview = QPixmap(56, 20)
    preview.fill(Qt.GlobalColor.transparent)
    painter = QPainter(preview)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    bounds = QRectF(3, 2, 50, 15)
    painter.setPen(QPen(QColor("#475360"), 1))
    painter.drawLine(bounds.bottomLeft(), bounds.bottomRight())
    painter.setPen(QPen(QColor("#6cafed"), 1.5))
    painter.drawPolyline(_polyline(bounds, points))
    painter.end()
    return QIcon(preview)


class SpeedCurveGraph(CurvePointEditor):
    moved = Signal(tuple)

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("nonmeteorSpeedCurveGraph")
        self.setAccessibleName("非流星段速度曲线")
        self.setToolTip("点击加点，拖动调整。右键或 Delete 删除中间点，Esc 取消拖动。横轴为原片时间，纵轴为对数倍速。")
        self.duration = 0.
        self.pointsEdited.connect(self.moved)

    def _bounds(self):
        return QRectF(35., 13., max(1, self.width() - 51), self.height() - 37.)

    _curve_rect = _bounds

    def _normalized_value(self, speed):
        return log(speed, _SPEED_LIMIT)

    def _point_value(self, normalized):
        return round(_SPEED_LIMIT ** normalized, 2)

    def set_curve(self, points, duration):
        self.duration = duration
        axis = "原片百分比" if duration is None else "原片时间"
        self.setToolTip(f"点击加点，拖动调整。右键或 Delete 删除中间点，Esc 取消拖动。横轴为{axis}，纵轴为对数倍速。")
        self.set_control_points(points)

    def paintEvent(self, event):
        if not self.points:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        bounds = self._bounds()
        painter.fillRect(bounds, QColor("#151a21"))
        for speed in (1, 4, 16, 64):
            y = _point(bounds, (0, speed)).y()
            painter.setPen(QPen(QColor("#384350"), 1))
            painter.drawLine(QPointF(bounds.left(), y), QPointF(bounds.right(), y))
            painter.setPen(QColor("#aab7c8"))
            painter.drawText(QRectF(0, y - 7, 30, 15), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                             f"{speed}×")
        painter.setPen(QColor("#aab7c8"))
        first, last = ("0%", "100%") if self.duration is None else ("0 秒", f"{self.duration:.2f} 秒")
        painter.drawText(QRectF(bounds.left(), bounds.bottom() + 3, bounds.width(), 16), Qt.AlignmentFlag.AlignLeft, first)
        painter.drawText(QRectF(bounds.left(), bounds.bottom() + 3, bounds.width(), 16), Qt.AlignmentFlag.AlignRight,
                         last)
        positions = [_point(bounds, point) for point in self.points]
        painter.setPen(QPen(QColor("#6cafed"), 2.))
        painter.drawPolyline(_polyline(bounds, self.points))
        for index, position in enumerate(positions):
            painter.setPen(QPen(QColor("#10151c"), 1))
            active = self._point_is_highlighted(index)
            painter.setBrush(QColor("#eef6ff" if active else "#83bdf4"))
            radius = 6.5 if active else 5.5
            painter.drawEllipse(position, radius, radius)


class VideoSpeedCurve(QWidget):
    pointsChanged = Signal(tuple)
    resetRequested = Signal()

    def __init__(self):
        super().__init__()
        from video_intervals import SPEED_CURVE_PRESETS

        self.setObjectName("nonmeteorSpeedCurveEditor")
        self.setAccessibleName("非流星段速度曲线编辑器")
        self._presets = {key: tuple(points) for key, points in SPEED_CURVE_PRESETS.items()}
        self._points = ()
        self._duration = 0.
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.preset = QComboBox()
        self.preset.setObjectName("nonmeteorSpeedCurvePreset")
        self.preset.setAccessibleName("选择非流星段起始曲线")
        self.preset.setIconSize(QSize(56, 20))
        self.preset.addItem("选择起始曲线")
        for key, title in _PRESETS:
            self.preset.addItem(_preset_icon(self._presets[key]), title, key)
        self.preset.activated.connect(self._choose_preset)
        row.addWidget(self.preset, 1)
        self.reset = QPushButton("恢复曲线")
        self.reset.setObjectName("nonmeteorSpeedCurveReset")
        self.reset.setToolTip("恢复当前区间继承的速度曲线。")
        self.reset.clicked.connect(self.resetRequested)
        row.addWidget(self.reset)
        layout.addLayout(row)
        self.graph = SpeedCurveGraph(self)
        self.graph.moved.connect(self._commit)
        layout.addWidget(self.graph)
        self.hide()

    @property
    def points(self):
        return self._points

    def set_curve(self, points, duration_seconds, *, default_points=None):
        points = tuple(tuple(point) for point in (points or default_points or ()))
        if not points:
            self.clear_curve()
            return
        duration = None if duration_seconds is None else float(duration_seconds)
        if (points, duration) != (self._points, self._duration):
            self._points, self._duration = points, duration
            self.graph.set_curve(points, duration)
            self._sync_preset()
        self.show()

    def clear_curve(self):
        self._points, self._duration = (), 0.
        self.graph.set_curve((), 0.)
        self.preset.setCurrentIndex(0)
        self.hide()

    def begin_edit(self):
        if self.isVisible():
            self.graph.setFocus(Qt.FocusReason.OtherFocusReason)

    def _sync_preset(self):
        key = next((key for key, points in self._presets.items() if points == self._points), None)
        self.preset.setCurrentIndex(max(0, self.preset.findData(key)))

    def _choose_preset(self, index):
        key = self.preset.itemData(index)
        if key is not None:
            self._commit(self._presets[key])

    def _commit(self, points):
        self._points = points
        self.graph.set_curve(points, self._duration)
        self._sync_preset()
        self.pointsChanged.emit(points)
