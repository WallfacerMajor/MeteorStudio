"""Panel controls and size constraints shared by the Qt workspaces."""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton,
                               QToolButton, QVBoxLayout, QWidget)

from studio_qt.shortcuts import shortcut_text

PANEL_NAMES = {"left": "左侧功能区", "right": "右侧参数栏", "bottom": "胶片带"}
PANEL_KEYS = {"left": "Ctrl+B / F7", "right": "Ctrl+Alt+B / F8", "bottom": "Ctrl+J / F6"}
SIDE_LIMITS = {"left": (220, 420), "right": (250, 440)}
GUTTER_WIDTH = 11
SASH_WIDTH = 5


def panel_hint(side, opened):
    return f"{'收起' if opened else '展开'}{PANEL_NAMES[side]} ({shortcut_text(PANEL_KEYS[side])})"


@dataclass
class PanelState:
    left_open: bool = True
    left_width: int = 274
    right_open: bool = True
    right_width: int = 285
    bottom_open: bool = True
    filmstrip_height: int = 0


class LayoutButton(QToolButton):
    def __init__(self, side):
        super().__init__()
        self.side = side
        self.setObjectName(f"toggle{side.title()}PanelButton")
        self.setAccessibleName(f"切换{PANEL_NAMES[side]}")
        self.setProperty("layoutButton", True)
        self.setFixedSize(25, 27)
        self.setCheckable(True)

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        box = QRectF((self.width() - 15) / 2, (self.height() - 12) / 2, 15, 12)
        enabled = self.isEnabled()
        accent = QColor("#5aa9f0")
        if self.side == "bottom":
            pane = box.adjusted(0, 8, 0, 0)
        elif self.side == "left":
            pane = box.adjusted(0, 0, -10, 0)
        else:
            pane = box.adjusted(10, 0, 0, 0)
        painter.setPen(QPen(QColor("#b9c6d2" if enabled else "#5d6873"), 1.2))
        if self.isChecked() and enabled:
            painter.fillRect(pane, accent)
            painter.setPen(QPen(accent, 1.2))
        painter.drawRoundedRect(box, 1.4, 1.4)
        if self.side == "bottom":
            painter.drawLine(pane.topLeft(), pane.topRight())
        elif self.side == "left":
            painter.drawLine(pane.topRight(), pane.bottomRight())
        else:
            painter.drawLine(pane.topLeft(), pane.bottomLeft())


class PanelGutter(QToolButton):
    inwardDragged = Signal()

    def __init__(self, side):
        super().__init__()
        self.side = side
        self.setObjectName(f"{side}PanelGutter")
        self.setProperty("panelGutter", True)
        self.setFixedWidth(GUTTER_WIDTH)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._press_x = None
        self._opened_by_drag = False
        self.set_open(True)

    def set_open(self, opened):
        self._opened = opened
        self.setText("◂" if (self.side == "left") == opened else "▸")
        self.setToolTip(panel_hint(self.side, opened))
        self.setAccessibleName(self.toolTip().partition(" (")[0])

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._press_x = event.globalPosition().x()
            self._opened_by_drag = False
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._press_x is not None and not self._opened:
            inward = (event.globalPosition().x() - self._press_x) * (1 if self.side == "left" else -1)
            if inward >= 9:
                self._opened_by_drag = True
                self.setDown(False)
                self.inwardDragged.emit()
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._press_x = None
        if self._opened_by_drag:
            self._opened_by_drag = False
            event.accept()
        else:
            super().mouseReleaseEvent(event)


class PanelSash(QWidget):
    dragStarted = Signal()
    dragged = Signal(int)
    resetRequested = Signal()

    def __init__(self, side):
        super().__init__()
        self.side = side
        self.setObjectName(f"{side}PanelSash")
        self._vertical = side == "bottom"
        if self._vertical:
            self.setFixedHeight(SASH_WIDTH)
        else:
            self.setFixedWidth(SASH_WIDTH)
        self.setCursor(Qt.CursorShape.SplitVCursor if self._vertical else Qt.CursorShape.SplitHCursor)
        self.setToolTip("拖动调整高度，双击恢复默认高度" if self._vertical
                        else "拖动调整宽度，继续拖窄可收起，双击恢复默认宽度")
        self.setAccessibleName(f"调整{PANEL_NAMES[side]}大小")
        self._press = None
        self._highlight = False
        self._hover = QTimer(self, singleShot=True, interval=120)
        self._hover.timeout.connect(self.update)

    def sizeHint(self):
        return QSize(SASH_WIDTH, SASH_WIDTH)

    def enterEvent(self, event):
        self._hover.start()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hover.stop()
        self.update()
        super().leaveEvent(event)

    def _position(self, event):
        point = event.globalPosition()
        return point.y() if self._vertical else point.x()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._press = self._position(event)
            self._highlight = True
            self.dragStarted.emit()
            self.update()
            event.accept()

    def mouseMoveEvent(self, event):
        if self._press is not None:
            direction = 1 if self.side == "left" else -1
            self.dragged.emit(round((self._position(event) - self._press) * direction))
            event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.cancel_drag()
            event.accept()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.cancel_drag()
            self.resetRequested.emit()
            event.accept()

    def cancel_drag(self):
        self._press = None
        self._highlight = False
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#181c22"))
        active = self._highlight or (self.underMouse() and not self._hover.isActive())
        painter.setPen(QColor("#5aa9f0" if active else "#303946"))
        if self._vertical:
            painter.drawLine(0, 0, self.width(), 0)
        else:
            x = self.width() // 2
            painter.drawLine(x, 0, x, self.height())


class WorkspacePanels:
    """Add edge controls to a module's existing horizontal layout in place."""

    def __init__(self, module, window, key, left=None, right=None, *, right_width=285, left_width=None,
                 left_limits=None):
        self.widgets = {"right": right}
        if left is not None:
            self.widgets["left"] = left
        self.defaults = PanelState(left_open=left is not None, right_width=right_width,
                                   left_width=left_width or (44 if key == "composite" else 274))
        self.limits = {**SIDE_LIMITS, **({"left": (44, 84)} if key == "composite" else {})}
        if left_limits is not None:
            self.limits["left"] = left_limits
        self.gutters = {}
        self.sashes = {}
        self.row = module.layout()
        for side, panel in self.widgets.items():
            gutter = self.gutters[side] = PanelGutter(side)
            gutter.clicked.connect(lambda checked=False, side=side: window.toggle_panel(side))
            gutter.inwardDragged.connect(lambda side=side: window.set_panel_open(side, True))
            self.row.insertWidget(0 if side == "left" else self.row.count(), gutter)
            sash = self.sashes[side] = PanelSash(side)
            self.row.insertWidget(self.row.indexOf(panel) + (side == "left"), sash)
            sash.dragStarted.connect(lambda side=side: window.start_panel_drag(side))
            sash.dragged.connect(lambda delta, side=side: window.resize_panel_from_drag(side, delta))
            sash.resetRequested.connect(lambda side=side: window.reset_panel_size(side))

    def widths(self, state, available, adjusting=None):
        # Preserve the saved widths while this window is temporarily narrow.
        center = min(432, max(294, available - 618))
        gaps = (len(self.widgets) + 2) * self.row.spacing()
        budget = available - center - len(self.widgets) * GUTTER_WIDTH - gaps
        minimums = {}
        widths = {}
        for side in self.widgets:
            if not getattr(state, f"{side}_open"):
                continue
            budget -= SASH_WIDTH
            minimums[side] = self.limits[side][0]
            widths[side] = getattr(state, f"{side}_width")
        minimum_total = sum(minimums.values())
        if minimum_total > budget:
            # The photo list keeps room for two adjacent import buttons in compact windows.
            left = budget // 2
            return {"left": left, "right": budget - left}
        for side in (adjusting, "right", "left"):
            if side in widths:
                excess = max(0, sum(widths.values()) - budget)
                widths[side] -= min(excess, widths[side] - minimums[side])
        return widths

    def apply(self, state, available, adjusting=None):
        widths = self.widths(state, available, adjusting)
        for side, panel in self.widgets.items():
            opened = getattr(state, f"{side}_open")
            if side in widths and panel.width() != widths[side]:
                panel.setFixedWidth(widths[side])
            panel.setVisible(opened)
            self.gutters[side].set_open(opened)
            if side in self.sashes:
                self.sashes[side].setVisible(opened)


class BottomPanel(QWidget):
    """The docked filmstrip and its search and filter controls."""

    def __init__(self, filmstrip, window):
        super().__init__()
        self.setObjectName("bottomPanel")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.sash = PanelSash("bottom")
        self.sash.dragStarted.connect(lambda: window.start_panel_drag("bottom"))
        self.sash.dragged.connect(lambda delta: window.resize_panel_from_drag("bottom", delta))
        self.sash.resetRequested.connect(lambda: window.reset_panel_size("bottom"))
        layout.addWidget(self.sash)
        self.header = QFrame()
        self.header.setObjectName("bottomPanelHeader")
        bar = QHBoxLayout(self.header)
        bar.setContentsMargins(8, 0, 8, 0)
        bar.setSpacing(9)
        bar.addWidget(QLabel("胶片带"))
        bar.addWidget(filmstrip.controls, 1)
        collapse = QToolButton()
        collapse.setText("▾")
        collapse.setObjectName("bottomPanelCollapseButton")
        collapse.setAccessibleName("收起胶片带")
        collapse.setToolTip(panel_hint("bottom", True))
        collapse.setFixedWidth(25)
        collapse.clicked.connect(lambda: window.set_panel_open("bottom", False))
        bar.addWidget(collapse)
        layout.addWidget(self.header)
        self.filmstrip = filmstrip
        layout.addWidget(filmstrip)
        self.apply(False)

    def apply(self, opened):
        self.setFixedHeight(self.filmstrip.view.height() + 2 + self.header.sizeHint().height() + self.sash.height())
        self.setVisible(opened)


class CollapsedBottomPanel(QFrame):
    def __init__(self, filmstrip, window):
        super().__init__()
        self.setObjectName("bottomPanelCollapsedBar")
        self.setFixedHeight(20)
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 0, 8, 0)
        row.setSpacing(8)
        expand = QToolButton()
        expand.setText("▴ 展开胶片带")
        expand.setObjectName("bottomPanelExpandButton")
        expand.setAccessibleName("展开胶片带")
        expand.setToolTip(panel_hint("bottom", False))
        expand.clicked.connect(lambda: window.set_panel_open("bottom", True))
        row.addWidget(expand)
        count = QLabel(filmstrip.count.text())
        count.setProperty("muted", True)
        filmstrip.countChanged.connect(count.setText)
        row.addWidget(count)
        row.addStretch()


class RuntimeLogPanel(QFrame):
    """The readable and copyable content of the runtime log tools."""

    def __init__(self, parent, dismiss):
        super().__init__(parent)
        self.setObjectName("runtimeLogPanel")
        self.setAccessibleName("运行日志面板")
        self.setProperty("panel", True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(9, 7, 9, 3)
        layout.setSpacing(6)
        header = QHBoxLayout()
        header.addWidget(QLabel("运行日志"))
        header.addStretch()
        copy = QPushButton("复制日志")
        copy.setObjectName("copyRuntimeLogButton")
        copy.clicked.connect(lambda: QApplication.clipboard().setText(self.text.toPlainText()))
        header.addWidget(copy)
        close = QToolButton()
        close.setText("×")
        close.setObjectName("closeRuntimeLogButton")
        close.setAccessibleName("收起运行日志")
        close.setToolTip("收起运行日志")
        close.clicked.connect(dismiss)
        header.addWidget(close)
        layout.addLayout(header)
        self.text = QPlainTextEdit()
        self.text.setObjectName("runtimeLogText")
        self.text.setAccessibleName("运行日志")
        self.text.setReadOnly(True)
        layout.addWidget(self.text, 1)
        self.hide()


class RuntimeLogRail(QWidget):
    """The optional, resizable log dock on the left edge."""

    default_width = 300

    def __init__(self, parent, toggle_log, set_width):
        super().__init__(parent)
        self.setObjectName("runtimeLogRail")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.panel = RuntimeLogPanel(self, toggle_log)
        self.text = self.panel.text
        layout.addWidget(self.panel)
        self.sash = PanelSash("left")
        self.sash.setObjectName("runtimeLogPanelSash")
        self.sash.setAccessibleName("调整运行日志宽度")
        self.sash.setToolTip("拖动调整日志宽度，双击恢复默认宽度")
        self._drag_width = self.default_width
        self.sash.dragStarted.connect(self._start_drag)
        self.sash.dragged.connect(lambda delta: set_width(self._drag_width + delta))
        self.sash.resetRequested.connect(lambda: set_width(self.default_width))
        layout.addWidget(self.sash)
        self.apply(False, self.default_width)

    def _start_drag(self):
        self._drag_width = self.panel.width()

    def apply(self, opened, width):
        if not opened:
            self.sash.cancel_drag()
        width = max(1, int(width))
        self.setFixedWidth(width + self.sash.width() if opened else 0)
        self.panel.setFixedWidth(width)
        self.panel.setVisible(opened)
        self.sash.setVisible(opened)
        self.setVisible(opened)
