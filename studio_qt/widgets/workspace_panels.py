"""Panel controls and size constraints shared by the Qt workspaces."""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QRectF, QSignalBlocker, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel, QPlainTextEdit,
                               QPushButton, QStackedWidget, QTabBar, QToolButton, QVBoxLayout, QWidget)

from studio_qt.shortcuts import shortcut_text

PANEL_NAMES = {"left": "左侧功能区", "right": "右侧参数栏", "bottom": "底部功能区"}
PANEL_KEYS = {"left": "Ctrl+B / F7", "right": "Ctrl+Alt+B / F8", "bottom": "Ctrl+J / F6"}
SIDE_LIMITS = {"left": (220, 420), "right": (250, 440)}
GUTTER_WIDTH = 11
SASH_WIDTH = 5
FILMSTRIP_TAB, HISTORY_TAB, LOG_TAB = range(3)


def panel_hint(side, opened):
    return f"{'收起' if opened else '展开'}{PANEL_NAMES[side]} ({shortcut_text(PANEL_KEYS[side])})"


@dataclass
class PanelState:
    left_open: bool = True
    left_width: int = 274
    right_open: bool = True
    right_width: int = 285
    bottom_open: bool = True
    log_height: int = 180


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

    def __init__(self, module, window, key, left=None, right=None, *, right_width=285):
        self.widgets = {"right": right}
        if left is not None:
            self.widgets["left"] = left
        self.defaults = PanelState(left_open=left is not None, right_width=right_width,
                                   left_width=44 if key == "composite" else 274)
        self.gutters = {}
        self.sashes = {}
        self.row = module.layout()
        for side, panel in self.widgets.items():
            gutter = self.gutters[side] = PanelGutter(side)
            gutter.clicked.connect(lambda checked=False, side=side: window.toggle_panel(side))
            gutter.inwardDragged.connect(lambda side=side: window.set_panel_open(side, True))
            self.row.insertWidget(0 if side == "left" else self.row.count(), gutter)
            if side == "left" and key == "composite":
                continue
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
            if side not in self.sashes:
                budget -= self.defaults.left_width
                continue
            budget -= SASH_WIDTH
            minimums[side] = SIDE_LIMITS[side][0]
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
    """One docked region, with controls for the selected tab in its header."""

    def __init__(self, filmstrip, history, window):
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
        self.tabs = QTabBar()
        self.tabs.setObjectName("bottomPanelTabs")
        self.tabs.setAccessibleName("底部功能区")
        self.tabs.setDrawBase(False)
        self.tabs.setExpanding(False)
        self.tabs.addTab("胶片带")
        self.tabs.addTab("操作历史")
        self.tabs.addTab("运行日志")
        self.tabs.currentChanged.connect(window.select_bottom_tab)
        bar.addWidget(self.tabs)
        self.filmstrip_controls = filmstrip.controls
        bar.addWidget(self.filmstrip_controls, 1)
        self.history_controls = history.controls
        bar.addWidget(self.history_controls, 1)
        self.log_controls = QWidget()
        buttons = QHBoxLayout(self.log_controls)
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.addStretch()
        copy = QPushButton("复制日志")
        copy.setObjectName("copyRuntimeLogButton")
        copy.clicked.connect(lambda: QApplication.clipboard().setText(self.log_text.toPlainText()))
        buttons.addWidget(copy)
        bar.addWidget(self.log_controls, 1)
        collapse = QToolButton()
        collapse.setText("▾")
        collapse.setObjectName("bottomPanelCollapseButton")
        collapse.setAccessibleName("收起底部功能区")
        collapse.setToolTip(panel_hint("bottom", True))
        collapse.setFixedWidth(25)
        collapse.clicked.connect(lambda: window.set_panel_open("bottom", False))
        bar.addWidget(collapse)
        layout.addWidget(self.header)
        self.pages = QStackedWidget()
        self.filmstrip = filmstrip
        self.pages.addWidget(filmstrip)
        self.pages.addWidget(history)
        self.log_text = QPlainTextEdit()
        self.log_text.setObjectName("runtimeLogText")
        self.log_text.setAccessibleName("运行日志")
        self.log_text.setReadOnly(True)
        self.pages.addWidget(self.log_text)
        layout.addWidget(self.pages, 1)
        self.apply(False, FILMSTRIP_TAB, 180)

    def apply(self, opened, index, log_height, *, home=False):
        with QSignalBlocker(self.tabs):
            self.tabs.setTabEnabled(FILMSTRIP_TAB, not home)
            self.tabs.setCurrentIndex(index)
        self.pages.setCurrentIndex(index)
        is_filmstrip = index == FILMSTRIP_TAB
        self.filmstrip_controls.setVisible(is_filmstrip)
        self.history_controls.setVisible(index == HISTORY_TAB)
        self.log_controls.setVisible(index == LOG_TAB)
        self.sash.setVisible(not is_filmstrip and not home)
        if not is_filmstrip:
            self.pages.setMinimumHeight(0)
            self.pages.setMaximumHeight(16777215)
            self.setFixedHeight(log_height)
        else:
            self.pages.setFixedHeight(self.filmstrip.view.height() + 2)
            self.setFixedHeight(self.pages.height() + self.header.sizeHint().height())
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
        expand.setText("▴ 展开底部栏")
        expand.setObjectName("bottomPanelExpandButton")
        expand.setAccessibleName("展开底部功能区")
        expand.setToolTip(panel_hint("bottom", False))
        expand.clicked.connect(lambda: window.set_panel_open("bottom", True))
        row.addWidget(expand)
        count = QLabel(filmstrip.count.text())
        count.setProperty("muted", True)
        filmstrip.countChanged.connect(count.setText)
        row.addWidget(count)
        row.addStretch()
        log = QToolButton()
        log.setText("日志")
        log.setObjectName("bottomPanelLogButton")
        log.setAccessibleName("打开运行日志")
        log.setToolTip(shortcut_text("查看运行日志（Ctrl+L）"))
        log.clicked.connect(window.toggle_log)
        row.addWidget(log)
