"""The current workspace's view of the project edit timeline."""

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QHeaderView, QLabel,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from studio_qt.project_state import MODULES


class HistoryWindow(QDialog):
    def __init__(self, window):
        super().__init__(window, Qt.WindowType.Tool | Qt.WindowType.WindowCloseButtonHint)
        self.setObjectName("operationHistoryWindow")
        self.setWindowTitle("操作历史")
        self.setMinimumSize(290, 200)
        self.resize(376, 328)
        self.panel = HistoryPanel(window)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        layout.addWidget(self.panel.controls)
        layout.addWidget(self.panel)


class HistoryPanel(QTreeWidget):
    def __init__(self, window):
        super().__init__()
        self.setObjectName("operationHistoryList")
        self.setAccessibleName("操作历史时间线")
        self.setColumnCount(3)
        self.setHeaderHidden(True)
        self.setRootIsDecorated(False)
        self.setItemsExpandable(False)
        self.setUniformRowHeights(True)
        self.header().setStretchLastSection(False)
        for column in (0, 2):
            self.header().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self._window = window
        self._history = window.history
        self.itemClicked.connect(self._activate)
        self.itemActivated.connect(self._activate)

        self.controls = QWidget()
        self.controls.setObjectName("operationHistoryControls")
        row = QHBoxLayout(self.controls)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self.count = QLabel()
        self.count.setProperty("muted", True)
        row.addWidget(self.count)
        row.addStretch(1)
        self._history.changed.connect(self.refresh)
        self.refresh()

    @staticmethod
    def _stays_in_workspace(entry, workspace):
        return entry.module == entry.source == entry.target == workspace

    def can_activate(self, index):
        history = self._history
        workspace = self._window.current_module
        if not isinstance(index, int) or not workspace or not 0 <= index <= len(history.entries):
            return False
        if index == history.cursor:
            return False
        first, last = sorted((history.cursor, index))
        return all(self._stays_in_workspace(entry, workspace) for entry in history.entries[first:last])

    def refresh(self, *_):
        timeline = self._history
        active_workspace = self._window.current_module
        rows = [(index, entry.label, entry.timestamp, self._stays_in_workspace(entry, active_workspace))
                for index, entry in enumerate(timeline.entries, 1)
                if entry.module == active_workspace]
        self.count.setText(f"{MODULES.get(active_workspace, '当前工作区')} · {len(rows)} 步")
        start = timeline.cursor
        while start and self._stays_in_workspace(timeline.entries[start - 1], active_workspace):
            start -= 1
        if start < timeline.cursor and self.can_activate(start) and not any(index == start and local
                                                                            for index, _, _, local in rows):
            rows.append((start, "本段操作前", "", True))
            rows.sort()
        selected = None
        with QSignalBlocker(self):
            self.clear()
            for index, description, timestamp, local in rows:
                current = index == timeline.cursor
                indicator = "●" if current else "○" if index > timeline.cursor else "·"
                item = QTreeWidgetItem([indicator, description, timestamp])
                item.setData(0, Qt.ItemDataRole.UserRole, index)
                item.setTextAlignment(0, Qt.AlignmentFlag.AlignCenter)
                reachable = local and self.can_activate(index)
                hint = description if reachable or current else f"{description}\n跨工作区操作请从主窗口撤销或重做。"
                item.setToolTip(1, hint)
                if not current and not reachable:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsSelectable)
                if index > timeline.cursor or not current and not reachable:
                    for column in range(3):
                        item.setForeground(column, QColor("#8291a2"))
                self.addTopLevelItem(item)
                if current:
                    selected = item
            if selected is not None:
                self.setCurrentItem(selected)
                self.scrollToItem(selected)

    def _activate(self, item, _column):
        index = item.data(0, Qt.ItemDataRole.UserRole)
        if item.flags() & Qt.ItemFlag.ItemIsSelectable and self.can_activate(index):
            self._window.jump_from_history_panel(index)
