"""The workbench's docked view of the project-wide edit timeline."""

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QHeaderView, QLabel, QPushButton,
                               QTreeWidget, QTreeWidgetItem, QWidget)

from studio_qt.project_state import MODULES


class HistoryPanel(QTreeWidget):
    def __init__(self, window):
        super().__init__()
        self.setObjectName("operationHistoryList")
        self.setAccessibleName("操作历史时间线")
        self.setColumnCount(4)
        self.setHeaderHidden(True)
        self.setRootIsDecorated(False)
        self.setItemsExpandable(False)
        self.setUniformRowHeights(True)
        self.header().setStretchLastSection(False)
        for column in (0, 1, 3):
            self.header().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.header().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self._window = window
        self._history = window.history
        self.itemClicked.connect(self._activate)
        self.itemActivated.connect(self._activate)

        self.controls = QWidget()
        self.controls.setObjectName("operationHistoryControls")
        row = QHBoxLayout(self.controls)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self.scope = QComboBox()
        self.scope.setObjectName("operationHistoryScope")
        self.scope.setAccessibleName("显示哪些工作区的历史")
        self.scope.addItems(("全部工作区", "仅当前工作区"))
        self.scope.currentIndexChanged.connect(self.refresh)
        row.addWidget(self.scope)
        self.count = QLabel()
        self.count.setProperty("muted", True)
        row.addWidget(self.count)
        row.addStretch(1)
        self.clear_button = QPushButton("清空历史")
        self.clear_button.setObjectName("clearOperationHistory")
        self.clear_button.setToolTip("保留当前成果，将当前状态设为历史起点。")
        self.clear_button.clicked.connect(window.clear_operation_history)
        row.addWidget(self.clear_button)
        self._history.changed.connect(self.refresh)
        self.refresh()

    def refresh(self, *_):
        timeline = self._history
        current_only = self.scope.currentIndex() == 1
        active_workspace = self._window.current_module
        self.count.setText(f"共 {len(timeline.entries)} 步")
        self.clear_button.setEnabled(bool(timeline.entries))
        selected = None
        with QSignalBlocker(self):
            self.clear()
            rows = [(0, "", timeline.baseline, "")]
            rows.extend((index, MODULES.get(entry.module, "项目"), entry.label, entry.timestamp)
                        for index, entry in enumerate(timeline.entries, 1)
                        if not current_only or entry.module == active_workspace)
            for index, label, description, timestamp in rows:
                current = index == timeline.cursor
                indicator = "●" if current else "○" if index > timeline.cursor else "·"
                item = QTreeWidgetItem([indicator, label, description, timestamp])
                item.setData(0, Qt.ItemDataRole.UserRole, index)
                item.setTextAlignment(0, Qt.AlignmentFlag.AlignCenter)
                item.setToolTip(2, description)
                if index > timeline.cursor:
                    for column in range(4):
                        item.setForeground(column, QColor("#8291a2"))
                self.addTopLevelItem(item)
                if current:
                    selected = item
            if selected is not None:
                self.setCurrentItem(selected)
                self.scrollToItem(selected)

    def _activate(self, item, _column):
        self._window.jump_from_history_panel(item.data(0, Qt.ItemDataRole.UserRole))
