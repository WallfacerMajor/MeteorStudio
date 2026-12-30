"""Project-level navigation independent of the current workbench tool."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from html import escape
from pathlib import PurePath, PureWindowsPath

from PySide6.QtCore import QSignalBlocker, QSize, Qt, Signal
from PySide6.QtWidgets import QSizePolicy, QTabBar


@dataclass(frozen=True, slots=True)
class ProjectTab:
    project_id: str
    title: str
    path: str = ""
    dirty: bool = False


def _locations(path):
    if not path:
        return ()
    text = str(path)
    parent = PureWindowsPath(text).parent if "\\" in text else PurePath(text).parent
    return tuple(part.replace("\\", "/").rstrip("/") or "/" for part in parent.parts)


def _captions(entries):
    groups = defaultdict(list)
    for entry in entries:
        groups[entry.title.casefold()].append(entry)
    captions = {}
    for group in groups.values():
        if len(group) == 1:
            entry = group[0]
            captions[entry.project_id] = entry.title
            continue
        locations = [_locations(entry.path) for entry in group]
        for index, entry in enumerate(group):
            parts = locations[index]
            context = "/".join(parts) if parts else "未保存"
            for count in range(1, len(parts) + 1):
                candidate = parts[-count:]
                if all(other[-count:] != candidate for other_index, other in enumerate(locations)
                       if other_index != index):
                    context = "/".join(candidate)
                    break
            if locations.count(parts) > 1:
                occurrence = locations[:index + 1].count(parts)
                context = f"{context} {occurrence}"
            captions[entry.project_id] = f"{entry.title} · {context}"
    return captions


class ProjectTabBar(QTabBar):
    projectActivated = Signal(str)
    projectCloseRequested = Signal(str)
    projectOrderChanged = Signal(tuple)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("projectTabBar")
        self.setAccessibleName("打开的项目")
        self.setDocumentMode(True)
        self.setExpanding(False)
        self.setMovable(True)
        self.setTabsClosable(True)
        self.setUsesScrollButtons(True)
        self.setElideMode(Qt.TextElideMode.ElideMiddle)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumHeight(29)
        self._active_id = None
        self.setProperty("homeActive", True)
        self.setStyleSheet("""
            QTabBar#projectTabBar::tab {
                background: #23282f;
                color: #acb9c5;
                padding: 5px 8px;
                border-top: 2px solid transparent;
                border-right: 1px solid #171b20;
                min-width: 72px;
            }
            QTabBar#projectTabBar::tab:hover {
                background: #303740;
                color: #e3eaf1;
            }
            QTabBar#projectTabBar[homeActive="false"]::tab:selected {
                background: #353e48;
                border-top-color: #78beec;
                color: #f1f5f9;
            }
        """)
        self.currentChanged.connect(self._activate_index)
        self.tabBarClicked.connect(self._activate_index)
        self.tabCloseRequested.connect(self._request_close)
        self.tabMoved.connect(self._emit_order)
        self.hide()

    def minimumSizeHint(self):
        return QSize(86, super().minimumSizeHint().height())

    def set_projects(self, entries, active_id):
        entries = tuple(entries)
        wanted = {entry.project_id for entry in entries}
        if len(wanted) != len(entries) or "" in wanted:
            raise ValueError("每个项目标签需要单独的项目 ID")
        captions = _captions(entries)
        with QSignalBlocker(self):
            for index in reversed(range(self.count())):
                if self.tabData(index) not in wanted:
                    self.removeTab(index)
            for index, entry in enumerate(entries):
                old_index = next((i for i in range(index, self.count()) if self.tabData(i) == entry.project_id), -1)
                if old_index == -1:
                    self.insertTab(index, "")
                    self.setTabData(index, entry.project_id)
                elif old_index != index:
                    self.moveTab(old_index, index)
                dirty = " •" if entry.dirty else ""
                text = captions[entry.project_id] + dirty
                if self.tabText(index) != text:
                    self.setTabText(index, text)
                location = str(entry.path) if entry.path else "尚未保存为项目文件"
                state = "未保存的修改" if entry.dirty else ""
                self.setTabToolTip(index, "<br>".join(escape(item) for item in
                                                      (entry.title, location, state) if item))
                self.setAccessibleTabName(index, f"{captions[entry.project_id]}{'，未保存' if entry.dirty else ''}")
                position = self.style().styleHint(self.style().StyleHint.SH_TabBar_CloseButtonPosition)
                close = self.tabButton(index, QTabBar.ButtonPosition(position))
                if close is not None:
                    close.setAccessibleName(f"关闭项目 {entry.title}")
                    close.setToolTip(f"关闭项目 {entry.title}")
                if active_id == entry.project_id:
                    self.setCurrentIndex(index)
        self._set_active(active_id if active_id in wanted else None)
        self.setVisible(bool(entries))

    def _set_active(self, project_id):
        self._active_id = project_id
        home = project_id is None
        if self.property("homeActive") != home:
            self.setProperty("homeActive", home)
            self.style().unpolish(self)
            self.style().polish(self)
            self.update()

    def _activate_index(self, index):
        project_id = self.tabData(index)
        if project_id is not None and project_id != self._active_id:
            self._set_active(project_id)
            self.projectActivated.emit(project_id)

    def _request_close(self, index):
        project_id = self.tabData(index)
        if project_id is not None:
            self.projectCloseRequested.emit(project_id)

    def _emit_order(self, *_):
        self.projectOrderChanged.emit(tuple(self.tabData(index) for index in range(self.count())))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self._request_close(self.tabAt(event.position().toPoint()))
            event.accept()
            return
        super().mouseReleaseEvent(event)
