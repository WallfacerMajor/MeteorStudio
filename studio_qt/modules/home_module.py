"""Project launcher, recovery banner and recent projects inside the workbench."""
from __future__ import annotations

import base64
import binascii
import sys
from datetime import datetime
from pathlib import Path
from random import Random

from PySide6.QtCore import QProcess, QRect, Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QLinearGradient, QPainter, QPixmap
from PySide6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QMenu, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget)

from studio_qt.project_state import MODULES


TOOLS = (
    ("照片", (("screening", "流星筛选", "从连拍照片中找流星"),
             ("alignment", "星空对齐", "逐张把流星对到参考图"),
             ("composite", "流星合成", "融合普通底片或银拱"),
             ("control_points", "整组控制点", "生成 PTGui 控制点"))),
    ("视频", (("live_video", "实拍流星视频", "相机原片变速与同屏"),
             ("timelapse_video", "延时流星视频", "提取延时流星与尾迹"))),
    ("色彩与实验室", (("darkroom", "暗房精修", "校色、缩星与堆栈"),
                  ("winter", "快速出图", "自动增强冬季银河"))),
)


def label(text="", *, name=None, muted=False):
    result = QLabel(text)
    result.setTextFormat(Qt.TextFormat.PlainText)
    if name:
        result.setObjectName(name)
    if muted:
        result.setProperty("muted", True)
    return result


class ElidedLabel(QLabel):
    def __init__(self, text, *, tooltip=None):
        super().__init__()
        self.full_text = ""
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.set_full_text(text, tooltip)

    def set_full_text(self, text, tooltip=None):
        self.full_text = text
        self.setToolTip(text if tooltip is None else tooltip)
        self._elide()

    def _elide(self):
        self.setText(self.fontMetrics().elidedText(self.full_text, Qt.TextElideMode.ElideMiddle,
                                                   self.contentsRect().width()))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._elide()


def saved_time(value):
    try:
        date = datetime.fromisoformat(value).astimezone()
    except (TypeError, ValueError):
        return ""
    if date.date() == datetime.now().date():
        return f"今天 {date:%H:%M}"
    return f"{date:%Y-%m-%d %H:%M}"


class ProjectCover(QWidget):
    def __init__(self, metadata):
        super().__init__()
        self.image = QPixmap()
        data = metadata.get("thumbnail_jpg_b64", "")
        if isinstance(data, str) and len(data) <= 34_000:
            try:
                self.image.loadFromData(base64.b64decode(data, validate=True))
            except (binascii.Error, ValueError):
                pass
        self.module = MODULES.get(metadata.get("active_module"), "")
        rng = Random(720)
        self.stars = [(rng.random(), rng.random(), rng.choice((1, 1, 1, 2))) for _ in range(43)]
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(104)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        height = round(self.width() * .625)
        if height != self.height():
            self.setFixedHeight(height)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if not self.image.isNull():
            size = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatioByExpanding)
            target = QRect((self.width() - size.width()) // 2, (self.height() - size.height()) // 2,
                           size.width(), size.height())
            painter.drawPixmap(target, self.image)
        else:
            surface = QLinearGradient(0, 0, self.width(), self.height())
            surface.setColorAt(0, QColor("#111823"))
            surface.setColorAt(1, QColor("#293746"))
            painter.fillRect(self.rect(), surface)
            for x, y, radius in self.stars:
                painter.fillRect(int(x * self.width()), int(y * self.height()), radius, radius, QColor("#8a9dad"))
        if self.module:
            painter.setPen(QColor("#e6ecf2"))
            width = painter.fontMetrics().horizontalAdvance(self.module) + 12
            badge = QRect(6, 6, width, 19)
            painter.fillRect(badge, QColor(16, 19, 24, 220))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, self.module)


class RecentCard(QFrame):
    def __init__(self, home, path, metadata, pinned):
        super().__init__()
        self.setObjectName("recentProjectCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(7)
        layout.addWidget(ProjectCover(metadata))
        details = QVBoxLayout()
        details.setSpacing(4)
        layout.addLayout(details, 1)
        name = metadata.get("name") or Path(path).stem
        top = QHBoxLayout()
        top.setSpacing(6)
        open_project = QPushButton(name)
        open_project.setObjectName("recentOpenProject")
        open_project.setAccessibleName(f"打开项目 {name}")
        open_project.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        open_project.setToolTip(path)
        open_project.clicked.connect(lambda: home.open_recent(path, name=name))
        top.addWidget(open_project, 1)
        pin = QPushButton("已置顶" if pinned else "置顶")
        pin.setObjectName("pinProject")
        pin.setCheckable(True)
        pin.setChecked(pinned)
        pin.clicked.connect(lambda checked: home.window_api.pin_recent(path, checked))
        top.addWidget(pin)
        details.addLayout(top)
        summary = (metadata.get("summary") or "项目") if Path(path).is_file() else "文件不存在"
        saved = saved_time(metadata.get("saved_at"))
        summary_label = ElidedLabel(summary)
        summary_label.setObjectName("recentProjectSummary")
        if summary == "文件不存在":
            summary_label.setProperty("warning", True)
        details.addWidget(summary_label)
        details.addWidget(label(saved, muted=True))
        directory = ElidedLabel(str(Path(path).parent), tooltip=path)
        directory.setProperty("muted", True)
        details.addWidget(directory)
        for target in (self, open_project):
            target.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            target.customContextMenuRequested.connect(
                lambda position, target=target: home.recent_menu(path, pinned, target.mapToGlobal(position), name=name))
        self._open_project = open_project
        self._name = name

    def resizeEvent(self, event):
        super().resizeEvent(event)
        button = self._open_project
        button.setText(button.fontMetrics().elidedText(self._name, Qt.TextElideMode.ElideMiddle,
                                                      max(1, button.width() - 10)))

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._open_project.click()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class HomeModule(QWidget):
    def __init__(self, window):
        super().__init__()
        self.window_api = window
        self.setObjectName("homeModule")
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        content.setObjectName("homeContent")
        scroll.setWidget(content)
        surround = QHBoxLayout(content)
        surround.setContentsMargins(16, 14, 16, 12)
        page = QWidget()
        page.setMaximumWidth(1160)
        surround.addStretch()
        surround.addWidget(page, 100)
        surround.addStretch()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        root.addWidget(scroll, 1)

        self.recovery = QFrame()
        self.recovery.setObjectName("recoveryBanner")
        recovery_row = QHBoxLayout(self.recovery)
        recovery_row.setContentsMargins(12, 9, 12, 9)
        recovery_copy = QVBoxLayout()
        recovery_copy.setSpacing(3)
        recovery_copy.addWidget(label("上次未保存的工作会话", name="recoveryHeading"))
        self.recovery_details = ElidedLabel("")
        self.recovery_details.setProperty("muted", True)
        recovery_copy.addWidget(self.recovery_details)
        recovery_row.addLayout(recovery_copy, 1)
        restore = QPushButton("恢复上次工作")
        restore.setProperty("primary", True)
        restore.setObjectName("restoreDraft")
        restore.clicked.connect(window.restore_draft)
        recovery_row.addWidget(restore)
        discard = QPushButton("丢弃草稿")
        discard.setObjectName("discardDraft")
        discard.clicked.connect(window.discard_draft)
        recovery_row.addWidget(discard)
        layout.addWidget(self.recovery)
        self.recovery.hide()

        layout.addWidget(self._photo_workflow())
        layout.addWidget(label("独立工具", name="homeSectionTitle"))
        layout.addLayout(self._tool_grid())
        layout.addSpacing(3)

        recent_header = QHBoxLayout()
        recent_header.setSpacing(6)
        recent_header.addWidget(label("最近打开的项目", name="homeSectionTitle"))
        open_project = QPushButton("打开项目…")
        open_project.setObjectName("homeOpenProject")
        open_project.clicked.connect(window.choose_project)
        recent_header.addWidget(open_project)
        recent_header.addStretch(1)
        self.search = QLineEdit()
        self.search.setObjectName("recentSearch")
        self.search.setPlaceholderText("搜索最近项目")
        self.search.setToolTip("按项目名称或文件路径搜索")
        self.search.setClearButtonEnabled(True)
        self.search.setAcceptDrops(False)
        self.search.setMaximumWidth(215)
        self.search.textChanged.connect(self.refresh_recent)
        recent_header.addWidget(self.search)
        self.clean = QPushButton("清理失效项")
        self.clean.setObjectName("clearMissingProjects")
        self.clean.clicked.connect(window.clear_missing_recents)
        recent_header.addWidget(self.clean)
        layout.addLayout(recent_header)
        self.recent_grid = QGridLayout()
        self.recent_grid.setVerticalSpacing(9)
        self.recent_grid.setHorizontalSpacing(9)
        for column in range(3):
            self.recent_grid.setColumnStretch(column, 1)
        layout.addLayout(self.recent_grid)
        layout.addStretch()

    def _photo_workflow(self):
        card = QFrame()
        card.setObjectName("photoWorkflowCard")
        row = QHBoxLayout(card)
        row.setContentsMargins(10, 8, 10, 8)
        row.setSpacing(12)
        start = QPushButton("流星照片合成")
        start.setObjectName("startPhotoWorkflow")
        start.setProperty("primary", True)
        start.clicked.connect(self.window_api.start_photo_workflow)
        row.addWidget(start)
        description = label("底片精修 → 流星筛选 → 对齐合成", muted=True)
        description.setWordWrap(True)
        row.addWidget(description, 1)
        return card

    def _tool_grid(self):
        buttons = QGridLayout()
        buttons.setSpacing(7)
        columns = 4
        tools = [tool for _, group in TOOLS for tool in group]
        for index, (key, title, description) in enumerate(tools):
            item = QPushButton(title)
            item.setObjectName(f"workflow_{key}")
            item.setProperty("homeTool", True)
            item.setAccessibleDescription(description)
            item.clicked.connect(lambda checked=False, key=key: self.window_api.start_workflow(key))
            item.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            details = QVBoxLayout(item)
            details.setContentsMargins(10, 23, 10, 7)
            caption = label(description, muted=True)
            caption.setWordWrap(True)
            caption.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            details.addWidget(caption, 0, Qt.AlignmentFlag.AlignTop)
            buttons.addWidget(item, index // columns, index % columns)
        for column in range(columns):
            buttons.setColumnStretch(column, 1)
        return buttons

    def refresh(self):
        state = self.window_api.recovery_state
        self.recovery.setVisible(state is not None)
        if state is not None:
            meta = state.get("project_meta", {})
            self.recovery_details.set_full_text(" · ".join(filter(None, (
                MODULES.get(state.get("module")), meta.get("summary"), saved_time(meta.get("saved_at")),
            ))))
        self.refresh_recent()

    def refresh_recent(self):
        while self.recent_grid.count():
            item = self.recent_grid.takeAt(0)
            widget = item.widget()
            widget.hide()
            widget.deleteLater()
        columns = 3
        self.cards = []
        records = self.window_api.recent_projects()
        self.clean.setVisible(any(not Path(path).is_file() for path, _, _ in records))
        self.search.setVisible(bool(records))
        query = self.search.text().strip().casefold()
        records = [(path, metadata, pin) for path, metadata, pin in records
                   if query in path.casefold() or query in (metadata.get("name") or "").casefold()]
        for index, (path, metadata, pin) in enumerate(records):
            card = RecentCard(self, path, metadata, pin)
            self.recent_grid.addWidget(card, index // columns, index % columns)
            self.cards.append(card)
        if not records:
            message = "没有符合搜索条件的项目。" if query else "暂无最近项目"
            empty = label(message, name="recentEmpty", muted=True)
            empty.setWordWrap(True)
            self.recent_grid.addWidget(empty, 0, 0, 1, columns)

    def open_recent(self, path, *, name=None):
        if Path(path).is_file():
            self.window_api._open_with_check(path, name=name)
            return
        menu = self._missing_menu(path)
        menu.exec(self.cursor().pos())

    def _missing_menu(self, path):
        menu = QMenu(self)
        menu.addAction("重新定位项目文件…", lambda: self.window_api.relocate_recent(path))
        menu.addAction("从列表移除", lambda: self.window_api.remove_recent(path))
        return menu

    def recent_menu(self, path, pinned, position, *, name=None):
        if not Path(path).is_file():
            self._missing_menu(path).exec(position)
            return
        menu = QMenu(self)
        menu.addAction("打开项目", lambda: self.open_recent(path, name=name))
        menu.addAction("取消置顶" if pinned else "置顶", lambda: self.window_api.pin_recent(path, not pinned))
        menu.addAction("在文件管理器中显示", lambda: self.reveal_project(path))
        menu.addAction("从最近列表移除", lambda: self.window_api.remove_recent(path))
        menu.exec(position)

    @staticmethod
    def reveal_project(path):
        if sys.platform == "win32":
            started, _ = QProcess.startDetached("explorer.exe", ["/select,", str(Path(path))])
        elif sys.platform == "darwin":
            started, _ = QProcess.startDetached("open", ["-R", path])
        else:
            started = False
        if not started:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).parent)))
