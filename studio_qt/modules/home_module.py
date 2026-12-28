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
from PySide6.QtWidgets import (QButtonGroup, QDialog, QDialogButtonBox, QFileDialog,
                               QFormLayout, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QMenu, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget)

from studio_qt.project_state import MODULES
from studio_qt.shortcuts import shortcut_text


PHOTO_STEPS = (
    ("screening", "1. 筛片", "打开筛片，挑出有流星的照片"),
    ("alignment", "2. 对齐", "打开对齐，将流星照片与参考图对齐"),
    ("composite", "3. 合成", "打开合成，将流星照片叠到底图"),
    ("darkroom", "4. 暗房精修", "打开暗房，调整照片与合成图的颜色"),
)
VIDEO_WORKFLOWS = (
    ("live_video", "实拍流星视频", "剪辑相机直录的星空视频，空白快进，流星原速同屏。"),
    ("timelapse_video", "延时流星视频", "从照片合成的延时片提取流星，手绘蒙版，保留尾迹。"),
)
DEFAULT_PROJECT_NAME = "未命名项目"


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
    def __init__(self, metadata, compact=False):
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
        if compact:
            self.setFixedSize(96, 60)
        else:
            self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            self.setFixedHeight(104)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not (self.minimumWidth() == self.maximumWidth()):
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
    def __init__(self, home, path, metadata, pinned, compact):
        super().__init__()
        self.setObjectName("recentProjectCard")
        layout = QHBoxLayout(self) if compact else QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(7)
        layout.addWidget(ProjectCover(metadata, compact))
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
        open_project.clicked.connect(lambda: home.open_recent(path))
        top.addWidget(open_project, 1)
        pin = QPushButton("已置顶" if pinned else "置顶")
        pin.setObjectName("pinProject")
        pin.setCheckable(True)
        pin.setChecked(pinned)
        pin.clicked.connect(lambda checked: home.window_api.pin_recent(path, checked))
        top.addWidget(pin)
        details.addLayout(top)
        summary = metadata.get("summary") if Path(path).is_file() else "文件不存在"
        summary_label = ElidedLabel(summary or "项目")
        summary_label.setObjectName("recentProjectSummary")
        if summary == "文件不存在":
            summary_label.setProperty("warning", True)
        details.addWidget(summary_label)
        details.addWidget(label(saved_time(metadata.get("saved_at")), muted=True))
        parent = str(Path(path).parent)
        directory = ElidedLabel(parent, tooltip=path)
        directory.setProperty("muted", True)
        details.addWidget(directory)
        for target in (self, open_project):
            target.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            target.customContextMenuRequested.connect(
                lambda position, target=target: home.recent_menu(path, pinned, target.mapToGlobal(position)))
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
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        rail = QFrame()
        rail.setObjectName("homeRail")
        rail.setFixedWidth(170)
        rail_layout = QVBoxLayout(rail)
        rail_layout.setContentsMargins(14, 24, 14, 16)
        rail_layout.setSpacing(10)
        rail_layout.addWidget(label("星野工具箱", name="homeBrand"))
        rail_layout.addWidget(label("星空摄影工作台", muted=True))
        rail_layout.addSpacing(16)
        for title, name, callback in (
                ("新建项目…", "homeNewProject", window.new_project),
                ("打开项目…", "homeOpenProject", window.choose_project),
                ("直接导入素材…", "homeImportMedia", window.choose_import)):
            action = QPushButton(title)
            action.setObjectName(name)
            action.setMinimumHeight(34)
            if name == "homeNewProject":
                action.setProperty("primary", True)
            action.clicked.connect(callback)
            rail_layout.addWidget(action)
        rail_layout.addStretch()
        settings = QPushButton("功能与组件…")
        settings.setObjectName("homeComponents")
        settings.clicked.connect(window.open_settings)
        rail_layout.addWidget(settings)
        root.addWidget(rail)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        content.setObjectName("homeContent")
        scroll.setWidget(content)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(16, 18, 16, 16)
        layout.setSpacing(9)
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

        layout.addWidget(label("开始创作", name="homeSectionTitle"))
        layout.addWidget(self._photo_workflow())
        layout.addWidget(self._quick_develop())
        videos = QHBoxLayout()
        videos.setSpacing(8)
        for key, title, description in VIDEO_WORKFLOWS:
            videos.addWidget(self._video_workflow(key, title, description), 1)
        layout.addLayout(videos)
        layout.addSpacing(5)

        recent_header = QHBoxLayout()
        recent_header.setSpacing(6)
        recent_header.addWidget(label("最近打开的项目", name="homeSectionTitle"))
        recent_header.addStretch()
        self.search = QLineEdit()
        self.search.setObjectName("recentSearch")
        self.search.setPlaceholderText("搜索项目名称或路径")
        self.search.setClearButtonEnabled(True)
        self.search.setAcceptDrops(False)
        self.search.setMaximumWidth(215)
        self.search.textChanged.connect(self.refresh_recent)
        recent_header.addWidget(self.search)
        self.view_buttons = QButtonGroup(self)
        self.compact = window.settings.value("recentProjectsList", False, type=bool)
        for choice, title in enumerate(("网格", "列表")):
            button = QPushButton(title)
            button.setObjectName("recentGrid" if choice == 0 else "recentList")
            button.setCheckable(True)
            button.setChecked(int(self.compact) == choice)
            self.view_buttons.addButton(button, choice)
            recent_header.addWidget(button)
        self.view_buttons.idClicked.connect(self._view_changed)
        self.clean = QPushButton("清理失效项")
        self.clean.setObjectName("clearMissingProjects")
        self.clean.clicked.connect(window.clear_missing_recents)
        recent_header.addWidget(self.clean)
        layout.addLayout(recent_header)
        self.recent_grid = QGridLayout()
        self.recent_grid.setVerticalSpacing(9)
        self.recent_grid.setHorizontalSpacing(9)
        layout.addLayout(self.recent_grid)
        layout.addStretch()

    def _photo_workflow(self):
        card = QFrame()
        card.setObjectName("photoWorkflowCard")
        card.setAccessibleName("流星照片工作流")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(11, 8, 11, 9)
        layout.setSpacing(5)
        header = QHBoxLayout()
        header.addWidget(label("流星照片", name="workflowTitle"))
        header.addStretch(1)
        start = QPushButton("导入连续照片开始 →")
        start.setObjectName("homeImportSequence")
        start.setProperty("primary", True)
        start.clicked.connect(lambda: self.window_api.choose_import(target="screening"))
        header.addWidget(start)
        layout.addLayout(header)
        layout.addWidget(label("从选片到精修，照片和处理结果留在同一项目。", muted=True))
        steps = QHBoxLayout()
        steps.setSpacing(4)
        panorama = QPushButton("银拱全景 ↗")
        panorama.setObjectName("workflow_panorama")
        panorama.setToolTip("打开合成的银拱全景模式")
        panorama.clicked.connect(lambda: self.window_api.start_workflow("panorama"))
        for key, title, hint in PHOTO_STEPS:
            if key != "screening":
                steps.addWidget(label("→", muted=True))
            stage = QPushButton(title)
            stage.setObjectName(f"workflow_{key}")
            stage.setToolTip(hint)
            stage.clicked.connect(lambda checked=False, key=key: self.window_api.start_workflow(key))
            if key == "composite":
                composite_stage = QHBoxLayout()
                composite_stage.setSpacing(2)
                composite_stage.addWidget(stage, 1)
                composite_stage.addWidget(panorama)
                steps.addLayout(composite_stage, 2)
            else:
                steps.addWidget(stage, 1)
        layout.addLayout(steps)
        return card

    def _quick_develop(self):
        card = QFrame()
        card.setProperty("workflowCard", True)
        row = QHBoxLayout(card)
        row.setContentsMargins(10, 8, 10, 8)
        row.setSpacing(12)
        entry = QPushButton("快速出图")
        entry.setObjectName("workflow_winter")
        entry.setProperty("primary", True)
        entry.clicked.connect(lambda: self.window_api.start_workflow("winter"))
        row.addWidget(entry)
        description = label("冬季银河增强 · 单张已显影照片或同机位多张 ARW，导出 16 位 TIFF。", muted=True)
        description.setWordWrap(True)
        row.addWidget(description, 1)
        return card

    def _video_workflow(self, key, title, description):
        card = QFrame()
        card.setProperty("workflowCard", True)
        copy = QVBoxLayout(card)
        copy.setContentsMargins(10, 4, 10, 7)
        copy.setSpacing(3)
        button = QPushButton(f"{title} ↗")
        button.setObjectName(f"workflow_{key}")
        button.setProperty("videoWorkflowAction", True)
        button.setAccessibleName(f"打开{title}")
        button.clicked.connect(lambda: self.window_api.start_workflow(key))
        copy.addWidget(button)
        note = label(description, muted=True)
        note.setWordWrap(True)
        copy.addWidget(note, 1)
        return card

    def refresh(self):
        state = self.window_api.recovery_state
        self.recovery.setVisible(state is not None)
        if state is not None:
            meta = state.get("project_meta", {})
            self.recovery_details.set_full_text(" · ".join(filter(None, (
                MODULES.get(state.get("module")), meta.get("summary"), saved_time(meta.get("saved_at")),
            ))))
        self.refresh_recent()

    def _view_changed(self, choice):
        self.compact = bool(choice)
        self.window_api.settings.setValue("recentProjectsList", self.compact)
        self.refresh_recent()

    def refresh_recent(self):
        while self.recent_grid.count():
            item = self.recent_grid.takeAt(0)
            widget = item.widget()
            widget.hide()
            widget.deleteLater()
        columns = 1 if self.compact else 3
        for index in range(3):
            self.recent_grid.setColumnStretch(index, int(index < columns))
        self.cards = []
        records = self.window_api.recent_projects()
        self.clean.setEnabled(any(not Path(path).is_file() for path, _, _ in records))
        query = self.search.text().strip().casefold()
        records = [(path, metadata, pin) for path, metadata, pin in records
                   if query in path.casefold() or query in (metadata.get("name") or "").casefold()]
        for index, (path, metadata, pin) in enumerate(records):
            card = RecentCard(self, path, metadata, pin, self.compact)
            self.recent_grid.addWidget(card, index // columns, index % columns)
            self.cards.append(card)
        if not records:
            message = ("没有符合搜索条件的项目。" if query else
                       "暂无最近项目。新建项目，或把照片文件夹、视频或 .meteorqt 项目拖到这里。")
            empty = label(message, name="recentEmpty", muted=True)
            empty.setWordWrap(True)
            self.recent_grid.addWidget(empty, 0, 0, 1, columns)

    def open_recent(self, path):
        if Path(path).is_file():
            self.window_api._open_with_check(path)
            return
        menu = self._missing_menu(path)
        menu.exec(self.cursor().pos())

    def _missing_menu(self, path):
        menu = QMenu(self)
        menu.addAction("重新定位项目文件…", lambda: self.window_api.relocate_recent(path))
        menu.addAction("从列表移除", lambda: self.window_api.remove_recent(path))
        return menu

    def recent_menu(self, path, pinned, position):
        if not Path(path).is_file():
            self._missing_menu(path).exec(position)
            return
        menu = QMenu(self)
        menu.addAction("打开项目", lambda: self.open_recent(path))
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


class NewProjectDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.setObjectName("newProjectDialog")
        self.setWindowTitle("新建星野项目")
        self.setMinimumWidth(540)
        self._photos = []
        self._photo_shots = []
        self._videos = []
        self._projects = []
        self._media_folder = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(21, 18, 21, 17)
        layout.setSpacing(10)
        layout.addWidget(label("新建星野项目", name="homeBrand"))
        form = QFormLayout()
        form.setVerticalSpacing(9)
        self.name = QLineEdit(DEFAULT_PROJECT_NAME)
        self.name.setObjectName("newProjectName")
        form.addRow("项目名称", self.name)
        self._last_save_folder = window.settings.value("lastProjectSaveFolder", "", type=str)
        self.folder = QLineEdit()
        self.folder.setObjectName("newProjectFolder")
        self.folder.setPlaceholderText(self._last_save_folder or shortcut_text("可选 · 留空稍后按 Ctrl+S 保存"))
        self.folder.setToolTip(shortcut_text("可选。留空可稍后按 Ctrl+S 保存。"))
        save_row = QHBoxLayout()
        save_row.addWidget(self.folder, 1)
        save_row.addWidget(self._picker("选择文件夹…", "newProjectChooseSaveFolder", self._choose_save_folder))
        form.addRow("项目保存位置", save_row)

        media = QWidget()
        media_layout = QVBoxLayout(media)
        media_layout.setContentsMargins(0, 0, 0, 0)
        media_layout.setSpacing(5)
        self.media = QLineEdit()
        self.media.setObjectName("newProjectMedia")
        self.media.setReadOnly(True)
        self.media.setPlaceholderText("可选 · 留空创建空项目")
        media_layout.addWidget(self.media)
        media_buttons = QHBoxLayout()
        media_buttons.addWidget(self._picker("选择文件夹…", "newProjectChooseMediaFolder", self._choose_media_folder))
        media_buttons.addWidget(self._picker("选择文件…", "newProjectChooseMediaFiles", self._choose_media_files))
        self._clear_media = self._picker("清除素材", "newProjectClearMedia", lambda: self.set_media([]))
        self._clear_media.hide()
        media_buttons.addWidget(self._clear_media)
        media_buttons.addStretch()
        media_layout.addLayout(media_buttons)
        form.addRow("导入初始素材", media)
        layout.addLayout(form)
        self.video_options = QWidget()
        self.video_options.setObjectName("newProjectVideoOptions")
        video_row = QHBoxLayout(self.video_options)
        video_row.setContentsMargins(0, 0, 0, 0)
        video_row.setSpacing(5)
        video_row.addWidget(label("视频拍摄方式"))
        self.video_type = QButtonGroup(self)
        for key, title in (("live_video", "相机实拍视频"),
                           ("timelapse_video", "照片合成的延时视频"), ("photos", "导入照片序列")):
            button = QPushButton(title)
            button.setObjectName(f"newProjectMedia_{key}")
            button.setCheckable(True)
            button.setAutoDefault(False)
            self.video_type.addButton(button)
            video_row.addWidget(button)
            if key == "live_video":
                button.setChecked(True)
                self._live_video_option = button
            elif key == "photos":
                self._photos_option = button
        video_row.addStretch()
        layout.addWidget(self.video_options)
        self.video_options.hide()
        self.error = label()
        self.error.setProperty("warning", True)
        self.error.setWordWrap(True)
        self.error.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.error.hide()
        layout.addWidget(self.error)
        buttons = QDialogButtonBox()
        cancel = buttons.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        cancel.setAutoDefault(False)
        cancel.clicked.connect(self.reject)
        create = buttons.addButton("创建项目", QDialogButtonBox.ButtonRole.AcceptRole)
        create.setProperty("primary", True)
        create.setObjectName("createProject")
        create.setDefault(True)
        create.clicked.connect(self._validate)
        layout.addWidget(buttons)
        self.name.setFocus()
        self.name.selectAll()

    @staticmethod
    def _picker(title, name, callback):
        button = QPushButton(title)
        button.setObjectName(name)
        button.setAutoDefault(False)
        button.clicked.connect(callback)
        return button

    def _choose_save_folder(self):
        selected = QFileDialog.getExistingDirectory(
            self, "选择项目保存文件夹", self.folder.text() or self._last_save_folder)
        if selected:
            self.folder.setText(selected)

    def _media_start(self):
        first = next(iter(self._photos or self._projects or self._videos), "")
        return self._media_folder or (str(Path(first).parent) if first else "")

    def _choose_media_folder(self):
        selected = QFileDialog.getExistingDirectory(self, "选择素材文件夹", self._media_start())
        if selected:
            self.set_media([selected], folder=selected)

    def _choose_media_files(self):
        from studio_qt.modules.workflow_widgets import filter_for

        photos, videos = self._media_suffixes()
        filters = ";;".join((filter_for(photos | videos | {".pts"}, "照片、视频与 PTGui 工程"),
                            filter_for(photos, "照片"), filter_for(videos, "视频"),
                            filter_for({".pts"}, "PTGui 工程")))
        selected, _ = QFileDialog.getOpenFileNames(self, "选择初始素材", self._media_start(), filters)
        if selected:
            self.set_media(selected)

    @staticmethod
    def _media_suffixes():
        from meteor_screening_core import IMAGE_SUFFIXES
        from video_meteor_core import VIDEO_SUFFIXES

        return IMAGE_SUFFIXES, VIDEO_SUFFIXES

    def set_media(self, selection, *, folder=""):
        from meteor_screening_core import screening_sources_from_paths
        from studio_qt.modules.workflow_widgets import discover_paths

        photos, videos = self._media_suffixes()
        try:
            files = [Path(path) for path in discover_paths(selection, photos | videos | {".pts"})
                     if not Path(path).name.startswith("._")]
        except OSError as error:
            self._show_error(f"无法读取素材：{error}")
            return
        if selection and not files:
            self._show_error("所选位置没有可导入的照片、视频或 PTGui 工程。")
            return
        photo_files = [path for path in files if path.suffix.lower() in photos]
        self._photos = [str(path) for path in photo_files]
        self._photo_shots = [str(shot.path) for shot in screening_sources_from_paths(photo_files)]
        self._videos = [str(path) for path in files if path.suffix.lower() in videos]
        self._projects = [str(path) for path in files if path.suffix.lower() == ".pts"]
        self._media_folder = folder
        if selection and self.name.text().strip() == DEFAULT_PROJECT_NAME:
            self.name.setText(Path(folder).name if folder else Path(selection[0]).stem)
        display = folder or (str(files[0]) if len(files) == 1 else f"已选择 {len(files)} 个素材文件" if files else "")
        self.media.setText(display)
        self.media.setToolTip("\n".join([str(path) for path in files[:5]]))
        self._clear_media.setVisible(bool(files))
        self._photos_option.setVisible(bool(self._photos))
        self.video_options.setVisible(bool(self._videos))
        self._live_video_option.setChecked(True)
        self.error.hide()
        if self.isVisible():
            self.adjustSize()

    def _route_media(self):
        if self._videos and not self._photos_option.isChecked():
            return self.video_type.checkedButton().objectName().removeprefix("newProjectMedia_"), self._videos
        if self._projects and not self._videos:
            return "alignment", self._projects
        if self._photos:
            if len(self._photo_shots) >= 3:
                return "screening", [self._media_folder] if self._media_folder else self._photos
            return "darkroom", self._photo_shots
        return "screening", []

    def _validate(self):
        from studio_qt.project_state import PROJECT_SUFFIX

        name, folder = (field.text().strip() for field in (self.name, self.folder))
        normalized = (name[:-len(PROJECT_SUFFIX)] if name.lower().endswith(PROJECT_SUFFIX) else name).strip()
        target, media = self._route_media()
        if not normalized or normalized.endswith(".") or any(char in normalized for char in '<>:"/\\|?*'):
            message = "请输入有效的项目名称。"
        elif folder and not Path(folder).expanduser().is_dir():
            message = "请选择有效的项目保存文件夹。"
        elif folder and (Path(folder).expanduser() / f"{normalized}{PROJECT_SUFFIX}").exists():
            message = "同一文件夹内已有同名项目，请改用其他名称。"
        elif target == "alignment" and len(media) > 1:
            message = "请只选择一个 PTGui 工程。"
        else:
            self.values = normalized, target, folder, media
            self.accept()
            return
        self._show_error(message)

    def _show_error(self, message):
        self.error.setText(message)
        self.error.show()
