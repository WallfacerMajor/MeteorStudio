"""Single-window MeteorStudio Qt workbench and module coordination."""
from __future__ import annotations

import os
import sys
import traceback
from dataclasses import dataclass, fields, replace
from datetime import datetime
from pathlib import Path
from time import monotonic

from PySide6.QtCore import QEvent, QPoint, QSettings, QStandardPaths, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QAction, QIcon, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QAbstractSpinBox, QApplication, QButtonGroup, QComboBox,
                               QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
                               QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QProgressBar,
                               QPushButton, QSizePolicy, QSlider, QStackedWidget, QStatusBar, QTextEdit,
                               QToolButton, QVBoxLayout, QWidget)

from runtime_log import append_runtime_log, runtime_log_text
from software_registry import SoftwareRegistry
from studio_qt.asset_annotations import has_annotation, normalize_annotation, project_annotations
from studio_qt.dialogs.export_dialog import ExportDialog
from studio_qt.jobs import Job, JobSignals
from studio_qt.modules.home_module import TOOLS, ElidedLabel, HomeModule
from studio_qt.photo_workflow import (BASE_STEP, COMPOSE_STEP, PHOTO_WORKFLOW, SCREENING_STEP,
                                     PhotoWorkflowBar, photo_workflow_state, workflow_signature)
from studio_qt.project_state import (MODULES, PROJECT_FILTER, PROJECT_SUFFIX, default_autosave_path,
                                     is_recovery_path, prepare_project, project_file_revision, project_metadata,
                                     project_summary, project_thumbnail, read_project,
                                     read_project_header, read_project_with_revision, read_recovery_summary,
                                     recovery_paths, source_paths)
from studio_qt.recovery_writer import RecoveryRequest, RecoveryWriter
from studio_qt.shortcuts import home_shortcut, shortcut_text
from studio_qt.state_snapshot import SnapshotDict, freeze, thaw
from studio_qt.theme import apply_theme
from studio_qt.widgets.filmstrip import Filmstrip
from studio_qt.widgets.history_panel import HistoryWindow
from studio_qt.widgets.project_open_progress import ProjectOpenProgress
from studio_qt.widgets.project_tabs import ProjectTab, ProjectTabBar
from studio_qt.widgets.workspace_panels import (BottomPanel, CollapsedBottomPanel, LayoutButton, RuntimeLogRail,
                                                WorkspacePanels, panel_hint)


_MODULE_HINTS = {"home": "", "screening": "可以导入连续照片", "alignment": "导入待对齐的照片或 PTGui 工程",
                 "composite": "等待导入流星照片", "darkroom": "导入要处理的照片",
                 "live_video": "", "timelapse_video": ""}
_OPEN_PROJECT_FILTER = f"MeteorStudio 项目和实拍区间项目 (*{PROJECT_SUFFIX} *.json);;{PROJECT_FILTER};;实拍视频区间项目 (*.json)"
_VIDEO_MODULES = ("live_video", "timelapse_video")
_LIVE_EXPORT_KINDS = ("retime", "collection", "live_same")
_VIDEO_EXPORT_LABELS = {"retime": "整体变速视频", "collection": "片段合集", "live_same": "流星同屏",
                        "same": "延时流星同屏", "dynamic": "延时动态视频"}
_TOOL_NAMES = {key: title for _, tools in TOOLS for key, title, _ in tools}
_APPLICATION_ICON = Path(__file__).with_name("assets") / "meteorstudio.png"


def _apply_application_icon(app):
    if not app.property("meteorStudioApplicationIcon"):
        app.setWindowIcon(QIcon(str(_APPLICATION_ICON)))
        app.setProperty("meteorStudioApplicationIcon", True)
    return app.windowIcon()


def _make_workspace(key, window):
    if key == "screening":
        from studio_qt.modules.screening_module import ScreeningModule

        return ScreeningModule(window)
    if key == "alignment":
        from studio_qt.modules.alignment_module import AlignmentModule

        return AlignmentModule(window)
    if key == "composite":
        from studio_qt.modules.composite_module import CompositeModule

        return CompositeModule(window)
    if key == "darkroom":
        from studio_qt.modules.darkroom_module import DarkroomModule

        return DarkroomModule(window)
    if key == "live_video":
        from studio_qt.modules.live_video_module import LiveVideoModule

        return LiveVideoModule(window)
    from studio_qt.modules.timelapse_video_module import TimelapseVideoModule

    return TimelapseVideoModule(window)


class Workspaces(dict):
    """Explicit lookup opens a page. Iteration and get only see opened pages."""

    def __init__(self, window):
        super().__init__()
        self.window = window

    def __missing__(self, key):
        if key not in MODULES:
            raise KeyError(key)
        return self.window._open_workspace(key)


class BrandIcon(QWidget):
    def __init__(self, icon):
        super().__init__()
        self.setObjectName("workbenchAppIcon")
        self.setFixedSize(24, 24)
        self._icon = icon

    def paintEvent(self, event):
        painter = QPainter(self)
        self._icon.paint(painter, self.rect())


class MainWindow(QMainWindow):
    _recovery_written = Signal(object, object, object)

    def __init__(self, *, autosave_path=None, settings=None, restore_autosave=True, registry=None, start_on_home=True,
                 workbench=None, home_only=False):
        super().__init__(workbench.project_pages if workbench is not None else None)
        self.workbench = workbench
        self._home_only = home_only
        if workbench is not None:
            self.setWindowFlags(Qt.WindowType.Widget)
        self._show_history_on_activate = False
        self._show_export_on_activate = False
        self.setAcceptDrops(True)
        self.setObjectName("meteorStudioWorkbench")
        self.setWindowTitle("星野工具箱 · MeteorStudio")
        self.setMinimumSize(700, 446)
        self.resize(1280, 800)
        app = QApplication.instance()
        self.setWindowIcon(_apply_application_icon(app))
        if app.property("meteorStudioTheme") is None:
            apply_theme(app)
            app.setProperty("meteorStudioTheme", True)
        self.autosave_path = Path(autosave_path) if autosave_path is not None else default_autosave_path()
        if settings is None:
            settings_path = os.environ.get("METEOR_QT_SETTINGS")
            settings = (QSettings(settings_path, QSettings.Format.IniFormat) if settings_path else
                        QSettings("MeteorStudio", "WorkbenchQt"))
        self.settings = settings
        isolated_software = os.environ.get("METEOR_QT_SETTINGS")
        self.registry = registry if registry is not None else SoftwareRegistry(
            Path(isolated_software).with_suffix(".software.json") if isolated_software else None)
        self.project_path: Path | None = None
        self.project_name = "未命名项目"
        self.export_preferences = {}
        self.asset_annotations = SnapshotDict()
        self.photo_workflow = None
        self.dirty = False
        self.current_module = "screening"
        self._active_workspace = "screening"
        self._thumbnail = ""
        self._recent_metadata = {}
        self.recovery_state = None
        self._pending_recovery_path = None
        self._current_recovery_path = None
        self._history_transaction = False
        self._history_replaying = False
        from studio_qt.history import History

        self.history = History(self)
        self._loading = True
        self._image_info = {}
        self._module_status = {}
        self._module_tasks = {}
        self._export_dialog = None
        self._settings_dialog = None
        self.modules = Workspaces(self)
        self._unopened_states = {}
        self._project_generation = 0
        self._project_revision = 0
        self._formal_save_error = False
        self._recovery_writer = RecoveryWriter(self._recovery_written.emit)
        self._recovery_written.connect(self._finish_recovery, Qt.ConnectionType.QueuedConnection)
        self._workspace_panels = {}
        self._panel_states = {}
        self._panel_snapshots = {}
        self._workflow_small_filmstrip = {}
        self._log_open = False
        self._log_width = self.settings.value("runtimeLogWidth", 310, type=int)
        self._workbench_shortcuts = []
        self._video_layout_ready = {}
        self._panel_drag = None
        self._autosave = QTimer(self)
        self._autosave.setInterval(750)
        self._autosave.setSingleShot(True)
        self._autosave.timeout.connect(self._write_recovery)
        self._build()
        self.history.changed.connect(self.refresh_actions)
        self.history.cleared.connect(self._clear_module_history)
        self._install_shortcuts()
        app.installEventFilter(self)
        self._loading = False
        if restore_autosave:
            self._find_pending_draft()
        if home_only or workbench is None:
            self.set_module("home" if home_only or start_on_home else self.current_module)

    def __getattr__(self, key):
        if key in MODULES and "modules" in self.__dict__:
            return self.modules[key]
        raise AttributeError(key)

    def _find_pending_draft(self):
        self.recovery_state = None
        self._pending_recovery_path = None
        try:
            candidates = recovery_paths(self.autosave_path)
        except OSError as error:
            self.show_error(f"无法查找自动恢复记录：{error}", traceback.format_exc())
            return
        active_drafts = (self.workbench.active_drafts() if self.workbench is not None else {self._current_recovery_path})
        for candidate in candidates:
            if candidate in active_drafts:
                continue
            try:
                stat = candidate.stat()
                if not stat.st_size:
                    continue
                state = read_recovery_summary(candidate)
                if state is None:
                    continue
                meta = state.setdefault("project_meta", {})
                if not meta.get("saved_at"):
                    meta["saved_at"] = datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat()
            except FileNotFoundError:
                continue
            except (ValueError, OSError, KeyError, TypeError) as error:
                self.show_error(f"无法读取自动恢复记录：{error}", traceback.format_exc())
                continue
            self._pending_recovery_path = candidate
            self.recovery_state = state
            return

    def _build(self):
        self.root = QWidget(self)
        root = QVBoxLayout(self.root)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.setCentralWidget(self.root)
        top = QFrame()
        top.setObjectName("workbenchTop")
        top.setFixedHeight(48)
        header = QHBoxLayout(top)
        header.setContentsMargins(13, 0, 12, 0)
        header.setSpacing(8)
        self._top_frame, self._top_layout = top, header
        left = QHBoxLayout()
        self._top_left = left
        left.setSpacing(7)
        self._brand_icon = BrandIcon(self.windowIcon())
        left.addWidget(self._brand_icon)
        brand = QLabel("星野工具箱")
        self._brand_text = brand
        brand.setObjectName("workbenchBrand")
        left.addWidget(brand)
        self.home_button = QToolButton()
        self.home_button.setObjectName("homeButton")
        self.home_button.setText("主页")
        self.home_button.setFixedWidth(46)
        self.home_button.setCheckable(self.workbench is None)
        self.home_button.setToolTip(shortcut_text(f"返回主页（{home_shortcut()}）"))
        self.home_button.clicked.connect(lambda: self.set_module("home"))
        left.addWidget(self.home_button)
        self.project_button = QToolButton()
        self.project_button.setObjectName("fileMenuButton")
        self.project_button.setText("文件")
        self.project_button.setFixedWidth(55)
        self.project_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.project_menu = QMenu(self.project_button)
        self.project_menu.aboutToShow.connect(self._populate_project_menu)
        self.project_button.setMenu(self.project_menu)
        left.addWidget(self.project_button)
        self._build_view_menu(left)
        if self.workbench is not None:
            self.workflow_button = QToolButton()
            self.workflow_button.setObjectName("projectWorkflowMenu")
            self.workflow_button.setText("工作区")
            self.workflow_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
            workflow_menu = QMenu(self.workflow_button)
            for key, caption in MODULES.items():
                action = workflow_menu.addAction(caption)
                action.setObjectName(f"navigate_{key}")
                action.triggered.connect(lambda checked=False, workspace=key: self.set_module(workspace))
            self.workflow_button.setMenu(workflow_menu)
            left.addWidget(self.workflow_button)
        self.project_caption = ElidedLabel("")
        self.project_caption.setObjectName("projectCaption")
        self.project_caption.setProperty("muted", True)
        self.project_caption.setMinimumWidth(65)
        self.project_caption.setMaximumWidth(136)
        left.addWidget(self.project_caption, 1)
        left.addStretch()
        header.addLayout(left, 1)
        module_bar = QFrame()
        module_bar.setObjectName("moduleBar")
        module_layout = QHBoxLayout(module_bar)
        module_layout.setContentsMargins(3, 2, 3, 2)
        module_layout.setSpacing(2)
        self.module_buttons = QButtonGroup(self)
        self.tabs = {}
        for key, label in MODULES.items():
            tab = QToolButton()
            tab.setText(label)
            tab.setFixedWidth(tab.fontMetrics().horizontalAdvance(label) + 26)
            tab.setProperty("moduleTab", True)
            tab.setObjectName(f"module_{key}")
            tab.setCheckable(True)
            tab.clicked.connect(lambda checked=False, key=key: self.set_module(key))
            self.module_buttons.addButton(tab)
            module_layout.addWidget(tab)
            self.tabs[key] = tab
        if self.workbench is None:
            header.addWidget(module_bar, 0, Qt.AlignmentFlag.AlignCenter)
        else:
            module_bar.setParent(top)
            module_bar.hide()
            self.project_tab_slot = QWidget(top)
            self.project_tab_slot.setMinimumWidth(92)
            tabs_layout = QHBoxLayout(self.project_tab_slot)
            tabs_layout.setContentsMargins(0, 0, 0, 0)
            tabs_layout.setSpacing(0)
            header.addWidget(self.project_tab_slot, 3)
        right = QHBoxLayout()
        self._top_right = right
        right.setSpacing(6)
        right.addStretch()
        self.undo_button = QPushButton("撤销")
        self.undo_button.setObjectName("undoButton")
        self.undo_button.clicked.connect(lambda: self._use_module("undo"))
        self.redo_button = QPushButton("重做")
        self.redo_button.setObjectName("redoButton")
        self.history_button = QPushButton("操作历史")
        self.history_button.setObjectName("openOperationHistory")
        self.history_button.setCheckable(True)
        self.history_button.setToolTip(shortcut_text("展开或收起操作历史（Ctrl+Alt+H）"))
        self.history_button.clicked.connect(self.toggle_history)
        self.redo_button.clicked.connect(lambda: self._use_module("redo"))
        self.save_button = QPushButton("保存")
        self.save_button.setObjectName("saveProjectButton")
        self.save_button.setToolTip(shortcut_text("保存项目（Ctrl+S）"))
        self.save_button.clicked.connect(lambda: self.save_project())
        self.export_button = QPushButton("导出…")
        self.export_button.setObjectName("exportButton")
        self.export_button.setProperty("primary", True)
        self.export_button.clicked.connect(self.open_export)
        self.video_export_menu = QMenu(self.export_button)
        self.video_export_menu.setObjectName("videoExportMenu")
        settings = QPushButton("设置")
        settings.setObjectName("openSettings")
        settings.setAccessibleName("功能与组件")
        settings.setToolTip("查看功能与组件")
        settings.clicked.connect(self.open_settings)
        help_button = QPushButton("帮助")
        help_button.setObjectName("openWorkspaceHelp")
        help_button.setToolTip("查看工作区帮助与快捷键（F1）")
        help_button.clicked.connect(self.open_help)
        self._secondary_top_actions = (settings, help_button)
        self._compact_width = False
        self._header_mode = None
        self._editing_buttons = (self.save_button, self.undo_button, self.redo_button, self.history_button,
                                 self.export_button)
        for button in self._editing_buttons:
            right.addWidget(button)
        self._layout_buttons = {side: LayoutButton(side) for side in ("left", "right", "bottom")}
        for side, button in self._layout_buttons.items():
            button.clicked.connect(lambda checked=False, side=side: self.toggle_panel(side))
            right.addWidget(button)
        for button in self._secondary_top_actions:
            right.addWidget(button)
        header.addLayout(right, 1)
        root.addWidget(top)
        self.photo_workflow_bar = PhotoWorkflowBar(self.root)
        self.photo_workflow_bar.stepRequested.connect(self._show_photo_workflow_step)
        self.photo_workflow_bar.baseKindChanged.connect(self._change_workflow_base_kind)
        self.photo_workflow_bar.advanceRequested.connect(self._advance_photo_workflow)
        root.addWidget(self.photo_workflow_bar)

        self.pages = QStackedWidget()
        self.pages.setObjectName("modulePages")
        self.pages.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        work_area = QWidget()
        row = QHBoxLayout(work_area)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        self.log_rail = RuntimeLogRail(work_area, self.toggle_log, self._set_log_width)
        self.log_panel = self.log_rail.panel
        self.log_text = self.log_rail.text
        row.addWidget(self.log_rail)
        row.addWidget(self.pages, 1)
        root.addWidget(work_area, 1)
        self.filmstrip = Filmstrip(self, docked=True)
        self.filmstrip.set_annotations(self.asset_annotations, refresh=False)
        self.filmstrip.pathSelected.connect(self._select_filmstrip_photo)
        self.filmstrip.selectionChanged.connect(self._filmstrip_selection_changed)
        self.filmstrip.allSelected.connect(lambda paths: self._filmstrip_selection_changed(paths, keep_focus=True))
        self.filmstrip.annotationRequested.connect(self._set_filmstrip_annotations)
        self.filmstrip.contextRequested.connect(self._open_filmstrip_menu)
        self.history_window = HistoryWindow(self)
        self.history_panel = self.history_window.panel
        self._history_positioned = False
        self.bottom_panel = BottomPanel(self.filmstrip, self)
        self.collapsed_bottom_panel = CollapsedBottomPanel(self.filmstrip, self)
        root.addWidget(self.bottom_panel)
        root.addWidget(self.collapsed_bottom_panel)
        self._status = QStatusBar(self)
        self._status.setFixedHeight(26)
        self._status.setSizeGripEnabled(False)
        self.setStatusBar(self._status)
        status_inset = QWidget()
        status_inset.setFixedWidth(3)
        self._status.addWidget(status_inset)
        self._status_text = QLabel("可以导入连续照片")
        self._status_text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._status_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._status_text.setTextFormat(Qt.TextFormat.PlainText)
        self._status.addWidget(self._status_text, 1)
        self._progress = QProgressBar()
        self._progress.setFixedSize(95, 6)
        self._progress.setTextVisible(False)
        self._status.addWidget(self._progress)
        self._progress.hide()
        self._progress_time = QLabel()
        self._progress_time.setProperty("muted", True)
        self._status.addWidget(self._progress_time)
        self._progress_time.hide()
        self._progress_cancel = QPushButton("取消操作")
        self._progress_cancel.setObjectName("cancelStatusOperation")
        self._progress_cancel.setStyleSheet("QPushButton#cancelStatusOperation { min-height:16px; padding:0 7px; }")
        self._progress_cancel.setFixedHeight(22)
        self._progress_cancel.clicked.connect(self._cancel_status_operation)
        self._status.addWidget(self._progress_cancel)
        self._progress_cancel.hide()
        self._progress_clock = QTimer(self)
        self._progress_clock.setInterval(250)
        self._progress_clock.timeout.connect(self._update_progress_time)
        self._metadata = QLabel("")
        self._metadata.setProperty("muted", True)
        self._status.addPermanentWidget(self._metadata)
        self._metadata.hide()
        self._save_status = QLabel("")
        self._save_status.setProperty("muted", True)
        self._save_status.setMinimumWidth(69)
        self._status.addPermanentWidget(self._save_status)
        self._missing_status = QLabel()
        self._missing_status.setProperty("warning", True)
        self._status.addPermanentWidget(self._missing_status)
        self._missing_status.hide()
        save_inset = QWidget()
        save_inset.setFixedWidth(5)
        self._status.addPermanentWidget(save_inset)

        if self.workbench is None or self._home_only:
            self.home = HomeModule(self)
            self.pages.addWidget(self.home)
        else:
            self.home = self.workbench.home_page.home
        self._update_project_caption()

    def _open_workspace(self, key):
        loading = self._loading
        self._loading = True
        try:
            widget = _make_workspace(key, self)
            self.modules[key] = widget
            self.pages.addWidget(widget)
            widget.canvas.zoomChanged.connect(lambda zoom: self._zoom_changed(widget, zoom))
            if key == "screening":
                sides = WorkspacePanels(widget, self, key, widget.left_panel, widget.right_panel, right_width=280)
            elif key == "composite":
                sides = WorkspacePanels(widget, self, key, widget.toolbar, widget.inspector, right_width=300)
            else:
                left = getattr(widget, "canvas_tools", None)
                if left is None:
                    left = self._build_canvas_tools(widget)
                    sides = WorkspacePanels(widget, self, key, left, widget.inspector_shell,
                                            left_width=48, left_limits=(44, 84))
                else:
                    sides = WorkspacePanels(widget, self, key, left, widget.inspector_shell,
                                            left_width=96, left_limits=(84, 160))
            self._workspace_panels[key] = sides
            self._panel_states[key] = self._restore_panel_layout(key, sides.defaults)
            if key in self._unopened_states:
                widget.load_state(self._available_selection(key, thaw(self._unopened_states[key])))
                del self._unopened_states[key]
            return widget
        except Exception:
            if key in self.modules:
                self.pages.removeWidget(self.modules.pop(key))
                shutdown = getattr(widget, "shutdown", None)
                if shutdown is not None:
                    shutdown()
                widget.deleteLater()
            self._workspace_panels.pop(key, None)
            self._panel_states.pop(key, None)
            raise
        finally:
            self._loading = loading

    @staticmethod
    def _build_canvas_tools(module):
        tools = QFrame(module)
        tools.setObjectName("workspaceCanvasTools")
        tools.setProperty("panel", True)
        column = QVBoxLayout(tools)
        column.setContentsMargins(4, 5, 4, 4)
        column.setSpacing(4)
        for text, caption, action in (("适应", "适合窗口", module.canvas.fit),
                                       ("1:1", "查看原始尺寸", module.canvas.actual_size)):
            tool = QToolButton(tools)
            tool.setText(text)
            tool.setAccessibleName(caption)
            tool.setToolTip(caption)
            tool.clicked.connect(action)
            column.addWidget(tool)
        column.addStretch()
        module.layout().insertWidget(0, tools)
        return tools

    def _build_view_menu(self, layout):
        self.view_button = QToolButton()
        self.view_button.setObjectName("viewMenuButton")
        self.view_button.setText("视图")
        self.view_button.setFixedWidth(55)
        self.view_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.view_menu = QMenu(self.view_button)
        self._view_actions = {}
        for key, label, shortcut, callback in (
            ("left", "左侧功能区", "Ctrl+B", lambda: self.toggle_panel("left")),
            ("right", "右侧参数栏", "Ctrl+Alt+B", lambda: self.toggle_panel("right")),
            ("bottom", "底部胶片带", "Ctrl+J", lambda: self.toggle_panel("bottom")),
            ("history", "操作历史", "Ctrl+Alt+H", self.toggle_history),
            ("log", "左侧运行日志", "Ctrl+L", self.toggle_log),
            ("", "", "", None),
            ("sides", "收起/恢复两侧面板", "Tab", lambda: self._toggle_panel_group("sides")),
            ("zen", "沉浸全画布模式", "Shift+Tab", lambda: self._toggle_panel_group("zen")),
            ("", "", "", None),
            ("reset", "重置当前工作区布局", "", self._reset_panel_layout),
        ):
            if not key:
                self.view_menu.addSeparator()
                continue
            action = self.view_menu.addAction(f"{label}\t{shortcut_text(shortcut)}" if shortcut else label)
            action.setObjectName(f"view{key.title()}Action")
            action.setCheckable(key in ("left", "right", "bottom", "history", "log", "zen"))
            action.triggered.connect(lambda checked=False, call=callback: call())
            self._view_actions[key] = action
        self.view_button.setMenu(self.view_menu)
        layout.addWidget(self.view_button)

    def _install_shortcuts(self):
        home_bindings = (("Ctrl+O", self.choose_project), ("Ctrl+L", self.toggle_log), ("F1", self.open_help))
        project_bindings = (
                    ("Ctrl+S", self.save_project), ("Ctrl+Shift+S", self.save_project_as),
                    (home_shortcut(), lambda: self.set_module("home")), ("Ctrl+I", self.choose_import),
                    ("Ctrl+W", self.close_project),
                    ("Ctrl+Shift+E", self.open_export),
                    ("Ctrl+Alt+H", self.toggle_history),
                    ("Ctrl+B", lambda: self.toggle_panel("left")), ("F7", lambda: self.toggle_panel("left")),
                    ("Ctrl+Alt+B", lambda: self.toggle_panel("right")), ("F8", lambda: self.toggle_panel("right")),
                    ("Ctrl+J", lambda: self.toggle_panel("bottom")), ("F6", lambda: self.toggle_panel("bottom")),
                    ("Ctrl+0", lambda: self._use_canvas("fit")),
                    ("Ctrl+1", lambda: self._canvas_number_shortcut(1)),
                    ("Ctrl+2", lambda: self._canvas_number_shortcut(2)),
                    ("Ctrl+3", lambda: self._canvas_number_shortcut(3)),
                    ("Ctrl+4", lambda: self._canvas_number_shortcut(4)),
                    ("Ctrl+Z", lambda: self._use_module("undo")),
                    ("Ctrl+Shift+Z", lambda: self._use_module("redo")),
                    ("Ctrl+Y", lambda: self._use_module("redo")))
        for shortcut, function in (*home_bindings, *(() if self._home_only else project_bindings)):
            action = QAction(self)
            action.setShortcut(QKeySequence(shortcut))
            action.setProperty("projectOnly", (shortcut, function) not in home_bindings)
            if self.workbench is not None:
                action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
                action.setEnabled(self.workbench.current_page is self)
            action.triggered.connect(lambda checked=False, call=function: call())
            self.addAction(action)
            self._workbench_shortcuts.append(action)
            if shortcut in ("Ctrl+Alt+H", "Ctrl+L", "Ctrl+Z", "Ctrl+Shift+Z", "Ctrl+Y"):
                self.history_window.addAction(action)

    def eventFilter(self, watched, event):
        if event.type() not in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress, QEvent.Type.KeyRelease,
                                QEvent.Type.Show, QEvent.Type.Hide, QEvent.Type.WindowDeactivate):
            return False
        if self.workbench is not None and self.workbench.current_project is not self:
            return False
        if event.type() in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress) and isinstance(watched, QWidget):
            if QWidget.window(watched) is self.window() and self.filmstrip.handle_annotation_key(event):
                return True
            if (self.current_module == "live_video" and QWidget.window(watched) is self.window() and
                    (watched is self or self.isAncestorOf(watched)) and
                    event.matches(QKeySequence.StandardKey.SelectAll)):
                edit_controls = (QLineEdit, QPlainTextEdit, QTextEdit, QComboBox, QAbstractSpinBox)
                focus = QApplication.focusWidget()
                live = self.modules.get("live_video")
                if (not isinstance(watched, edit_controls) and not isinstance(focus, edit_controls) and
                        live is not None and not live.has_modal_scan() and live._manual_track_target is None):
                    if event.type() == QEvent.Type.KeyPress and not event.isAutoRepeat():
                        self.filmstrip.select_all_visible()
                    event.accept()
                    return True
        if watched is self.history_window and event.type() in (QEvent.Type.Show, QEvent.Type.Hide):
            self._sync_history_action(event.type() == QEvent.Type.Show)
        if event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) and isinstance(watched, QWidget):
            if QWidget.window(watched) is not self.window() or (watched is not self and not self.isAncestorOf(watched)):
                return False
            focus = QApplication.focusWidget()
            text_input = (QLineEdit, QPlainTextEdit, QTextEdit)
            if isinstance(watched, text_input) or isinstance(focus, text_input):
                return False
            if isinstance(watched, (QComboBox, QAbstractSpinBox)) and event.type() == QEvent.Type.KeyPress:
                return False
            if isinstance(watched, QSlider) and event.key() in (
                    Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down,
                    Qt.Key.Key_PageUp, Qt.Key.Key_PageDown, Qt.Key.Key_Home, Qt.Key.Key_End):
                return False
            if (self.current_module == "live_video" and
                    watched.objectName() in {"live_density_editor", "nonmeteorSpeedCurveGraph"} and
                    event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down,
                                    Qt.Key.Key_Escape, Qt.Key.Key_Delete, Qt.Key.Key_Backspace)):
                return False
            if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
                focus = QApplication.focusWidget() or watched
                while focus is not None and focus is not self:
                    if focus is self.filmstrip.view and self.filmstrip.multi_select:
                        return False
                    if isinstance(focus, QAbstractItemView) and focus is not self.filmstrip.view:
                        return False
                    focus = focus.parentWidget()
            current = self.modules.get(self.current_module)
            if current is not None:
                pressed = event.type() == QEvent.Type.KeyPress
                modifiers = event.modifiers()
                if (pressed and event.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab)
                        and modifiers in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier)):
                    control = focus or watched
                    while control is not None and control is not self:
                        if (isinstance(control, (QComboBox, QAbstractSpinBox))
                                or (isinstance(control, QAbstractItemView)
                                    and control.state() == QAbstractItemView.State.EditingState)):
                            return False
                        control = control.parentWidget()
                    if not event.isAutoRepeat():
                        group = "zen" if event.key() == Qt.Key.Key_Backtab or modifiers else "sides"
                        self._toggle_panel_group(group)
                    return True
                if pressed and current.handle_key(event):
                    return True
                if pressed and event.modifiers() == Qt.KeyboardModifier.NoModifier:
                    if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
                        self.filmstrip.move_selection(-1 if event.key() == Qt.Key.Key_Left else 1)
                        return True
                if current.canvas.handle_key(event, pressed):
                    return True
        if event.type() == QEvent.Type.WindowDeactivate and watched is self.window():
            current = self.modules.get(self.current_module)
            if current is not None:
                self._release_canvas_keys(current.canvas)
        return False

    def activate_project(self, active):
        for shortcut in self._workbench_shortcuts:
            shortcut.setEnabled(active and (self.current_module != "home" or not shortcut.property("projectOnly")))
        if active:
            if self._show_history_on_activate and self.history_window.isHidden():
                self.toggle_history()
            if self._show_export_on_activate and self._export_dialog is not None:
                self._export_dialog.show()
            return
        current = self.modules.get(self.current_module)
        if current is not None:
            self._release_canvas_keys(current.canvas)
        self._show_history_on_activate = self.history_window.isVisible()
        self.history_window.hide()
        self._show_export_on_activate = bool(self._export_dialog and self._export_dialog.isVisible())
        if self._export_dialog is not None:
            self._export_dialog.hide()
        for dialog in (getattr(self, "_help_dialog", None), self._settings_dialog):
            if dialog is not None:
                dialog.hide()

    @staticmethod
    def _release_canvas_keys(canvas):
        from PySide6.QtGui import QKeyEvent
        canvas.cancel_gesture()
        for key in (Qt.Key.Key_H, Qt.Key.Key_Backslash, Qt.Key.Key_Space, Qt.Key.Key_Alt):
            canvas.handle_key(QKeyEvent(QEvent.Type.KeyRelease, key, Qt.KeyboardModifier.NoModifier), False)

    def _use_module(self, method):
        if method in ("undo", "redo"):
            self._step_history(method == "redo")
            return
        current = self.modules.get(self.current_module)
        if current is not None:
            getattr(current, method)()
            self.refresh_actions()

    def _use_canvas(self, method):
        current = self.modules.get(self.current_module)
        if current is not None:
            getattr(current.canvas, method)()

    def _canvas_number_shortcut(self, number):
        if self.current_module == "composite":
            focus = QApplication.focusWidget()
            if not isinstance(focus, (QLineEdit, QPlainTextEdit, QTextEdit, QAbstractSpinBox)):
                self.modules["composite"].set_canvas_view_number(number)
        elif number == 1:
            self._use_canvas("actual_size")

    def open_help(self):
        from studio_qt.dialogs.workspace_help import WorkspaceHelpDialog

        dialog = getattr(self, "_help_dialog", None)
        if dialog is None:
            dialog = self._help_dialog = WorkspaceHelpDialog(self)
        dialog.choose_workspace(self.current_module)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _select_filmstrip_photo(self, path):
        module = self.modules.get(self.current_module)
        if self.current_module == "screening":
            module.select_photo(path, selection_source="filmstrip")
        elif self.current_module == "live_video":
            module.select_photo(path, candidate_number=self.filmstrip.matched_candidate_number(path))
        elif module is not None:
            module.select_photo(path)

    def _filmstrip_selection_changed(self, paths, *, keep_focus=False):
        if self.current_module == "live_video":
            self.modules["live_video"].set_filmstrip_selection(paths, keep_focus=keep_focus)
            self.update_export_action()

    def _open_filmstrip_menu(self, path, position):
        module = self.modules.get(self.current_module)
        menu = getattr(module, "filmstrip_menu", None)
        if menu is not None:
            menu(path, position)

    @staticmethod
    def _drop_paths(event):
        return [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]

    def dragEnterEvent(self, event):
        paths = self._drop_paths(event)
        if paths and (self.current_module != "home" or self._project_drop(paths)):
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = self._drop_paths(event)
        if not paths or (self.current_module == "home" and not self._project_drop(paths)):
            return
        self.route_import(paths)
        event.acceptProposedAction()

    def set_module(self, key):
        if key not in _MODULE_HINTS or self._modal_scan_running():
            return
        is_home = key == "home"
        if self.workbench is not None:
            if is_home and not self._home_only:
                self.workbench.show_home()
                return
            if self._home_only and not is_home:
                return
        module = self.home if is_home else self.modules[key]
        previous = self.modules.get(self.current_module)
        if previous is not None and key != self.current_module:
            self._release_canvas_keys(previous.canvas)
            if self._export_dialog is not None:
                if self._export_dialog.running:
                    self._export_dialog.hide()
                else:
                    self._retire_export_dialog()
        self.current_module = key
        self._render_module_status()
        self.home_button.setChecked(is_home)
        if is_home:
            checked = self.module_buttons.checkedButton()
            if checked is not None:
                self.module_buttons.setExclusive(False)
                checked.setChecked(False)
                self.module_buttons.setExclusive(True)
            self.home.refresh()
        else:
            self._active_workspace = key
            self.tabs[key].setChecked(True)
            if self.photo_workflow is not None:
                step = {"darkroom": BASE_STEP, "screening": SCREENING_STEP,
                        "alignment": COMPOSE_STEP, "composite": COMPOSE_STEP}.get(key)
                if step is not None:
                    self.photo_workflow["step"] = step
                if step == COMPOSE_STEP:
                    self.photo_workflow["compose_module"] = key
        self._apply_workspace_controls()
        self.pages.setCurrentWidget(module)
        self._adjust_workbench_layout()
        self._apply_panel_layout()
        self.history_panel.refresh()
        if not is_home:
            module.refresh_filmstrip()
        self.refresh_actions()
        self._refresh_metadata()
        self.remember_view()
        if self.workbench is not None and self.workbench.current_project is self:
            self.workbench._update_tabs()

    def _apply_workspace_controls(self):
        is_home = self.current_module == "home"
        for control in (*self._editing_buttons, *self._layout_buttons.values()):
            control.setVisible(not is_home)
        self._save_status.setVisible(not is_home)
        self._missing_status.setVisible(not is_home and bool(self._missing_status.text()))
        self.home_button.setVisible(not is_home)
        for action in self.view_menu.actions():
            action.setVisible(not is_home or action is self._view_actions["log"])
        if self.workbench is not None:
            self.workflow_button.setVisible(not is_home and self.photo_workflow is None)
        active = self.workbench is None or self.workbench.current_page is self
        for action in self._workbench_shortcuts:
            action.setEnabled(active and (not is_home or not action.property("projectOnly")))

    @staticmethod
    def _project_drop(paths):
        return (next((path for path in paths if Path(path).suffix.casefold() == PROJECT_SUFFIX), None) or
                (paths[0] if len(paths) == 1 and Path(paths[0]).suffix.casefold() == ".json" else None))

    def set_filmstrip(self, module, items, current_path=None, *, preserve_scroll=False, selection_keys=None):
        if getattr(self, "modules", {}).get(self.current_module) is module:
            self.filmstrip.set_workspace(self.current_module)
            self.filmstrip.set_edge_centering(self.current_module == "live_video")
            self.filmstrip.set_items(items, current_path, preserve_scroll=preserve_scroll, selection_keys=selection_keys,
                                     preserve_selection=(self.current_module == "screening"
                                                         and module._selection_source == "filmstrip"))

    def add_filmstrip_annotations(self, menu, path):
        if menu.actions():
            menu.addSeparator()
        self.filmstrip.add_annotation_actions(menu, path)

    def _set_filmstrip_annotation(self, key, changes):
        self._set_filmstrip_annotations((key,), changes)

    def _set_filmstrip_annotations(self, keys, changes):
        keys = tuple(dict.fromkeys(keys))
        before, after = {}, {}
        for key in keys:
            previous = normalize_annotation(self.asset_annotations.get(key))
            record = normalize_annotation({**previous, **changes})
            if record != previous:
                before[key], after[key] = previous, record
        if not after:
            return
        if len(keys) > 1:
            confirm = QMessageBox(QMessageBox.Icon.Question, "应用素材标签",
                                  f"已选 {len(keys)} 项，将修改 {len(after)} 项。", parent=self)
            apply = confirm.addButton("应用修改", QMessageBox.ButtonRole.AcceptRole)
            cancel = confirm.addButton("取消", QMessageBox.ButtonRole.RejectRole)
            confirm.setDefaultButton(cancel)
            confirm.setEscapeButton(cancel)
            confirm.exec()
            if confirm.clickedButton() is not apply:
                return

        def restore(values):
            for key, value in values.items():
                if has_annotation(value):
                    self.asset_annotations[key] = value
                else:
                    self.asset_annotations.pop(key, None)
            self.filmstrip.set_annotations(self.asset_annotations)

        restore(after)
        field = next(iter(changes)) if len(changes) == 1 else "label"
        label = {"rating": "修改素材星级", "flag": "修改素材旗标", "color": "修改颜色标记"}.get(field, "编辑素材标签")
        if len(keys) > 1:
            label += f" · {len(after)} 项"
        self.record_history(self.modules.get(self.current_module), label, before, after, restore)
        self.changed()

    def import_screening(self, items, base_path=None, base_size=None):
        if self._handoff("composite", self.composite.import_screening, items, base_path, base_size, source="screening"):
            self.show_status(f"已带入 {len(items)} 张保留照片和 {sum(len(item.get('tracks', ())) for item in items)} 条确认轨迹")

    def import_alignment(self, items, base_path=None, base_size=None):
        self._handoff("alignment", self.alignment.import_screening, items, base_path, base_size, source="screening")

    def import_composite(self, items, base_path=None, base_size=None):
        self._handoff("composite", self.composite.import_alignment, items, base_path, base_size, source="alignment")

    def import_darkroom_stack(self, paths):
        if self._handoff("darkroom", self.darkroom.import_stack, paths, label="带入暗房堆栈", source="screening"):
            self.show_status(f"已带入 {len(paths)} 张照片 · 均值降噪堆栈", module="darkroom")

    def import_darkroom(self, paths):
        if self._handoff("darkroom", self.darkroom.import_finished, paths, label="送合成成片到暗房", source="composite"):
            self.show_status(f"已载入合成成片 · {Path(self.darkroom.current).name}", module="darkroom")

    def set_composite_base(self, path):
        if self._handoff("composite", self.composite.set_clean_base, path, label="设为合成底图", source="darkroom"):
            self.show_status(f"已设为干净底图 · {Path(path).name}", module="composite")

    def _photo_workflow_base(self):
        workflow = self.photo_workflow
        if workflow is None:
            return None
        base = workflow["base"]
        path = base.get("developed_path")
        return base if path and base.get("kind") == workflow["base_kind"] and Path(path).is_file() else None

    def _refresh_photo_workflow(self):
        workflow = self.photo_workflow
        if workflow is None or self.current_module not in ("darkroom", "screening", "alignment", "composite"):
            self.photo_workflow_bar.apply(None)
            return
        base = self._photo_workflow_base()
        ready = busy = False
        if self.current_module == "darkroom" and "darkroom" in self.modules:
            ready = self.darkroom.can_workflow_base()
            busy = self.darkroom._handoff_running
        elif self.current_module == "screening" and "screening" in self.modules:
            ready = bool(base and self.screening.can_workflow_handoff(base))
            busy = self.screening._handoff_running
        self.photo_workflow_bar.apply(
            workflow, base_ready=bool(base), can_advance=ready, busy=busy,
            compose_ready=bool(base and workflow["linked_base_path"] == base["developed_path"]))

    def _show_photo_workflow_step(self, step):
        workflow = self.photo_workflow
        if workflow is None:
            return
        before = self.current_module
        if step == BASE_STEP:
            self.set_module("darkroom")
        elif base := self._photo_workflow_base():
            if step == SCREENING_STEP:
                self.set_module("screening")
            elif step == COMPOSE_STEP and workflow["linked_base_path"] == base["developed_path"]:
                self.set_module(workflow["compose_module"])
        if self.current_module != before and (self.project_path is not None or workflow["base"]):
            self.changed()
        self._refresh_photo_workflow()

    def _change_workflow_base_kind(self, kind):
        workflow = self.photo_workflow
        if workflow is not None and workflow["base_kind"] != kind:
            workflow["base_kind"] = kind
            self.changed()

    def _advance_photo_workflow(self):
        workflow = self.photo_workflow
        if workflow is None:
            return
        if workflow["step"] == BASE_STEP:
            self.darkroom.send_workflow_base(workflow["base_kind"], self._photo_workflow_base())
        elif workflow["step"] == SCREENING_STEP and (base := self._photo_workflow_base()):
            self.screening.handoff("photo_workflow", workflow_base=base)

    def accept_photo_workflow_base(self, base):
        workflow = self.photo_workflow
        if workflow is None or self.current_module != "darkroom" or workflow["base_kind"] != base["kind"]:
            return
        if workflow["base"] != base:
            workflow["base"] = base
            self.changed()
        self.set_module("screening")
        self.show_status("暗房精修底片已就绪 · 导入连续照片以筛选流星", module="screening")

    def import_workflow_screening(self, items, base):
        workflow = self.photo_workflow
        if workflow is None or self.current_module != "screening" or self._photo_workflow_base() != base:
            return
        signature = workflow_signature(base["developed_path"], items)
        if signature == workflow["screening_signature"]:
            self._show_photo_workflow_step(COMPOSE_STEP)
            return
        if workflow["screening_signature"] and QMessageBox.question(
                self, "重新带入对齐合成", "底片或保留的照片已变化。重新带入会更新对齐素材和现有合成，是否继续？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel) != QMessageBox.StandardButton.Yes:
            return
        key = "composite" if base["kind"] == "panorama" else "alignment"
        importer = (self.composite.import_workflow_panorama if key == "composite"
                    else self.alignment.import_workflow_screening)
        if self._handoff(key, importer, items, base, label="带入对齐合成", source="screening"):
            workflow["screening_signature"] = signature
            workflow["linked_base_path"] = base["developed_path"]
            self.changed()

    def import_workflow_aligned(self, items, base):
        active_base = self._photo_workflow_base()
        if (self.current_module != "alignment" or not active_base or
                active_base["developed_path"] != base.get("developed_path")):
            return False
        return self._handoff("composite", self.composite.import_workflow_aligned, items, base,
                             label="使用对齐结果合成", source="alignment")

    def work_cache(self):
        return self.autosave_path.parent / "workbench-cache"

    def photo_workflow_asset_directory(self):
        if self.project_path is not None:
            return self.project_path.with_suffix(".素材") / "暗房底片"
        return self.autosave_path.parent / "photo-workflow-bases"

    def _handoff(self, key, handler, *args, label=None, source):
        label = label or f"从{MODULES[source]}带入{MODULES[key]}"
        try:
            edited = self.record_module_edit(self.modules[key], label, lambda: handler(*args),
                                             source=source, target=key)
        except (OSError, ValueError) as error:
            self.show_error(f"无法带入{MODULES[key]}：{error}", traceback.format_exc())
            return False
        if edited is False:
            return False
        self.set_module(key)
        self.changed()
        return True

    def _status_module(self, module):
        if module is None:
            return self.current_module
        if isinstance(module, str):
            return module
        return next((key for key, widget in self.modules.items() if widget is module), None)

    def _set_module_status(self, text, progress, module):
        module = self._status_module(module)
        if module not in _MODULE_HINTS:
            return
        if progress is not None:
            previous = self._module_status.get(module, ("", None))[1]
            progress = (*progress, previous[2] if previous else monotonic(), None, "")
        self._module_status[module] = text, progress
        if module == self.current_module:
            self._render_module_status()

    def _visible_progress(self):
        tasks = self._module_tasks.get(self.current_module, {})
        if tasks:
            return tasks.get("导出") or next(reversed(tasks.values()))
        return self._module_status.get(self.current_module, (_MODULE_HINTS[self.current_module], None))

    def _render_module_status(self):
        text, progress = self._visible_progress()
        self._status_text.setText(text)
        self._status_text.setToolTip(text)
        self._progress.setVisible(progress is not None)
        self._progress_time.setVisible(progress is not None)
        if progress is None:
            self._progress_cancel.hide()
            self._progress_clock.stop()
        else:
            value, maximum, _, cancel, phase = progress
            self._progress.setRange(0, maximum)
            self._progress.setValue(value)
            self._progress_cancel.setVisible(bool(cancel or self._implicit_cancel()))
            self._progress_cancel.setEnabled(not text.startswith("正在取消"))
            self._update_progress_time()
            if not self._progress_clock.isActive():
                self._progress_clock.start()

    def _implicit_cancel(self):
        module = self.modules.get(self.current_module)
        return getattr(module, "cancel_operation", None) or getattr(module, "cancel_analysis", None)

    def _cancel_status_operation(self):
        _, progress = self._visible_progress()
        if progress:
            cancel = progress[3] or self._implicit_cancel()
            if cancel:
                cancel()

    def _update_progress_time(self):
        _, progress = self._visible_progress()
        if progress:
            value, maximum, started, _, phase = progress
            age = int(monotonic() - started)
            percentage = f"{round(100 * value / maximum)}% · " if maximum else ""
            prefix = f"{phase} · " if phase else ""
            self._progress_time.setText(f"{prefix}{percentage}已用 {age // 60:02}:{age % 60:02}")

    def show_status(self, text, *, module=None):
        self._set_module_status(text, None, module)

    def show_progress(self, text, value, maximum, *, module=None, phase="", cancel=None):
        if not phase:
            self._set_module_status(text, (value, maximum), module)
            return
        module = self._status_module(module)
        if module not in _MODULE_HINTS:
            return
        tasks = self._module_tasks.setdefault(module, {})
        previous = tasks.get(phase)
        started = previous[1][2] if previous else monotonic()
        tasks[phase] = text, (value, maximum, started, cancel, phase)
        if module == self.current_module:
            self._render_module_status()

    def finish_progress(self, text="", *, module=None, phase=""):
        module = self._status_module(module)
        self._module_tasks.get(module, {}).pop(phase, None)
        self.show_status(text or _MODULE_HINTS.get(module, ""), module=module)

    def show_error(self, text, details=None, *, module=None):
        self.show_status(text, module=module)
        append_runtime_log(text, details)
        if self.log_text.isVisible():
            self._refresh_log()

    def set_image_info(self, module, width, height, depth=None):
        self._image_info[module] = (width, height, depth)
        if self.modules.get(self.current_module) is module:
            self._refresh_metadata()

    def _zoom_changed(self, module, zoom):
        if self.modules.get(self.current_module) is module:
            self._refresh_metadata()

    def _refresh_metadata(self):
        module = self.modules.get(self.current_module)
        if module is None:
            self._metadata.hide()
            return
        width, height = module.canvas.image_size
        info = self._image_info.get(module)
        depth = None
        if info:
            width, height, depth = info
        if width and height:
            suffix = f"  ·  {depth} 位" if depth else ""
            zoom_percent = module.canvas.zoom * module.canvas.devicePixelRatioF() * 100
            text = f"{zoom_percent:.0f}%  ·  {width} × {height}{suffix}"
            self._metadata.setText(text)
            self._metadata.setFixedWidth(self._metadata.fontMetrics().horizontalAdvance(text) + 2)
            self._metadata.show()
            self._status.layout().activate()
        else:
            self._metadata.hide()

    def _refresh_log(self):
        text = runtime_log_text()
        previous = self.log_text.toPlainText()
        if text == previous:
            return
        scroll = self.log_text.verticalScrollBar()
        position = scroll.value()
        cursor = self.log_text.textCursor()
        selection = cursor.anchor(), cursor.position()
        follow = not cursor.hasSelection() and position == scroll.maximum()
        self.log_text.setPlainText(text)
        if selection[0] != selection[1] and text.startswith(previous):
            cursor = self.log_text.textCursor()
            cursor.setPosition(selection[0])
            cursor.setPosition(selection[1], cursor.MoveMode.KeepAnchor)
            self.log_text.setTextCursor(cursor)
        scroll.setValue(scroll.maximum() if follow else position)

    def toggle_log(self):
        self._log_open = not self._log_open
        for group in ("sides", "zen"):
            self._panel_snapshots.pop((self.current_module, group), None)
        if self._log_open:
            self._refresh_log()
        self._apply_panel_layout()

    def _set_log_width(self, width):
        self._log_width = max(220, min(int(width), 440, self.width() - 340))
        self.settings.setValue("runtimeLogWidth", self._log_width)
        self._apply_panel_layout()

    def toggle_history(self):
        if not self.history_window.isHidden():
            self.history_window.hide()
            return
        if not self._history_positioned:
            self._history_positioned = True
            origin = self.mapToGlobal(QPoint(self.width() - self.history_window.width() - 24, 58))
            bounds = self.screen().availableGeometry()
            self.history_window.move(max(bounds.left(), min(origin.x(), bounds.right() - self.history_window.width())),
                                     max(bounds.top(), min(origin.y(), bounds.bottom() - self.history_window.height() - 24)))
        self.history_panel.refresh()
        self.history_window.show()
        self.history_window.raise_()
        self.history_window.activateWindow()

    def _sync_history_action(self, opened):
        self._view_actions["history"].setChecked(opened)
        self.history_button.setChecked(opened)

    def jump_from_history_panel(self, index):
        if self.history_panel.can_activate(index):
            self._jump_history(index)

    def clear_operation_history(self):
        self._finish_history_gesture()
        self.history.clear()

    @staticmethod
    def _panel_settings_prefix(key):
        return f"workspaces/{key}/layout"

    def _restore_panel_layout(self, key, defaults):
        state = replace(defaults)
        prefix = self._panel_settings_prefix(key)
        for field in fields(state):
            fallback = getattr(defaults, field.name)
            key_name = "leftToolbarOpen" if field.name == "left_open" else field.name
            try:
                value = self.settings.value(f"{prefix}/{key_name}", fallback, type=type(fallback))
            except (TypeError, ValueError):
                value = fallback
            setattr(state, field.name, value)
        state.left_open = defaults.left_open and state.left_open
        state.left_width = self._clamp_panel_dimension(key, "left", state.left_width)
        state.right_width = self._clamp_panel_dimension(key, "right", state.right_width)
        if state.filmstrip_height:
            state.filmstrip_height = max(39, min(220, state.filmstrip_height))
        return state

    def _save_panel_layout(self):
        key = self.current_module
        state = self._panel_states[key]
        prefix = self._panel_settings_prefix(key)
        for field in fields(state):
            key_name = "leftToolbarOpen" if field.name == "left_open" else field.name
            self.settings.setValue(f"{prefix}/{key_name}", getattr(state, field.name))

    def _reset_panel_layout(self):
        key = self.current_module
        if key not in self._workspace_panels:
            return
        self._panel_states[key] = replace(self._workspace_panels[key].defaults)
        self._workflow_small_filmstrip.pop(key, None)
        self._panel_snapshots.pop((key, "sides"), None)
        self._panel_snapshots.pop((key, "zen"), None)
        self._apply_panel_layout()
        self._save_panel_layout()

    def _apply_panel_layout(self, adjusting=None):
        key = self.current_module
        state = self._panel_states.get(key)
        sides = self._workspace_panels.get(key)
        home = state is None
        ready = not home and (key not in _VIDEO_MODULES or self.modules[key].source_ready())
        log_width = max(220, min(self._log_width, 440, self.width() - 340))
        self.log_rail.apply(self._log_open, log_width)
        self._view_actions["log"].setChecked(self._log_open)
        available = self.width() - self.log_rail.width()
        right_available = ready and (not self._log_open or available >= 580)
        if sides is not None:
            effective = replace(state, left_open=ready and state.left_open and not self._log_open,
                                right_open=state.right_open and right_available)
            sides.apply(effective, available, adjusting)
            if key in _VIDEO_MODULES:
                self._video_layout_ready[key] = ready
            sides.gutters["right"].setVisible(right_available)
            if "left" in sides.gutters:
                sides.gutters["left"].setVisible(ready and not self._log_open and not effective.left_open)
        bottom_open = ready and self._bottom_panel_open(state)
        if not home:
            self.filmstrip.set_view_height(self._filmstrip_height(state))
        self.bottom_panel.apply(bottom_open)
        self.collapsed_bottom_panel.setVisible(ready and not bottom_open)
        for side, button in self._layout_buttons.items():
            supported = ready and (side == "bottom" or side in sides.widgets)
            if side == "right" and not right_available:
                supported = False
            shown = state if side == "bottom" or sides is None else effective
            opened = bottom_open if side == "bottom" else supported and getattr(shown, f"{side}_open")
            button.setEnabled(supported)
            button.setChecked(opened)
            button.setToolTip(panel_hint(side, opened) if supported else
                              {"left": "当前工作区无左侧功能区", "right": "当前工作区无右侧参数栏",
                               "bottom": "当前工作区无胶片带"}[side])
            if side == "right" and ready and not right_available:
                button.setToolTip("收起左侧运行日志后可显示右侧参数栏")
            self._view_actions[side].setEnabled(supported)
            self._view_actions[side].setChecked(opened)
        for name in ("sides", "zen", "reset"):
            self._view_actions[name].setEnabled(ready)
        self._view_actions["zen"].setChecked(ready and (key, "zen") in self._panel_snapshots)

    def refresh_video_layout(self, module):
        key = self.current_module
        if (key in _VIDEO_MODULES and self.modules.get(key) is module and key in self._panel_states
                and self._video_layout_ready.get(key) != module.source_ready()):
            self._apply_panel_layout()

    def _workflow_compact_filmstrip(self, key):
        return (self.photo_workflow is not None and self.height() < 510 and
                key in ("darkroom", "alignment", "composite"))

    def _bottom_panel_open(self, state):
        if self._workflow_compact_filmstrip(self.current_module):
            return state.bottom_open and self._workflow_small_filmstrip.get(self.current_module, False)
        return state.bottom_open

    def toggle_panel(self, side):
        key = self.current_module
        state = self._panel_states.get(key)
        if state is not None and self._video_layout_ready.get(key, True):
            if side == "left" and self._log_open and side in self._workspace_panels[key].widgets:
                self._log_open = False
                self.set_panel_open(side, True)
                return
            if side == "right" and not self._layout_buttons[side].isEnabled():
                return
            opened = self._bottom_panel_open(state) if side == "bottom" else getattr(state, f"{side}_open")
            self.set_panel_open(side, not opened)

    def set_panel_open(self, side, opened):
        key = self.current_module
        state = self._panel_states.get(key)
        if state is None:
            return
        if side != "bottom" and side not in self._workspace_panels[key].widgets:
            return
        if side == "bottom" and self._workflow_compact_filmstrip(key):
            self._workflow_small_filmstrip[key] = opened
            if opened and not state.bottom_open:
                state.bottom_open = True
                self._save_panel_layout()
            self._apply_panel_layout()
            return
        field = f"{side}_open"
        if getattr(state, field) != opened:
            setattr(state, field, opened)
            self._panel_snapshots.pop((key, "zen"), None)
            if side != "bottom":
                self._panel_snapshots.pop((key, "sides"), None)
            self._save_panel_layout()
        self._apply_panel_layout()

    def _toggle_panel_group(self, group):
        key = self.current_module
        if key not in self._panel_states or not self._video_layout_ready.get(key, True):
            return
        state = self._panel_states[key]
        sides = self._workspace_panels[key]
        scope = tuple(sides.widgets) + (("bottom",) if group == "zen" else ())
        names = tuple(f"{side}_open" for side in scope)
        current = tuple(getattr(state, name) for name in names) + (self._log_open,)
        storage = key, group
        if any(current):
            self._panel_snapshots[storage] = current
            values = (False,) * len(current)
        else:
            values = self._panel_snapshots.pop(storage, (True,) * len(names) + (False,))
        if group == "sides":
            self._panel_snapshots.pop((key, "zen"), None)
        elif current[:-2] != values[:-2] or current[-1] != values[-1]:
            self._panel_snapshots.pop((key, "sides"), None)
        for name, value in zip(names, values):
            setattr(state, name, value)
        self._log_open = values[-1]
        if self._log_open:
            self._refresh_log()
        self._apply_panel_layout()
        self._save_panel_layout()

    def _clamp_panel_dimension(self, key, side, value):
        low, high = self._workspace_panels[key].limits[side]
        return max(low, min(high, value))

    def _filmstrip_height(self, state):
        window_height = self.height()
        if self.current_module in _VIDEO_MODULES:
            default = min(118, 39 + round(max(0, window_height - 446) * .25))
        elif self.current_module == "composite":
            # Leave room for the two tool rows above the composition canvas.
            default = min(86, 45 + round(max(0, window_height - 420) * .18))
        else:
            default = min(110, 64 + round(max(0, window_height - 530) * .20))
        limit = max(default, min(220, round(window_height * .35) - 90))
        # Only a dragged height is persisted. Zero always uses the current responsive default.
        return min(state.filmstrip_height or default, limit)

    def start_panel_drag(self, side):
        key = self.current_module
        state = self._panel_states.get(key)
        if side == "bottom":
            preferred = state.filmstrip_height
            start = self.filmstrip.view.height()
        else:
            preferred = getattr(state, f"{side}_width")
            start = self._workspace_panels[key].widgets[side].width()
        self._panel_drag = key, side, start, preferred

    def resize_panel_from_drag(self, side, delta):
        key = self.current_module
        if self._panel_drag is None or self._panel_drag[:2] != (key, side):
            return
        _, _, start, preferred = self._panel_drag
        state = self._panel_states.get(key)
        if state is None:
            return
        if side == "bottom":
            state.filmstrip_height = max(39, min(220, start + delta)) if delta else preferred
            self._apply_panel_layout()
            self._save_panel_layout()
            return
        low, _ = self._workspace_panels[key].limits[side]
        field = f"{side}_width"
        if start + delta < min(start, low) - 55:
            setattr(state, field, preferred)
            self._workspace_panels[key].sashes[side].cancel_drag()
            self.set_panel_open(side, False)
            return
        setattr(state, field, self._clamp_panel_dimension(key, side, start + delta) if delta else preferred)
        self._apply_panel_layout(side)
        self._save_panel_layout()

    def reset_panel_size(self, side):
        key = self.current_module
        state = self._panel_states.get(key)
        if state is None:
            return
        field = "filmstrip_height" if side == "bottom" else f"{side}_width"
        setattr(state, field, getattr(self._workspace_panels[key].defaults, field))
        self._apply_panel_layout()
        self._save_panel_layout()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "_secondary_top_actions") and hasattr(self, "filmstrip"):
            self._adjust_workbench_layout()
        if hasattr(self, "log_rail") and hasattr(self, "_status"):
            self._apply_panel_layout()

    def _adjust_workbench_layout(self):
        compact_width = self.width() < 1210
        narrow = self.width() < 790
        tab_padding = 8 if narrow else 12 if self.width() < 900 else 16 if compact_width else 26
        is_home = self.current_module == "home"
        header_mode = compact_width, narrow, tab_padding, is_home
        if header_mode != self._header_mode:
            self._header_mode = header_mode
            self._compact_width = compact_width
            for control in (self._brand_icon, self._brand_text, self.project_caption, *self._secondary_top_actions):
                control.setVisible(not compact_width and (control is not self.project_caption or self.workbench is None))
            if is_home:
                self._brand_icon.show()
                self.project_caption.hide()
            settings, _ = self._secondary_top_actions
            settings.setObjectName("homeComponents" if is_home else "openSettings")
            settings.setText("功能与组件…" if is_home else "设置")
            settings.setVisible(is_home or not compact_width)
            for tab in self.tabs.values():
                tab.setFixedWidth(tab.fontMetrics().horizontalAdvance(tab.text()) + tab_padding)
            self.home_button.setFixedWidth(42 if narrow else 46)
            self.project_button.setFixedWidth(48 if narrow else 55)
            self.view_button.setFixedWidth(48 if narrow else 55)
            self._top_left.setSpacing(2 if narrow else 4 if compact_width else 7)
            h_margin = 4 if narrow else 7 if compact_width else 13
            self._top_layout.setContentsMargins(h_margin, 0, h_margin, 0)
            self._top_layout.setSpacing(3 if narrow else 5 if compact_width else 8)
            self._top_right.setSpacing(2 if narrow else 3 if compact_width else 6)
            for control in (self.history_button, self.export_button):
                control.setMinimumWidth(control.fontMetrics().horizontalAdvance(control.text()) + 10)
            for button in self._layout_buttons.values():
                button.setFixedWidth(22 if narrow else 25)
        compact_height = self.height() < 610
        short = self.height() < 480
        self._top_frame.setFixedHeight(34 if short else 39 if compact_height else 48)

    def open_settings(self, *, components=(), message=""):
        if self._settings_dialog is None:
            from studio_qt.dialogs.components_dialog import ComponentsDialog

            self._settings_dialog = ComponentsDialog(self, self.registry)
        self._settings_dialog.present(components, message)

    def require_component_paths(self, keys, *, task, alternative=""):
        paths = tuple(self.registry.resolve(key) for key in keys)
        missing = tuple(key for key, path in zip(keys, paths) if path is None)
        if missing:
            names = {"siril": "Siril", "ptgui": "PTGui", "starnet": "StarNet", "ffmpeg": "FFmpeg"}
            tools = "、".join(names[key] for key in missing)
            text = f"{task}需要 {tools}。{alternative}"
            self.open_settings(components=tuple("video" if key == "ffmpeg" else key for key in missing), message=text)
            raise ValueError(text)
        return paths

    def export_parent(self):
        return self.export_preferences.get("export_dir") or self.settings.value("exportDirectory", "") or QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.DocumentsLocation)

    def recent_export_dirs(self):
        return self.settings.value("recentExportDirectories", [], type=list)

    def remember_export_preferences(self, values):
        updated = {**self.export_preferences, **values}
        if updated != self.export_preferences:
            self.export_preferences = updated
            self.changed()
        directory = values.get("export_dir")
        if directory:
            directory = str(directory)
            self.settings.setValue("exportDirectory", directory)
            self.settings.setValue("recentExportDirectories",
                                   [directory, *(item for item in self.recent_export_dirs() if item != directory)][:10])

    def refresh_actions(self):
        if self._loading:
            return
        entries, cursor = self.history.entries, self.history.cursor
        for button, entry, label, keys in (
                (self.undo_button, entries[cursor - 1] if cursor else None, "撤销", "Ctrl+Z"),
                (self.redo_button, entries[cursor] if cursor < len(entries) else None, "重做", "Ctrl+Shift+Z")):
            button.setEnabled(entry is not None)
            button.setToolTip(f"{label}：{self._history_caption(entry)}（{shortcut_text(keys)}）" if entry else
                              f"当前没有可{label}的操作")
        self.update_export_action()

    @staticmethod
    def _history_caption(entry):
        return f"{MODULES.get(entry.module, '胶片带')} · {entry.label}"

    def _clear_module_history(self):
        for module in self.modules.values():
            for name in ("_history", "_redo", "_future"):
                stack = getattr(module, name, None)
                if stack is not None:
                    stack.clear()

    def record_history(self, module, label, before, after, restore, *, merge=None, source=None, target=None):
        if self._loading or self._history_replaying or self._history_transaction:
            return
        key = self._status_module(module) if module is not None else self._active_workspace
        if before == after:
            return
        from studio_qt.history import HistoryDelta

        delta = HistoryDelta.capture(before, after, restore)
        self.history.record(key, label, source or key, target or key,
                            delta.undo, delta.redo, merge_key=merge)

    def record_module_edit(self, module, label, edit, *, merge=None, source=None, target=None, scope=None):
        if self._loading or self._history_replaying or self._history_transaction:
            return edit()
        if scope == "clip":
            capture, restore = module.history_clip_state, module.restore_history_clip
        elif scope:
            capture = getattr(module, f"capture_{scope}_history")
            restore = getattr(module, f"restore_{scope}_history")
        else:
            capture, restore = getattr(module, "project_snapshot", module.dump_state), module.load_state
        before = freeze(capture())
        self._history_transaction = True
        try:
            result = edit()
        finally:
            self._history_transaction = False
        after = freeze(capture())
        caption = label(module, before, after) if callable(label) else label
        self.record_history(module, caption, before, after, restore,
                            merge=merge, source=source, target=target)
        return result

    def _finish_history_gesture(self):
        from studio_qt.widgets.parameter_slider import ParameterSlider

        module = self.modules.get(self.current_module)
        if module is not None:
            for slider in module.findChildren(ParameterSlider):
                slider.finish_edit()
            self._release_canvas_keys(module.canvas)

    def _step_history(self, redo):
        self._finish_history_gesture()
        cursor, entries = self.history.cursor, self.history.entries
        if (redo and cursor == len(entries)) or (not redo and not cursor):
            return
        entry = entries[cursor if redo else cursor - 1]
        self._jump_history(cursor + (1 if redo else -1), workspace=entry.target if redo else entry.source,
                           status=f"{'已重做' if redo else '已撤销'}：{self._history_caption(entry)}")

    def _jump_history(self, index, *, workspace=None, status=None):
        if not 0 <= index <= len(self.history.entries) or self._history_replaying:
            return
        self._finish_history_gesture()
        cursor = self.history.cursor
        if index == cursor or index > len(self.history.entries):
            return
        entries = self.history.entries
        if workspace is None:
            workspace = entries[index - 1].target if index else entries[0].source
        self._history_replaying = True
        try:
            self.history.jump(index)
            self.set_module(workspace)
        finally:
            self._history_replaying = False
        self.changed()
        self.show_status(status or (f"已回到：{self._history_caption(entries[index - 1])}" if index
                                    else f"已回到：{self.history.baseline}"))

    def update_export_action(self):
        module = getattr(self, "modules", {}).get(self.current_module)
        has_progress = bool(self._export_dialog and self._export_dialog.running)
        video = self.current_module in _VIDEO_MODULES
        ready = has_progress or bool(module and (module.source_ready() if self.current_module == "live_video"
                                                 else module.can_export()))
        self.export_button.setEnabled(ready)
        self.export_button.setText("查看进度" if has_progress else "导出 ▾" if video else "导出…")
        reason = {"screening": "先保留至少一张照片。", "composite": "先选择底图并启用至少一颗流星。",
                  "alignment": "先导入待对齐的照片并选择对齐图。", "darkroom": "先导入照片并选择处理方式。",
                  "live_video": "先导入实拍视频并确认导出范围。",
                  "timelapse_video": "先导入延时视频并确认导出范围。"}
        tip = (f"查看{MODULES[self._export_dialog.mode]}导出进度（Ctrl+Shift+E）" if has_progress else
               ("选择导出内容（Ctrl+Shift+E）" if video else "导出当前模块结果（Ctrl+Shift+E）") if ready else
               reason.get(self.current_module, "当前模块尚未提供导出。"))
        self.export_button.setToolTip(shortcut_text(tip))
        self._refresh_photo_workflow()

    def _populate_video_export_menu(self, menu, module):
        menu.clear()
        live = self.current_module == "live_video"
        ready = module.source_ready() if live else module.can_export()
        kinds = _LIVE_EXPORT_KINDS if live else tuple(choice[0] for choice in module.export_outputs())
        for kind in kinds:
            action = menu.addAction(_VIDEO_EXPORT_LABELS[kind])
            action.setObjectName(f"exportVideo_{kind}")
            action.setEnabled(ready)
            action.triggered.connect(lambda checked=False, kind=kind: self.open_export(module=module, output_kind=kind))

    def _confirm_live_export(self, module, kind, confirm_defaults, *, failure=None):
        if not module.source_ready():
            return False
        failure, defaults = (failure, False) if failure else module.video_export_status(kind)
        if not failure and not (defaults and confirm_defaults):
            return True
        text = failure or "还没有调整过变速，当前会使用默认的流星速度和非流星段倍速。"
        dialog = QMessageBox(QMessageBox.Icon.Question, f"导出{_VIDEO_EXPORT_LABELS[kind]}", text, parent=self)
        dialog.setObjectName("liveExportSetupDialog")
        setup = dialog.addButton("去设置", QMessageBox.ButtonRole.ActionRole)
        cancel = dialog.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        proceed = dialog.addButton("使用默认设置继续", QMessageBox.ButtonRole.AcceptRole) if not failure else None
        dialog.setDefaultButton(setup)
        dialog.setEscapeButton(cancel)
        dialog.exec()
        if dialog.clickedButton() is setup:
            module._select_stage(1 if kind == "live_same" else 2)
        return proceed is not None and dialog.clickedButton() is proceed

    def open_export(self, *, module=None, clip_keys=None, output_kind=None, confirm_defaults=True):
        current = self.modules.get(self.current_module)
        if module is not None and module is not current:
            return None
        clip_keys = tuple(clip_keys) if clip_keys is not None else None
        if clip_keys is not None and (self.current_module != "live_video" or not clip_keys):
            return None
        if clip_keys is not None and output_kind is None:
            output_kind = "clips"
        video = self.current_module in _VIDEO_MODULES
        existing = self._export_dialog
        if existing is not None and existing.running:
            existing.show()
            existing.raise_()
            return existing
        if video and output_kind is None and self.export_button.isEnabled():
            self._populate_video_export_menu(self.video_export_menu, current)
            self.video_export_menu.popup(self.export_button.mapToGlobal(QPoint(0, self.export_button.height())))
            return None
        live = self.current_module == "live_video"
        if current is None or (not live and not current.can_export()):
            self.show_status(self.export_button.toolTip())
            return None
        if live and output_kind == "collection" and clip_keys is None:
            if not current.source_ready():
                return None
            clip_keys = tuple(current.selected_clip_keys())
            if not clip_keys:
                self._confirm_live_export(current, output_kind, False,
                                          failure="请先在胶片带选择至少一个要导出的流星片段。")
                return None
        choices = (("clips", "collection") if clip_keys else _LIVE_EXPORT_KINDS if live else
                   tuple(choice[0] for choice in current.export_outputs()) if video else ())
        if video and output_kind not in choices:
            return None
        if (existing is not None and existing.isVisible() and existing.module is current
                and existing.clip_keys == clip_keys and existing.output_kind == output_kind):
            existing.show()
            existing.raise_()
            return existing
        if live and not clip_keys and not self._confirm_live_export(current, output_kind, confirm_defaults):
            return None
        if existing is not None:
            self._retire_export_dialog()
        try:
            dialog = self._export_dialog = ExportDialog(self, current, self.current_module, clip_keys=clip_keys,
                                                        output_kind=output_kind)
        except (OSError, ValueError) as error:
            self._export_dialog = None
            self.show_error(f"无法准备导出：{error}", traceback.format_exc())
            return None
        dialog.show()
        dialog.raise_()
        return dialog

    def _retire_export_dialog(self):
        dialog, self._export_dialog = self._export_dialog, None
        dialog.close()
        dialog.deleteLater()

    def refresh_export_dialog(self, previous):
        if previous is not self._export_dialog or previous.mode != self.current_module:
            return
        form = previous.form_values() if hasattr(previous, "form_values") else None
        destination, options = previous.destination.text(), previous._options()
        module, clip_keys, kind = previous.module, previous.clip_keys, previous.output_kind
        self._retire_export_dialog()
        dialog = self.open_export(module=module, clip_keys=clip_keys, output_kind=kind, confirm_defaults=False)
        if dialog is not None:
            if form is not None:
                dialog.restore_form_values(form)
            else:
                dialog.destination.setText(destination)
                for key, check in dialog.output_checks.items():
                    if key in options:
                        check.setChecked(options[key])
            dialog.status_text.setText("工作内容已更新，请确认导出选项。")

    def _update_project_caption(self, status=None):
        if self._home_only:
            self._save_status.clear()
            return
        name = self.project_name + (" *" if self.dirty else "")
        self.setWindowTitle(f"星野工具箱 · {name}")
        self.project_caption.set_full_text(name, str(self.project_path) if self.project_path else name)
        self._save_status.setText(status or ("有未保存更改" if self.dirty else "已保存" if self.project_path else ""))

    def changed(self):
        if self._home_only or self._loading or self._history_replaying:
            return
        self.dirty = True
        self._advance_recovery_revision()
        self._update_project_caption()
        self.refresh_actions()
        self._refresh_metadata()
        self._autosave.start()

    def remember_view(self):
        if not self._loading and self.dirty:
            self._advance_recovery_revision()
            self._autosave.start()

    def _advance_recovery_revision(self):
        self._project_revision += 1
        self._recovery_writer.edited((self._project_generation, self._project_revision))

    def _snapshot(self):
        state = {"module": self._active_workspace, **{key: self._unopened_states.get(key, {}) for key in MODULES}}
        for key, module in self.modules.items():
            capture = getattr(module, "project_snapshot", module.dump_state)
            state[key] = freeze(capture())
        if self.asset_annotations:
            state["asset_annotations"] = self.asset_annotations.version
        if self.photo_workflow is not None:
            state["photo_workflow"] = freeze(self.photo_workflow)
        screening = self.modules.get("screening") if self._active_workspace == "screening" else None
        options = {"name": self.project_name, "thumbnail": self._thumbnail,
                   "preferences": self.export_preferences,
                   "kept": len(screening._kept) if screening is not None else None}
        return state, freeze(options)

    def _state(self):
        state, options = self._snapshot()
        state = thaw(state)
        state["project_meta"] = project_metadata(state, **options)
        return state

    def _write_recovery(self, *, draft_only=False):
        if not self.dirty:
            return
        try:
            state, options = self._snapshot()
            if self.project_path is not None and not draft_only and not self._thumbnail:
                module = self.modules.get(self._active_workspace)
                image = module.canvas.image_for_thumbnail() if module is not None else None
                self._thumbnail = project_thumbnail(image)
                options = {**options, "thumbnail": self._thumbnail}
            state = freeze({**state, "_metadata_options": options})
            self._recovery_writer.submit(RecoveryRequest(self._project_generation, self._project_revision,
                                                         self.autosave_path, state, self.project_path, draft_only))
        except (OSError, TypeError, ValueError, KeyError) as error:
            self._update_project_caption("自动保存失败")
            self.show_error(f"自动保存失败：{error}", traceback.format_exc())

    def _finish_recovery(self, version, result, error):
        if not self.dirty or version != (self._project_generation, self._project_revision):
            return
        if error is not None:
            self._update_project_caption("自动保存失败")
            self.show_error(f"自动保存失败：{error}", "".join(traceback.format_exception(error)))
        elif result.formal:
            self.dirty = False
            self._formal_save_error = False
            self._current_recovery_path = None
            self._autosave.stop()
            self._update_project_caption(f"已自动写入项目 · {datetime.now():%H:%M:%S}")
        else:
            self._current_recovery_path = result.path
            if self.project_path is not None:
                self._formal_save_error = True
                self._update_project_caption("正式项目未保存 · 草稿已保存，请另存为")
                if result.formal_error is not None:
                    self.show_error(f"无法自动写入正式项目：{result.formal_error}",
                                    "".join(traceback.format_exception(result.formal_error)))
            else:
                self._update_project_caption("草稿已保存，首次请保存项目")

    def _populate_project_menu(self):
        self.project_menu.clear()
        self.project_menu.addAction("打开项目…", QKeySequence("Ctrl+O"), self.choose_project)
        if self.current_module != "home":
            self.project_menu.addSeparator()
            self.project_menu.addAction("保存项目", QKeySequence("Ctrl+S"), self.save_project)
            self.project_menu.addAction("另存项目为…", QKeySequence("Ctrl+Shift+S"), self.save_project_as)
            self.project_menu.addAction("导入素材到当前模块…", QKeySequence("Ctrl+I"), self.choose_import)
            if self.current_module in _VIDEO_MODULES and not (self._export_dialog and self._export_dialog.running):
                export = self.project_menu.addMenu(f"导出\t{shortcut_text('Ctrl+Shift+E')}")
                export.setObjectName("fileVideoExportMenu")
                self._populate_video_export_menu(export, self.modules[self.current_module])
            else:
                export = self.project_menu.addAction("导出当前模块结果…", QKeySequence("Ctrl+Shift+E"), self.open_export)
            export.setEnabled(self.export_button.isEnabled())
            self.project_menu.addAction("关闭当前项目", QKeySequence("Ctrl+W"), self.close_project)
        self.project_menu.addSeparator()
        recent = self.project_menu.addMenu("最近打开的项目")
        for path, meta, _ in self.recent_projects():
            action = recent.addAction(meta.get("name") or Path(path).stem)
            action.setToolTip(path)
            action.triggered.connect(lambda checked=False, path=path, name=meta.get("name"):
                                     self.home.open_recent(path, name=name))
        if recent.actions():
            recent.addSeparator()
        recent.addAction("清空失效记录", self.clear_missing_recents)
        if self._compact_width:
            self.project_menu.addSeparator()
            if self.current_module != "home":
                self.project_menu.addAction("功能与组件…", self.open_settings)
            self.project_menu.addAction("打开工作区帮助", self.open_help)

    def recent_projects(self):
        raw = self.settings.value("recentProjects", [], type=list)
        pinned = self.settings.value("pinnedProjects", [], type=list)
        fallback = self.settings.value("recentProjectMetadata", {}) or {}
        paths = [*dict.fromkeys([*pinned, *raw])]
        return [(path, self._recent_meta(path, fallback.get(path, {})), path in pinned) for path in paths]

    def _recent_meta(self, path, fallback):
        file = Path(path)
        try:
            stat = file.stat()
            stored = self._recent_metadata.get(path)
            signature = stat.st_mtime_ns, stat.st_size
            if stored is not None and stored[0] == signature:
                return stored[1]
            if fallback and fallback.get("mtime_ns") == stat.st_mtime_ns:
                return fallback
            data = read_project_header(file, metadata_only=True)
            meta = data.get("project_meta")
            if not meta:
                data = read_project(file)
                meta = {"name": file.stem, "summary": project_summary(data), "active_module": data.get("module")}
            meta.setdefault("saved_at", datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat())
            self._recent_metadata[path] = signature, meta
            return meta
        except (OSError, ValueError, TypeError, KeyError):
            return fallback or self._recent_metadata.get(path, (None, {}))[1]

    def _push_recent(self, path, metadata):
        value = str(path)
        recent = [item for item in self.settings.value("recentProjects", [], type=list) if item != value]
        recent = [value, *recent][:24]
        self.settings.setValue("recentProjects", recent)
        pinned = self.settings.value("pinnedProjects", [], type=list)
        cached = self.settings.value("recentProjectMetadata", {}) or {}
        record = {key: val for key, val in metadata.items() if key != "export_preferences"}
        record["mtime_ns"] = path.stat().st_mtime_ns
        cached[value] = record
        self.settings.setValue("recentProjectMetadata", {key: cached[key] for key in {*recent, *pinned} if key in cached})
        if self.current_module == "home":
            self.home.refresh_recent()

    def pin_recent(self, path, checked):
        pinned = [item for item in self.settings.value("pinnedProjects", [], type=list) if item != path]
        self.settings.setValue("pinnedProjects", [path, *pinned] if checked else pinned)
        self.home.refresh_recent()

    def remove_recent(self, path):
        self._remove_recent_paths({path})

    def clear_missing_recents(self):
        self._remove_recent_paths({path for path, _, _ in self.recent_projects() if not Path(path).is_file()})

    def _remove_recent_paths(self, paths):
        for key in ("recentProjects", "pinnedProjects"):
            self.settings.setValue(key, [item for item in self.settings.value(key, [], type=list) if item not in paths])
        cache = self.settings.value("recentProjectMetadata", {}) or {}
        self.settings.setValue("recentProjectMetadata", {key: val for key, val in cache.items() if key not in paths})
        self.home.refresh_recent()

    def relocate_recent(self, previous):
        name, _ = QFileDialog.getOpenFileName(self, "重新定位项目文件", str(Path(previous).parent), PROJECT_FILTER)
        if name:
            pinned = previous in self.settings.value("pinnedProjects", [], type=list)
            def update_recent(project):
                self.remove_recent(previous)
                if pinned and project.project_path is not None:
                    project.pin_recent(str(project.project_path), True)

            if self.workbench is not None:
                self.workbench.request_open_project(name, source=self, on_opened=update_recent)
            elif self._open_with_check(name):
                update_recent(self)

    def _confirm_replace(self):
        if self._modal_scan_running():
            return False
        if self._export_dialog is not None and self._export_dialog.running:
            self._export_dialog.show()
            self.show_status("请等待当前导出完成。")
            return False
        self._finish_history_gesture()
        if not self.dirty:
            return True
        formal = self.project_path is not None
        if formal and not self._formal_save_error and self.save_project():
            return True
        message = ("无法写入当前正式项目。可以另存为新项目，或继续编辑。" if formal else
                   "当前项目还没有正式位置。请保存项目，以便下次直接打开。")
        box = QMessageBox(QMessageBox.Icon.Question, "保存当前项目", message, parent=self)
        save = box.addButton("另存为项目…" if formal else "保存项目…", QMessageBox.ButtonRole.AcceptRole)
        discard = box.addButton("放弃更改", QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton("继续编辑", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(save)
        box.setEscapeButton(cancel)
        box.exec()
        clicked = box.clickedButton()
        if clicked is discard:
            self._autosave.stop()
            self._advance_recovery_revision()
            return True
        return clicked is save and self.save_project_as()

    @staticmethod
    def _available_selection(key, part):
        if key == "darkroom" and part.get("current") and not Path(part["current"]).is_file():
            available = next((value for value in part.get("paths", ()) if Path(value).is_file()), "")
            return {**part, "current": available}
        if key == "screening" and part.get("current_path") and not Path(part["current_path"]).is_file():
            available = next((item["path"] for item in part.get("results", ())
                              if item.get("path") and Path(item["path"]).is_file()), "")
            return {**part, "current_path": available, "active_identity": None, "active_geometry": None}
        return part

    def _apply_state(self, state, path, *, show_workspace=True, missing_count=None):
        self._loading = True
        self._autosave.stop()
        try:
            if self._export_dialog is not None:
                self._retire_export_dialog()
            self._image_info.clear()
            self._module_status.clear()
            self._module_tasks.clear()
            self.photo_workflow = photo_workflow_state(state.get("photo_workflow"))
            self._workflow_small_filmstrip.clear()
            self.asset_annotations = SnapshotDict(project_annotations(state.get("asset_annotations")))
            self.filmstrip.set_annotations(self.asset_annotations, refresh=False)
            self.filmstrip.reset_filters()
            self.filmstrip.clear_multi_selection()
            key = state.get("module", "screening")
            self._active_workspace = key if key in MODULES else "screening"
            self._unopened_states = {}
            if show_workspace:
                self.modules[self._active_workspace]
            self._unopened_states = {key: freeze(state[key]) for key in MODULES if key not in self.modules and key in state}
            for key, module in self.modules.items():
                module.load_state(self._available_selection(key, state.get(key, {})))
            self.project_path = path
            meta = state.get("project_meta", {})
            self.project_name = meta.get("name") or (path.stem if path is not None else "未命名项目")
            self._thumbnail = meta.get("thumbnail_jpg_b64", "")
            self.export_preferences = dict(meta.get("export_preferences") or {})
            self.dirty = False
            self.set_module(self._active_workspace if show_workspace else "home")
        finally:
            self._loading = False
        self.refresh_actions()
        self._update_project_caption()
        missing = self._missing_count(state) if missing_count is None else missing_count
        self._missing_status.setText(f"找不到 {missing} 个素材文件" if missing else "")
        self._missing_status.setVisible(bool(missing))

    def start_workflow(self, key):
        if self.workbench is not None and self.current_module == "home":
            return self.workbench._open_in_project(self, lambda project: project._open_independent_tool(key))
        return self._open_independent_tool(key)

    def _open_independent_tool(self, key):
        if key not in _TOOL_NAMES:
            return False
        initial = self.workbench is not None
        previous_loading = self._loading
        if initial:
            self.project_name = _TOOL_NAMES[key]
            self._loading = True
        try:
            if key == "winter":
                self.set_module("darkroom")
                self.darkroom.open_winter()
            elif key == "composite":
                self.set_module("composite")
                self.composite.set_mode("combined")
            elif key in ("alignment", "control_points"):
                self.set_module("alignment")
                self.alignment._set_mode(int(key == "control_points"))
            else:
                self.set_module(key)
        finally:
            self._loading = previous_loading
        self._update_project_caption()
        self.refresh_actions()
        return True

    def start_photo_workflow(self):
        if self.workbench is not None:
            return self.workbench._open_in_project(self, MainWindow._create_photo_workflow)
        return self._confirm_replace() and self._create_photo_workflow()

    def _create_photo_workflow(self):
        state = {"module": "darkroom", "photo_workflow": {"kind": PHOTO_WORKFLOW}}
        state["project_meta"] = project_metadata(state, name="流星照片合成")
        self._apply_state(state, None)
        self._clear_current_recovery()
        self.history.clear("流星照片合成")
        self.show_status("导入一张底片，或导入已拼好的银拱全景", module="darkroom")
        return True

    def choose_import(self, *, target=None):
        if self.current_module == "home" or self._modal_scan_running():
            return
        active = target or self.current_module
        if active in _VIDEO_MODULES:
            self.modules[active]._choose_files()
            return
        photo_sequence = target == "screening"
        title = "导入连续照片" if photo_sequence else "导入素材"
        description = "选择连拍照片文件或保存连拍照片的文件夹。" if photo_sequence else "选择要导入的素材。"
        box = QMessageBox(QMessageBox.Icon.Question, title, description,
                          QMessageBox.StandardButton.Cancel, self)
        files = box.addButton("选择文件…", QMessageBox.ButtonRole.AcceptRole)
        folder = box.addButton("选择文件夹…", QMessageBox.ButtonRole.ActionRole)
        box.setDefaultButton(files)
        box.exec()
        if box.clickedButton() is files:
            from meteor_screening_core import IMAGE_SUFFIXES
            from video_meteor_core import VIDEO_SUFFIXES
            from studio_qt.modules.workflow_widgets import filter_for

            suffixes = IMAGE_SUFFIXES if photo_sequence else IMAGE_SUFFIXES | VIDEO_SUFFIXES | {".pts", PROJECT_SUFFIX}
            paths, _ = QFileDialog.getOpenFileNames(self, title, "",
                                                  filter_for(suffixes, "照片" if photo_sequence else "素材与项目"))
        elif box.clickedButton() is folder:
            chosen = QFileDialog.getExistingDirectory(self, title)
            paths = [chosen] if chosen else []
        else:
            paths = []
        if paths:
            self.route_import(paths, target=target)

    def route_import(self, paths, *, target=None, video_default=None):
        try:
            project = self._project_drop(paths)
            if project is not None:
                return self._open_with_check(project)
            if self._home_only:
                return False
            if target is None:
                target = self.current_module
            if target == "home":
                from meteor_screening_core import IMAGE_SUFFIXES
                from video_meteor_core import VIDEO_SUFFIXES
                from studio_qt.modules.workflow_widgets import discover_paths

                pts = [path for path in paths if Path(path).suffix.casefold() == ".pts"]
                videos = discover_paths(paths, VIDEO_SUFFIXES)
                photos = discover_paths(paths, IMAGE_SUFFIXES)
                if pts:
                    target, paths = "alignment", pts
                elif videos and (not photos or self._choose_video_or_photos()):
                    target = video_default or self._choose_video_workspace()
                    paths = videos
                elif photos:
                    target, paths = "screening", paths
                else:
                    raise ValueError("未找到可导入的照片或视频。")
            if target:
                self.set_module(target)
                self.modules[target].import_paths(paths)
        except (OSError, ValueError) as error:
            self.show_error(f"导入失败：{error}", traceback.format_exc())
        return False

    def _choose_video_or_photos(self):
        result = QMessageBox.question(self, "选择素材类型", "文件夹里同时有照片和视频。是否导入视频？",
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        return result == QMessageBox.StandardButton.Yes

    def _choose_video_workspace(self):
        box = QMessageBox(QMessageBox.Icon.Question, "选择视频工作流", "这些视频是如何拍摄的？",
                          QMessageBox.StandardButton.Cancel, self)
        live = box.addButton("相机实拍视频", QMessageBox.ButtonRole.AcceptRole)
        timelapse = box.addButton("连续照片合成的延时视频", QMessageBox.ButtonRole.ActionRole)
        box.exec()
        return {live: "live_video", timelapse: "timelapse_video"}.get(box.clickedButton())

    def choose_project(self):
        if self._modal_scan_running():
            return
        name, _ = QFileDialog.getOpenFileName(self, "打开项目", str(self.project_path or ""), _OPEN_PROJECT_FILTER)
        if name:
            self._open_with_check(name)

    def _open_with_check(self, path, *, name=None):
        if self.workbench is not None:
            return self.workbench.request_open_project(path, source=self, name=name)
        if Path(path).suffix.casefold() == ".json":
            return self._open_interval_project(path)
        return self.load_project(path)

    def _open_interval_project(self, path):
        from studio_qt.modules.live_video_module import read_interval_project

        path = Path(path).expanduser().resolve()
        previous = None
        try:
            state = {"module": "live_video", "live_video": read_interval_project(path)}
            state["project_meta"] = project_metadata(state, name=path.stem)
            if not self._confirm_replace():
                return False
            previous = self._state(), self.project_path, self.dirty, self.current_module
            self._apply_state(state, None)
        except (OSError, TypeError, ValueError, KeyError, AttributeError, OverflowError) as error:
            details = traceback.format_exc()
            if previous is not None:
                saved, saved_path, dirty, module = previous
                self._apply_state(saved, saved_path, show_workspace=module != "home")
                self.dirty = dirty
                self._update_project_caption()
                if dirty:
                    self._autosave.start()
            self.show_error(f"打开区间项目失败：{error}", details)
            return False
        self._finish_opened_project(path, state, None, self._missing_count(state), interval=True)
        return True

    def load_project(self, path):
        if self._export_dialog is not None and self._export_dialog.running:
            self.show_status("请等待当前导出完成。")
            return False
        path = Path(path).expanduser().resolve()
        previous = None
        try:
            state, revision = read_project_with_revision(path)
            if not self._confirm_replace():
                return False
            if project_file_revision(path) != revision:
                state, revision = read_project_with_revision(path)
            previous = self._state(), self.project_path, self.dirty, self.current_module
            self._apply_state(state, path)
        except (OSError, TypeError, ValueError, KeyError) as error:
            details = traceback.format_exc()
            if previous is not None:
                saved, saved_path, dirty, module = previous
                self._apply_state(saved, saved_path, show_workspace=module != "home")
                self.dirty = dirty
                self._update_project_caption()
                if dirty:
                    self._autosave.start()
            self.show_error(f"打开项目失败：{error}", details)
            return False
        self._finish_opened_project(path, state, revision, self._missing_count(state))
        return True

    def _finish_opened_project(self, path, state, revision, missing, *, interval=False):
        self._clear_current_recovery(disk_revision=revision)
        action = "打开区间项目" if interval else "打开项目"
        self.history.clear(f"{action} · {self.project_name}")
        if interval:
            self.changed()
        else:
            meta = state.get("project_meta") or project_metadata(state, name=self.project_name)
            self._push_recent(path, meta)
        suffix = f" · 找不到 {missing} 个素材文件" if missing else ""
        self.show_status(f"已{action} · {path.name}{suffix}")

    def save_project_as(self):
        if self._home_only or self._modal_scan_running():
            return False
        folder = self.settings.value("lastProjectSaveFolder", "") or QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.DocumentsLocation)
        suggested = str(self.project_path or Path(folder) / f"{self.project_name}{PROJECT_SUFFIX}")
        name, _ = QFileDialog.getSaveFileName(self, "保存项目", suggested, PROJECT_FILTER)
        return bool(name and self.save_project(name))

    def save_project(self, path=None):
        if self._home_only or self._modal_scan_running():
            return False
        if path is None:
            if self.project_path is None:
                return self.save_project_as()
            path = self.project_path
        path = Path(path).expanduser()
        if not path.suffix:
            path = path.with_suffix(PROJECT_SUFFIX)
        temporary = None
        same_target = False
        try:
            if path.suffix.casefold() != PROJECT_SUFFIX:
                raise ValueError(f"请使用 {PROJECT_SUFFIX} 项目文件扩展名。")
            if path.is_symlink():
                raise ValueError("请选择一个项目文件，不能覆盖照片或文件链接。")
            path = path.resolve()
            if is_recovery_path(self.autosave_path.resolve(), path):
                raise ValueError("请选择不同于自动恢复文件的位置。")
            if self.workbench is not None and self.workbench.project_for_path(path, other_than=self) is not None:
                raise ValueError("此项目已在另一个标签打开，请选择另一个保存位置。")
            same_target = self.project_path == path
            expected = None
            if not same_target and project_file_revision(path) is not None:
                # A pre-existing destination must itself be a writable Qt project.
                _, expected = read_project_with_revision(path)
            self._finish_history_gesture()
            self._autosave.stop()
            self._advance_recovery_revision()
            state = self._state()
            module = self.modules.get(self._active_workspace)
            candidates = (item for item in source_paths(state, self._active_workspace) if item)
            image = module.canvas.image_for_thumbnail() if module is not None else None
            thumbnail = project_thumbnail(image, candidates) or self._thumbnail
            name = self.project_name if same_target else path.stem
            state["project_meta"].update(name=name, thumbnail_jpg_b64=thumbnail)
            request = RecoveryRequest(self._project_generation, self._project_revision,
                                      self.autosave_path, state, path)
            temporary = prepare_project(path, state)
            revision = self._recovery_writer.save_formal(request, temporary, use_new_target=not same_target,
                                                         expected=expected)
            if revision is None:
                raise OSError("当前项目又有更新，请重新保存。")
        except (OSError, TypeError, ValueError, KeyError) as error:
            if same_target:
                self._formal_save_error = True
                self._update_project_caption("正式项目保存失败 · 请另存为")
                self._write_recovery(draft_only=True)
            elif self.dirty:
                self._autosave.start()
            self.show_error(f"保存项目失败：{error}", traceback.format_exc())
            return False
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
        self.project_path = path
        self.project_name = name
        self._thumbnail = thumbnail
        self.dirty = False
        self.settings.setValue("lastProjectSaveFolder", str(path.parent))
        self._push_recent(path, state["project_meta"])
        self._autosave.stop()
        self._clear_current_recovery(disk_revision=revision)
        self._show_saved(path)
        return True

    def _show_saved(self, path):
        status = f"已保存 · {datetime.now():%H:%M:%S}"
        self._update_project_caption(status)
        self.show_status(f"{status} · {path.name}")

    @staticmethod
    def _missing_count(state):
        return sum(not Path(path).is_file() for path in set(filter(None, source_paths(state))))

    def _clear_current_recovery(self, *, adopt=None, disk_revision=None):
        self._project_generation += 1
        self._project_revision = 0
        self._formal_save_error = False
        path = self._recovery_writer.reset((self._project_generation, 0), adopted=adopt,
                                          project=self.project_path, disk_revision=disk_revision)
        self._current_recovery_path = adopt
        if path is None or path == adopt:
            return
        try:
            path.unlink(missing_ok=True)
        except OSError as error:
            self.show_error(f"删除当前恢复记录失败：{error}", traceback.format_exc())

    def discard_draft(self):
        if self._pending_recovery_path is None:
            return
        try:
            self._pending_recovery_path.unlink(missing_ok=True)
        except OSError as error:
            self.show_error(f"无法丢弃草稿：{error}", traceback.format_exc())
            return
        self._find_pending_draft()
        self.home.refresh()
        self.show_status("已丢弃草稿")

    def restore_draft(self, *, in_current=False):
        if self.recovery_state is None:
            return
        if self.workbench is not None and not in_current:
            return self.workbench.restore_draft(self)
        recovery_path = self._pending_recovery_path
        if not self._confirm_replace():
            return
        try:
            state = read_project(recovery_path)
        except (OSError, TypeError, ValueError, KeyError) as error:
            self.show_error(f"无法恢复草稿：{error}", traceback.format_exc())
            return
        saved_path = state.get("project_path")
        path, revision = None, None
        if saved_path:
            candidate = Path(saved_path)
            expected = state.get("recovery_project_revision")
            if (candidate.is_absolute() and candidate.suffix.casefold() == PROJECT_SUFFIX and isinstance(expected, list)
                    and len(expected) == 5 and all(type(value) is int for value in expected)):
                try:
                    if project_file_revision(candidate) == tuple(expected):
                        read_project_header(candidate, metadata_only=True)
                        already_open = (self.workbench is not None and
                                        self.workbench.project_for_path(candidate, other_than=self) is not None)
                        if not already_open and project_file_revision(candidate) == tuple(expected):
                            path, revision = candidate.resolve(), tuple(expected)
                except (OSError, ValueError):
                    pass
        previous = self._state(), self.project_path, self.dirty
        try:
            self._apply_state(state, path)
        except (OSError, TypeError, ValueError, KeyError) as error:
            self._apply_state(previous[0], previous[1])
            self.dirty = previous[2]
            self._update_project_caption()
            if self.dirty:
                self._autosave.start()
            self.set_module("home")
            self.show_error(f"无法恢复草稿：{error}", traceback.format_exc())
            return False
        self._clear_current_recovery(adopt=recovery_path, disk_revision=revision)
        self.history.clear(f"恢复草稿 · {self.project_name}")
        if self.workbench is None:
            self._find_pending_draft()
        else:
            self.recovery_state = None
            self._pending_recovery_path = None
        self.dirty = True
        self._update_project_caption("已恢复草稿，请另存为项目" if saved_path and path is None else "已恢复工作进度")
        if path is not None:
            self._autosave.start()
        missing = self._missing_count(state)
        suffix = f" · 找不到 {missing} 个素材文件" if missing else ""
        detail = "无法核对草稿对应的正式项目版本，已恢复为独立草稿，请另存为项目" if saved_path and path is None else "已恢复工作进度"
        self.show_status(f"{detail}{suffix}")
        return True

    def close_project(self):
        if self.workbench is not None:
            return self.workbench.close_project_tab(self.workbench.project_id(self))
        if self._confirm_replace():
            self._apply_state({}, None, show_workspace=False)
            self._clear_current_recovery()
            self.history.clear("初始状态")

    def _modal_scan_running(self):
        video = self.modules.get("live_video")
        return bool(video and getattr(video, "has_modal_scan", lambda: False)())

    def closeEvent(self, event):
        if self.workbench is not None:
            event.ignore()
            self.close_project()
            return
        if self._export_dialog is not None and self._export_dialog.running:
            self.show_status("照片仍在导出，请等待完成后关闭窗口。")
            self._export_dialog.show()
            event.ignore()
            return
        if not self._confirm_replace():
            event.ignore()
            return
        self.shutdown_project()
        super().closeEvent(event)

    def shutdown_project(self):
        self._autosave.stop()
        self.settings.sync()
        self._clear_current_recovery()
        self._recovery_writer.close()
        for module in self.modules.values():
            shutdown = getattr(module, "shutdown", None)
            if shutdown is not None:
                shutdown()
        for dialog in (self.history_window, self._export_dialog, self._settings_dialog, getattr(self, "_help_dialog", None)):
            if dialog is not None:
                dialog.close()
        QApplication.instance().removeEventFilter(self)


@dataclass
class PendingProjectOpen:
    path: Path
    source: MainWindow
    progress: ProjectOpenProgress
    on_opened: object = None
    project: MainWindow | None = None
    payload: tuple | None = None


class ProjectWorkbench(QMainWindow):
    """One application window with a separate workbench instance per open document."""

    def __init__(self, **project_options):
        super().__init__()
        self.setObjectName("meteorStudioProjectWorkbench")
        self.setWindowIcon(_apply_application_icon(QApplication.instance()))
        self.setMinimumSize(700, 446)
        self.resize(1280, 800)
        self.setAcceptDrops(True)
        self.project_pages = QStackedWidget(self)
        self.project_pages.setObjectName("projectPages")
        self.setCentralWidget(self.project_pages)
        self.project_tabs = ProjectTabBar(self)
        self.project_tabs.projectActivated.connect(self.select_project)
        self.project_tabs.projectCloseRequested.connect(self.close_project_tab)
        self.project_tabs.projectOrderChanged.connect(self._reorder_projects)
        self.projects = {}
        self._order = []
        self._next_id = 0
        self._origins = {}
        self._pending_open = None
        self._project_read = JobSignals(self)
        self._project_read.result.connect(self._project_read_ready, Qt.ConnectionType.QueuedConnection)
        self._project_read.error.connect(self._project_read_failed, Qt.ConnectionType.QueuedConnection)
        self.home_page = MainWindow(**project_options, workbench=self, home_only=True)
        self.home_page.setObjectName("workbenchHomePage")
        self.project_pages.addWidget(self.home_page)
        self._project_options = {**project_options, "settings": self.home_page.settings,
                                 "registry": self.home_page.registry, "autosave_path": self.home_page.autosave_path,
                                 "restore_autosave": False}
        self.show_home()
        for keys, step in (("Ctrl+Tab", 1), ("Ctrl+Shift+Tab", -1)):
            shortcut = QShortcut(QKeySequence(keys), self)
            shortcut.activated.connect(lambda step=step: self._step_project(step))
        QApplication.instance().installEventFilter(self)

    @property
    def current_page(self):
        try:
            return self.project_pages.currentWidget()
        except RuntimeError:
            return None

    @property
    def current_project(self):
        page = self.current_page
        return None if page is getattr(self, "home_page", None) else page

    @staticmethod
    def project_id(project):
        return project.property("documentTabId") if project is not None else None

    @staticmethod
    def _path_key(path):
        if not path:
            return None
        candidate = Path(path).expanduser()
        try:
            return os.path.normcase(str(candidate.resolve()))
        except (OSError, RuntimeError):
            return os.path.normcase(str(candidate.absolute()))

    def project_for_path(self, path, *, other_than=None):
        key = self._path_key(path)
        if key is None:
            return None
        for tab, project in self.projects.items():
            if project is other_than:
                continue
            if key == self._path_key(project.project_path) or key == self._path_key(self._origins.get(tab)):
                return project
        return None

    def active_drafts(self):
        return {project._recovery_writer.recovery_path for project in self.projects.values()}

    def _stage_project(self):
        project = MainWindow(**self._project_options, workbench=self)
        self._next_id += 1
        project.setProperty("documentTabId", str(self._next_id))
        self.project_pages.addWidget(project)
        return project

    def _publish_project(self, project, *, origin=None):
        tab = self.project_id(project)
        self.projects[tab] = project
        self._order.append(tab)
        if origin is not None:
            self._origins[tab] = origin
        project.windowTitleChanged.connect(self._update_tabs)
        self.select_project(tab)

    def _update_tabs(self, *_):
        active = self.current_project
        tabs = []
        for tab in self._order:
            project = self.projects[tab]
            path = str(project.project_path or self._origins.get(tab) or "")
            tabs.append(ProjectTab(tab, project.project_name, path, project.dirty))
        self.project_tabs.set_projects(tabs, self.project_id(active))
        self.setWindowTitle(active.windowTitle() if active is not None else "星野工具箱 · MeteorStudio")

    def _navigation_blocked(self):
        project = self.current_project
        return project is not None and project._modal_scan_running()

    def select_project(self, tab):
        if self._navigation_blocked():
            self._update_tabs()
            return
        project = self.projects.get(tab)
        if project is not None:
            self._activate_page(project)

    def show_home(self):
        if self._navigation_blocked():
            return
        self.home_page._find_pending_draft()
        self.home_page.home.refresh()
        self._activate_page(self.home_page)

    def _activate_page(self, page):
        old = self.current_page
        if old is not None and old is not page:
            old.activate_project(False)
        self.project_pages.setCurrentWidget(page)
        if self.project_tabs.parentWidget() is not page.project_tab_slot:
            page.project_tab_slot.layout().addWidget(self.project_tabs)
        focus = page.focusWidget()
        if old is not page and not (focus is not None and focus.isVisibleTo(page) and
                                    focus.hasFocus() and page.isAncestorOf(focus)):
            module = page.modules.get(page.current_module)
            target = focus if focus is not None and focus.isVisibleTo(page) else module.canvas if module else page
            target.setFocus(Qt.FocusReason.OtherFocusReason)
        page.activate_project(True)
        self._update_tabs()

    def _step_project(self, step):
        if self._order:
            current = self.project_id(self.current_project)
            index = self._order.index(current) + step if current is not None else (0 if step > 0 else -1)
            self.select_project(self._order[index % len(self._order)])

    def _reorder_projects(self, order):
        if self._navigation_blocked():
            self._update_tabs()
        elif set(order) == set(self._order) and len(order) == len(self._order):
            self._order = list(order)

    def _open_in_project(self, source, action, *, origin=None):
        if self._navigation_blocked() or self._pending_open is not None:
            return False
        source = source or self.current_page
        project = self._stage_project()
        try:
            if action(project):
                self._publish_project(project, origin=origin)
                return True
            error = project._status_text.text()
        except (OSError, TypeError, ValueError, KeyError, AttributeError) as problem:
            error = f"无法打开工作区：{problem}"
            source.show_error(error, traceback.format_exc())
        self._remove_project(project)
        if error:
            source.show_status(error)
        return False

    def open_project(self, path, *, source=None):
        if self._navigation_blocked() or self._pending_open is not None:
            return False
        try:
            origin = Path(path).expanduser().resolve()
        except (OSError, RuntimeError) as error:
            (source or self.current_page).show_error(f"打开项目失败：{error}", traceback.format_exc())
            return False
        existing = self.project_for_path(origin)
        if existing is not None:
            self.select_project(self.project_id(existing))
            return True
        if origin.suffix.casefold() == ".json":
            return self._open_in_project(source, lambda project: project._open_interval_project(origin), origin=str(origin))
        return self._open_in_project(source, lambda project: project.load_project(origin))

    def request_open_project(self, path, *, source=None, name=None, on_opened=None):
        source = source or self.current_page
        if self._pending_open is not None or self._navigation_blocked():
            return False
        try:
            path = Path(path).expanduser().resolve()
        except (OSError, RuntimeError) as error:
            source.show_error(f"打开项目失败：{error}", traceback.format_exc())
            return False
        existing = self.project_for_path(path)
        if existing is not None:
            self.select_project(self.project_id(existing))
            if on_opened is not None:
                on_opened(existing)
            return True
        progress = ProjectOpenProgress(name or path.stem, path, self)
        request = PendingProjectOpen(path, source, progress, on_opened)
        self._pending_open = request
        progress.rejected.connect(self._cancel_project_open)
        progress.show()

        def read():
            interval = path.suffix.casefold() == ".json"
            if interval:
                from studio_qt.modules.live_video_module import read_interval_project

                state = {"module": "live_video", "live_video": read_interval_project(path)}
                state["project_meta"] = project_metadata(state, name=path.stem)
                revision = None
            else:
                state, revision = read_project_with_revision(path)
            return state, revision, MainWindow._missing_count(state), interval

        QThreadPool.globalInstance().start(Job(request, read, self._project_read))
        return True

    def _project_read_ready(self, request, payload):
        if self._pending_open is not request:
            return
        request.payload = payload
        request.progress.stage.setText("正在准备工作区…")
        # Give the progress window a paint before installing UI-owned state.
        QTimer.singleShot(0, self._install_pending_project)

    def _install_pending_project(self):
        request = self._pending_open
        if request is None or request.payload is None or request.project is not None:
            return
        state, revision, missing, interval = request.payload
        try:
            if not interval and project_file_revision(request.path) != revision:
                raise OSError("项目在打开期间已被修改，请重新打开。")
            project = self._stage_project()
            request.project = project
            project._apply_state(state, None if interval else request.path, missing_count=missing)
            if project.current_module in _VIDEO_MODULES:
                module = project.modules[project.current_module]
                if module.current and not module.source_ready():
                    request.progress.stage.setText("正在读取视频首帧…")
                    module.sourceLoadFinished.connect(self._pending_media_finished, Qt.ConnectionType.QueuedConnection)
                    return
        except (OSError, TypeError, ValueError, KeyError, AttributeError, OverflowError) as error:
            self._project_read_failed(request, str(error), traceback.format_exc())
            return
        self._publish_pending_project()

    def _pending_media_finished(self, success):
        request = self._pending_open
        if request is not None and request.project is not None:
            project = request.project
            if self.sender() is project.modules.get(project.current_module):
                self._publish_pending_project(success)

    def _publish_pending_project(self, media_ready=True):
        request = self._pending_open
        if request is None or request.project is None:
            return
        project = request.project
        state, revision, missing, interval = request.payload
        media_error = project._status_text.text() if not media_ready else ""
        project._finish_opened_project(request.path, state, revision, missing, interval=interval)
        if media_error:
            project.show_status(media_error)
        self._release_project_open(request, discard=False)
        self._publish_project(project, origin=str(request.path) if interval else None)
        if request.on_opened is not None:
            request.on_opened(project)

    def _project_read_failed(self, request, error, details):
        if self._pending_open is request:
            self._release_project_open(request, discard=True)
            request.source.show_error(f"打开项目失败：{error}", details)

    def _cancel_project_open(self):
        if request := self._pending_open:
            self._release_project_open(request, discard=True)
            request.source.show_status(f"已取消打开 · {request.path.name}")

    def _release_project_open(self, request, *, discard):
        self._pending_open = None
        request.progress.hide()
        request.progress.deleteLater()
        if discard and request.project is not None:
            self._remove_project(request.project)
            self._update_tabs()

    def restore_draft(self, source):
        def restore(project):
            project._pending_recovery_path = source._pending_recovery_path
            project.recovery_state = source.recovery_state
            return project.restore_draft(in_current=True)

        return self._open_in_project(source, restore)

    def _remove_project(self, project):
        tab = self.project_id(project)
        if self.project_tabs.parentWidget() is project.project_tab_slot:
            self.project_tabs.hide()
            self.project_tabs.setParent(self)
        project.activate_project(False)
        project.shutdown_project()
        self.project_pages.removeWidget(project)
        if tab in self.projects:
            self.projects.pop(tab)
            self._order.remove(tab)
            self._origins.pop(tab, None)
        project.deleteLater()

    def close_project_tab(self, tab):
        project = self.projects.get(tab)
        if project is None or self._navigation_blocked():
            return False
        original = self.current_page
        index = self._order.index(tab)
        if project.dirty or (project._export_dialog is not None and project._export_dialog.running):
            self.select_project(tab)
        if not project._confirm_replace():
            self._activate_page(original)
            return False
        self._remove_project(project)
        if original is self.home_page or not self._order:
            self.show_home()
        elif original is project:
            self.select_project(self._order[min(index, len(self._order) - 1)])
        else:
            self._activate_page(original)
        return True

    def eventFilter(self, watched, event):
        if event.type() not in (QEvent.Type.DragEnter, QEvent.Type.Drop) or not isinstance(watched, QWidget):
            return False
        if watched.window() is not self or not event.mimeData().hasUrls():
            return False
        if self._navigation_blocked():
            event.ignore()
            return True
        paths = MainWindow._drop_paths(event)
        if project := MainWindow._project_drop(paths):
            if event.type() == QEvent.Type.Drop:
                self.request_open_project(project)
            event.acceptProposedAction()
            return True
        if self.current_project is None:
            event.ignore()
            return True
        return False

    def closeEvent(self, event):
        if self._navigation_blocked():
            event.ignore()
            return
        self._cancel_project_open()
        original = self.current_page
        for tab, project in self.projects.items():
            if project._export_dialog is not None and project._export_dialog.running:
                self.select_project(tab)
                project._confirm_replace()
                event.ignore()
                return
        approved = []
        for tab in self._order:
            project = self.projects[tab]
            if project.dirty:
                self.select_project(tab)
            if not project._confirm_replace():
                for earlier in approved:
                    if earlier.dirty:
                        earlier._autosave.start()
                self._activate_page(original)
                event.ignore()
                return
            approved.append(project)
        QApplication.instance().removeEventFilter(self)
        for project in approved:
            self._remove_project(project)
        self.home_page.shutdown_project()
        super().closeEvent(event)


def main(argv=None):
    if sys.platform == "win32":
        from ctypes import windll

        windll.shell32.SetCurrentProcessExplicitAppUserModelID("MeteorStudio.Workbench")
    app = QApplication(sys.argv if argv is None else argv)
    app.setApplicationName("MeteorStudio Qt")
    app.setOrganizationName("MeteorStudio")
    app.setApplicationDisplayName("星野工具箱")
    if os.environ.get("METEOR_QT_SMOKE_REPORT"):
        from studio_qt.packaged_smoke import run

        return run(app, MainWindow, workbench_type=ProjectWorkbench)
    window = ProjectWorkbench()
    window.show()
    if len(app.arguments()) > 1:
        if project := MainWindow._project_drop(app.arguments()[1:]):
            window.request_open_project(project)
    return app.exec()
