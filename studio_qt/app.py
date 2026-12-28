"""Single-window MeteorStudio Qt workbench and module coordination."""
from __future__ import annotations

import os
import sys
import traceback
from dataclasses import fields, replace
from datetime import datetime
from pathlib import Path
from time import monotonic

from PySide6.QtCore import QEvent, QPointF, QSettings, QStandardPaths, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QKeySequence, QPainter, QPainterPath, QColor
from PySide6.QtWidgets import (QAbstractItemView, QAbstractSpinBox, QApplication, QButtonGroup, QComboBox,
                               QDialog, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
                               QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QProgressBar,
                               QPushButton, QSizePolicy, QSlider, QStackedWidget, QStatusBar, QTextEdit,
                               QToolButton, QVBoxLayout, QWidget)

from runtime_log import append_runtime_log, runtime_log_text
from software_registry import SoftwareRegistry
from studio_qt.asset_annotations import FLAG_LABELS, has_annotation, normalize_annotation, project_annotations
from studio_qt.dialogs.asset_annotation_dialog import AssetAnnotationDialog
from studio_qt.dialogs.export_dialog import ExportDialog
from studio_qt.modules.home_module import ElidedLabel, HomeModule, NewProjectDialog
from studio_qt.project_state import (MODULES, PROJECT_FILTER, PROJECT_SUFFIX, default_autosave_path,
                                     is_recovery_path, project_metadata, project_summary, project_thumbnail, read_project,
                                     read_project_header, read_recovery_summary, recovery_paths, source_paths, write_project)
from studio_qt.recovery_writer import RecoveryRequest, RecoveryWriter
from studio_qt.shortcuts import home_shortcut, shortcut_text
from studio_qt.state_snapshot import SnapshotDict, freeze, thaw
from studio_qt.theme import apply_theme
from studio_qt.widgets.filmstrip import Filmstrip
from studio_qt.widgets.history_panel import HistoryPanel
from studio_qt.widgets.workspace_panels import (BottomPanel, CollapsedBottomPanel, FILMSTRIP_TAB, HISTORY_TAB,
                                                LayoutButton, LOG_TAB, SIDE_LIMITS, WorkspacePanels, panel_hint)


_MODULE_HINTS = {"home": "", "screening": "可以导入连续照片", "alignment": "导入待对齐的照片或 PTGui 工程",
                 "composite": "等待导入流星照片", "darkroom": "导入要处理的照片",
                 "live_video": "导入相机录制的星空视频", "timelapse_video": "导入延时视频"}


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
    def __init__(self):
        super().__init__()
        self.setFixedSize(20, 24)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#83b9ee"))
        star = QPainterPath(QPointF(9, 3))
        for x, y in ((11.2, 9.8), (18, 12), (11.2, 14.2), (9, 21),
                     (6.8, 14.2), (0, 12), (6.8, 9.8)):
            star.lineTo(x, y)
        star.closeSubpath()
        painter.drawPath(star)


class MainWindow(QMainWindow):
    _recovery_written = Signal(object, object, object)

    def __init__(self, *, autosave_path=None, settings=None, restore_autosave=True, registry=None, start_on_home=True):
        super().__init__()
        self.setAcceptDrops(True)
        self.setObjectName("meteorStudioWorkbench")
        self.setWindowTitle("星野工具箱 · MeteorStudio")
        self.setMinimumSize(700, 446)
        self.resize(1280, 800)
        app = QApplication.instance()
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
        self.dirty = False
        self.current_module = "screening"
        self._active_workspace = "screening"
        self._thumbnail = ""
        self._recent_metadata = {}
        self.recovery_state = None
        self._pending_recovery_path = None
        self._current_recovery_path = None
        self._initial_import_project = None
        self._initial_history_import = None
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
        self._recovery_writer = RecoveryWriter(self._recovery_written.emit)
        self._recovery_written.connect(self._finish_recovery, Qt.ConnectionType.QueuedConnection)
        self._workspace_panels = {}
        self._panel_states = {}
        self._panel_snapshots = {}
        self._bottom_tabs = {}
        self._home_log_open = False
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
        self.set_module("home" if start_on_home else self.current_module)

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
        for candidate in candidates:
            if candidate == self._current_recovery_path:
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
        self._brand_icon = BrandIcon()
        left.addWidget(self._brand_icon)
        brand = QLabel("星野工具箱")
        self._brand_text = brand
        brand.setObjectName("workbenchBrand")
        left.addWidget(brand)
        self.home_button = QToolButton()
        self.home_button.setObjectName("homeButton")
        self.home_button.setText("主页")
        self.home_button.setFixedWidth(46)
        self.home_button.setCheckable(True)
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
        header.addWidget(module_bar, 0, Qt.AlignmentFlag.AlignCenter)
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
        log = QPushButton("日志")
        log.setObjectName("openRuntimeLog")
        log.setToolTip(shortcut_text("查看运行日志（Ctrl+L）"))
        log.clicked.connect(self.toggle_log)
        settings = QPushButton("设置")
        settings.setObjectName("openSettings")
        settings.setAccessibleName("功能与组件")
        settings.setToolTip("查看功能与组件")
        settings.clicked.connect(self.open_settings)
        help_button = QPushButton("帮助")
        help_button.setObjectName("openWorkspaceHelp")
        help_button.setToolTip("查看工作区帮助与快捷键（F1）")
        help_button.clicked.connect(self.open_help)
        self._secondary_top_actions = (log, settings, help_button)
        self._compact_width = False
        self._header_mode = None
        for button in (self.save_button, self.undo_button, self.redo_button, self.history_button, self.export_button):
            right.addWidget(button)
        self._layout_buttons = {side: LayoutButton(side) for side in ("left", "right", "bottom")}
        for side, button in self._layout_buttons.items():
            button.clicked.connect(lambda checked=False, side=side: self.toggle_panel(side))
            right.addWidget(button)
        for button in self._secondary_top_actions:
            right.addWidget(button)
        header.addLayout(right, 1)
        root.addWidget(top)

        self.pages = QStackedWidget()
        self.pages.setObjectName("modulePages")
        self.pages.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        root.addWidget(self.pages, 1)
        self.filmstrip = Filmstrip(self, docked=True)
        self.filmstrip.set_annotations(self.asset_annotations, refresh=False)
        self.filmstrip.pathSelected.connect(self._select_filmstrip_photo)
        self.filmstrip.contextRequested.connect(self._open_filmstrip_menu)
        self.history_panel = HistoryPanel(self)
        self.bottom_panel = BottomPanel(self.filmstrip, self.history_panel, self)
        self.log_text = self.bottom_panel.log_text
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

        self.home = HomeModule(self)
        self.pages.addWidget(self.home)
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
                sides = WorkspacePanels(widget, self, key, right=widget.inspector_shell)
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
            ("bottom", "底部胶片带", "Ctrl+J", self._toggle_filmstrip_tab),
            ("history", "操作历史", "Ctrl+Alt+H", self.toggle_history),
            ("log", "底部运行日志", "Ctrl+L", self.toggle_log),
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
        bindings = (("Ctrl+N", self.new_project), ("Ctrl+O", self.choose_project),
                    ("Ctrl+S", self.save_project), ("Ctrl+Shift+S", self.save_project_as),
                    (home_shortcut(), lambda: self.set_module("home")), ("Ctrl+I", self.choose_import),
                    ("Ctrl+W", self.close_project),
                    ("Ctrl+Shift+E", self.open_export), ("Ctrl+L", self.toggle_log),
                    ("Ctrl+Alt+H", self.toggle_history),
                    ("Ctrl+B", lambda: self.toggle_panel("left")), ("F7", lambda: self.toggle_panel("left")),
                    ("Ctrl+Alt+B", lambda: self.toggle_panel("right")), ("F8", lambda: self.toggle_panel("right")),
                    ("Ctrl+J", lambda: self.toggle_panel("bottom")), ("F6", lambda: self.toggle_panel("bottom")),
                    ("F1", self.open_help),
                    ("Ctrl+0", lambda: self._use_canvas("fit")),
                    ("Ctrl+1", lambda: self._canvas_number_shortcut(1)),
                    ("Ctrl+2", lambda: self._canvas_number_shortcut(2)),
                    ("Ctrl+3", lambda: self._canvas_number_shortcut(3)),
                    ("Ctrl+4", lambda: self._canvas_number_shortcut(4)),
                    ("Ctrl+Z", lambda: self._use_module("undo")),
                    ("Ctrl+Shift+Z", lambda: self._use_module("redo")),
                    ("Ctrl+Y", lambda: self._use_module("redo")))
        for shortcut, function in bindings:
            action = QAction(self)
            action.setShortcut(QKeySequence(shortcut))
            action.triggered.connect(lambda checked=False, call=function: call())
            self.addAction(action)

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) and isinstance(watched, QWidget):
            if QWidget.window(watched) is not self:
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
            if (self.current_module == "live_video" and watched.objectName() == "live_density_editor" and
                    event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right,
                                    Qt.Key.Key_Up, Qt.Key.Key_Down)):
                return False
            if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
                focus = QApplication.focusWidget() or watched
                while focus is not None and focus is not self:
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
        if event.type() == QEvent.Type.WindowDeactivate and watched is self:
            current = self.modules.get(self.current_module)
            if current is not None:
                self._release_canvas_keys(current.canvas)
        return False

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
        elif module is not None:
            module.select_photo(path)

    def _open_filmstrip_menu(self, path, position):
        module = self.modules.get(self.current_module)
        menu = getattr(module, "filmstrip_menu", None)
        if menu is not None:
            menu(path, position)

    @staticmethod
    def _drop_paths(event):
        return [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]

    def dragEnterEvent(self, event):
        if self._drop_paths(event):
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = self._drop_paths(event)
        if not paths:
            return
        self.route_import(paths)
        event.acceptProposedAction()

    def set_module(self, key):
        if key not in _MODULE_HINTS:
            return
        is_home = key == "home"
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
        self.pages.setCurrentWidget(module)
        self._adjust_workbench_layout()
        self._apply_panel_layout()
        self.history_panel.refresh()
        if not is_home:
            module.refresh_filmstrip()
        self.refresh_actions()
        self._refresh_metadata()
        self.remember_view()

    def set_filmstrip(self, module, items, current_path=None, *, preserve_scroll=False):
        if getattr(self, "modules", {}).get(self.current_module) is module:
            self.filmstrip.set_workspace(self.current_module)
            self.filmstrip.set_items(items, current_path, preserve_scroll=preserve_scroll,
                                     preserve_selection=(self.current_module == "screening"
                                                         and module._selection_source == "filmstrip"))

    def add_filmstrip_annotations(self, menu, path):
        item = self.filmstrip.raw_item(path)
        key = self.filmstrip.annotation_key(path)
        record = normalize_annotation(self.asset_annotations.get(key))
        if menu.actions():
            menu.addSeparator()
        menu.addAction("编辑名称和备注…", lambda: self._edit_filmstrip_annotation(key, item))
        ratings = ((0, "未评分"), *((value, f"{value} 星") for value in range(1, 6)))
        for title, field, entries in (("旗标", "flag", FLAG_LABELS.items()), ("星级", "rating", ratings)):
            submenu = menu.addMenu(title)
            group = QActionGroup(submenu)
            for value, label in entries:
                action = submenu.addAction(label)
                group.addAction(action)
                action.setCheckable(True)
                action.setChecked(record[field] == value)
                action.triggered.connect(lambda checked=False, field=field, value=value: self._set_filmstrip_annotation(
                    key, {field: value}))

    def _edit_filmstrip_annotation(self, key, item):
        record = normalize_annotation(self.asset_annotations.get(key))
        dialog = AssetAnnotationDialog(self, item, self.filmstrip.default_name(item), record)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._set_filmstrip_annotation(key, dialog.values())

    def _set_filmstrip_annotation(self, key, changes):
        previous = normalize_annotation(self.asset_annotations.get(key))
        record = normalize_annotation({**previous, **changes})
        if record == previous:
            return
        def restore(value):
            if has_annotation(value):
                self.asset_annotations[key] = value
            else:
                self.asset_annotations.pop(key, None)
            self.filmstrip.set_annotations(self.asset_annotations)

        restore(record)
        field = next(iter(changes)) if len(changes) == 1 else "details"
        label = {"rating": "修改照片星级", "flag": "修改照片旗标", "details": "编辑名称与备注",
                 "name": "编辑素材名称", "note": "编辑素材备注"}.get(field, "编辑名称与备注")
        self.record_history(self.modules.get(self.current_module), label, previous, record, restore)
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

    def work_cache(self):
        return self.autosave_path.parent / "workbench-cache"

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
        self.log_text.setPlainText(runtime_log_text())
        self.log_text.verticalScrollBar().setValue(self.log_text.verticalScrollBar().maximum())

    def toggle_log(self):
        self.select_bottom_tab(LOG_TAB)

    def _toggle_filmstrip_tab(self):
        self._toggle_bottom_tab(FILMSTRIP_TAB)

    def toggle_history(self):
        self._toggle_bottom_tab(HISTORY_TAB)

    def _toggle_bottom_tab(self, index):
        key = self.current_module
        state = self._panel_states.get(key)
        is_open = state.bottom_open if state is not None else self._home_log_open
        selected = self._bottom_tabs.get(key, FILMSTRIP_TAB if state is not None else LOG_TAB)
        if is_open and selected == index:
            self.set_panel_open("bottom", False)
        else:
            self.select_bottom_tab(index)

    def jump_from_history_panel(self, index):
        self._jump_history(index)
        self.select_bottom_tab(HISTORY_TAB)

    def clear_operation_history(self):
        self._finish_history_gesture()
        self.history.clear()

    def select_bottom_tab(self, index):
        key = self.current_module
        if key == "home" and index == FILMSTRIP_TAB:
            return
        self._bottom_tabs[key] = index
        if index == LOG_TAB:
            self._refresh_log()
        self.set_panel_open("bottom", True)

    @staticmethod
    def _panel_settings_prefix(key):
        return f"workspaces/{key}/layout"

    def _restore_panel_layout(self, key, defaults):
        state = replace(defaults)
        prefix = self._panel_settings_prefix(key)
        for field in fields(state):
            fallback = getattr(defaults, field.name)
            try:
                value = self.settings.value(f"{prefix}/{field.name}", fallback, type=type(fallback))
            except (TypeError, ValueError):
                value = fallback
            setattr(state, field.name, value)
        state.left_open = defaults.left_open and state.left_open
        state.left_width = (self._clamp_panel_dimension("left", state.left_width)
                            if key == "screening" else defaults.left_width)
        state.right_width = self._clamp_panel_dimension("right", state.right_width)
        state.log_height = self._clamp_panel_dimension("bottom", state.log_height)
        return state

    def _save_panel_layout(self):
        key = self.current_module
        state = self._panel_states[key]
        prefix = self._panel_settings_prefix(key)
        for field in fields(state):
            self.settings.setValue(f"{prefix}/{field.name}", getattr(state, field.name))

    def _reset_panel_layout(self):
        key = self.current_module
        if key not in self._workspace_panels:
            return
        self._panel_states[key] = replace(self._workspace_panels[key].defaults)
        self._panel_snapshots.pop((key, "sides"), None)
        self._panel_snapshots.pop((key, "zen"), None)
        self._bottom_tabs[key] = FILMSTRIP_TAB
        self._apply_panel_layout()
        self._save_panel_layout()

    def _apply_panel_layout(self, adjusting=None):
        key = self.current_module
        state = self._panel_states.get(key)
        sides = self._workspace_panels.get(key)
        home = state is None
        if sides is not None:
            sides.apply(state, self.width(), adjusting)
        bottom_open = self._home_log_open if home else state.bottom_open
        index = self._bottom_tabs.get(key, LOG_TAB if home else FILMSTRIP_TAB)
        height = self._effective_log_height(180 if home else state.log_height)
        if index == HISTORY_TAB and not home:
            module = self.modules[key]
            workspace_chrome = module.height() - module.canvas.viewport_rect().height()
            available = int(self.height() * .45) - self._top_frame.height() - self._status.height()
            height = min(height, max(54, int(available - workspace_chrome)))
        self.bottom_panel.apply(bottom_open, index, height, home=home)
        self.collapsed_bottom_panel.setVisible(not home and not bottom_open)
        for side, button in self._layout_buttons.items():
            supported = not home and (side == "bottom" or side in sides.widgets)
            opened = supported and getattr(state, f"{side}_open")
            button.setEnabled(supported)
            button.setChecked(opened)
            button.setToolTip(panel_hint(side, opened) if supported else
                              {"left": "当前工作区无左侧功能区", "right": "当前工作区无右侧参数栏",
                               "bottom": "当前工作区无胶片带"}[side])
            self._view_actions[side].setEnabled(supported)
            self._view_actions[side].setChecked(opened and (side != "bottom" or index == FILMSTRIP_TAB))
        self._view_actions["log"].setChecked(bottom_open and index == LOG_TAB)
        self._view_actions["history"].setChecked(bottom_open and index == HISTORY_TAB)
        self.history_button.setChecked(bottom_open and index == HISTORY_TAB)
        for name in ("sides", "zen", "reset"):
            self._view_actions[name].setEnabled(not home)
        self._view_actions["zen"].setChecked((key, "zen") in self._panel_snapshots)

    def toggle_panel(self, side):
        state = self._panel_states.get(self.current_module)
        if state is not None:
            self.set_panel_open(side, not getattr(state, f"{side}_open"))

    def set_panel_open(self, side, opened):
        key = self.current_module
        state = self._panel_states.get(key)
        if state is None:
            if side == "bottom":
                self._home_log_open = opened
                self._apply_panel_layout()
            return
        if side != "bottom" and side not in self._workspace_panels[key].widgets:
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
        if key not in self._panel_states:
            return
        state = self._panel_states[key]
        sides = self._workspace_panels[key]
        scope = tuple(sides.widgets) + (("bottom",) if group == "zen" else ())
        names = tuple(f"{side}_open" for side in scope)
        current = tuple(getattr(state, name) for name in names)
        storage = key, group
        if any(current):
            self._panel_snapshots[storage] = current
            values = (False,) * len(names)
        else:
            values = self._panel_snapshots.pop(storage, (True,) * len(names))
        if group == "sides":
            self._panel_snapshots.pop((key, "zen"), None)
        elif current[:-1] != values[:-1]:
            self._panel_snapshots.pop((key, "sides"), None)
        for name, value in zip(names, values):
            setattr(state, name, value)
        self._apply_panel_layout()
        self._save_panel_layout()

    @staticmethod
    def _clamp_panel_dimension(side, value):
        low, high = (130, 300) if side == "bottom" else SIDE_LIMITS[side]
        return max(low, min(high, value))

    def _effective_log_height(self, preferred):
        return round(preferred * self._log_scale())

    def _log_scale(self):
        height = self.height()
        return min(1.0, height / 670, .53 + max(0, height - 447) / 223 * .47)

    def start_panel_drag(self, side):
        key = self.current_module
        state = self._panel_states.get(key)
        if side == "bottom":
            preferred = state.log_height if state else 180
            start = self.bottom_panel.height()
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
            state.log_height = self._clamp_panel_dimension(side, preferred + round(delta / self._log_scale()))
        else:
            low, _ = SIDE_LIMITS[side]
            field = f"{side}_width"
            if start + delta < min(start, low) - 55:
                setattr(state, field, preferred)
                self._workspace_panels[key].sashes[side].cancel_drag()
                self.set_panel_open(side, False)
                return
            setattr(state, field, self._clamp_panel_dimension(side, start + delta) if delta else preferred)
        self._apply_panel_layout(side)
        self._save_panel_layout()

    def reset_panel_size(self, side):
        key = self.current_module
        state = self._panel_states.get(key)
        if state is None:
            return
        field = "log_height" if side == "bottom" else f"{side}_width"
        setattr(state, field, getattr(self._workspace_panels[key].defaults, field))
        self._apply_panel_layout()
        self._save_panel_layout()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "_secondary_top_actions") and hasattr(self, "filmstrip"):
            self._adjust_workbench_layout()
        if self._panel_states:
            self._apply_panel_layout()

    def _adjust_workbench_layout(self):
        compact_width = self.width() < 1210
        narrow = self.width() < 790
        tab_padding = 8 if narrow else 12 if self.width() < 900 else 16 if compact_width else 26
        header_mode = compact_width, narrow, tab_padding
        if header_mode != self._header_mode:
            self._header_mode = header_mode
            self._compact_width = compact_width
            for control in (self._brand_icon, self._brand_text, self.project_caption, *self._secondary_top_actions):
                control.setVisible(not compact_width)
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
            for button in self._layout_buttons.values():
                button.setFixedWidth(22 if narrow else 25)
        compact_height = self.height() < 610
        short = self.height() < 480
        self._top_frame.setFixedHeight(34 if short else 39 if compact_height else 48)
        short_strip = short and self.current_module in ("live_video", "timelapse_video")
        self.filmstrip.set_compact(compact_height, short=short_strip)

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
        if self._initial_history_import == key and label.startswith("导入"):
            self._initial_history_import = None
            return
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
        ready = has_progress or bool(module and module.can_export())
        self.export_button.setEnabled(ready)
        self.export_button.setText("查看进度" if has_progress else "导出…")
        reason = {"screening": "先保留至少一张照片。", "composite": "先选择底图并启用至少一颗流星。",
                  "alignment": "先导入待对齐的照片并选择对齐图。", "darkroom": "先导入照片并选择处理方式。",
                  "live_video": "先导入实拍视频并确认导出范围。",
                  "timelapse_video": "先导入延时视频并确认导出范围。"}
        tip = (f"查看{MODULES[self._export_dialog.mode]}导出进度（Ctrl+Shift+E）" if has_progress else
               "导出当前模块结果（Ctrl+Shift+E）" if ready else
               reason.get(self.current_module, "当前模块尚未提供导出。"))
        self.export_button.setToolTip(shortcut_text(tip))

    def open_export(self):
        existing = self._export_dialog
        if existing is not None and (existing.running or (existing.isVisible() and existing.mode == self.current_module)):
            existing.show()
            existing.raise_()
            return existing
        module = self.modules.get(self.current_module)
        if module is None or not module.can_export():
            self.show_status(self.export_button.toolTip())
            return None
        if existing is not None:
            self._retire_export_dialog()
        try:
            dialog = self._export_dialog = ExportDialog(self, module, self.current_module)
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
        self._retire_export_dialog()
        dialog = self.open_export()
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
        name = self.project_name + (" *" if self.dirty else "")
        self.setWindowTitle(f"星野工具箱 · {name}")
        self.project_caption.set_full_text(name, str(self.project_path) if self.project_path else name)
        self._save_status.setText(status or ("有未保存更改" if self.dirty else "已保存" if self.project_path else "新项目"))

    def changed(self):
        if self._loading or self._history_replaying:
            return
        self.dirty = True
        self._advance_recovery_revision()
        self._update_project_caption()
        self.refresh_actions()
        self._refresh_metadata()
        self._autosave.start()
        if self.project_path is not None and self._initial_import_project == self.project_path:
            path, self._initial_import_project = self.project_path, None
            QTimer.singleShot(0, lambda: self.save_project() if self.project_path == path and self.dirty else None)

    def remember_view(self):
        if not self._loading and (self.dirty or self.project_path is not None):
            self._advance_recovery_revision()
            if self.dirty and self._save_status.text() == "已自动保存":
                self._update_project_caption()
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

    def _write_recovery(self):
        if not self.dirty:
            return
        try:
            state, options = self._snapshot()
            state = freeze({**state, "_metadata_options": options, "dirty": True,
                            "project_path": str(self.project_path) if self.project_path else ""})
            self._recovery_writer.submit(RecoveryRequest(self._project_generation, self._project_revision,
                                                         self.autosave_path, state))
        except (OSError, TypeError, ValueError) as error:
            self._update_project_caption("自动保存失败")
            self.show_error(f"自动保存失败：{error}", traceback.format_exc())

    def _finish_recovery(self, version, path, error):
        if not self.dirty or version != (self._project_generation, self._project_revision):
            return
        if error is not None:
            self._update_project_caption("自动保存失败")
            self.show_error(f"自动保存失败：{error}", "".join(traceback.format_exception(error)))
        else:
            self._current_recovery_path = path
            self._update_project_caption("已自动保存")

    def _populate_project_menu(self):
        self.project_menu.clear()
        for label, call, key in (("新建项目", self.new_project, "Ctrl+N"),
                                 ("打开项目…", self.choose_project, "Ctrl+O"),
                                 ("保存项目", self.save_project, "Ctrl+S"),
                                 ("另存项目为…", self.save_project_as, "Ctrl+Shift+S")):
            action = self.project_menu.addAction(label)
            action.setShortcut(QKeySequence(key))
            action.triggered.connect(lambda checked=False, call=call: call())
        self.project_menu.addSeparator()
        self.project_menu.addAction("导入素材到当前模块…", QKeySequence("Ctrl+I"), self.choose_import)
        export = self.project_menu.addAction("导出当前模块结果…", QKeySequence("Ctrl+Shift+E"), self.open_export)
        export.setEnabled(self.export_button.isEnabled())
        self.project_menu.addSeparator()
        recent = self.project_menu.addMenu("最近打开的项目")
        for path, meta, _ in self.recent_projects():
            action = recent.addAction(meta.get("name") or Path(path).stem)
            action.setToolTip(path)
            action.triggered.connect(lambda checked=False, path=path: self.home.open_recent(path))
        if recent.actions():
            recent.addSeparator()
        recent.addAction("清空失效记录", self.clear_missing_recents)
        self.project_menu.addAction("关闭项目并返回主页", QKeySequence("Ctrl+W"), self.close_project)
        if self._compact_width:
            self.project_menu.addSeparator()
            self.project_menu.addAction("查看运行日志", self.toggle_log)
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
            if self._open_with_check(name):
                self.remove_recent(previous)
                if pinned:
                    self.pin_recent(str(self.project_path), True)

    def _confirm_replace(self):
        if self._export_dialog is not None and self._export_dialog.running:
            self._export_dialog.show()
            self.show_status("请等待当前导出完成。")
            return False
        if not self.dirty:
            return True
        box = QMessageBox(QMessageBox.Icon.Question, "保存当前项目", "当前项目有未保存的更改。", parent=self)
        save = box.addButton("保存项目", QMessageBox.ButtonRole.AcceptRole)
        discard = box.addButton("放弃更改", QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton("继续编辑", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(save)
        box.setEscapeButton(cancel)
        box.exec()
        clicked = box.clickedButton()
        return clicked is discard or (clicked is save and self.save_project())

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

    def _apply_state(self, state, path, *, show_workspace=True):
        self._loading = True
        self._autosave.stop()
        try:
            if self._export_dialog is not None:
                self._retire_export_dialog()
            self._image_info.clear()
            self._module_status.clear()
            self._module_tasks.clear()
            self._initial_import_project = None
            self._initial_history_import = None
            self.asset_annotations = SnapshotDict(project_annotations(state.get("asset_annotations")))
            self.filmstrip.set_annotations(self.asset_annotations, refresh=False)
            self.filmstrip.reset_filters()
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
        missing = self._missing_count(state)
        self._missing_status.setText(f"找不到 {missing} 个素材文件" if missing else "")
        self._missing_status.setVisible(bool(missing))

    def new_project(self):
        dialog = NewProjectDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted or not self._confirm_replace():
            return
        name, target, folder, media = dialog.values
        state = {"module": target}
        state["project_meta"] = project_metadata(state, name=name)
        path = None
        if folder:
            path = (Path(folder).expanduser() / f"{name}{PROJECT_SUFFIX}").resolve()
            try:
                if path.exists() or path.is_symlink():
                    raise ValueError("同一文件夹内已有同名项目，请改用其他名称。")
                write_project(path, {**state, **{key: state.get(key, {}) for key in MODULES}})
            except (OSError, ValueError) as error:
                self.show_error(f"无法新建项目：{error}", traceback.format_exc())
                return
        self._apply_state(state, path)
        self._clear_current_recovery()
        if path is not None:
            self.settings.setValue("lastProjectSaveFolder", str(path.parent))
            self._push_recent(path, state["project_meta"])
            self._show_saved(path)
        else:
            self.show_status(f"已新建项目 · {name}")
        if media:
            self._initial_import_project = path
            self._initial_history_import = target
            self.route_import(media, target=target)
            if target != "screening" or not self.screening._busy_import:
                self._initial_history_import = None
        self.history.clear(f"新建项目 · {name}")

    def start_workflow(self, key):
        if key == "winter":
            self.set_module("darkroom")
            self.darkroom.open_winter()
        elif key in ("panorama", "composite"):
            self.set_module("composite")
            self.composite.set_mode("panorama" if key == "panorama" else "combined")
        else:
            self.set_module(key)

    def choose_import(self, *, target=None):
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
            project = next((path for path in paths if Path(path).suffix.casefold() == PROJECT_SUFFIX), None)
            if project is not None:
                return self._open_with_check(project)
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
        name, _ = QFileDialog.getOpenFileName(self, "打开项目", str(self.project_path or ""), PROJECT_FILTER)
        if name:
            self._open_with_check(name)

    def _open_with_check(self, path):
        if self._confirm_replace():
            return self.load_project(path)
        return False

    def load_project(self, path):
        if self._export_dialog is not None and self._export_dialog.running:
            self.show_status("请等待当前导出完成。")
            return False
        path = Path(path).expanduser().resolve()
        previous = None
        try:
            state = read_project(path)
            previous = self._state(), self.project_path, self.dirty
            self._apply_state(state, path)
        except (OSError, TypeError, ValueError, KeyError) as error:
            details = traceback.format_exc()
            if previous is not None:
                self._apply_state(previous[0], previous[1])
                self.dirty = previous[2]
                if self.dirty:
                    self._autosave.start()
            self.show_error(f"打开项目失败：{error}", details)
            return False
        meta = state.get("project_meta") or project_metadata(state, name=self.project_name)
        self._push_recent(path, meta)
        self._clear_current_recovery()
        self.history.clear(f"打开项目 · {self.project_name}")
        missing = self._missing_count(state)
        suffix = f" · 找不到 {missing} 个素材文件" if missing else ""
        self.show_status(f"已打开项目 · {path.name}{suffix}")
        return True

    def save_project_as(self):
        suggested = str(self.project_path or Path(self.export_parent()) / f"{self.project_name}{PROJECT_SUFFIX}")
        name, _ = QFileDialog.getSaveFileName(self, "保存项目", suggested, PROJECT_FILTER)
        return bool(name and self.save_project(name))

    def save_project(self, path=None):
        if path is None:
            if self.project_path is None:
                return self.save_project_as()
            path = self.project_path
        path = Path(path).expanduser()
        if not path.suffix:
            path = path.with_suffix(PROJECT_SUFFIX)
        old_thumbnail = self._thumbnail
        try:
            if path.suffix.casefold() != PROJECT_SUFFIX:
                raise ValueError(f"请使用 {PROJECT_SUFFIX} 项目文件扩展名。")
            if path.is_symlink():
                raise ValueError("请选择一个项目文件，不能覆盖照片或文件链接。")
            path = path.resolve()
            if is_recovery_path(self.autosave_path.resolve(), path):
                raise ValueError("请选择不同于自动恢复文件的位置。")
            # A pre-existing file with this extension must itself be a Qt project.
            if path.exists():
                read_project(path)
            state = self._state()
            module = self.modules.get(self._active_workspace)
            candidates = (item for item in source_paths(state, self._active_workspace) if item)
            image = module.canvas.image_for_thumbnail() if module is not None else None
            thumbnail = project_thumbnail(image, candidates) or self._thumbnail
            name = self.project_name if self.project_path is None and self.project_name != "未命名项目" else path.stem
            if self.project_path == path:
                name = self.project_name
            state["project_meta"].update(name=name, thumbnail_jpg_b64=thumbnail)
            write_project(path, state)
        except (OSError, TypeError, ValueError) as error:
            self._thumbnail = old_thumbnail
            self.show_error(f"保存项目失败：{error}", traceback.format_exc())
            return False
        self.project_path = path
        self.project_name = name
        self._thumbnail = thumbnail
        self.dirty = False
        self.settings.setValue("lastProjectSaveFolder", str(path.parent))
        self._push_recent(path, state["project_meta"])
        self._autosave.stop()
        self._clear_current_recovery()
        self._show_saved(path)
        return True

    def _show_saved(self, path):
        status = f"已保存 · {datetime.now():%H:%M:%S}"
        self._update_project_caption(status)
        self.show_status(f"{status} · {path.name}")

    @staticmethod
    def _missing_count(state):
        return sum(not Path(path).is_file() for path in set(filter(None, source_paths(state))))

    def _clear_current_recovery(self, *, adopt=None):
        self._project_generation += 1
        self._project_revision = 0
        path = self._recovery_writer.reset((self._project_generation, 0), adopted=adopt)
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

    def restore_draft(self):
        if self.recovery_state is None:
            return
        recovery_path = self._pending_recovery_path
        if not self._confirm_replace():
            return
        try:
            state = read_project(recovery_path)
        except (OSError, TypeError, ValueError, KeyError) as error:
            self.show_error(f"无法恢复草稿：{error}", traceback.format_exc())
            return
        saved_path = state.get("project_path")
        path = Path(saved_path) if saved_path else None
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
            return
        self._clear_current_recovery(adopt=recovery_path)
        self.history.clear(f"恢复草稿 · {self.project_name}")
        self._find_pending_draft()
        self.dirty = True
        self._update_project_caption("已恢复工作进度")
        missing = self._missing_count(state)
        suffix = f" · 找不到 {missing} 个素材文件" if missing else ""
        self.show_status(f"已恢复工作进度{suffix}")

    def close_project(self):
        if self._confirm_replace():
            self._apply_state({}, None, show_workspace=False)
            self._clear_current_recovery()
            self.history.clear("初始状态")

    def closeEvent(self, event):
        if self._export_dialog is not None and self._export_dialog.running:
            self.show_status("照片仍在导出，请等待完成后关闭窗口。")
            self._export_dialog.show()
            event.ignore()
            return
        if not self._confirm_replace():
            event.ignore()
            return
        self._autosave.stop()
        self.settings.sync()
        self._clear_current_recovery()
        self._recovery_writer.close()
        for module in self.modules.values():
            shutdown = getattr(module, "shutdown", None)
            if shutdown is not None:
                shutdown()
        QApplication.instance().removeEventFilter(self)
        super().closeEvent(event)


def main(argv=None):
    app = QApplication(sys.argv if argv is None else argv)
    app.setApplicationName("MeteorStudio Qt")
    app.setOrganizationName("MeteorStudio")
    app.setApplicationDisplayName("星野工具箱")
    if os.environ.get("METEOR_QT_SMOKE_REPORT"):
        from studio_qt.packaged_smoke import run

        return run(app, MainWindow)
    window = MainWindow()
    window.show()
    if len(app.arguments()) > 1:
        window.route_import(app.arguments()[1:], target="home", video_default="live_video")
    return app.exec()
