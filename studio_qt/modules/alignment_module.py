"""Per-photo star alignment and whole-set PTGui control points."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from threading import Event

from studio_qt.history import history_edit
from studio_qt.photo_workflow_inputs import developed_base
from studio_qt.state_snapshot import SnapshotDict

from PySide6.QtCore import QThreadPool, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox,
                               QFileDialog, QHBoxLayout, QMenu, QStackedWidget, QTreeWidget, QTreeWidgetItem,
                               QVBoxLayout, QWidget)

from meteor_composer_core import image_info
from meteor_raw_io import RAW_SUFFIXES
from output_paths import new_output_dir, output_parent
from platform_utils import external_program_environment, mac_application_bundle
from studio_qt.jobs import Job
from studio_qt.shortcuts import is_delete_key
from studio_qt.modules.workflow_widgets import (WorkflowModule, button, discover_paths,
                                                filter_for, label, section, show_folder)
from studio_qt.theme import STATE_COLORS


PHOTOS = frozenset({".tif", ".tiff", ".png", ".jpg", ".jpeg"}) | RAW_SUFFIXES
BRIDGE_PHOTOS = PHOTOS
MATCH_MODES = ("adjacent", "all", "reference")
PROJECTIONS = ("rectilinear", "mercator", "equirectangular", "stereographic")
CANVAS_SCALES = (1.0, 1.35, 1.7)
SENSOR_DIAGONAL = 43.2666


def _original_tracks(size, segments):
    if not segments:
        return []
    width, height = size
    return [{"track_index": index, "score": 100,
             "start_normalized": [x1 / max(1, width - 1), y1 / max(1, height - 1)],
             "end_normalized": [x2 / max(1, width - 1), y2 / max(1, height - 1)]}
            for index, (x1, y1, x2, y2) in enumerate(segments)]


def _handoff_segments(size, tracks, count):
    segments = [None] * count
    if tracks:
        width, height = size
        for track in tracks:
            index = track.get("track_index")
            start = track.get("aligned_start_normalized")
            end = track.get("aligned_end_normalized")
            if (isinstance(index, int) and 0 <= index < count and isinstance(start, list)
                    and isinstance(end, list) and len(start) == len(end) == 2
                    and all(math.isfinite(v) for v in (*start, *end))):
                segments[index] = [start[0] * max(1, width - 1), start[1] * max(1, height - 1),
                                   end[0] * max(1, width - 1), end[1] * max(1, height - 1)]
    return segments


class AlignmentModule(WorkflowModule):
    _operation_update = Signal(object)

    def __init__(self, window):
        super().__init__(window)
        self.setObjectName("alignmentModule")
        self.mode = 0
        self.sources = []
        self.tracks = {}
        self.source_sizes = {}
        self.reference = ""
        self.reference_size = ()
        self.workflow_base = None
        self.group_paths = []
        self.project = ""
        self._project_paths = []
        self.current = ["", ""]
        self.results = {}
        self.base_layer = ""
        self.base_size = ()
        self.group_result = {}
        self.results_dir = ["", ""]
        self._loading = False
        self._reference_exif = None
        self._reference_probe_key = None
        self._reference_pending = False
        self._operation = None
        self._operations = QThreadPool(self)
        self._operations.setMaxThreadCount(1)
        self._operation_update.connect(self._apply_operation_update, Qt.ConnectionType.QueuedConnection)
        self._modes = self.add_modes(("逐张对齐", "整组控制点"), self._set_mode)
        self.toolbar.setContentsMargins(9, 4, 9, 4)
        self.toolbar.addStretch()
        self.add_photos = button("导入照片", self._choose_photos)
        self.add_folder = button("导入文件夹", self._choose_folder)
        self.toolbar.addWidget(self.add_photos)
        self.toolbar.addWidget(self.add_folder)

        self.views = QStackedWidget()
        self.panel.addWidget(self.views, 1)
        self._build_align_view()
        self._build_group_view()
        self._option_controls = {
            self.reference_focal: ("修改参考图焦距", self.reference_focal.value, self.reference_focal.setValue),
            self.focal: ("修改补充焦距", self.focal.value, self.focal.setValue),
            self.sensor: ("修改传感器对角线", self.sensor.value, self.sensor.setValue),
            self.local_projection: ("切换极速局部对齐", self.local_projection.isChecked,
                                    self.local_projection.setChecked),
            self.lab_enabled: ("切换实验投影", self.lab_enabled.isChecked, self.lab_enabled.setChecked),
            self.lab_projection: ("修改实验投影", self.lab_projection.currentIndex, self.lab_projection.setCurrentIndex),
            self.lab_canvas: ("修改公共画布", self.lab_canvas.currentIndex, self.lab_canvas.setCurrentIndex),
            self.remove_old: ("切换移除原有控制点", self.remove_old.isChecked, self.remove_old.setChecked),
            self.match_mode: ("修改照片匹配顺序", self.match_mode.currentIndex, self.match_mode.setCurrentIndex),
        }
        self._history_options = {control: option[1]() for control, option in self._option_controls.items()}
        self.software = button("查看对齐组件", lambda: window.open_settings(components=("siril", "ptgui")))
        self.software.setToolTip("查看 Siril 和 PTGui 的安装与检查结果")
        self.panel.addWidget(self.software)
        self.output = button("打开结果文件夹", self._open_result)
        self.footer.add_button(self.output, row=2)
        self.footer.show()
        self._refresh()

    def _view(self, title):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        heading = label(title)
        heading.setProperty("heading", True)
        layout.addWidget(heading)
        self.views.addWidget(panel)
        return layout

    def _build_align_view(self):
        form = self._view("逐张对齐 · 用于流星合成")
        self.reference_section, reference_controls = section(form, "对齐参考图", opened=True)
        self.choose_reference = button("选择对齐参考图", self._choose_reference)
        self.mid_reference = button("用中间帧作参考", self._use_middle_reference)
        reference_controls.addWidget(self.choose_reference)
        reference_controls.addWidget(self.mid_reference)
        self.ref_name = label("", muted=True)
        reference_controls.addWidget(self.ref_name)
        self.ref_focal_label = label("", muted=True, wrap=True)
        reference_controls.addWidget(self.ref_focal_label)
        self.reference_focal = QDoubleSpinBox()
        self.reference_focal.setObjectName("alignmentReferenceFocal")
        self.reference_focal.setAccessibleName("参考图焦距")
        self.reference_focal.setRange(0, 1000)
        self.reference_focal.setDecimals(1)
        self.reference_focal.setSuffix(" mm")
        self.reference_focal.setSpecialValueText("填写参考图焦距")
        self.reference_focal.valueChanged.connect(self._option_changed)
        reference_controls.addWidget(self.reference_focal)
        self.align_status = label("", muted=True, wrap=True)
        form.addWidget(self.align_status)
        self.align_list = QTreeWidget()
        self.align_list.setObjectName("alignmentResults")
        self.align_list.setHeaderLabels(("照片", "状态", "匹配误差", "焦距", "星点有效区", "控制点", "说明"))
        self.align_list.setRootIsDecorated(False)
        self.align_list.setUniformRowHeights(True)
        self.align_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.align_list.setMinimumHeight(102)
        for column, width in enumerate((90, 78, 76, 65, 85, 64, 160)):
            self.align_list.setColumnWidth(column, width)
        for column in range(3, self.align_list.columnCount()):
            self.align_list.setColumnHidden(column, True)
        self.align_list.currentItemChanged.connect(self._select_alignment_row)
        self.align_list.itemSelectionChanged.connect(self._refresh_review_actions)
        self._set_table_menu(self.align_list, 0)
        form.addWidget(self.align_list)
        comparison_controls = QHBoxLayout()
        comparison_controls.setSpacing(8)
        self.original = QCheckBox("对比参考图 (\\)")
        self.original.toggled.connect(self.canvas.set_comparison)
        self.split = QCheckBox("分割对比")
        self.split.toggled.connect(self.canvas.set_split_view)
        comparison_controls.addWidget(self.original)
        comparison_controls.addWidget(self.split)
        comparison_controls.addStretch()
        form.addLayout(comparison_controls)
        _, details = section(form, "当前行详情")
        self.align_note = label("", muted=True, wrap=True)
        self.align_note.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        details.addWidget(self.align_note)
        self.find_review = button("定位待复查", self._locate_review)
        self.mark_creative = button("标记为创意放置", lambda: self._decide_alignment("创意放置"))
        self.mark_discarded = button("丢弃待处理项", lambda: self._decide_alignment("已丢弃"))
        self.open_row_project = button("打开该行工程文件夹", self._open_row_project)
        for action in (self.find_review, self.mark_creative, self.mark_discarded, self.open_row_project):
            details.addWidget(action)
        self.unaligned = QCheckBox("查看未对齐原片")
        self.unaligned.toggled.connect(self._comparison_source_changed)
        details.addWidget(self.unaligned)
        _, advanced = section(form, "高级")
        self.local_projection = QCheckBox("极速局部对齐")
        self.local_projection.setObjectName("alignmentLocalProjection")
        self.local_projection.setToolTip("仅重投影已确认流星附近区域，保留独立 PTGui 工程。"
                                         "缺少已确认流星或星点复核失败时，输出完整对齐图。")
        self.local_projection.toggled.connect(self._option_changed)
        advanced.addWidget(self.local_projection)
        advanced.addWidget(label("仅投影已确认流星附近，省去整图 TIFF。", muted=True, wrap=True))
        self.clear_alignment = button("清空列表", lambda: self._remove_paths(0, self.sources))
        advanced.addWidget(self.clear_alignment)
        advanced.addWidget(label("缺少 EXIF 时使用的焦距"))
        self.focal = QDoubleSpinBox()
        self.focal.setDecimals(1)
        self.focal.setRange(0, 1000)
        self.focal.setSuffix(" mm")
        self.focal.setSpecialValueText("只使用 EXIF 焦距")
        self.focal.valueChanged.connect(self._option_changed)
        advanced.addWidget(self.focal)
        advanced.addWidget(label("传感器对角线"))
        self.sensor = QDoubleSpinBox()
        self.sensor.setDecimals(4)
        self.sensor.setRange(1, 100)
        self.sensor.setSuffix(" mm")
        self.sensor.setValue(SENSOR_DIAGONAL)
        self.sensor.valueChanged.connect(self._sensor_changed)
        advanced.addWidget(self.sensor)
        _, lab = section(form, "对齐实验室")
        self.lab_enabled = QCheckBox("启用实验投影")
        self.lab_enabled.toggled.connect(self._lab_changed)
        lab.addWidget(self.lab_enabled)
        lab.addWidget(label("输出投影"))
        self.lab_projection = QComboBox()
        self.lab_projection.addItems(("透视", "墨卡托", "等距柱状", "立体"))
        self.lab_projection.setCurrentIndex(1)
        lab.addWidget(self.lab_projection)
        lab.addWidget(label("公共画布"))
        self.lab_canvas = QComboBox()
        self.lab_canvas.addItems(("100%", "135%", "170%"))
        self.lab_canvas.setCurrentIndex(1)
        lab.addWidget(self.lab_canvas)
        for control in (self.lab_projection, self.lab_canvas):
            control.setEnabled(False)
            control.currentIndexChanged.connect(self._option_changed)
        self.align_button = button("开始对齐", self._start_operation, primary=True)
        self.align_button.setObjectName("photoWorkflowStartAlignment")
        self.footer.add_button(self.align_button, primary=True)
        self.handoff_button = button("使用对齐结果并带入合成 →", self._handoff)
        self.footer.add_button(self.handoff_button, row=1)

    def _build_group_view(self):
        form = self._view("整组控制点 · 用于全景接片")
        self.project_section, project_controls = section(form, "输入工程", opened=True)
        self.choose_project = button("载入 PTGui 工程", self._choose_project)
        project_controls.addWidget(self.choose_project)
        self.project_name = label("", muted=True)
        project_controls.addWidget(self.project_name)
        self.clear_project = button("移除输入工程", self._clear_project)
        project_controls.addWidget(self.clear_project)
        self.remove_old = QCheckBox("移除原有控制点")
        self.remove_old.setToolTip("仅在新工程里从头匹配控制点")
        self.remove_old.toggled.connect(self._option_changed)
        project_controls.addWidget(self.remove_old)
        self.group_status = label("", muted=True, wrap=True)
        form.addWidget(self.group_status)
        self.group_list = QTreeWidget()
        self.group_list.setObjectName("alignmentGroupDiagnostics")
        self.group_list.setHeaderLabels(("照片", "星点数", "状态/分组", "说明"))
        self.group_list.setRootIsDecorated(False)
        self.group_list.setUniformRowHeights(True)
        self.group_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.group_list.setMinimumHeight(102)
        for column, width in enumerate((73, 44, 67, 72)):
            self.group_list.setColumnWidth(column, width)
        self.group_list.currentItemChanged.connect(self._select_group_row)
        self._set_table_menu(self.group_list, 1)
        form.addWidget(self.group_list, 1)
        self.open_ptgui_result = button("在 PTGui 打开结果", self._open_ptgui_result)
        self.footer.add_button(self.open_ptgui_result, row=1)
        _, advanced = section(form, "高级")
        self.clear_group = button("清空列表", lambda: self._remove_paths(1, self.group_paths))
        advanced.addWidget(self.clear_group)
        advanced.addWidget(label("照片匹配顺序"))
        self.match_mode = QComboBox()
        self.match_mode.addItems(("优先相邻照片，补配未连接分组", "全组两两匹配", "固定机位 · 与首张匹配"))
        self.match_mode.currentIndexChanged.connect(self._option_changed)
        advanced.addWidget(self.match_mode)
        self.group_button = button("生成控制点", self._start_operation, primary=True)
        self.footer.add_button(self.group_button, primary=True)

    def _option_changed(self, *_):
        control = self.sender()
        option = getattr(self, "_option_controls", {}).get(control)
        if option:
            label, read, restore = option
            before, after = self._history_options[control], read()
            self._history_options[control] = after
            record = getattr(self.window_api, "record_history", None)
            if record and not self._loading:
                record(self, label, before, after, lambda value: self._restore_history_option(restore, value),
                       merge=control.objectName() or label if isinstance(control, QDoubleSpinBox) else None)
        if not self._loading:
            self._refresh_buttons()
            self.window_api.changed()

    def _restore_history_option(self, restore, value):
        if self._operation is not None:
            self._generation += 1
            self._operation[1].set()
            self._end_operation("已取消对齐任务")
        restore(value)

    def can_undo(self):
        history = getattr(self.window_api, "history", None)
        return bool(history and history.cursor)

    def can_redo(self):
        history = getattr(self.window_api, "history", None)
        return bool(history and history.cursor < len(history.entries))

    def undo(self):
        if self.can_undo():
            self.window_api._step_history(False)

    def redo(self):
        if self.can_redo():
            self.window_api._step_history(True)

    def _sensor_changed(self):
        self._refresh_reference_focal()
        self._option_changed()

    def _lab_changed(self, enabled):
        self.lab_projection.setEnabled(enabled)
        self.lab_canvas.setEnabled(enabled)
        self.local_projection.setEnabled(not enabled)
        self._option_changed()

    def _refresh_reference_focal(self):
        path = self._reference_metadata_path()
        key = path, self.sensor.value()
        if key != self._reference_probe_key:
            self._reference_probe_key = key
            self._reference_exif = None
            self._reference_pending = bool(path)
            if path:
                def probe():
                    from ptgui_pipeline import read_lens_info

                    try:
                        lens = read_lens_info(path, 1.0, key[1])
                        return key, lens.focal_length if lens.source.startswith("EXIF") else None
                    except (OSError, ValueError, TypeError):
                        return key, None

                self._operations.start(Job((self._generation, "reference"), probe, self._signals))
        self.reference_focal.setVisible(bool(self.reference) and not self._reference_pending and self._reference_exif is None)
        self.ref_focal_label.setText(
            f"参考图焦距 {self._reference_exif:.1f} mm（EXIF）" if self._reference_exif is not None else
            "正在读取参考图焦距…" if self._reference_pending else
            "请填写精修底片的拍摄焦距与传感器尺寸" if self.workflow_base and path is None else
            "参考图缺少 EXIF 焦距，请填写拍摄焦距" if self.reference else "")
        self.ref_focal_label.setVisible(bool(self.reference))

    def _reference_metadata_path(self):
        if self.workflow_base:
            source = self.workflow_base.get("source_path")
            if source and self.workflow_base.get("developed_direct") is True:
                return Path(source)
            return None
        return Path(self.reference) if self.reference else None

    @history_edit("切换对齐方式")
    def _set_mode(self, index):
        if not self.workflow_base and self.mode != index:
            self.mode = index
            self._refresh()
            self._show_current()
            self._show_workflow_status()
            self.window_api.changed()

    def _choose_photos(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "导入照片", "", filter_for(PHOTOS if self.mode == 0 else BRIDGE_PHOTOS))
        if paths:
            self.import_paths(paths)

    def _choose_folder(self):
        path = QFileDialog.getExistingDirectory(self, "导入照片文件夹")
        if path:
            self.import_paths([path])

    def _choose_reference(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择对齐参考图", "", filter_for(PHOTOS))
        if path:
            self._set_reference(str(Path(path).resolve()))

    @history_edit("选择对齐参考图")
    def _set_reference(self, path):
        if self._operation or self.workflow_base or not path or path == self.reference:
            return
        self.reference = path
        self.reference_size = self.source_sizes.get(path, ())
        self.reference_focal.setValue(0)
        self._clear_results(0)
        self._refresh()
        self._show_current()
        self._show_workflow_status()
        self.window_api.changed()

    def _use_middle_reference(self):
        if self.sources:
            self._set_reference(self.sources[len(self.sources) // 2])

    def _choose_project(self):
        path, _ = QFileDialog.getOpenFileName(self, "打开 PTGui 工程", "", "PTGui 工程 (*.pts)")
        if path:
            self.import_paths([path])

    @history_edit("移除 PTGui 工程")
    def _clear_project(self):
        self.project = ""
        self._project_paths = []
        self.remove_old.setChecked(False)
        self.current[1] = self.group_paths[0] if self.group_paths else ""
        self._clear_results(1)
        self._refresh()
        self._show_current()
        self._show_workflow_status()
        self.window_api.changed()

    def _group_images(self):
        return self._project_paths if self.project else self.group_paths

    @history_edit(lambda module, before, after: "导入 PTGui 工程" if after["project"] != before["project"] else "导入对齐照片")
    def import_paths(self, paths):
        if self._operation:
            return
        try:
            projects = [str(Path(path).resolve()) for path in paths if Path(path).suffix.lower() == ".pts"]
            if len(projects) > 1:
                raise ValueError("一次请选择一个 PTGui 工程")
            if projects:
                from meteor_cli_alignment import control_points_inspect

                images = control_points_inspect({"project_file": projects[0]})["source_paths"]
                self.mode = 1
                self.project = projects[0]
                self._project_paths = images
                self.project_section.setChecked(True)
                self.remove_old.setChecked(False)
                self.current[1] = images[0] if images else ""
                self._clear_results(1)
            else:
                photos = discover_paths(paths, BRIDGE_PHOTOS if self.mode else PHOTOS)
                if not photos:
                    raise ValueError("未找到此工作区支持的照片")
                if self.mode and self.project:
                    raise ValueError("当前根据 PTGui 工程载入照片。请先移除输入工程，再添加照片。")
                target = self.group_paths if self.mode else self.sources
                additions = [path for path in photos if path not in target]
                if not additions:
                    return
                target.extend(additions)
                self.current[self.mode] = self.current[self.mode] or additions[0]
                self._clear_results(self.mode)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.window_api.show_error(f"无法导入素材：{exc}")
            return
        self._refresh()
        self._show_current()
        self._show_workflow_status()
        self.window_api.changed()

    def import_workflow_screening(self, items, base):
        path, size = developed_base(base, "single")
        return self.import_screening(items, path, size, workflow_base=dict(base))

    def import_screening(self, items, base_path=None, base_size=None, *, workflow_base=None):
        if self._operation:
            self.window_api.show_error("对齐正在处理照片，请完成或取消后再带入。", module=self)
            return False
        self.mode = 0
        self.workflow_base = workflow_base
        self.sources = list(dict.fromkeys(item["path"] for item in items))
        self.tracks = {item["path"]: item.get("segments", item.get("tracks", [])) for item in items}
        self.source_sizes = {item["path"]: (item["width"], item["height"]) for item in items
                             if item.get("width") and item.get("height")}
        if base_path:
            if base_path != self.reference:
                self.reference_focal.setValue(0)
            self.reference = base_path
            self.reference_size = base_size or ()
        self.current[0] = self.sources[0] if self.sources else ""
        self._clear_results(0)
        self._refresh()
        self._show_current()
        self._show_workflow_status()
        self.window_api.changed()

    def _set_table_menu(self, tree, mode):
        tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        tree.customContextMenuRequested.connect(lambda pos: self._table_menu(tree, mode, pos))

    def _table_menu(self, tree, mode, pos):
        item = tree.itemAt(pos)
        if item is not None and not item.isSelected():
            tree.setCurrentItem(item)
        path = item.data(0, Qt.ItemDataRole.UserRole) if item else ""
        self._material_menu(path, mode, self._selected_paths(mode), tree.viewport().mapToGlobal(pos))

    def _material_menu(self, path, mode, selected, position, *, filmstrip=False):
        menu = QMenu(self)
        if mode == 0 and path and not self.workflow_base:
            use_reference = menu.addAction("设为对齐参考图", lambda: self._set_reference(path))
            use_reference.setEnabled(not self._operation and path != self.reference)
        if selected:
            remove = menu.addAction("移除选中照片", lambda: self._remove_paths(mode, selected))
            remove.setEnabled(not self._operation and not (mode and self.project))
        if path:
            menu.addAction("打开所在文件夹", lambda: show_folder(Path(path).parent))
        annotations = getattr(self.window_api, "add_filmstrip_annotations", None)
        if filmstrip and callable(annotations):
            annotations(menu, path)
        if menu.actions():
            menu.exec(position)

    def filmstrip_menu(self, path, position):
        filmstrip = self.window_api.filmstrip
        selected = filmstrip.selected_paths()
        self._material_menu(path, self.mode, selected if path in selected else [path], position, filmstrip=True)

    def handle_key(self, event):
        if not is_delete_key(event.key()) or event.modifiers() != Qt.KeyboardModifier.NoModifier:
            return False
        table = self.group_list if self.mode else self.align_list
        focus = QApplication.focusWidget()
        if focus is table or (focus is not None and table.isAncestorOf(focus)):
            self._remove_paths(self.mode, self._selected_paths(self.mode))
            return True
        filmstrip = self.window_api.filmstrip
        if focus is filmstrip.view or (focus is not None and filmstrip.view.isAncestorOf(focus)):
            self._remove_paths(self.mode, filmstrip.selected_paths())
            return True
        return False

    @history_edit(lambda module, before, after: "清空照片列表" if not after["sources" if after["mode"] == 0 else "group_paths"] else "移除选中照片")
    def _remove_paths(self, mode, paths):
        if not paths or self._operation or (mode and self.project):
            return
        removed = set(paths)
        current = self.group_paths if mode else self.sources
        current[:] = [path for path in current if path not in removed]
        if not mode:
            for path in removed:
                self.tracks.pop(path, None)
                self.source_sizes.pop(path, None)
        if self.current[mode] in removed:
            self.current[mode] = current[0] if current else ""
        self._clear_results(mode)
        self._refresh()
        self._show_current()
        self._show_workflow_status()
        self.window_api.changed()

    def status_message(self):
        if self.mode:
            if self.group_result.get("output_project"):
                remaining = len(self.group_result.get("isolated_images", ()))
                count = self.group_result.get("added_points", 0)
                summary = f"已生成 {count} 组控制点"
                return summary + (f" · {remaining} 张未连接" if remaining else " · 可在 PTGui 打开结果")
            try:
                count = len(self._group_images())
            except (OSError, ValueError, KeyError, TypeError):
                return "找不到 PTGui 工程或工程内的照片"
            return (f"已载入 {count} 张照片，可以生成控制点工程" if count >= 2 else
                    "导入至少两张照片，或打开已有 PTGui 工程")
        if self.results and self.base_layer:
            pending = sum(self._row_status(path)[0] == "原始未对齐" for path in self.results)
            return (f"{pending} 张照片保留原片，可带入合成后手动放置" if pending else
                    f"已处理 {len(self.results)} 张照片，可以带入合成")
        if not self.sources:
            return "导入要逐张对齐的流星照片"
        if not self.reference:
            return f"已载入 {len(self.sources)} 张流星照片，请选择对齐参考图"
        return f"已载入 {len(self.sources)} 张流星照片，可以开始对齐"

    def _clear_results(self, mode):
        self.results_dir[mode] = ""
        if mode:
            self.group_result = {}
        else:
            self.results = {}
            self.base_layer = ""
            self.base_size = ()

    def _row_status(self, path):
        result = self.results.get(path)
        if not result:
            return "等待对齐", "neutral"
        if result.get("status") == "创意放置":
            return "创意放置", "review"
        if result.get("status") == "已丢弃":
            return "已丢弃", "reject"
        layer = result.get("output_layer")
        if result.get("stage") == "stars":
            if result.get("status") == "可对齐":
                return "已匹配星点", "keep"
            return result.get("status") or "需复查", "review"
        if not layer and result.get("status", "").startswith("工程已生成"):
            return ("需复查", "review") if "复查" in result["status"] else ("工程已生成", "keep")
        if not layer or Path(layer) == Path(path):
            return "原始未对齐", "review"
        from ptgui_pipeline import needs_alignment_review

        if result.get("aligned_offset_xy") is not None:
            return "已局部对齐", "keep"
        return ("需复查", "review") if needs_alignment_review(result.get("status", "")) else ("已对齐", "keep")

    def _result_message(self, path):
        message = self.results.get(path, {}).get("message", "")
        if any(word in message for word in ("PTGui.exe", "PTGui Pro", "需要激活 PTGui")):
            return "PTGui 未生成对齐图。请在功能与组件中检查 PTGui，并确认已激活。详情见 pipeline.log。"
        if self._row_status(path)[0] == "原始未对齐":
            return "此图保留原片。可带入合成后手动放置，详细原因见结果目录中的 pipeline.log。"
        if self._row_status(path)[0] == "需复查":
            return "请对比参考图与对齐图，检查星点是否重合。"
        return message

    def _result_columns(self, path):
        state, _ = self._row_status(path)
        result = self.results.get(path, {})
        focal, sky, error = (result.get(field) for field in ("focal_length", "sky_coverage", "median_error"))
        return (Path(path).name, state, f"{error:.2f} px" if error is not None else "—",
                f"{focal:.1f} mm" if focal is not None else "—",
                f"{sky:.1%}" if sky is not None else "—", str(result.get("control_points", "—")),
                result.get("message", ""))

    def _select_alignment_row(self, item, _previous):
        if not item:
            return
        self.current[0] = item.data(0, Qt.ItemDataRole.UserRole)
        self._refresh_review_actions()
        self._show_current()
        self.refresh_filmstrip()
        self.window_api.remember_view()

    def _pending_review(self, path):
        return self._row_status(path)[0] in {"原始未对齐", "需复查"}

    def _selected_paths(self, mode=0):
        tree = self.group_list if mode else self.align_list
        return [item.data(0, Qt.ItemDataRole.UserRole) for item in tree.selectedItems()]

    def _refresh_review_actions(self):
        path = self.current[0]
        if path:
            name, state, error, focal, sky, points, note = self._result_columns(path)
            hint = self._result_message(path)
            detail = (f"{name} · {state}\n焦距 {focal} · 星点有效区 {sky}\n控制点 {points} · 匹配误差 {error}")
            self.align_note.setText("\n".join(part for part in (detail, note, hint if hint != note else "") if part))
        else:
            self.align_note.setText("请选择一张照片")
        selected = any(self._pending_review(path) for path in self._selected_paths())
        self.mark_creative.setEnabled(selected and not self._operation)
        self.mark_discarded.setEnabled(selected and not self._operation)
        self.find_review.setEnabled(any(self._pending_review(path) for path in self.sources))
        self.open_row_project.setEnabled(bool(path and self.results_dir[0] and path in self.results))
        comparable = self.results.get(path, {}).get("output_layer") not in ("", None, path)
        for control in (self.original, self.split, self.unaligned):
            control.setEnabled(comparable)

    def _locate_review(self):
        for index in range(self.align_list.topLevelItemCount()):
            row = self.align_list.topLevelItem(index)
            if self._pending_review(row.data(0, Qt.ItemDataRole.UserRole)):
                self.align_list.setCurrentItem(row)
                self.align_list.scrollToItem(row)
                break

    def _decide_alignment(self, decision):
        if self._operation:
            return
        paths = [path for path in self._selected_paths() if self._pending_review(path)]
        if not paths:
            return
        before = {path: self.results[path] for path in paths}
        creative = decision == "创意放置"
        after = {path: {**item, "status": decision, "output_layer": path if creative else None,
                        "message": ("保留原片，带入合成后可手动移动、旋转或缩放" if creative else "用户选择丢弃此项")}
                 for path, item in before.items()}
        self._restore_alignment_rows(after)
        record = getattr(self.window_api, "record_history", None)
        if record:
            record(self, "标记为创意放置" if creative else "丢弃待处理项", before, after,
                   self._restore_alignment_rows)
        self.window_api.show_status(f"{decision} · {len(paths)} 张", module=self)

    def _restore_alignment_rows(self, rows):
        if self._operation:
            self._generation += 1
            self._operation[1].set()
            self._end_operation("已取消对齐任务")
        self.results.update(rows)
        self._refresh()
        self._show_current()
        self.window_api.changed()

    def _open_row_project(self):
        path = Path(self.current[0])
        if not self.results_dir[0]:
            return
        root = Path(self.results_dir[0])
        projects = root / "ptgui_project"
        for folder, name in (("ready_projects", f"{path.stem}_READY.pts"),
                             ("sky_projects", f"{path.stem}_sky.pts")):
            target = projects / folder / name
            if target.is_file():
                show_folder(target.parent)
                return
        show_folder(root)

    def _open_ptgui_result(self):
        path = Path(self.group_result.get("output_project", ""))
        if not path.is_file():
            self.window_api.show_error("找不到整组控制点工程")
            return
        try:
            executable, = self.window_api.require_component_paths(("ptgui",), task="打开整组工程")
            bundle = mac_application_bundle(executable) if sys.platform == "darwin" else None
            command = ["/usr/bin/open", "-a", str(bundle), str(path)] if bundle else [str(executable), str(path)]
            subprocess.Popen(command, cwd=path.parent, env=external_program_environment(command[0]))
        except ValueError as error:
            self.window_api.show_status(str(error), module=self)
        except OSError as error:
            self.window_api.show_error("无法在 PTGui 打开工程", str(error))

    def _refresh(self):
        self._modes.button(self.mode).setChecked(True)
        for control in (*self._modes.buttons(), self.choose_reference, self.mid_reference,
                        self.lab_enabled, self.local_projection):
            control.setVisible(not self.workflow_base)
        self.views.setCurrentIndex(self.mode)
        self.align_button.setVisible(self.mode == 0)
        self.handoff_button.setVisible(self.mode == 0)
        self.group_button.setVisible(self.mode == 1)
        self.set_empty_action("导入照片", self._choose_photos, "可以拖入多张照片或文件夹")
        self.ref_name.setText(self.ref_name.fontMetrics().elidedText(
            Path(self.reference).name if self.reference else "尚未选择参考图", Qt.TextElideMode.ElideMiddle, 245))
        self.ref_name.setToolTip(self.reference)
        self._refresh_reference_focal()
        self.align_status.setText(f"{len(self.sources)} 张流星照片" if self.sources else "导入要对齐的流星照片")
        selected_paths = set(self._selected_paths())
        self.align_list.blockSignals(True)
        self.align_list.clear()
        for path in self.sources:
            item = QTreeWidgetItem(self._result_columns(path))
            self.align_list.addTopLevelItem(item)
            item.setData(0, Qt.ItemDataRole.UserRole, path)
            item.setToolTip(0, path)
            item.setToolTip(6, item.text(6))
            item.setForeground(1, QColor(STATE_COLORS[self._row_status(path)[1]]))
            if path == self.current[0]:
                self.align_list.setCurrentItem(item)
        if selected_paths:
            for index in range(self.align_list.topLevelItemCount()):
                item = self.align_list.topLevelItem(index)
                if item.data(0, Qt.ItemDataRole.UserRole) in selected_paths:
                    item.setSelected(True)
        self.align_list.blockSignals(False)
        self._refresh_review_actions()
        self.project_name.setText(self.project_name.fontMetrics().elidedText(
            Path(self.project).name if self.project else "也可使用两张以上的照片新建工程",
            Qt.TextElideMode.ElideMiddle, 245))
        self.project_name.setToolTip(self.project)
        self.clear_project.setVisible(bool(self.project))
        self.remove_old.setVisible(bool(self.project))
        images = self._group_images()
        components = self.group_result.get("matched_components", [])
        isolated = {int(i) - 1 for i in self.group_result.get("isolated_images", [])}
        groups = {i: n + 1 for n, indices in enumerate(components) for i in indices}
        self.group_status.setText(f"{len(images)} 张照片" +
                                  (f" · {len(components)} 组 · {len(isolated)} 张未连接" if components else ""))
        selected_groups = set(self._selected_paths(1))
        diagnostics = self._group_diagnostics
        self.group_list.blockSignals(True)
        self.group_list.clear()
        for index, path in enumerate(images):
            state = ("未连接" if index in isolated else f"第 {groups[index]} 组" if index in groups else "")
            item = QTreeWidgetItem(self.group_list)
            item.setText(0, Path(path).name)
            item.setData(0, Qt.ItemDataRole.UserRole, path)
            item.setToolTip(0, path)
            self._set_group_diagnostics(item, diagnostics.get(index, {}), state)
            if path == self.current[1]:
                self.group_list.setCurrentItem(item)
        for index in range(self.group_list.topLevelItemCount()):
            item = self.group_list.topLevelItem(index)
            if item.data(0, Qt.ItemDataRole.UserRole) in selected_groups:
                item.setSelected(True)
        self.group_list.blockSignals(False)
        self._refresh_buttons()
        self.output.setVisible(bool(self.results_dir[self.mode]))
        self.refresh_filmstrip()

    @property
    def _group_diagnostics(self):
        return {entry["index"]: entry for entry in self.group_result.get("images", ())}

    def _set_group_diagnostics(self, item, diagnostic, group=""):
        message = diagnostic.get("error") or diagnostic.get("warning") or ""
        if diagnostic.get("error"):
            status, color = group or "检测失败", "reject"
        elif group:
            status, color = group, "review" if group == "未连接" or message else "keep"
        elif diagnostic:
            status, color = "已找星点", "review" if message else "keep"
        else:
            status, color = "等待检测", "neutral"
        item.setText(1, str(diagnostic.get("stars", "—")))
        item.setText(2, status)
        item.setForeground(2, QColor(STATE_COLORS[color]))
        if diagnostic.get("error"):
            summary = "无可用星点" if "星表" in message or "星点太少" in message else "检测失败"
        elif message:
            summary = "星点有拖线" if "拖线" in message else "星点稀少"
        else:
            summary = ""
        item.setText(3, summary)
        item.setToolTip(2, status)
        item.setToolTip(3, message)

    def _refresh_buttons(self):
        busy = self._operation is not None
        locked_group = bool(self.mode and self.project)
        for control in (self.add_photos, self.add_folder):
            control.setEnabled(not busy and not locked_group)
        for control in (self.choose_reference, self.choose_project, self.clear_project, self.remove_old,
                        self.match_mode, self.lab_enabled, self.focal, self.reference_focal, self.sensor):
            control.setEnabled(not busy)
        for control in (self.lab_projection, self.lab_canvas):
            control.setEnabled(not busy and self.lab_enabled.isChecked())
        self.local_projection.setEnabled(not busy and not self.lab_enabled.isChecked())
        self.mid_reference.setEnabled(not busy and len(self.sources) > 1)
        self.clear_alignment.setEnabled(not busy and bool(self.sources))
        self.clear_group.setEnabled(not busy and not self.project and bool(self.group_paths))
        self.align_button.setEnabled(not busy and not self._reference_pending and bool(self.sources and self.reference))
        self.align_button.setToolTip("" if self.align_button.isEnabled() else "先导入流星照片并选择对齐参考图")
        self.handoff_button.setEnabled(not busy and bool(self.results and self.base_layer))
        self.handoff_button.setToolTip("对齐后可带入合成，失败的照片也会保留原片供手动放置")
        self.group_button.setEnabled(not busy and len(self._group_images()) >= 2)
        self.group_button.setToolTip("" if self.group_button.isEnabled() else "请打开含至少两张照片的工程或导入照片")
        group_ready = bool(self.group_result.get("output_project"))
        self.open_ptgui_result.setVisible(self.mode == 1 and group_ready)
        self.open_ptgui_result.setEnabled(not busy and group_ready)
        for control, primary in ((self.handoff_button, self.handoff_button.isEnabled()),
                                 (self.align_button, not self.handoff_button.isEnabled()),
                                 (self.open_ptgui_result, group_ready), (self.group_button, not group_ready)):
            if control.property("primary") != primary:
                control.setProperty("primary", primary)
                control.style().unpolish(control)
                control.style().polish(control)

    def _select_group_row(self, item, _previous):
        if item:
            self.current[1] = item.data(0, Qt.ItemDataRole.UserRole)
            self._show_current()
            self.refresh_filmstrip()
            self.window_api.remember_view()

    def _show_current(self):
        path = self.current[self.mode] or (self.reference if not self.mode else "")
        record = self.results.get(path, {}) if not self.mode else {}
        processed = record.get("output_layer")
        if not processed or processed == path:
            self.original.setChecked(False)
            self.split.setChecked(False)
            self._show_photo(path)
            return
        comparison = self.base_layer or record.get("comparison_layer") or self.reference
        comparison = path if self.unaligned.isChecked() else comparison
        if record.get("aligned_offset_xy") is not None:
            def preview():
                from ptgui_local_projection import LocalProjectedSource
                from studio_qt.modules.workflow_widgets import PhotoPreview
                from studio_qt.widgets.photo_canvas import photo_image

                patch = LocalProjectedSource.open(processed)
                height, width = patch.shape[:2]
                return PhotoPreview(photo_image(patch.patch_canvas()), width, height, 16), self._read_preview(comparison)

            self._show_photo(path, work=preview)
        else:
            self._show_photo(path, processed, comparison=comparison)

    def _comparison_source_changed(self, unaligned):
        self.original.setText("对比未对齐原片 (\\)" if unaligned else "对比参考图 (\\)")
        self._show_current()
        self.original.setChecked(unaligned)

    def select_photo(self, path):
        if path and path != self.current[self.mode]:
            self.current[self.mode] = path
            self._refresh()
            self._show_current()
            self.window_api.remember_view()

    def refresh_filmstrip(self, *, preserve_scroll=False):
        try:
            paths = self._group_images() if self.mode else self.sources
        except (OSError, ValueError, KeyError, TypeError):
            paths = []
        entries = []
        for path in paths:
            status, color = self._row_status(path) if not self.mode else ("", "neutral")
            entries.append({"path": path, "state": color, "badge": status,
                            "tooltip": f"{status} · {path}" if status else path})
        self.window_api.set_filmstrip(self, entries, self.current[self.mode], preserve_scroll=preserve_scroll)

    def can_export(self):
        if self._operation or (not self.mode and self._reference_pending):
            return False
        if not self.mode:
            return bool(self.sources and self.reference)
        try:
            return len(self._group_images()) >= 2
        except (ValueError, OSError, KeyError, TypeError):
            return False

    def _software(self):
        require = self.window_api.require_component_paths
        if self.mode and self.project:
            siril, = require(("siril",), task="为已有工程补配控制点")
            return siril, None
        return require(("siril", "ptgui"), task="新建整组控制点工程" if self.mode else "逐张对齐流星",
                       alternative="也可载入已有 PTGui 工程补配控制点。" if self.mode else "")

    def _start_operation(self):
        if not self.can_export():
            return
        try:
            snapshot = self.export_snapshot()
        except (OSError, ValueError) as error:
            self.window_api.show_error(str(error), module=self)
            return
        token, cancel = object(), Event()
        mode = snapshot["mode"]
        phase = "控制点" if mode else "对齐"
        self._operation = (token, cancel, phase)
        (self.project_section if mode else self.reference_section).setChecked(False)
        self.inspector.verticalScrollBar().setValue(0)
        self._clear_results(mode)
        self._refresh()
        self._show_current()
        self.window_api.show_progress("准备照片…", 0, 100, module=self, phase=phase,
                                      cancel=self.cancel_operation)
        cache_root = self.window_api.work_cache() / "alignment"
        progress_value = 0

        def progress(done, total, message):
            nonlocal progress_value
            progress_value = done
            self._operation_update.emit((token, "progress", (done, total, message)))

        def item_progress(index, item):
            data = asdict(item)
            data["stage"] = "stars" if progress_value < 52 else ""
            if item.output_layer and item.output_layer != item.source:
                projected_ref = Path(item.output_layer).parent.parent / "aligned_reference" / "alignment_reference.tif"
                data["comparison_layer"] = str(projected_ref) if projected_ref.is_file() else snapshot["reference"]
            self._operation_update.emit((token, "item", (index, data)))

        def group_progress(done, total, data):
            self._operation_update.emit((token, "diagnostic", (data["index"], data)))
            progress(done * 60 / total, 100, f"星点检测 {done}/{total} · {Path(data['path']).name}")

        def work():
            directory = new_output_dir(str(cache_root), snapshot["inputs"], "控制点" if mode else "星空对齐")
            try:
                self.export(snapshot, directory, {"layers": True, "exact_directory": True},
                            progress, cancel, item_progress=item_progress, image_progress=group_progress)
            except Exception as error:
                if mode and not cancel.is_set() and (directory / "report.json").is_file():
                    return token, mode, directory, self._read_result(directory, mode), str(error)
                raise
            return token, mode, directory, self._read_result(directory, mode), ""

        self._operations.start(Job((self._generation, "alignment"), work, self._signals))

    def cancel_operation(self):
        if self._operation is not None:
            _, cancel, phase = self._operation
            cancel.set()
            self.window_api.show_progress("正在取消…", 0, 0, module=self, phase=phase,
                                          cancel=self.cancel_operation)

    def _apply_operation_update(self, event):
        token, kind, data = event
        if self._operation is None or token is not self._operation[0] or self._operation[1].is_set():
            return
        if kind == "progress":
            done, total, message = data
            self.window_api.show_progress(message, round(done), total, module=self,
                                          phase=self._operation[2], cancel=self.cancel_operation)
            return
        index, record = data
        if kind == "diagnostic":
            self.group_result.setdefault("images", []).append(record)
            row = self.group_list.topLevelItem(index)
            if row is not None:
                self._set_group_diagnostics(row, record)
            return
        path = record["source"]
        self.results[path] = record
        row = self.align_list.topLevelItem(index)
        if row is not None and row.data(0, Qt.ItemDataRole.UserRole) == path:
            for column, value in enumerate(self._result_columns(path)):
                row.setText(column, value)
            row.setToolTip(6, row.text(6))
            row.setForeground(1, QColor(STATE_COLORS[self._row_status(path)[1]]))
        if path == self.current[0] and self.mode == 0:
            self._refresh_review_actions()
            if record.get("comparison_layer"):
                self._show_current()
        self.refresh_filmstrip(preserve_scroll=True)

    def _end_operation(self, message):
        _, _, phase = self._operation
        self._operation = None
        self._refresh()
        self._show_current()
        self.window_api.finish_progress(message, module=self, phase=phase)

    def _job_result(self, key, result):
        generation, kind = key
        if generation != self._generation:
            return
        if kind == "reference":
            ref_key, focal = result
            if ref_key == self._reference_probe_key:
                self._reference_pending = False
                self._reference_exif = focal
                self._refresh_reference_focal()
                self._refresh_buttons()
                self.window_api.refresh_actions()
            return
        if kind == "alignment":
            token, mode, directory, data, error = result
            if self._operation is None or token is not self._operation[0]:
                return
            if self._operation[1].is_set():
                self._clear_results(mode)
                self._end_operation("已取消")
                return
            self._install_result(directory, mode, data)
            self._end_operation(f"未能生成工程 · {error}" if error else self.status_message())
            if error:
                self.window_api.show_error(f"未能生成工程：{error}", str(directory), module=self)
            elif self.workflow_base and mode == 0:
                self._handoff()
            return
        if kind == "handoff":
            token, items, base, size, workflow_base = result
            if self._operation is None or token is not self._operation[0]:
                return
            if self._operation[1].is_set():
                self._end_operation("已取消")
                return
            self._end_operation("已准备对齐结果")
            if workflow_base:
                self.window_api.import_workflow_aligned(items, workflow_base)
            else:
                self.window_api.import_composite(items, base_path=base, base_size=size)
            return
        super()._job_result(key, result)

    def _job_error(self, key, error, details):
        generation, kind = key
        if generation == self._generation and kind in {"alignment", "handoff"} and self._operation:
            _, cancel, phase = self._operation
            if kind == "alignment":
                self._clear_results(int(phase == "控制点"))
            self._end_operation("已取消" if cancel.is_set() else error)
            if not cancel.is_set():
                self.window_api.show_error(error, details, module=self)
            return
        super()._job_error(key, error, details)

    def _open_result(self):
        if self.results_dir[self.mode]:
            show_folder(Path(self.results_dir[self.mode]))

    def export_description(self):
        return ("生成独立 PTGui 工程，保留投影与镜头设置。" if self.mode else
                "逐张对齐到所选参考图。每张照片有独立 PTGui 工程，可继续带入合成。")

    def export_outputs(self):
        if self.mode:
            return [("project", "整组 PTGui 控制点工程", True, True)]
        return [("project", "逐张 PTGui 工程", True, True), ("layers", "16 位对齐图层", True)]

    def export_snapshot(self):
        if self.mode:
            siril, ptgui = self._software()
            paths = self._group_images()
            return {"mode": self.mode, "inputs": paths + ([self.project] if self.project else []),
                    "images": paths, "project": self.project, "siril": siril, "ptgui": ptgui,
                    "match": MATCH_MODES[self.match_mode.currentIndex()], "remove": self.remove_old.isChecked()}
        if self._reference_pending:
            raise ValueError("正在读取参考图焦距，请稍候。")
        reference_focal = self._reference_exif or self.reference_focal.value()
        if not reference_focal:
            self.reference_section.setChecked(True)
            self.reference_focal.setFocus()
            self.inspector.ensureWidgetVisible(self.reference_focal)
            raise ValueError("参考图缺少 EXIF 焦距，请填写拍摄焦距。")
        siril, ptgui = self._software()
        return {"mode": self.mode, "inputs": [self.reference, *self.sources],
                "reference": self.reference, "sources": list(self.sources), "tracks": dict(self.tracks),
                "source_sizes": dict(self.source_sizes), "reference_size": self.reference_size,
                "siril": siril, "ptgui": ptgui, "fallback": self.focal.value() or None,
                "reference_focal": reference_focal, "sensor_diagonal": self.sensor.value(),
                "workflow_base": self.workflow_base,
                "local_projection": not self.workflow_base and self.local_projection.isChecked(),
                "laboratory": not self.workflow_base and self.lab_enabled.isChecked(),
                "projection": PROJECTIONS[self.lab_projection.currentIndex()],
                "canvas_scale": CANVAS_SCALES[self.lab_canvas.currentIndex()]}

    def export(self, snapshot, directory, options, progress=None, cancel_event=None, *,
               item_progress=None, image_progress=None):
        progress = progress or (lambda *_: None)
        destination = output_parent(str(directory), snapshot["inputs"])
        exact_directory = bool(options.get("exact_directory"))

        def check():
            if cancel_event is not None and cancel_event.is_set():
                from background_tasks import TaskCancelledError

                raise TaskCancelledError("任务已取消")

        check()
        if snapshot["mode"]:
            from starpoint_bridge.bridge import run

            project = Path(snapshot["project"]) if snapshot["project"] else None

            def group_message(message):
                if message.startswith("星点检测") and image_progress is not None:
                    return
                if message.startswith("完成"):
                    value = 100
                elif message.startswith("复核"):
                    value = 95
                elif message.startswith(("开始", "匹配", "连接覆盖", "未连接", "  ")):
                    value = 75
                else:
                    value = 0
                progress(value, 100, message)

            try:
                result, _ = run([Path(p) for p in snapshot["images"]], project, destination,
                                snapshot["siril"], snapshot["ptgui"], mode=snapshot["match"],
                                notify=group_message,
                                check=check, remove_existing_points=snapshot["remove"],
                                exact_directory=exact_directory, image_progress=image_progress)
            except RuntimeError as exc:
                if "PTGui 新建工程失败" in str(exc):
                    raise RuntimeError("PTGui 未能新建工程。请在功能与组件中检查 PTGui 并确认已激活，"
                                       "或打开已有 PTGui 工程补配控制点。详细原因见输出目录的 ptgui.log。") from exc
                raise
            return result.parent

        from ptgui_pipeline import ImageLensInfo, read_lens_info, run_alignment_pipeline

        base = Path(snapshot["reference"])
        paths = [Path(p) for p in snapshot["sources"]]
        fallback = snapshot["fallback"]
        diagonal = snapshot["sensor_diagonal"]
        workflow_base = snapshot.get("workflow_base")
        reference_lens = None
        if workflow_base:
            focal = float(snapshot["reference_focal"])
            metadata = workflow_base.get("source_path")
            if metadata and workflow_base.get("developed_direct") is True:
                reference_lens = read_lens_info(Path(metadata), focal, diagonal)
            if reference_lens is None or not reference_lens.source.startswith("EXIF"):
                reference_lens = ImageLensInfo(focal, diagonal, None, "用户填写（精修底片）")
        lenses = [read_lens_info(path, fallback or 1, diagonal) for path in paths]
        if fallback is None:
            missing = [path.name for path, lens in zip(paths, lenses) if lens.source.startswith("兜底值")]
            if missing:
                raise ValueError("照片缺少 EXIF 焦距，请在高级中设置补充焦距。\n" + "\n".join(missing))
        tracks = {}
        for path in paths:
            check()
            segments = snapshot["tracks"].get(str(path), [])
            if segments:
                size = snapshot.get("source_sizes", {}).get(str(path)) or image_info(path)[:2]
                tracks[path.name.casefold()] = _original_tracks(size, segments)
        result = run_alignment_pipeline(base, paths, destination, snapshot["ptgui"], snapshot["siril"],
                                        progress=lambda value, message: progress(value, 100, message),
                                        focal_length=float(fallback or lenses[0].focal_length),
                                        reference_focal_length=float(snapshot["reference_focal"]),
                                        sensor_diagonal=diagonal, laboratory=snapshot["laboratory"],
                                        panorama_projection=snapshot["projection"] if snapshot["laboratory"] else "rectilinear",
                                        canvas_scale=snapshot["canvas_scale"] if snapshot["laboratory"] else 1.0,
                                        export_layers=bool(options.get("layers")),
                                        local_projection=bool(snapshot.get("local_projection")),
                                        confirmed_tracks_by_file=tracks, cancel_check=check, item_progress=item_progress,
                                        exact_directory=exact_directory, reference_lens=reference_lens)
        return Path(result.project_dir)

    def export_completed(self, directory, snapshot=None):
        directory = Path(directory)
        if snapshot is not None:
            if snapshot["mode"] == 0 and (snapshot["reference"] != self.reference or
                                          snapshot["sources"] != self.sources or
                                          snapshot["tracks"] != self.tracks):
                return
            if snapshot["mode"] == 1 and (snapshot["project"] != self.project or
                                          snapshot["images"] != self._group_images()):
                return
        mode = snapshot["mode"] if snapshot is not None else int(not (directory / "alignment_manifest.json").is_file())
        self._install_result(directory, mode, self._read_result(directory, mode))
        self._refresh()
        self._show_current()

    @staticmethod
    def _read_result(directory, mode):
        manifest = "report.json" if mode else "alignment_manifest.json"
        return json.loads((directory / manifest).read_text(encoding="utf-8"))

    @history_edit("应用对齐结果")
    def _install_result(self, directory, mode, data):
        self.results_dir[mode] = str(directory)
        if mode:
            self.group_result = data
        else:
            by_source = {str(Path(path)): item for item in data["items"] if (path := item.get("source"))}
            self.results = {path: by_source[str(Path(path))] for path in self.sources if str(Path(path)) in by_source}
            self.base_layer = data.get("base_layer") or self.reference
            self.base_size = data.get("base_size") or self.reference_size
        self.window_api.changed()

    def _handoff(self):
        if self._operation or not self.base_layer:
            return
        base, base_size = self.base_layer, self.base_size
        workflow_base = self.workflow_base
        token = object()
        source_rows = [(path, self.results.get(path, {}), self.tracks.get(path, []),
                        self.source_sizes.get(path), self._row_status(path)[0]) for path in self.sources]
        self._operation = (token, Event(), "带入合成")
        self._refresh_buttons()
        self.window_api.show_progress("准备带入对齐结果…", 0, 0, module=self, phase="带入合成")

        def work():
            if not Path(base).is_file():
                raise ValueError("找不到对齐参考图层，请重新对齐")
            items = []
            for path, result, segments, source_size, status in source_rows:
                if result.get("status") == "已丢弃":
                    continue
                aligned = result.get("output_layer")
                width, height = source_size or result.get("source_size") or image_info(Path(path))[:2]
                item = {"path": path, "tracks": segments, "segments": segments,
                        "width": width, "height": height, "alignment_status": status}
                if aligned and Path(aligned) != Path(path) and Path(aligned).is_file():
                    aligned_size = result.get("output_size") or image_info(Path(aligned))[:2]
                    item["aligned_path"] = aligned
                    item["aligned_width"], item["aligned_height"] = aligned_size
                    if result.get("aligned_offset_xy") is not None:
                        item["aligned_offset_xy"] = result["aligned_offset_xy"]
                    item["aligned_segments"] = _handoff_segments(aligned_size, result.get("aligned_tracks", []), len(segments))
                items.append(item)
            return token, items, base, base_size or image_info(Path(base))[:2], workflow_base

        self._operations.start(Job((self._generation, "handoff"), work, self._signals))

    def dump_state(self):
        return {"mode": self.mode, "sources": self.sources, "tracks": self.tracks,
                "workflow_base": self.workflow_base,
                "source_sizes": self.source_sizes, "reference_size": self.reference_size,
                "reference": self.reference, "group_paths": self.group_paths, "project": self.project,
                "current": self.current, "results": self.results, "base_layer": self.base_layer, "base_size": self.base_size,
                "group_result": self.group_result, "results_dir": self.results_dir,
                "focal": self.focal.value(), "match_mode": self.match_mode.currentIndex(),
                "reference_focal": self.reference_focal.value(), "sensor": self.sensor.value(),
                "lab_enabled": self.lab_enabled.isChecked(), "lab_projection": self.lab_projection.currentIndex(),
                "local_projection": self.local_projection.isChecked(),
                "lab_canvas": self.lab_canvas.currentIndex(),
                "remove_old": self.remove_old.isChecked(), "show_comparison": self.original.isChecked(),
                "split_comparison": self.split.isChecked(), "compare_unaligned": self.unaligned.isChecked()}

    @property
    def results(self):
        return self._results

    @results.setter
    def results(self, values):
        self._results = SnapshotDict(values)

    def project_snapshot(self):
        return {**self.dump_state(), "results": self.results.version}

    def load_state(self, state):
        self._generation += 1
        if self._operation:
            _, cancel, phase = self._operation
            cancel.set()
            self._operation = None
            self.window_api.finish_progress(module=self, phase=phase)
        self._operations.clear()
        self._reference_probe_key = None
        self._loading = True
        try:
            for key, default in {"mode": 0, "sources": [], "tracks": {}, "reference": "",
                                 "workflow_base": None,
                                 "group_paths": [], "project": "", "current": ["", ""], "results": {},
                                 "base_layer": "", "group_result": {}, "results_dir": ["", ""],
                                 "source_sizes": {}, "reference_size": (), "base_size": ()}.items():
                setattr(self, key, state.get(key, default))
            self._project_paths = []
            if self.project:
                from meteor_cli_alignment import control_points_inspect

                try:
                    self._project_paths = control_points_inspect({"project_file": self.project})["source_paths"]
                except (OSError, ValueError, KeyError, TypeError):
                    pass
            self.focal.setValue(state.get("focal", 0))
            self.reference_focal.setValue(state.get("reference_focal", state.get("focal", 0)))
            self.sensor.setValue(state.get("sensor", SENSOR_DIAGONAL))
            self.lab_enabled.setChecked(state.get("lab_enabled", False))
            self.local_projection.setChecked(state.get("local_projection", False))
            self.lab_projection.setCurrentIndex(state.get("lab_projection", 1))
            self.lab_canvas.setCurrentIndex(state.get("lab_canvas", 1))
            self.match_mode.setCurrentIndex(state.get("match_mode", 0))
            self.remove_old.setChecked(state.get("remove_old", False))
            self.unaligned.setChecked(state.get("compare_unaligned", False))
            self.original.setChecked(state.get("show_comparison", False))
            self.split.setChecked(state.get("split_comparison", False))
        finally:
            self._loading = False
        self._refresh()
        self._show_current()

    def shutdown(self):
        if self._operation:
            self._operation[1].set()
        self._operations.clear()
        super().shutdown()
