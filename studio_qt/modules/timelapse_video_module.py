"""Review timelapse events, edit their masks and export meteor effects."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from studio_qt.history import history_edit

from PySide6.QtCore import QItemSelectionModel, QSignalBlocker, QThreadPool, QTimer, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QHBoxLayout,
                               QHeaderView, QTreeWidget, QTreeWidgetItem)

from background_tasks import CancellationToken
from studio_qt.jobs import Job, JobSignals
from studio_qt.modules.timelapse_edit import (clean_reference, defaults, event_from_row, frame_offsets,
                                             merge_rows, retain_review, review_frame, row_with_strokes,
                                             split_row)
from studio_qt.modules.video_base import (VideoBase, _time, export_destination, export_progress,
                                         staged_video_export, video_audio_stage)
from studio_qt.modules.workflow_widgets import button, filter_for, label, section
from studio_qt.shortcuts import is_delete_key
from studio_qt.video_project import initial_timelapse_video
from studio_qt.widgets.photo_canvas import photo_image
from video_meteor_core import (CURVE_MODES, EFFECT_MODES, VIDEO_SUFFIXES, VideoStroke,
                               event_strokes_for_view, resolve_settings)


def _prepared_layers(path, state, update):
    from video_meteor_core import prepare_layers

    clean = clean_reference(path, state)
    events = [event_from_row(row) for row in state["scan"].get("candidates", [])]
    settings = defaults(state)
    info, clips = prepare_layers(path, clean, events, settings, update)
    if not clips:
        raise ValueError("入选流星的蒙版内没有提取到可播放的亮度")
    return clean, settings, events, info, clips


def _same_screen_inputs(path, state, update, prepared=None):
    from video_meteor_core import fixed_video_background, suppressed_source_clips

    clean, settings, events, info, clips = prepared or _prepared_layers(path, state, update)
    if state["background"] == "fixed":
        return info, clips, fixed_video_background(path, clean, info, clips), None, []
    wanted = state["base_frame"]
    base = clips[0] if wanted is None else next((clip for clip in clips if clip.start_frame == wanted), None)
    if base is None:
        raise ValueError("选定的底片段没有可用亮度，请重新选择")
    suppressed = suppressed_source_clips(path, clean, events, settings, info, base, clips, update)
    return info, clips, None, base.start_frame, suppressed


class TimelapseVideoModule(VideoBase):
    module_id = "timelapse_video"
    module_caption = "延时视频"
    import_caption = "导入延时视频"
    initial_state = staticmethod(initial_timelapse_video)
    preview_parameters = {"background", "retain", "clean", "input_mode"}
    _phase_names = {"timelapse-scan": "识别延时流星", "timelapse-preview": "准备同屏预览"}

    def __init__(self, window):
        self._stroke = None
        self._draw_track = False
        self._operation = None
        self._review_key = None
        self._painted_review = None
        super().__init__(window)
        self._edit_pool = QThreadPool(self)
        self._edit_pool.setMaxThreadCount(1)
        self._edit_signals = JobSignals(self)
        self._edit_signals.result.connect(self._review_ready, Qt.ConnectionType.QueuedConnection)
        self._edit_signals.error.connect(self._review_failed, Qt.ConnectionType.QueuedConnection)
        self._edit_timer = QTimer(self)
        self._edit_timer.setSingleShot(True)
        self._edit_timer.timeout.connect(self._render_review)

    def _build_controls(self):
        self.toolbar.addWidget(label("延时流星"))
        self.toolbar.addStretch()
        self.toolbar.addWidget(button("添加视频", self._choose_files))
        self.set_empty_action("导入视频", self._choose_files)
        self.canvas.imagePressed.connect(self._press_mask)
        self.canvas.imageDragged.connect(self._drag_mask)
        self.canvas.imageReleased.connect(self._release_mask)
        self.canvas.gestureCancelled.connect(self._clear_manual)
        self._build_transport()
        self._build_events()

        _, playback = section(self.panel, "延时同屏与驻留设置", opened=True)
        self.background = QComboBox()
        self.background.setAccessibleName("同屏背景")
        self.background.addItems(("使用流星原片段作背景", "使用固定干净背景"))
        self.background.currentIndexChanged.connect(lambda index: self._set_value("background", ("clip", "fixed")[index]))
        playback.addWidget(self.background)
        self.use_base = button("选作底片段", self._choose_base)
        playback.addWidget(self.use_base)
        self.base_caption = label("", muted=True, wrap=True)
        playback.addWidget(self.base_caption)
        self.retain = QCheckBox("流星播完后留在原位")
        self.retain.toggled.connect(lambda checked: self._set_value("retain", checked))
        playback.addWidget(self.retain)
        self.preview = button("预览延时同屏", self.preview_effect)
        self.original = button("返回原延时片", self._return_to_source)
        playback.addWidget(self.preview)
        playback.addWidget(self.original)

        _, advanced = section(self.panel, "高级")
        _, recognition = section(advanced, "识别与参考视频")
        self.info_label = label("", muted=True, wrap=True)
        recognition.addWidget(self.info_label)
        self.threshold = self._spin(recognition, "自动保留分数", 0, 100, 72, " 分", None)
        self.threshold.valueChanged.connect(self._set_threshold)
        self.ignore = self._spin(recognition, "忽略画面底部", 0, 80, 0, "%", "ignore")
        self.gpu_inference = QCheckBox("优先使用 GPU 识别")
        self.gpu_inference.setChecked(self.window_api.settings.value("timelapseDirectML", True, type=bool))
        self.gpu_inference.setToolTip("支持 DirectML 时使用 GPU 复核，运行失败时自动改用 CPU。")
        self.gpu_inference.toggled.connect(lambda checked: self.window_api.settings.setValue("timelapseDirectML", checked))
        recognition.addWidget(self.gpu_inference)
        self.public_model_scan = button("用公开模型复核延时…", self._scan_with_public_model)
        self.public_model_scan.setToolTip("用实拍事件投影训练的实验模型，仅供非商业研究。")
        recognition.addWidget(self.public_model_scan)
        self.input_mode = QComboBox()
        self.input_mode.setAccessibleName("提取流星时的背景来源")
        self.input_mode.addItems(("用原片前后帧估算背景", "用干净参考视频提取"))
        self.input_mode.currentIndexChanged.connect(self._choose_input_mode)
        recognition.addWidget(self.input_mode)
        self.clean = button("选择干净参考视频…", self._choose_clean)
        recognition.addWidget(self.clean)
        self.clean_name = label("", muted=True, wrap=True)
        recognition.addWidget(self.clean_name)

        _, masks = section(advanced, "编辑流星蒙版")
        self._build_mask_controls(masks)
        _, effect = section(advanced, "流星效果与播放速度")
        self._build_effect_controls(effect)
        _, encoding = section(advanced, "导出画质")
        self._build_quality(encoding)
        encoding.addWidget(label("同屏与延时动态均导出无声视频。", muted=True, wrap=True))

        self.export_button = button("导出延时视频", self._open_export, primary=True)
        self.result_button = button("打开结果文件夹", self._open_result)
        self.footer.add_button(self.export_button, primary=True)
        self.footer.add_button(self.result_button, row=1)
        self.footer.show()

    def _build_events(self):
        self.summary = label("", wrap=True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.panel.addWidget(self.summary)
        self.scan_button = button("扫描延时流星", self.scan, primary=True)
        self.panel.addWidget(self.scan_button)
        controls = QHBoxLayout()
        self.candidate_filter = QComboBox()
        self.candidate_filter.setAccessibleName("筛选流星事件")
        self.candidate_filter.addItems(("全部事件", "待复核", "已保留", "已排除", "已锁定"))
        self.candidate_sort = QComboBox()
        self.candidate_sort.setAccessibleName("排序流星事件")
        self.candidate_sort.addItems(("按时间排序", "按分数排序", "按模型复核分排序"))
        for control in (self.candidate_filter, self.candidate_sort):
            control.currentIndexChanged.connect(self._candidate_filter_changed)
            controls.addWidget(control, 1)
        self.panel.addLayout(controls)
        self.candidate_count = label("", muted=True)
        self.panel.addWidget(self.candidate_count)
        self.candidates = QTreeWidget()
        self.candidates.setColumnCount(5)
        self.candidates.setHeaderLabels(("帧", "时间", "分数", "判断", "锁定"))
        self.candidates.setRootIsDecorated(False)
        self.candidates.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.candidates.setFixedHeight(123)
        self.candidates.setAccessibleName("延时流星事件")
        header = self.candidates.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.candidates.currentItemChanged.connect(self._tree_current)
        self.candidates.itemSelectionChanged.connect(self._update_selection_controls)
        self.panel.addWidget(self.candidates)
        decisions = QHBoxLayout()
        self.keep = button("入选事件", lambda: self._judge(True))
        self.keep.setToolTip("使用所选事件生成视频效果。")
        self.reject = button("排除事件", lambda: self._judge(False))
        self.reject.setToolTip("从视频效果的入选事件中移除。")
        for action in (self.keep, self.reject):
            decisions.addWidget(action, 1)
        self.panel.addLayout(decisions)
        self.manual = button("在画面描画流星轨迹", self._manual)
        self.panel.addWidget(self.manual)
        self.details = label("", muted=True, wrap=True)
        self.panel.addWidget(self.details)
        _, actions = section(self.panel, "管理事件")
        self.lock = button("锁定事件", self._toggle_lock)
        self.add_frame = button("添加当前帧", self._add_current_frame)
        self.merge = button("合并所选连续帧", self._merge_events)
        self.split = button("拆分多帧事件", self._split_event)
        for action in (self.lock, self.add_frame, self.merge, self.split):
            actions.addWidget(action)

    def _track_clean_path(self):
        if self.current and self.data and self.data["input_mode"] == "clean" and self.data["clean"]:
            return Path(self.data["clean"])
        return None

    def _build_mask_controls(self, layout):
        self.preview_mode = QComboBox()
        self.preview_mode.setAccessibleName("预览画面")
        self.preview_mode.addItems(("原视频帧 (1)", "提取的流星层 (2)", "融合后效果 (3)"))
        self.preview_mode.currentIndexChanged.connect(self._change_preview_mode)
        layout.addWidget(self.preview_mode)
        navigation = QHBoxLayout()
        self.previous_frame = button("上一流星帧", lambda: self._step_event(-1))
        self.next_frame = button("下一流星帧", lambda: self._step_event(1))
        navigation.addWidget(self.previous_frame, 1)
        navigation.addWidget(self.next_frame, 1)
        layout.addLayout(navigation)
        tools = QHBoxLayout()
        self.brush = button("画笔 (B)", lambda checked: self._set_tool("brush" if checked else "browse"))
        self.eraser = button("橡皮擦 (E)", lambda checked: self._set_tool("erase" if checked else "browse"))
        for action in (self.brush, self.eraser):
            action.setCheckable(True)
            tools.addWidget(action, 1)
        layout.addLayout(tools)
        self.brush_width = self._spin(layout, "画笔宽度", 1, 200, 24, " px", "brush_width")
        self.eraser_width = self._spin(layout, "橡皮宽度", 1, 200, 42, " px", "eraser_width")
        self.brush_feather = self._spin(layout, "笔画羽化", 0, 100, 14, " px", "brush_feather")
        history = QHBoxLayout()
        step = getattr(self.window_api, "_step_history", None)
        self.undo_mask = button("撤销编辑", (lambda: step(False)) if step else self.undo)
        self.redo_mask = button("重做编辑", (lambda: step(True)) if step else self.redo)
        if step:
            self.window_api.history.changed.connect(self._refresh_history_actions)
        history.addWidget(self.undo_mask, 1)
        history.addWidget(self.redo_mask, 1)
        layout.addLayout(history)
        self.delete_mask = button("删除事件蒙版", self._delete_mask)
        layout.addWidget(self.delete_mask)

    def _build_effect_controls(self, layout):
        self.effect_scope = QComboBox()
        self.effect_scope.setAccessibleName("流星效果作用范围")
        self.effect_scope.addItems(("全部流星 · 默认值", "选中流星 · 单颗调整"))
        self.effect_scope.currentIndexChanged.connect(self._refresh_effect)
        layout.addWidget(self.effect_scope)
        self.effect_fields = {}
        for key, title, values in (("effect_mode", "效果模式", EFFECT_MODES), ("curve", "流星速度曲线", CURVE_MODES)):
            layout.addWidget(label(title))
            control = QComboBox()
            control.setAccessibleName(title)
            control.addItems(values)
            control.currentTextChanged.connect(lambda value, field=key: self._set_effect(field, value))
            layout.addWidget(control)
            self.effect_fields[key] = control
        for key, title, low, high, suffix, decimals in (
                ("local_speed", "流星局部速度", 5, 100, "%", 1),
                ("hold_seconds", "清晰停留", 0, 2, " 秒", 2),
                ("fade_seconds", "淡出时间", 0, 3, " 秒", 2),
                ("brightness", "流星亮度", .25, 3, "×", 2),
                ("mask_width", "自动蒙版宽度", 2, 140, " px", 0),
                ("mask_feather", "自动蒙版羽化", 0, 100, " px", 0)):
            self._add_effect_spin(layout, key, title, low, high, suffix, decimals)
        _, curve_detail = section(layout, "自定义速度曲线")
        for key, title in (("curve_start", "起始速度"), ("curve_mid", "中段速度"), ("curve_end", "结束速度")):
            self._add_effect_spin(curve_detail, key, title, .1, 3, "×", 2)
        self.reset_effect = button("恢复全部全局参数", self._reset_effect)
        layout.addWidget(self.reset_effect)
        self.lapse_speed = self._spin(layout, "动态成片背景速度", 25, 100, 100, "%", "background_speed")
        layout.addWidget(label("背景速度与流星停留曲线用于「原片动态效果」。", muted=True, wrap=True))

    def _add_effect_spin(self, layout, key, title, low, high, suffix, decimals):
        field = self._spin(layout, title, low, high, low, suffix, None, decimals=decimals)
        field.valueChanged.connect(lambda value: self._set_effect(key, value))
        self.effect_fields[key] = field

    def status_message(self):
        if self._scan_pending:
            return "正在识别延时流星"
        if self.source_ready():
            return "扫描流星，或在当前帧描画流星轨迹"
        return ""

    def _current_row(self):
        rows, active = self._rows(), self._active()
        return rows[active] if 0 <= active < len(rows) else None

    def select_photo(self, path):
        if path != self.current:
            self._review_key = self._painted_review = None
            self.canvas.set_mask_tiles([])
            with QSignalBlocker(self.candidates), QSignalBlocker(self.preview_mode):
                self.candidates.clearSelection()
                self.preview_mode.setCurrentIndex(0)
        super().select_photo(path)

    def _busy(self):
        return self._scan_pending or self._prepare_pending

    def _refresh_bound(self):
        ready = self.source_ready()
        self.toolbar.parentWidget().setVisible(ready)
        self._transport.parentWidget().setVisible(ready)
        data = self.data or self.initial_state()
        self.summary.setText(Path(self.current).name if self.current else "等待导入延时视频")
        self._refresh_candidates()
        self.scan_button.setEnabled(ready and not self._busy())
        self.info_label.setText(f"{self.info.width} × {self.info.height} · {self.info.fps:.2f} 帧/秒"
                                if self.info else "")
        clean = data["clean"]
        self.clean_name.setText(Path(clean).name if clean else "")
        self.clean_name.setToolTip(clean)
        self.clean_name.setVisible(bool(clean))
        self.background.setCurrentIndex(int(data["background"] == "fixed"))
        self.input_mode.setCurrentIndex(int(data["input_mode"] == "clean"))
        self.retain.setChecked(data["retain"])
        self.base_caption.setText(
            "使用第一颗可用流星的片段" if data["base_frame"] is None else f"当前底片段 · 第 {data['base_frame']} 帧")
        self.base_caption.setVisible(data["background"] == "clip")
        self.quality.setCurrentIndex(data["quality"])
        fields = {key: getattr(self, key) for key in ("threshold", "ignore", "brush_width", "eraser_width", "brush_feather")}
        fields["background_speed"] = self.lapse_speed
        for key, control in fields.items():
            control.setValue(data[key])
            control.setEnabled(bool(self.info and not self._busy()))
        for control in (self.clean, self.background, self.retain, self.input_mode, self.quality,
                        self.public_model_scan):
            control.setEnabled(bool(self.info and not self._busy()))
        self._update_selection_controls()
        self._sync_cursor()
        self._refresh_export_actions(self.export_button, self.preview, self.original, self.result_button)
        super()._refresh_bound()

    def _review_state(self, row, context=None):
        if row.get("accepted"):
            return 2
        return 1 if row.get("decision", "auto") == "auto" else 3

    def _visible_events(self):
        scope = self.candidate_filter.currentIndex()
        visible = [(index, row) for index, row in enumerate(self._rows())
                   if scope == 0 or (scope == 4 and row.get("locked")) or self._review_state(row) == scope]
        order = self.candidate_sort.currentIndex()
        if order == 2:
            return sorted(visible, key=lambda entry: (-(entry[1].get("public_track_review") or {}).get("score", -1),
                                                      entry[1]["frame"]))
        return sorted(visible, key=lambda entry: (-entry[1]["score"] if order == 1 else entry[1]["frame"],
                                                  entry[1]["frame"]))

    def _selected_indices(self):
        return {item.data(0, Qt.ItemDataRole.UserRole) for item in self.candidates.selectedItems()}

    def _refresh_candidates(self, selected=None):
        visible = self._visible_events()
        if selected is None:
            selected = self._selected_indices()
            if self._active() >= 0:
                selected.add(self._active())
        scroll = self.candidates.verticalScrollBar().value()
        with QSignalBlocker(self.candidates):
            self.candidates.clear()
            for index, row in visible:
                start, end = row["frame"], row.get("last_frame", row["frame"])
                frame = str(start) if start == end else f"{start}–{end}"
                state = self._review_state(row)
                item = QTreeWidgetItem((frame, _time(start, self.info.fps) if self.info else "—", str(row["score"]),
                                        {1: "待复核", 2: "保留", 3: "排除"}[state],
                                        "已锁" if row.get("locked") else "—"))
                item.setData(0, Qt.ItemDataRole.UserRole, index)
                review = row.get("public_track_review")
                if review:
                    item.setToolTip(2, f"延时模型复核分 {review['score']:.1f}")
                    if self.candidate_sort.currentIndex() == 2:
                        item.setText(2, f"{review['score']:.1f} 模型")
                item.setForeground(3, QColor({1: "#dfb05c", 2: "#62b88a", 3: "#dc8f8f"}[state]))
                self.candidates.addTopLevelItem(item)
                if index == self._active():
                    self.candidates.setCurrentItem(item, 0, QItemSelectionModel.SelectionFlag.NoUpdate)
                item.setSelected(index in selected)
            self.candidates.verticalScrollBar().setValue(scroll)
        self.candidate_count.setText(f"{len(visible)} 条事件 · {sum(row.get('accepted', False) for row in self._rows())} 条已保留")

    def _candidate_filter_changed(self):
        self._refresh_candidates()
        self._update_selection_controls()
        self._mark_timeline()

    def _tree_current(self, item, _previous):
        if item is not None:
            self._select_candidate(item.data(0, Qt.ItemDataRole.UserRole))

    def _select_candidate(self, index, *, locate=True):
        if self._binding or not self.info or not 0 <= index < len(self._rows()):
            return
        self._clear_manual()
        self.data["active"] = index
        self._return_to_source()
        row = self._rows()[index]
        if locate:
            self.timeline.setValue(row["frame"])
        self._update_selection_controls()
        self._mark_timeline()
        self._overlay(self._source_frame)
        self.window_api.remember_view()

    def _review_candidate(self, index):
        if not self.info or not 0 <= index < len(self._rows()):
            return
        self._select_candidate(index)
        self._refresh_candidates({index})
        self._update_selection_controls()

    def _mark_timeline(self):
        self.timeline.marks = [] if self.info is None or self._play_kind != "source" else [
            (row["frame"], row.get("last_frame", row["frame"]),
             {1: "#c7a368", 2: "#62b88a", 3: "#92777a"}[self._review_state(row)],
             index, index == self._active()) for index, row in self._visible_events()]
        self.timeline.update()

    def _update_selection_controls(self):
        row = self._current_row()
        editable = bool(self.info and not self._busy())
        source = editable and self._play_kind == "source"
        unlocked = bool(row is not None and not row.get("locked"))
        for action in (self.keep, self.lock):
            action.setEnabled(bool(editable and row is not None))
        self.reject.setEnabled(editable and unlocked)
        self.lock.setText("解锁事件" if row and row.get("locked") else "锁定事件")
        self.manual.setEnabled(bool(source))
        self.add_frame.setEnabled(bool(source))
        selection = self._selected_indices()
        self.merge.setEnabled(editable and len(selection) > 1 and
                              all(not self._rows()[index].get("locked") for index in selection))
        offsets = frame_offsets(row, defaults(self.data)) if row is not None else []
        self.split.setEnabled(editable and unlocked and len(offsets) > 1)
        self.previous_frame.setEnabled(bool(row and source and any(row["frame"] + offset < self._source_frame for offset in offsets)))
        self.next_frame.setEnabled(bool(row and source and any(row["frame"] + offset > self._source_frame for offset in offsets)))
        for action in (self.brush, self.eraser):
            action.setEnabled(editable)
        self.delete_mask.setEnabled(bool(editable and unlocked and (row.get("lines") or row.get("strokes"))))
        self._refresh_history_actions()
        self.use_base.setEnabled(bool(editable and row and row.get("accepted") and (row.get("lines") or row.get("strokes"))))
        self.details.setText("当前事件已锁定" if row and not unlocked else "")

    def _refresh_history_actions(self):
        history = getattr(self.window_api, "history", None)
        undo = bool(history.cursor) if history is not None else self.can_undo()
        redo = history.cursor < len(history.entries) if history is not None else self.can_redo()
        self.undo_mask.setEnabled(undo)
        self.redo_mask.setEnabled(redo)
        self.details.setVisible(bool(self.details.text()))
        self._refresh_effect()

    def _identity_edit(self, *, active=None, locate=False, selected=None):
        if active is not None:
            self.data["active"] = active
        self._return_to_source()
        if selected is not None:
            self._refresh_candidates(selected)
        self._refresh()
        if locate and self._current_row() is not None:
            self.timeline.setValue(self._current_row()["frame"])
        self._overlay(self._source_frame)
        self.window_api.changed()

    @history_edit(lambda _, keep: "确认延时流星" if keep else "排除延时流星", label_from_args=True, scope="clip")
    def _judge(self, keep):
        row = self._current_row()
        if row is None or self._busy() or (row.get("locked") and not keep):
            return
        self._checkpoint()
        row.update(accepted=keep, decision="meteor" if keep else "exclude")
        if not keep and row["frame"] == self.data["base_frame"]:
            self.data["base_frame"] = None
        self._identity_edit()

    @history_edit(lambda module: "解锁延时流星" if (module._current_row() or {}).get("locked") else "锁定延时流星",
                  label_from_args=True, scope="clip")
    def _toggle_lock(self):
        row = self._current_row()
        if row is not None and not self._busy():
            self._checkpoint()
            row["locked"] = not row.get("locked")
            if row["locked"]:
                row.update(accepted=True, decision="meteor")
            self._identity_edit()

    @history_edit("添加当前流星帧", scope="clip")
    def _add_current_frame(self):
        if not self.info or self._busy() or self._play_kind != "source":
            return
        self._pause_review()
        frame = self._source_frame
        existing = next((index for index, row in enumerate(self._rows())
                         if row["frame"] <= frame <= row.get("last_frame", row["frame"])), None)
        if existing is not None:
            self._review_candidate(existing)
            return
        self._checkpoint()
        rows = self.data["scan"].setdefault("candidates", [])
        rows.append({"frame": frame, "score": 100, "accepted": True, "decision": "meteor", "strokes": []})
        self._identity_edit(active=len(rows) - 1, selected={len(rows) - 1})

    @history_edit("合并延时流星", scope="clip")
    def _merge_events(self):
        rows = self._rows()
        selected = self._selected_indices()
        if len(selected) < 2 or self._busy() or any(rows[index].get("locked") for index in selected):
            return
        try:
            merged = merge_rows([rows[index] for index in selected], defaults(self.data))
        except ValueError as error:
            self.window_api.show_status(str(error), module=self)
            return
        self._checkpoint()
        if self.data["base_frame"] in {rows[index]["frame"] for index in selected}:
            self.data["base_frame"] = merged["frame"]
        retained = [row for index, row in enumerate(rows) if index not in selected]
        self.data["scan"]["candidates"] = [*retained, merged]
        self._identity_edit(active=len(retained), locate=True, selected={len(retained)})

    @history_edit("拆分延时流星", scope="clip")
    def _split_event(self):
        row = self._current_row()
        if row is None or self._busy() or row.get("locked"):
            return
        pieces = split_row(row, defaults(self.data))
        if len(pieces) < 2:
            return
        self._checkpoint()
        index = self._active()
        self._rows()[index:index + 1] = pieces
        self._identity_edit(active=index, locate=True, selected={index})

    @history_edit("调整延时筛选灵敏度", merge=lambda module, *_: ("timelapse-threshold", module.current), scope="clip")
    def _set_threshold(self, value):
        if self._binding or not self.data or self.data["threshold"] == value:
            return
        self._checkpoint()
        self.data["threshold"] = value
        for row in self._rows():
            if not row.get("locked") and row.get("decision", "auto") == "auto":
                row["accepted"] = row["score"] >= value
        self._identity_edit()

    @history_edit("切换延时素材来源", scope="clip")
    def _choose_input_mode(self, index):
        if self._binding or not self.data:
            return
        if index and not self.data["clean"]:
            self._choose_clean()
            self._refresh()
        else:
            self._set_value("input_mode", "clean" if index else "source")
            self._overlay(self._source_frame)

    @history_edit("选择干净参考视频", scope="clip")
    def _choose_clean(self):
        picked, _ = QFileDialog.getOpenFileName(self, "选择干净参考视频", "", filter_for(VIDEO_SUFFIXES, "视频"))
        if not picked or not self.info:
            return
        path = str(Path(picked).resolve())
        if path == self.current:
            self.window_api.show_error("请选择另一段干净参考视频", module=self)
            return
        self._checkpoint()
        self.data.update(clean=path, input_mode="clean")
        self._identity_edit()

    @history_edit("选择延时参考片段", scope="clip")
    def _choose_base(self):
        row = self._current_row()
        if row and row.get("accepted") and not self._busy():
            self._checkpoint()
            self.data.update(base_frame=row["frame"], background="clip")
            self._identity_edit()

    def _refresh_effect(self):
        state, row = self.data, self._current_row()
        local = self.effect_scope.currentIndex() == 1
        settings = defaults(state or {})
        if local and row:
            settings = resolve_settings(event_from_row(row), settings)
        enabled = bool(self.info and not self._busy() and (not local or row))
        for key, control in self.effect_fields.items():
            value = getattr(settings, key)
            with QSignalBlocker(control):
                if isinstance(control, QComboBox):
                    control.setCurrentText(value)
                else:
                    control.setValue(value)
            source = "当前事件的单独设置" if local and row and row.get(key) is not None else "全局默认值"
            control.setToolTip(source)
            control.setEnabled(enabled and (not key.startswith("curve_") or settings.curve == "自定义"))
        self.reset_effect.setText("恢复选中流星的全局值" if local else "恢复全部全局参数")
        self.reset_effect.setEnabled(enabled)

    @history_edit(lambda module, key, value: f"调整{module.effect_fields[key].accessibleName()}",
                  label_from_args=True, scope="clip",
                  merge=lambda module, key, value: ("timelapse-effect", module.current, key))
    def _set_effect(self, key, value):
        if self._binding or self.data is None or self._busy():
            return
        row = self._current_row()
        local = self.effect_scope.currentIndex() == 1
        if local and row is None:
            return
        self._checkpoint()
        if local:
            row[key], row["use_custom"] = value, True
        else:
            self.data["defaults"][key] = value
        self._identity_edit()

    @history_edit("重置延时流星效果", scope="clip")
    def _reset_effect(self):
        row = self._current_row()
        local = self.effect_scope.currentIndex() == 1
        if self.data is None or self._busy() or (local and row is None):
            return
        self._checkpoint()
        if local:
            for key in self.effect_fields:
                row.pop(key, None)
            row["use_custom"] = False
        else:
            self.data.update(defaults={}, background_speed=100)
        self._identity_edit()

    def _step_event(self, direction):
        row = self._current_row()
        if row is not None:
            self._return_to_source()
            frames = [row["frame"] + offset for offset in frame_offsets(row, defaults(self.data))]
            target = (next((frame for frame in frames if frame > self._source_frame), frames[-1])
                      if direction > 0 else next((frame for frame in reversed(frames) if frame < self._source_frame), frames[0]))
            self.timeline.setValue(target)
            self.window_api.remember_view()

    def _manual_pending(self):
        return self._draw_track or self._stroke is not None

    def _manual(self):
        if self.info and not self._busy():
            self._pause_review()
            self._draw_track = True
            self._set_tool("brush")
            self.window_api.show_status("沿流星从一端拖到另一端，可用橡皮擦修改", module=self)

    def _set_tool(self, name):
        if self.data and self.info and not self._busy():
            self.data["mask_tool"] = name
            self._return_to_source()
            self._sync_cursor()
            self.window_api.remember_view()

    def _sync_cursor(self):
        data = self.data or self.initial_state()
        self.canvas.set_tool(data["mask_tool"], data["brush_width"], data["eraser_width"])
        self.brush.setChecked(data["mask_tool"] == "brush")
        self.eraser.setChecked(data["mask_tool"] == "erase")

    def _press_mask(self, point, mouse_button, modifiers):
        if (mouse_button != Qt.MouseButton.LeftButton or not self.info or self._busy() or
                self._play_kind != "source" or self.data["mask_tool"] == "browse"):
            return
        row = self._current_row()
        if row and not row["frame"] <= self._source_frame <= row.get("last_frame", row["frame"]):
            row = None
        if row and row.get("locked"):
            self.window_api.show_status("编辑蒙版前请先解锁事件", module=self)
            return
        erase = (self.data["mask_tool"] == "erase") != bool(modifiers & Qt.KeyboardModifier.AltModifier)
        if erase and (row is None or not (row.get("lines") or row.get("strokes"))):
            return
        self._pause_review()
        width = self.data["eraser_width" if erase else "brush_width"]
        self._stroke = ([point], width, erase, self._source_frame, self._active() if row is not None else -1)
        self.canvas.set_ink([point], width, erase)

    def _drag_mask(self, point, _button, _modifiers):
        if self._stroke is not None:
            points, width, erase, _, _ = self._stroke
            if (points[-1] - point).manhattanLength() >= 1:
                points.append(point)
                self.canvas.set_ink(points, width, erase)

    @history_edit("编辑流星轨迹蒙版", scope="clip")
    def _release_mask(self, point, mouse_button, _modifiers):
        if self._stroke is None or mouse_button != Qt.MouseButton.LeftButton:
            return
        points, width, erase, frame, active = self._stroke
        self._clear_manual()
        if not self.info or frame != self._source_frame:
            return
        native_width, native_height = self.info.width, self.info.height
        if points[-1] != point:
            points.append(point)
        normalized = [[max(0., min(1., position.x() / max(1, native_width - 1))),
                       max(0., min(1., position.y() / max(1, native_height - 1)))] for position in points]
        self._checkpoint()
        rows = self.data["scan"].setdefault("candidates", [])
        created = active < 0
        if created:
            rows.append({"frame": frame, "score": 100, "accepted": True, "decision": "meteor"})
            active = len(rows) - 1
        row = rows[active]
        strokes = event_strokes_for_view(event_from_row(row), defaults(self.data))
        strokes.append(VideoStroke(normalized, width, self.data["brush_feather"],
                                   erase=erase, frame_offset=frame - row["frame"]))
        rows[active] = row_with_strokes(row, strokes)
        if created and len(normalized) > 1:
            rows[active]["lines"] = [[*normalized[0], *normalized[-1]]]
        self._identity_edit(active=active, selected={active})
        if created:
            self.window_api.show_status("已添加流星轨迹并入选", module=self)

    def _clear_manual(self):
        self._draw_track = False
        self._stroke = None
        self.canvas.set_ink([])

    @history_edit("删除流星轨迹蒙版", scope="clip")
    def _delete_mask(self):
        row = self._current_row()
        if row is None or row.get("locked") or self._busy() or not (row.get("lines") or row.get("strokes")):
            return
        self._checkpoint()
        self._rows()[self._active()] = row_with_strokes(row, [])
        if self.data["base_frame"] == row["frame"]:
            self.data["base_frame"] = None
        self._identity_edit()

    def _change_preview_mode(self, index):
        if self.info:
            self._return_to_source()
            with QSignalBlocker(self.preview_mode):
                self.preview_mode.setCurrentIndex(index)
            self._seek(self.timeline.value())

    def _return_to_source(self):
        previous = self._play_kind
        super()._return_to_source()
        if previous != "source":
            with QSignalBlocker(self.preview_mode):
                self.preview_mode.setCurrentIndex(0)

    def _hide_return_action(self):
        self.original.hide()

    def _overlay(self, index):
        self.canvas.set_candidates([])
        row = self._current_row()
        if (not self.info or not row or self._play_kind != "source" or
                not row["frame"] <= index <= row.get("last_frame", row["frame"])):
            self.canvas.set_mask_tiles([])
            self._review_key = self._painted_review = None
            self._update_selection_controls()
            return
        key = (self._serial, index, deepcopy(row), self.preview_mode.currentIndex(),
               deepcopy(self.data["defaults"]), self.data["clean"], self.data["input_mode"])
        if self._painted_review and self._painted_review[0] == key:
            self._apply_review(*self._painted_review[1:])
        elif key != self._review_key:
            self.canvas.set_mask_tiles([])
            self._review_key = key
            self._edit_timer.start(25)
        self._update_selection_controls()

    def _render_review(self):
        key = self._review_key
        if key is None or self.info is None or self._play_kind != "source":
            return
        _, frame, row, preview, settings, clean, input_mode = key
        source, info = Path(self.current), self.info
        state = {"defaults": settings, "clean": clean, "input_mode": input_mode}
        occupied = {event["frame"] + offset for event in self._rows()
                    for offset in frame_offsets(event, defaults(state)) if event.get("accepted")}
        self._edit_pool.clear()

        def work():
            image, mask = review_frame(source, info, frame, row, state, preview, occupied)
            return photo_image(image), photo_image(mask)

        self._edit_pool.start(Job(key, work, self._edit_signals))

    def _review_ready(self, key, images):
        if self._review_key == key and self.info and self._play_kind == "source" and self._source_frame == key[1]:
            self._painted_review = key, *images
            self._apply_review(*images)

    def _apply_review(self, image, mask):
        if image is not None:
            self._place_frame(image)
        width, height = self.canvas.image_size
        self.canvas.set_mask_tiles([((0, 0, width, height), mask)] if width and height else [])

    def _review_failed(self, key, error, details):
        if self._review_key == key:
            self.window_api.show_error(f"无法显示流星层：{error}", details, module=self)

    def _start_operation(self, name, run):
        token = CancellationToken(name, self._generation)
        self._operation = name, token
        self._scan_pending = name == "timelapse-scan"
        self._prepare_pending = name == "timelapse-preview"
        phase = self._phase_names[name]
        if self._scan_pending:
            self._show_scan_dialog(phase, "timelapseVideo")
        self._refresh()
        self.window_api.show_progress(phase, 0, 100, module=self, phase=phase,
                                      cancel=None if self.has_modal_scan() else self.cancel_operation)

        def progress(value, message):
            token.raise_if_cancelled()
            self._signals.progress.emit((token.generation, name, token, value, message))

        def work():
            token.raise_if_cancelled()
            result = run(progress)
            token.raise_if_cancelled()
            return result

        self._run((name, token), work)

    def _job_progress(self, data):
        if len(data) == 4:
            super()._job_progress(data)
            return
        generation, name, token, value, message = data
        if generation == self._generation and self._operation == (name, token) and not token.cancelled:
            if self._scan_dialog is not None:
                self._scan_dialog.update_progress(value, message)
            self.window_api.show_progress(message, round(value), 100, module=self, phase=self._phase_names[name],
                                          cancel=None if self.has_modal_scan() else self.cancel_operation)

    def cancel_operation(self):
        if self._operation is not None:
            self._operation[1].cancel()
            if self._scan_dialog is not None:
                self._scan_dialog.cancelling()

    def _scan_with_public_model(self):
        if self._busy() or not self.source_ready():
            return
        picked, _ = QFileDialog.getOpenFileName(
            self, "选择延时复核模型（非商业研究）", "", "视频复核模型 (*.json)")
        if picked:
            self.scan(public_model_path=picked)

    def scan(self, *, public_model_path=None):
        if self._busy() or not self.source_ready():
            return
        self._return_to_source()
        source, state = self.current, deepcopy(self.data)
        use_gpu = self.gpu_inference.isChecked()

        def work(update):
            from video_meteor_core import analyze_video

            path = Path(source)
            diagnostics = {}
            extra = {}
            if public_model_path:
                from video_external_model import read_public_model
                model = read_public_model(public_model_path, "timelapse")
                extra["public_track_model"] = model
                diagnostics["public_track_model"] = model.title
            _, detected = analyze_video(path, clean_reference(path, state), state["ignore"], update,
                                        use_gpu=use_gpu, diagnostics=diagnostics, use_personal_model=False, **extra)
            rows = [{"frame": event.frame, "score": event.score, "lines": event.lines, "decision": "auto",
                     "track_evidence": event.track_evidence,
                     "accepted": event.score >= state["threshold"]} for event in detected]
            if public_model_path:
                for row in rows:
                    reviews = [facts["public_track_review"] for facts in row["track_evidence"]
                               if "public_track_review" in facts]
                    if reviews:
                        row["public_track_review"] = max(reviews, key=lambda review: review["score"])
            return source, rows, diagnostics

        self._start_operation("timelapse-scan", work)

    def preview_effect(self):
        if not self.can_export():
            return
        self._return_to_source()
        self.canvas.set_mask_tiles([])
        source, state = self.current, deepcopy(self.data)
        self._start_operation("timelapse-preview", lambda update: (
            source, state, _same_screen_inputs(Path(source), state, lambda value, message: update(value * 3, message))))

    def _is_own_job(self, key):
        kind = key[1]
        return isinstance(kind, tuple) and kind[0] in self._phase_names

    def _finish_operation(self, key, message):
        name, token = key[1]
        if key[0] != self._generation or self._operation != (name, token):
            return False
        self._operation = None
        self._scan_pending = self._prepare_pending = False
        self.window_api.finish_progress(message, module=self, phase=self._phase_names[name])
        self._refresh()
        self._close_scan_dialog()
        return True

    def _job_result(self, key, result):
        if not self._is_own_job(key):
            super()._job_result(key, result)
            return
        name, token = key[1]
        if token.cancelled:
            self._finish_operation(key, "已取消操作")
            return
        if not self._finish_operation(key, "延时流星识别完成" if name == "timelapse-scan" else "延时同屏预览已就绪"):
            return
        if name == "timelapse-scan":
            self._install_scan_result(result)
            return
        source, state, (info, clips, background, base, suppressed) = result
        keys = {"scan", "clean", "input_mode", "base_frame", "background", "retain", "defaults"}
        if source == self.current and all(state[key] == self.data[key] for key in keys):
            from video_same_screen_preview import SameScreenPreview

            self._serial += 1
            self._play_kind = "same"
            self._review_key = self._painted_review = None
            self._same_preview = SameScreenPreview(background, clips, info, state["retain"],
                                                  Path(source), base, suppressed)
            self.canvas.set_mask_tiles([])
            self._set_timeline(0)
            self._toggle_play()
        self._refresh()

    @history_edit("生成延时流星候选")
    def _install_scan_result(self, result):
        source, rows, diagnostics = result
        state = self.states[source]
        for row in rows:
            row["accepted"] = row["score"] >= state["threshold"]
        previous = state["scan"].get("candidates", [])
        active = state["active"]
        selected = previous[active] if 0 <= active < len(previous) else None
        candidates = retain_review(previous, rows)
        state["scan"]["candidates"] = candidates
        state["active"] = next((index for index, row in enumerate(candidates)
                                if selected is not None and row["frame"] == selected["frame"]), -1)
        with QSignalBlocker(self.candidates):
            self.candidates.clearSelection()
        self._refresh()
        self._overlay(self._source_frame)
        backends = diagnostics.get("ai_backends_used", ())
        backend = "、".join("GPU（DirectML）" if item == "DmlExecutionProvider" else "CPU" for item in backends)
        summary = f"识别完成 · {len(candidates)} 条事件"
        if backend:
            summary += f" · {backend} 复核 {len(diagnostics['ai_reviewed_frames'])} 帧"
        if diagnostics.get("public_track_model"):
            count = sum(bool(row.get("public_track_review")) for row in candidates)
            summary += f" · 实验模型复核 {count} 条"
            if count:
                self.candidate_sort.setCurrentIndex(2)
        self.window_api.show_status(summary, module=self)
        self.window_api.changed()

    def _job_error(self, key, error, details):
        if not self._is_own_job(key):
            super()._job_error(key, error, details)
            return
        name, token = key[1]
        message = "已取消操作" if token.cancelled else f"{self._phase_names[name]}未完成"
        if self._finish_operation(key, message) and not token.cancelled:
            self.window_api.show_error(f"{message}：{error}", details, module=self)

    def handle_key(self, event):
        if not self.source_ready() or event.modifiers() != Qt.KeyboardModifier.NoModifier:
            return False
        key = event.key()
        if key in (Qt.Key.Key_1, Qt.Key.Key_2, Qt.Key.Key_3) and self.info:
            self.preview_mode.setCurrentIndex(key - Qt.Key.Key_1)
            if self._play_kind != "source":
                self._change_preview_mode(self.preview_mode.currentIndex())
            return True
        if key in (Qt.Key.Key_B, Qt.Key.Key_E) and self.info:
            self._set_tool("brush" if key == Qt.Key.Key_B else "erase")
            return True
        if key in (Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight) and self.info:
            field = self.eraser_width if self.data["mask_tool"] == "erase" else self.brush_width
            field.setValue(field.value() + (-2 if key == Qt.Key.Key_BracketLeft else 2))
            return True
        if is_delete_key(key) and self._current_row() is not None:
            if not event.isAutoRepeat():
                self._delete_mask()
            return True
        return super().handle_key(event)

    def can_export(self):
        return bool(self.source_ready() and not self._busy() and any(
            row.get("accepted") and (row.get("lines") or any(not stroke.get("erase") for stroke in row.get("strokes", [])))
            for row in self._rows()))

    def export_outputs(self):
        return [("same", "延时流星同屏 MP4", True), ("dynamic", "原片动态效果 MP4", False)]

    def export_description(self):
        if not self.data:
            return ""
        background = "固定静止背景" if self.data["background"] == "fixed" else "延时片段背景"
        retain = "保留已结束的轨迹" if self.data["retain"] else "轨迹随流星划过而结束"
        return f"同屏使用{background} · {retain}。动态效果沿原片时间播放。"

    def export_snapshot(self):
        snapshot = super().export_snapshot()
        state = snapshot["state"]
        if state["clean"] and state["input_mode"] == "clean":
            snapshot["inputs"].append(state["clean"])
        return snapshot

    def export(self, snapshot, directory, options, progress=None, cancel_event=None):
        from video_export_names import video_output_names
        from video_meteor_core import fixed_background_frame_indices, render_video
        from video_playback_plan import build_playback_plan

        update = export_progress(progress, cancel_event)
        update(0, "准备延时视频")
        state, path = snapshot["state"], Path(snapshot["source"])
        quality = self._quality_for(state, options)
        nvenc = bool(options.get("nvenc"))
        resolution = options.get("resolution")
        include_audio = bool(options.get("include_audio", False))
        destination = export_destination(directory, snapshot, options)
        kind = options.get("output_kind")
        choices = ([kind] if kind in ("same", "dynamic") else
                   [choice for choice in ("same", "dynamic") if options.get(choice, choice == "same")])
        if not choices:
            raise ValueError("请选择延时视频的导出方式")
        prepared = _prepared_layers(path, state, lambda value, message: update(value * .8, message))
        with staged_video_export(destination, cancel_event) as working:
            for index, choice in enumerate(choices):
                def render_progress(value, message):
                    update(20 + (index + max(0, value - 25) / 75) * 80 / len(choices), message)

                if "output_name" in options:
                    filename = video_output_names(snapshot, choice, options)[0]
                else:
                    suffix = "同屏" if choice == "same" else "动态"
                    filename = f"{path.stem}_{suffix}.mp4"
                if choice == "same":
                    info, clips, background, base, suppressed = _same_screen_inputs(path, state, render_progress, prepared)
                    start, end = 0, None
                    if include_audio:
                        plan = build_playback_plan(info, clips, base, suppressed, state["retain"])
                        if base is None:
                            start = fixed_background_frame_indices(info, clips, prepared[0] is not None)[1]
                            end = min(info.frames, start + plan.output_frames)
                        else:
                            start, end = plan.base_start, plan.base_end
                    with video_audio_stage(working / filename, path, info, include_audio,
                                           source_start=start, source_end=end, cancel_event=cancel_event,
                                           progress=update) as target:
                        render_video(path, target, info, clips, 1., False, render_progress, quality,
                                     same_screen=True, fixed_background=background, retain_finished=state["retain"],
                                     base_clip_frame=base, suppressed_clips=suppressed, cancel_event=cancel_event,
                                     use_nvenc=nvenc, resolution=resolution)
                else:
                    _, _, _, info, clips = prepared
                    speed = state["background_speed"] / 100
                    positions = None
                    if include_audio:
                        from video_export_audio import dynamic_audio_positions

                        positions = dynamic_audio_positions(info, speed)
                    with video_audio_stage(working / filename, path, info, include_audio, positions=positions,
                                           cancel_event=cancel_event, progress=update) as target:
                        render_video(path, target, info, clips, speed, False, render_progress, quality,
                                     cancel_event=cancel_event, use_nvenc=nvenc, resolution=resolution)
        return destination

    def load_state(self, state):
        if self.has_modal_scan():
            return False
        if self._operation is not None:
            name, token = self._operation
            self.cancel_operation()
            self._finish_operation((self._generation, (name, token)), "已取消操作")
        self._review_key = self._painted_review = None
        self.canvas.set_mask_tiles([])
        with QSignalBlocker(self.candidates), QSignalBlocker(self.preview_mode):
            self.candidates.clear()
            self.preview_mode.setCurrentIndex(0)
        values = deepcopy(state)
        for saved in values.get("states", {}).values():
            if "input_mode" not in saved and saved.get("clean"):
                saved["input_mode"] = "clean"
        super().load_state(values)

    def restore_history_clip(self, state):
        if self.has_modal_scan():
            return False
        if self._operation is not None:
            name, token = self._operation
            self.cancel_operation()
            self._finish_operation((self._generation, (name, token)), "已取消操作")
        self._review_key = self._painted_review = None
        self._edit_timer.stop()
        self._edit_pool.clear()
        super().restore_history_clip(state)

    def shutdown(self):
        self.cancel_operation()
        self._edit_timer.stop()
        self._edit_pool.clear()
        self._review_key = None
        super().shutdown()
