"""Camera footage review, variable speed editing and live meteor composition."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from bisect import bisect_left
import hashlib
import json
from pathlib import Path
from threading import Event

from studio_qt.history import history_edit

from PySide6.QtCore import QEvent, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QHBoxLayout,
                               QInputDialog, QListWidget, QListWidgetItem, QMenu, QPushButton,
                               QSizePolicy, QStackedWidget, QToolButton, QVBoxLayout, QWidget)

from studio_qt.live_video_review import (FILTERS, SORTS, base_intervals, intervals_for_export as _intervals,
                                        review_groups, set_interval_speed, source_ranges as _ranges)
from studio_qt.modules.video_base import (VideoBase, _time, export_destination, export_progress,
                                         staged_video_export, video_setting_caption)
from studio_qt.modules.workflow_widgets import InspectorFooter, button, label, section, show_folder
from studio_qt.shortcuts import is_delete_key
from studio_qt.video_project import initial_live_composite, initial_live_video
from video_candidate_sort import restore_sort_preference
from studio_qt.widgets.video_live_timeline import LiveSourceTimeline
from studio_qt.widgets.video_onset_density import OnsetDensityEditor
from video_meteor_core import ENCODING_QUALITIES, VideoInfo


def _imported_live_settings(project):
    """Carry the old review's exact choices into the Qt project copy."""
    live = initial_live_composite()
    base = project.get("same_screen_base_index")
    live["base_index"] = base if isinstance(base, int) and not isinstance(base, bool) else None
    live["overlay_indices"] = [value for value in project.get("same_screen_indices", [])
                               if isinstance(value, int) and not isinstance(value, bool) and value != base]
    bounds = project.get("same_screen_source_bounds")
    if isinstance(bounds, (list, tuple)) and len(bounds) == 2 and all(
            isinstance(value, int) and not isinstance(value, bool) for value in bounds):
        live["source_bounds"] = list(bounds)
    def seconds(*keys, fallback):
        for key in keys:
            try:
                value = float(project[key])
                if 0 <= value < 86400:
                    return value
            except (KeyError, TypeError, ValueError):
                pass
        return fallback
    live["onset_min"] = seconds("same_screen_onset_min_seconds",
                                  "same_screen_first_onset_seconds", fallback=0.0)
    live["onset_max"] = seconds("same_screen_onset_max_seconds",
                                  "same_screen_last_onset_seconds",
                                  "same_screen_stagger_seconds", fallback=1.2)
    live["fingerprints"] = dict(project.get("same_screen_fingerprints") or {})
    return live

def _live_fingerprint(project, track):
    if track.get("base_only"):
        evidence = ("manual_background", track["start"], track["end"])
    else:
        evidence = [(project["candidates"][index].get("frame"),
                     project["candidates"][index].get("last_frame"),
                     project["candidates"][index].get("trajectory_group_id"),
                     project["candidates"][index].get("lines")) for index in track["members"]]
    return json.dumps(evidence, sort_keys=True, ensure_ascii=False)

class LiveVideoModule(VideoBase):
    operationProgress = Signal(object, float, str)
    livePrepareProgress = Signal(int, float, str)
    liveBatchReady = Signal(object)
    module_id = "live_video"
    module_caption = "实拍视频"
    import_caption = "导入实拍视频"
    initial_state = staticmethod(initial_live_video)

    def __init__(self, window):
        self.stage = 0
        self._start_frame = None
        self._positions = ()
        self._live_rows = []
        self._live_overlay_rows = []
        self._live_cache_key = None
        self._live_layer_cache = {}
        self._clip_cards = {}
        self._filmstrip_focus = ""
        self._clip_preview_active = False
        self._operation = None
        self._operation_percent = 0
        self._review_groups = []
        self._group_by_candidate = {}
        self._selected_interval_frame = None
        self._position_key = None
        self._render_positions = ()
        self._same_source_start = 0
        self._live_cancel_event = None
        self._live_request_token = 0
        self._live_ready_batch = None
        self._live_preview_requested = False
        super().__init__(window)
        self.operationProgress.connect(self._operation_progress, Qt.ConnectionType.QueuedConnection)
        self.livePrepareProgress.connect(self._live_prepare_progress, Qt.ConnectionType.QueuedConnection)
        self.liveBatchReady.connect(self._live_batch_received, Qt.ConnectionType.QueuedConnection)

    def _build_controls(self):
        self.stages = self.add_modes(("1. 选片与变速", "2. 流星原速同屏"), self._select_stage)
        self.toolbar.addStretch()
        self.import_review = button("载入区间项目", self._choose_review_project)
        self.import_review.setObjectName("import_review_project")
        self.toolbar.addWidget(self.import_review)
        self.toolbar.addWidget(button(self.import_caption, self._choose_files))
        self.import_folder = button("导入文件夹", self._choose_folder)
        self.toolbar.addWidget(self.import_folder)
        self.more_imports = QToolButton()
        self.more_imports.setText("更多导入")
        self.more_imports.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        imports = QMenu(self.more_imports)
        imports.addAction("导入文件夹", self._choose_folder)
        imports.addAction("载入区间项目", self._choose_review_project)
        self.more_imports.setMenu(imports)
        self.more_imports.hide()
        self.toolbar.addWidget(self.more_imports)
        self._preview_area = self.toolbar.parentWidget().parentWidget()
        self._preview_area.installEventFilter(self)
        self.set_empty_action(self.import_caption, self._choose_files, "可以拖入视频或文件夹")
        self._build_transport()

        self.stage_pages = QStackedWidget()
        self.panel.addWidget(self.stage_pages)
        review = QWidget()
        review_layout = QVBoxLayout(review)
        review_layout.setContentsMargins(0, 0, 0, 0)
        filters = [(index, FILTERS[index]) for index in (4, 2, 1, 3, 0)]
        self._build_review(review_layout, "扫描流星", "标记流星片段起点",
                           filters=filters, default_filter=4)
        self._build_candidate_actions(review_layout)
        self._build_retime_controls(review_layout)
        self.stage_pages.addWidget(review)
        self.stage_pages.addWidget(self._build_live_controls())

        self.stage_actions = QStackedWidget()
        self.stage_actions.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.inspector_shell.layout().replaceWidget(self.footer, self.stage_actions)
        self.footer.setParent(self.stage_actions)
        self.stage_actions.addWidget(self.footer)
        self.export_button = button("导出实拍视频", self._open_export, primary=True)
        self.result_button = button("打开结果文件夹", self._open_result)
        self.footer.add_button(self.export_button, primary=True)
        self.footer.add_button(self.result_button, row=1)
        same_footer = InspectorFooter()
        self.live_preview = button("预览实拍同屏", self._preview_live_same_screen)
        self.live_preview.setObjectName("live_preview")
        self.live_export = button("导出实拍同屏", self._open_export, primary=True)
        same_footer.add_button(self.live_preview)
        same_footer.add_button(self.live_export, primary=True)
        self.live_result = button("打开结果文件夹", self._open_result)
        same_footer.add_button(self.live_result, row=1)
        self.stage_actions.addWidget(same_footer)

    def _build_retime_controls(self, layout):
        _, playback = section(layout, "选中区间速度", opened=True)
        self.interval_scope = label("点击时间线选中空档或流星", muted=True, wrap=True)
        playback.addWidget(self.interval_scope)
        self.gap_speed = self._spin(playback, "本段倍速", 1, 64, 8, " ×", None, decimals=2)
        self.gap_speed.setKeyboardTracking(False)
        self.gap_speed.valueChanged.connect(self._set_local_speed)
        self.meteor_speed = QComboBox()
        self.meteor_speed.setAccessibleName("本颗流星恒定速度")
        for speed in (.25, .5, .75, 1.):
            self.meteor_speed.addItem(f"本颗流星恒定速度  {speed:g}×", speed)
        self.meteor_speed.activated.connect(lambda _: self._set_local_speed(self.meteor_speed.currentData()))
        playback.addWidget(self.meteor_speed)
        from studio_qt.widgets.video_speed_curve import VideoSpeedCurve
        self.speed_curve = VideoSpeedCurve()
        playback.addWidget(self.speed_curve)
        _, recognition = section(layout, "识别")
        self._build_recognition(recognition)
        _, advanced = section(layout, "高级 · 合并与项目")
        self.merge_nearby = QCheckBox("合并相近候选")
        self.merge_nearby.toggled.connect(lambda value: self._set_value("merge_nearby", value))
        advanced.addWidget(self.merge_nearby)
        self.merge_gap = self._spin(advanced, "间隔严格小于", 0, 60, 1., " 秒", "merge_gap", decimals=2)
        self.merge_gap.setKeyboardTracking(False)
        advanced.addWidget(label("相近候选可整组判断。已入选的短间隔原速通过，片段合并，合集去重。",
                                 muted=True, wrap=True))
        advanced.addWidget(button("保存区间项目", self._save_interval_project))
        restore = button("恢复上次编辑", self._restore_interval_draft)
        restore.setToolTip("恢复含实拍视频的工作台草稿，恢复前会确认未保存的修改")
        advanced.addWidget(restore)
        self.locator = QCheckBox("显示定位框 (H)")
        self.locator.toggled.connect(lambda value: self._set_value("locator", value))
        advanced.addWidget(self.locator)
        _, export = section(layout, "导出片段设置")
        self._build_quality(export)
        self.before = self._spin(export, "片段向前保留", 0, 60, 2, " 秒", "before", decimals=1)
        self.after = self._spin(export, "片段向后保留", 0, 60, 2, " 秒", "after", decimals=1)
        self.clip_count = label("", muted=True)
        export.addWidget(self.clip_count)
        export.addWidget(label("片段和合集保留原速，有原声时保留原声。整段变速和实拍同屏无声。",
                               muted=True, wrap=True))
        self.output_location = label("", muted=True, wrap=True)
        export.addWidget(self.output_location)
        export.addWidget(button("选择输出目录", self._choose_output_dir))

    def _build_transport(self):
        super()._build_transport()
        timeline_row = self.timeline.parentWidget().layout()
        self.timeline.frameClicked.connect(self._pick_timeline_interval)
        self.timeline_scale.hide()
        self.time.hide()
        self.background_speed = self._spin(timeline_row, "空档最高倍速", 1, 64, 8, " ×", "background_speed")
        self.background_speed.setToolTip("全局 · 修改所有空档的最高倍速")
        self.background_speed.setKeyboardTracking(False)
        self.transition = self._spin(timeline_row, "每端过渡", 0, 60, 1., " 秒", "transition", decimals=1)
        self.transition.setToolTip("全局 · 每端过渡秒数，短空档会缩短")
        self.transition.setSingleStep(.1)
        self.transition.setKeyboardTracking(False)
        self.timeline_tools = QPushButton("时间线工具")
        menu = QMenu(self.timeline_tools)
        self._compact_speed_actions = [
            menu.addAction(name, lambda checked=False, field=field, name=name: self._edit_compact_speed(field, name))
            for name, field in (("空档最高倍速", self.background_speed), ("每端过渡", self.transition))
        ]
        self._compact_speed_actions.append(menu.addSeparator())
        for name, action in (("显示全片", self.timeline.reset_view),
                             ("放大选中区间", self._zoom_selected),
                             ("上一颗流星", lambda: self._step_candidate(-1)),
                             ("下一颗流星", lambda: self._step_candidate(1)),
                             ("定位播放头", lambda: self.timeline.center_on(self.timeline.value())),
                             ("放大时间线", lambda: self.timeline.zoom_by(.7)),
                             ("缩小时间线", lambda: self.timeline.zoom_by(1.4)),
                             ("上一帧", lambda: self._step_frame(-1)),
                             ("下一帧", lambda: self._step_frame(1)),
                             ("跳至秒数", self._go_to_time)):
            menu.addAction(name, action)
        self.timeline_tools.setMenu(menu)
        timeline_row.addWidget(self.timeline_tools)

        self.play_mode = QComboBox()
        self.play_mode.addItems(("原片", "成片变速"))
        self.play_mode.setAccessibleName("播放模式")
        self.play_mode.activated.connect(self._set_play_mode)
        timeline_row.insertWidget(1, self.play_mode)
        self.time_overlay = QWidget(self.canvas)
        self.time_overlay.move(8, 8)
        self.time_overlay.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.time_overlay.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.time_overlay.setObjectName("liveTimeOverlay")
        self.time_overlay.setStyleSheet("#liveTimeOverlay { background:rgba(19,23,30,214); border-radius:4px; }")
        self.source_time = label("原片 00:00.00 / 00:00.00", muted=True)
        self.output_time = label("成片 00:00.00 / 00:00.00", muted=True)
        times = QVBoxLayout(self.time_overlay)
        times.setContentsMargins(7, 4, 7, 4)
        times.setSpacing(0)
        times.addWidget(self.source_time)
        times.addWidget(self.output_time)

    def _edit_compact_speed(self, field, title):
        if field is self.background_speed:
            value, accepted = QInputDialog.getInt(self, title, "倍速", field.value(),
                                                  field.minimum(), field.maximum())
        else:
            value, accepted = QInputDialog.getDouble(self, title, "秒数", field.value(),
                                                     field.minimum(), field.maximum(), field.decimals())
        if accepted:
            field.setValue(value)

    def eventFilter(self, watched, event):
        if watched is getattr(self, "_preview_area", None) and event.type() == QEvent.Type.Resize:
            width = event.size().width()
            compact_imports = width < 550
            self.import_review.setVisible(not compact_imports)
            self.import_folder.setVisible(not compact_imports)
            self.more_imports.setVisible(compact_imports)
            if hasattr(self, "_compact_speed_actions"):
                self._update_transport_layout(width)
        return super().eventFilter(watched, event)

    def _update_transport_layout(self, width):
        compact = width < 670 and not self.stage
        for field in (self.background_speed, self.transition):
            field.parentWidget().setVisible(not self.stage and not compact)
        for action in self._compact_speed_actions:
            action.setVisible(compact)
            action.setEnabled(bool(self.info))

    def _build_candidate_actions(self, layout):
        self.candidates.setFixedHeight(6 * (self.candidates.fontMetrics().height() + 2) + 2)
        sorting = QHBoxLayout()
        self.candidate_sort = QComboBox()
        self.candidate_sort.setAccessibleName("候选排序")
        for key, title in SORTS.items():
            self.candidate_sort.addItem(title, key)
        self.candidate_sort.activated.connect(self._set_candidate_sort)
        sorting.addWidget(self.candidate_sort, 1)
        self.sort_order = button("改为升序", self._toggle_sort_order)
        sorting.addWidget(self.sort_order)
        layout.insertLayout(3, sorting)
        self.member_box = QWidget()
        members = QVBoxLayout(self.member_box)
        members.setContentsMargins(0, 0, 0, 0)
        self.group_member = QComboBox()
        self.group_member.setAccessibleName("组内逐条")
        self.group_member.activated.connect(self._pick_group_member)
        members.addWidget(self.group_member)
        self.confirm_one = button("仅此条确认", lambda: self._judge(True, individual=True))
        self.exclude_one = button("仅此条排除", lambda: self._judge(False, individual=True))
        actions = QHBoxLayout()
        actions.addWidget(self.confirm_one)
        actions.addWidget(self.exclude_one)
        members.addLayout(actions)
        layout.addWidget(self.member_box)
        edits = QHBoxLayout()
        self.add_meteor = button("添加流星", self._add_current_meteor)
        self.remove_meteor = button("删除选中流星区间", self._delete_meteor_range)
        edits.addWidget(self.add_meteor)
        edits.addWidget(self.remove_meteor)
        layout.addLayout(edits)
        self.apply_times = button("应用起止时间", self._apply_times)
        self.start_seconds.editingFinished.disconnect()
        self.end_seconds.editingFinished.disconnect()
        layout.addWidget(self.apply_times)

    def _build_recognition(self, layout):
        self.info_label = label("", muted=True, wrap=True)
        layout.addWidget(self.info_label)
        self.ignore = self._spin(layout, "忽略画面底部", 0, 80, 0, "%", "ignore")
        self.sensitivity = self._spin(layout, "自动入选最低流星分", 0, 100, 50, " 分",
                                      "sensitivity")
        self.sensitivity.setKeyboardTracking(False)
        self.decode_mode = QComboBox()
        self.decode_mode.setAccessibleName("解码方式")
        for title, key in (("自动解码", "auto"), ("CPU 解码", "cpu"),
                           ("NVIDIA 解码", "nvidia"), ("CPU + 显卡并行解码", "hybrid")):
            self.decode_mode.addItem(title, key)
        self.decode_mode.activated.connect(lambda _: self._set_value("decode_mode",
                                                                    self.decode_mode.currentData()))
        layout.addWidget(self.decode_mode)
        self.auto_refine = QCheckBox("扫描后精修入选轨迹")
        self.auto_refine.toggled.connect(lambda value: self._set_value("refine_after_scan", value))
        layout.addWidget(self.auto_refine)
        self.refine_button = button("精修已入选轨迹", self._refine_timing)
        layout.addWidget(self.refine_button)
        self.ground_review = button("复核地景与车灯风险", self._review_ground)
        layout.addWidget(self.ground_review)
        self.reject_risk = button("移出风险自动入选", lambda: self._apply_ground_rejection(False))
        self.undo_risk = button("撤回风险移出", lambda: self._apply_ground_rejection(True))
        layout.addWidget(self.reject_risk)
        layout.addWidget(self.undo_risk)

    def _run_operation(self, kind, phase, work):
        if self._operation is not None:
            return
        token = Event()
        self._operation = token, phase
        self._operation_percent = 0
        self._scan_pending = kind == "scan"
        self._prepare_pending = kind == "live"
        self._refresh()
        self._operation_progress(token, 0, phase)

        def update(percent, message):
            if token.is_set():
                raise RuntimeError("操作已取消")
            self.operationProgress.emit(token, percent, message)

        self._run(("operation", kind, token), lambda: work(update, token))

    def _operation_progress(self, token, percent, message):
        if self._operation is None or self._operation[0] is not token or token.is_set():
            return
        self._operation_percent = max(self._operation_percent, min(100, round(percent)))
        self.window_api.show_progress(message, self._operation_percent, 100, module=self,
                                      phase=self._operation[1], cancel=self.cancel_operation)

    def cancel_operation(self):
        if self._live_cancel_event is not None:
            self._cancel_live_preview()
            return
        if self._operation is not None:
            token, phase = self._operation
            token.set()
            self.window_api.show_progress("正在取消操作…", self._operation_percent, 100,
                                          module=self, phase=phase, cancel=self.cancel_operation)

    def _end_operation(self, message=""):
        _, phase = self._operation
        self._operation = None
        self._scan_pending = self._prepare_pending = False
        self.window_api.finish_progress(message, module=self, phase=phase)
        self._refresh()

    def scan(self):
        if not self.info or self.stage or self._operation is not None:
            return
        source = self.current
        state = deepcopy(self.data)

        def work(update, cancel):
            from video_workflow import initial_interval_project, scan_review

            path = Path(source)
            info, events, risks, _ = scan_review(
                path, state["ignore"], state["decode_mode"],
                lambda value, message: update(value * .8, message), cancel,
                ground_progress=lambda value, message: update(80 + value * .2, message))
            return source, initial_interval_project(path, info, events, risks, state["sensitivity"],
                                                   state["ignore"], state["decode_mode"])

        self._run_operation("scan", "扫描流星", work)

    def _refine_timing(self):
        if not self.info or not self._rows() or self._operation is not None:
            return
        source = self.current
        before = deepcopy(self.data["scan"])
        project = self._interval_project()

        def work(update, cancel):
            from video_timing_refine import refine_project_video_timing

            refined, report = refine_project_video_timing(project, source, update, cancel)
            return source, before, refined, report

        self._run_operation("refine", "精修入选轨迹", work)

    def _review_ground(self):
        if not self.info or not self._rows() or self._operation is not None:
            return
        source = self.current
        before = deepcopy(self.data["scan"])
        project = self._interval_project()

        def work(update, cancel):
            from video_ground_review import review_ground_candidates

            reviewed, report = review_ground_candidates(project, source, update)
            return source, before, reviewed, report

        self._run_operation("ground", "复核地景与车灯", work)

    @history_edit(lambda _, undo: "恢复因地景风险移出的候选" if undo else "移出有地景风险的候选",
                  label_from_args=True, scope="clip")
    def _apply_ground_rejection(self, undo):
        from video_ground_review import apply_auto_ground_rejection, undo_auto_ground_rejection

        if not self.info or self._operation is not None:
            return
        operation = undo_auto_ground_rejection if undo else apply_auto_ground_rejection
        project = operation(self._interval_project())
        if project["candidates"] == self._rows():
            return
        self._checkpoint()
        self.data["scan"] = project
        self._after_review_edit()
        self.window_api.show_status("已撤回风险移出" if undo else "已移出高风险自动入选", module=self)

    def _job_result(self, key, result):
        if not isinstance(key[1], tuple) or key[1][0] != "operation":
            return super()._job_result(key, result)
        _, kind, token = key[1]
        if key[0] != self._generation or self._operation is None or self._operation[0] is not token:
            return
        if token.is_set():
            self._end_operation("已取消操作，保留已有结果")
            return
        self._end_operation()
        if kind == "live":
            self._preview_result(kind, result)
        elif kind == "scan":
            self._install_scan_result(result)
        else:
            self._install_review_result(kind, result)

    @history_edit("生成实拍流星候选")
    def _install_scan_result(self, result):
        source, project = result
        if source not in self.states:
            return
        state = self.states[source]
        before = state["scan"]
        # Keep explicit decisions and manual edits when a second scan replaces automatic findings.
        def identity(row):
            return row["frame"], tuple(tuple(line) for line in row.get("lines", ()))

        kept = {identity(row): row for row in before.get("candidates", ())
                if row.get("decision", "auto") != "auto"}
        project["candidates"] = [kept.pop(identity(row), row) for row in project["candidates"]]
        project["candidates"].extend(kept.values())
        project["manual_ranges"] = deepcopy(before.get("manual_ranges", []))
        if source == self.current:
            self._checkpoint()
        state.update(scan=project, active=-1)
        self._after_review_edit()
        self.window_api.show_status(f"扫描完成 · {len(project['candidates'])} 条候选", module=self)
        if source == self.current and state["refine_after_scan"]:
            self._refine_timing()

    @history_edit("应用实拍轨迹复核")
    def _install_review_result(self, kind, result):
        source, before, project, report = result
        state = self.states.get(source)
        if state is None or state["scan"] != before:
            self.window_api.show_status("候选已更新，本次结果未应用", module=self)
            return
        if source == self.current:
            self._checkpoint()
        state["scan"] = project
        self._after_review_edit()
        message = ("已完成入选轨迹精修" if kind == "refine" else
                   f"地景与车灯复核完成 · {report['risk_count']} 条风险")
        self.window_api.show_status(message, module=self)

    def _operation_error(self, key, error, details):
        _, _, token = key[1]
        if key[0] == self._generation and self._operation is not None and self._operation[0] is token:
            cancelled = token.is_set()
            self._end_operation("已取消操作，保留已有结果" if cancelled else "")
            if not cancelled:
                self.window_api.show_error(f"视频处理未完成：{error}", details, module=self)

    def _build_live_controls(self):
        self.live_panel = QWidget()
        self.live_panel.setObjectName("live_same_screen_panel")
        live = QVBoxLayout(self.live_panel)
        live.setContentsMargins(0, 0, 0, 0)
        live.setSpacing(6)
        live.addWidget(label("选择原片背景流星"))
        self.live_base = QComboBox()
        self.live_base.setObjectName("live_base")
        self.live_base.currentIndexChanged.connect(self._live_base_changed)
        live.addWidget(self.live_base)
        self.live_base_detail = label("", muted=True, wrap=True)
        live.addWidget(self.live_base_detail)
        self.live_count = label("", muted=True)
        live.addWidget(self.live_count)
        self.live_overlays = QListWidget()
        self.live_overlays.setObjectName("live_overlays")
        self.live_overlays.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        self.live_overlays.setFixedHeight(64)
        self.live_overlays.itemSelectionChanged.connect(self._live_overlays_changed)
        live.addWidget(self.live_overlays)
        live.addWidget(label("拖动原片段两端", muted=True))
        self.live_timeline = LiveSourceTimeline()
        self.live_timeline.boundsChanged.connect(self._live_bounds_changed)
        live.addWidget(self.live_timeline)
        self.live_range_readout = label("", muted=True)
        live.addWidget(self.live_range_readout)
        live.addWidget(label("随机出场区间（成片秒数）"))
        onset_row = QVBoxLayout()
        onset_row.setContentsMargins(0, 0, 0, 0)
        onset_row.setSpacing(4)
        live.addLayout(onset_row)
        self.live_first_onset = self._spin(onset_row, "从", 0, 3600, 0, " 秒", None, decimals=2)
        self.live_first_onset.setObjectName("live_first_onset")
        self.live_last_onset = self._spin(onset_row, "到", 0, 3600, 1.2, " 秒", None, decimals=2)
        self.live_last_onset.setObjectName("live_last_onset")
        self.live_first_onset.valueChanged.connect(self._live_time_changed)
        self.live_last_onset.valueChanged.connect(self._live_time_changed)
        self.live_density_preset = QComboBox()
        self.live_density_preset.setObjectName("live_density_preset")
        for caption, key in (("原有随机节奏", "original"), ("均匀", "even"),
                             ("开头密集", "early"), ("结尾密集", "late"),
                             ("中段密集", "middle"), ("两波出场", "waves"),
                             ("自定义", "custom")):
            self.live_density_preset.addItem(caption, key)
        self.live_density_preset.currentIndexChanged.connect(self._live_preset_changed)
        live.addWidget(self.live_density_preset)
        self.live_density_editor = OnsetDensityEditor()
        self.live_density_editor.setObjectName("live_density_editor")
        self.live_density_editor.pointsChanged.connect(self._live_density_changed)
        live.addWidget(self.live_density_editor)
        self.live_hint = label("", muted=True, wrap=True)
        live.addWidget(self.live_hint)
        self.live_progress = label("", muted=True, wrap=True)
        self.live_progress.hide()
        live.addWidget(self.live_progress)
        self.live_cancel = button("取消同屏准备", self._cancel_live_preview)
        self.live_cancel.hide()
        live.addWidget(self.live_cancel)
        self.live_original = button("返回原片", self._return_to_source)
        live.addWidget(self.live_original)
        live.addStretch()
        return self.live_panel

    def _choose_review_project(self):
        picked, _ = QFileDialog.getOpenFileName(self, "导入已筛选的视频项目", "", "流星视频筛选项目 (*.json)")
        if picked:
            try:
                self.import_interval_project(Path(picked))
            except (OSError, ValueError, TypeError, KeyError) as exc:
                self.window_api.show_error(f"无法导入筛选项目：{exc}", module=self)

    def _restore_interval_draft(self):
        draft = self.window_api.recovery_state or {}
        live = draft.get("live_video") or {}
        if not live.get("paths"):
            self.window_api.show_status("没有可恢复的实拍视频草稿", module=self)
            return
        self.window_api.restore_draft()
        if self.window_api.recovery_state is not draft:
            self.window_api.set_module(self.module_id)

    def _interval_project(self):
        state = self.data
        live = self._live_state()
        sort, descending = restore_sort_preference(state.get("candidate_sort"),
                                                   state.get("candidate_descending"))
        live_sort, live_descending = restore_sort_preference(state.get("same_screen_sort"),
                                                             state.get("same_screen_descending"), "visual")
        return {**deepcopy(state["scan"]), "version": 3, "workflow": "meteor_intervals",
                "video_path": self.current, "info": asdict(self.info),
                "output_dir": state["output_dir"], "candidates": deepcopy(self._rows()),
                "manual_ranges": deepcopy(state["scan"].get("manual_ranges", [])),
                "intervals": [asdict(item) for item in base_intervals(state, self.info)],
                "sensitivity": state["sensitivity"], "decode_mode": state["decode_mode"],
                "ignore_bottom": state["ignore"], "refine_after_scan": state["refine_after_scan"],
                "quality": ENCODING_QUALITIES[state["quality"]], "before_seconds": state["before"],
                "after_seconds": state["after"], "transition_seconds": state["transition"] / 10,
                "candidate_sort_key": sort, "candidate_sort_desc": descending,
                "same_screen_sort_key": live_sort, "same_screen_sort_desc": live_descending,
                "candidate_filter": FILTERS[state["candidate_filter"]], "selected_candidate_index": state["active"],
                "merge_nearby": state["merge_nearby"], "merge_gap_seconds": state["merge_gap"],
                "same_screen_indices": live["overlay_indices"],
                "same_screen_base_index": live["base_index"], "same_screen_source_bounds": live["source_bounds"],
                "same_screen_onset_min_seconds": live["onset_min"], "same_screen_onset_max_seconds": live["onset_max"],
                "same_screen_fingerprints": live["fingerprints"], "qt_live": deepcopy(live),
                "qt_frame": state["frame"], "qt_locator": state["locator"],
                "qt_interval_speeds": deepcopy(state["interval_speeds"]),
                "qt_background_speed": state["background_speed"], "qt_meteor_speed": state["meteor_speed"]}

    def _save_interval_project(self):
        if not self.info:
            return
        picked, _ = QFileDialog.getSaveFileName(self, "保存区间项目", f"{Path(self.current).stem}_区间.json",
                                                "流星区间项目 (*.json)")
        if not picked:
            return
        try:
            self.save_interval_project(picked)
        except (OSError, ValueError) as exc:
            self.window_api.show_error(f"保存区间项目失败：{exc}", module=self)

    def save_interval_project(self, destination):
        from studio_qt.project_state import is_recovery_path, write_project

        path = Path(destination)
        if (is_recovery_path(self.window_api.autosave_path.resolve(), path.resolve()) or
                path.name.casefold().startswith("video_intervals_autosave")):
            raise ValueError("自动保存记录只用于恢复，请另存为区间项目")
        if path.exists() and path.suffix.casefold() != ".json":
            raise ValueError("请选择 JSON 项目文件")
        write_project(path, self._interval_project())
        self.window_api.show_status(f"已保存区间项目 · {path.name}", module=self)

    @history_edit("导入实拍剪辑项目")
    def import_interval_project(self, source):
        """Read an established interval JSON; Qt owns only an in-memory copy."""
        project = json.loads(Path(source).read_text(encoding="utf-8"))
        if not isinstance(project, dict) or project.get("workflow") != "meteor_intervals":
            raise ValueError("请选择视频流星剪辑保存的区间项目 JSON")
        if not isinstance(project.get("candidates"), list):
            raise ValueError("项目缺少流星筛选结果")
        video = Path(project.get("video_path") or "").expanduser().resolve()
        if not video.is_file():
            raise ValueError(f"原视频不存在：{video}")
        path = str(video)
        imported = deepcopy(project)
        imported["video_path"] = path
        state = initial_live_video()
        state["scan"] = imported
        state["live"] = {**_imported_live_settings(imported), **(imported.get("qt_live") or {})}
        state["ignore"] = int(imported.get("ignore_bottom", 0))
        state["before"] = float(imported.get("before_seconds", 2))
        state["after"] = float(imported.get("after_seconds", 2))
        state["transition"] = round(float(imported.get("transition_seconds", 1)) * 10)
        state["merge_nearby"] = bool(imported.get("merge_nearby", True))
        state["merge_gap"] = float(imported.get("merge_gap_seconds", 1))
        state["sensitivity"] = int(imported.get("sensitivity", 50))
        state["decode_mode"] = imported.get("decode_mode", "auto")
        state["refine_after_scan"] = bool(imported.get("refine_after_scan", True))
        state["frame"] = int(imported.get("qt_frame", 0))
        state["locator"] = bool(imported.get("qt_locator", True))
        state["output_dir"] = str(imported.get("output_dir") or "")
        state["candidate_sort"], state["candidate_descending"] = restore_sort_preference(
            imported.get("candidate_sort_key", imported.get("candidate_sort")),
            imported.get("candidate_sort_desc", imported.get("candidate_descending")))
        state["same_screen_sort"], state["same_screen_descending"] = restore_sort_preference(
            imported.get("same_screen_sort_key", imported.get("same_screen_sort")),
            imported.get("same_screen_sort_desc", imported.get("same_screen_descending")), "visual")
        scope = imported.get("candidate_filter")
        state["candidate_filter"] = next((index for index, title in FILTERS.items() if title == scope), 4)
        from video_intervals import VideoInterval, normalize_meteor_speed
        intervals = normalize_meteor_speed([VideoInterval(**item) for item in imported.get("intervals", [])])
        if not imported["candidates"] and not imported.get("manual_ranges"):
            imported["manual_ranges"] = [(item.start, item.end) for item in intervals if item.kind == "meteor"]
        state["background_speed"] = imported.get("qt_background_speed", round(max(
            (item.peak for item in intervals if item.kind == "nonmeteor"), default=8.)))
        state["meteor_speed"] = imported.get("qt_meteor_speed", 100)
        state["interval_speeds"] = imported.get("qt_interval_speeds", [
            asdict(item) for item in intervals if item.peak !=
            (state["background_speed"] if item.kind == "nonmeteor" else state["meteor_speed"] / 100)])
        if imported.get("quality") in ENCODING_QUALITIES:
            state["quality"] = ENCODING_QUALITIES.index(imported["quality"])
        active = imported.get("selected_candidate_index", -1)
        if isinstance(active, int) and 0 <= active < len(imported["candidates"]):
            state["active"] = active
        self.paths = list(dict.fromkeys([*self.paths, path]))
        self.states[path] = state
        self._live_cache_key = None
        self._live_layer_cache = {}
        self.stage = 0
        self.candidate_filter.button(state["candidate_filter"]).setChecked(True)
        if self.current == path:
            self._return_to_source()
            self._refresh()
            self._probe()
        else:
            self.select_photo(path)
        self._refresh()
        self._queue_posters()
        self.window_api.changed()
        self.window_api.show_status(f"已导入 {len(imported['candidates'])} 条筛选结果，可进入多流星原速同屏", module=self)

    def refresh_filmstrip(self):
        items = self._source_cards()
        self._clip_cards = {}
        if (self.data and
                (self.data["scan"].get("candidates") or self.data["scan"].get("manual_ranges"))):
            from video_live_same_screen import list_selected_tracks

            project = self._live_project()
            rows = list_selected_tracks(project)
            fps = self.info.fps if self.info else float((project.get("info") or {}).get("fps") or 25)
            live = self._live_state()
            base = live["base_index"]
            overlays = set(live["overlay_indices"])
            if self.stage == 0:
                tracks = {row["index"]: row for row in rows}
                rows = [{**tracks.get(group["representative_index"], {}), **group,
                         "index": group["representative_index"],
                         "eligible": tracks.get(group["representative_index"], {}).get("eligible", False),
                         "label": self._group_caption(group)}
                        for group in self._review_groups]
            else:
                rows = sorted(rows, key=lambda row: (0 if row["index"] == base else
                                                     1 if len(row["members"]) > 1 or "已调边界" in row["label"] else
                                                     2 if row["index"] in overlays else 3,
                                                     row["start"], row["index"]))
            for row in rows:
                key = f"meteor-clip:{self.current}:{row['index']}"
                self._clip_cards[key] = row
                members = [project["candidates"][index] for index in row["members"]]
                thumb = max(members, key=lambda item: item.get("score", 0)).get("thumbnail_frame") if members else None
                frame = max(row["start"], min(row["end"] - 1,
                            int(thumb) if thumb is not None else (row["start"] + row["end"] - 1) // 2))
                badge = ("底片" if row["index"] == base else "叠加" if row["index"] in overlays else
                         "已合并" if len(row["members"]) > 1 else "手调" if "已调边界" in row["label"] else
                         "入选" if row.get("accepted", True) else "排除" if row.get("excluded") else "待复核")
                items.append({"path": key, "kind": "video_clip", "video_clip_source": self.current,
                              "annotation_key": self._clip_annotation_key(project, row),
                              "video_clip_frame": frame, "video_clip_crop": self._clip_thumbnail_crop(members),
                              "title": f"#{row['index'] + 1} · {_time(row['start'], fps)}" if row["index"] >= 0 else
                                       f"手动 · {_time(row['start'], fps)}",
                              "badge": badge, "state": "keep" if row.get("accepted", True) else
                              "reject" if row.get("excluded") else "review",
                              "tooltip": f"点击预览 {_time(row['start'], fps)}–{_time(row['end'], fps)} · {row['label']}"})
        focus = self._filmstrip_focus if self._filmstrip_focus in {item["path"] for item in items} else self.current
        self.window_api.set_filmstrip(self, items, focus, preserve_scroll=True)

    @staticmethod
    def _clip_annotation_key(project, row):
        """Track identity independent of review row number and edited clip edges."""
        from studio_qt.asset_annotations import asset_path_key

        candidates = project.get("candidates") or []
        members = [candidates[index] for index in row["members"]]
        group_ids = {str(item.get("trajectory_group_id")) for item in members
                     if item.get("trajectory_group_id") is not None}
        if len(group_ids) == 1:
            identity = ["group", next(iter(group_ids))]
        elif members:
            anchors = [[item.get("frame"), item.get("lines")] for item in members]
            identity = ["tracks", sorted(anchors, key=lambda item: json.dumps(item, default=str))]
        else:
            identity = ["manual", row["start"], row["end"]]
        payload = json.dumps([asset_path_key(project["video_path"]), identity],
                             sort_keys=True, ensure_ascii=False, default=str)
        return "video-clip:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _clip_thumbnail_crop(members):
        lines = [line for row in members for line in row.get("lines", ()) if len(line) >= 4]
        if not lines:
            return None
        try:
            xs = [float(line[index]) for line in lines for index in (0, 2)]
            ys = [float(line[index]) for line in lines for index in (1, 3)]
        except (TypeError, ValueError):
            return None
        if not all(0 <= value <= 1 for value in [*xs, *ys]):
            return None
        width = min(1., max(.28, (max(xs) - min(xs)) * 1.6))
        height = min(1., max(.28, (max(ys) - min(ys)) * 1.6))
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        left, top = max(0., min(cx - width / 2, 1 - width)), max(0., min(cy - height / 2, 1 - height))
        return round(left, 4), round(top, 4), round(left + width, 4), round(top + height, 4)

    def _play_clip_card(self, key):
        row = self._clip_cards.get(key)
        if row is None or self.info is None:
            return
        if self.stage == 0:
            self._review_candidate(row["index"])
            self._clip_preview_active = True
            return
        self._return_to_source()
        self._clip_preview_active = True
        self._filmstrip_focus = key
        if row["index"] >= 0:
            self.data["active"] = row["index"]
            self._refresh_candidates()
        self.canvas.set_candidates([])
        padding = round(.25 * self.info.fps)
        lead = max(0, row["start"] - padding)
        self._review_end = min(self.info.frames - 1, row["end"] - 1 + padding)
        self.timeline.setValue(lead)
        self._timer.start(max(15, round(1000 / self.info.fps)))
        self._update_play_caption()
        self.refresh_filmstrip()
        self.window_api.show_status(
            f"正在播放原片流星片段 {_time(row['start'], self.info.fps)}–{_time(row['end'], self.info.fps)}",
            module=self)

    def filmstrip_menu(self, path, position):
        if path not in self._clip_cards:
            return super().filmstrip_menu(path, position)
        menu = QMenu(self)
        row = self._clip_cards[path]
        current = row["index"] == self._live_state()["base_index"]
        if row["eligible"]:
            menu.addAction("查看当前底片设置" if current else "设为底片",
                           lambda: self._set_card_as_live_base(path))
        else:
            menu.addAction("无法设为底片 · 缺少轨迹位置").setEnabled(False)
        menu.addSeparator()
        menu.addAction("播放原片段", lambda: self._play_clip_card(path))
        menu.addAction("打开原视频文件夹", lambda: show_folder(Path(self.current).parent))
        annotations = getattr(self.window_api, "add_filmstrip_annotations", None)
        if callable(annotations):
            annotations(menu, path)
        menu.exec(position)

    def _set_card_as_live_base(self, path):
        row = self._clip_cards.get(path)
        if row is None or not row["eligible"]:
            return
        if self.stage != 1:
            self._select_stage(1)
        self._switch_live_base(row["index"])
        self.window_api.show_status(
            f"已设 #{row['index'] + 1} 为原片底片，可调起止并预览同屏"
            if row["index"] >= 0 else "已设手动片段为原片底片，可调起止并预览同屏",
            module=self)

    def _live_state(self):
        if self.data is None:
            return initial_live_composite()
        current = self.data.get("live")
        if not isinstance(current, dict):
            current = {}
        merged = {**initial_live_composite(), **current}
        # The group is independent of which member currently supplies the
        # original background. Older projects only have active overlay_indices.
        if "overlay_group" not in current:
            merged["overlay_group"] = list(current.get("overlay_indices") or [])
        if "overlay_group_fingerprints" not in current:
            saved = current.get("fingerprints") or {}
            merged["overlay_group_fingerprints"] = {
                str(index): saved[str(index)] for index in merged["overlay_group"]
                if str(index) in saved}
        merged.setdefault("base_bounds_history", {})
        merged.setdefault("base_history_order", [])
        self.data["live"] = merged
        return merged

    def _live_project(self, state=None, path=None, info=None):
        state = state or self.data
        project = state["scan"]
        if not project.get("candidates") and not project.get("manual_ranges"):
            raise ValueError("请先筛选并入选流星")
        result = dict(project)
        result["video_path"] = str(path or self.current)
        info = info or self.info
        if info is not None and not result.get("info"):
            result["info"] = asdict(info)
        return result

    def _live_request(self, state=None, path=None, info=None):
        from video_live_same_screen import live_same_screen_timing

        state = state or self.data
        live = {**initial_live_composite(), **state.get("live", {})}
        base = live["base_index"]
        overlays = list(live["overlay_indices"])
        if base is None or not overlays:
            raise ValueError("请选择一颗作原片背景，再选择至少一颗叠加流星")
        indices = [base, *[index for index in overlays if index != base]]
        project = self._live_project(state, path, info)
        options = {"onset_min_seconds": float(live["onset_min"]),
                   "onset_max_seconds": float(live["onset_max"]),
                   "background_bounds": tuple(live["source_bounds"]) if live["source_bounds"] else None}
        if live.get("density") is not None:
            options["onset_density"] = live["density"]
        timing = live_same_screen_timing(project, indices, base, info or self.info, **options)
        return project, indices, base, options, timing

    def _live_track_fingerprints(self):
        from video_live_same_screen import list_selected_tracks

        project = self._live_project()
        rows = list_selected_tracks(project)
        fingerprints = {str(row["index"]): _live_fingerprint(project, row)
                        for row in rows if row["eligible"]}
        return rows, fingerprints

    @staticmethod
    def _remember_live_base(live, fingerprints):
        base = live.get("base_index")
        fingerprint = fingerprints.get(str(base))
        if base is None or fingerprint is None:
            return
        history = live.setdefault("base_bounds_history", {})
        history[str(base)] = {"fingerprint": fingerprint,
                              "source_bounds": deepcopy(live.get("source_bounds"))}
        order = live.setdefault("base_history_order", [])
        if base not in order:
            order.append(base)

    @history_edit("选择同屏底片段", scope="clip")
    def _switch_live_base(self, base):
        """One route for a clip-card action and the background combo box."""
        if not self.data:
            return
        live = self._live_state()
        if base == live["base_index"]:
            return
        rows, fingerprints = self._live_track_fingerprints()
        valid = {row["index"] for row in rows if row["eligible"]}
        if base is not None and base not in valid:
            self.window_api.show_status("该片段没有可用的轨迹位置，不能作底片", module=self)
            return
        self._invalidate_live_prepare()
        self._checkpoint()
        self._remember_live_base(live, fingerprints)
        live["base_index"] = base
        saved = (live.get("base_bounds_history") or {}).get(str(base))
        live["source_bounds"] = (deepcopy(saved.get("source_bounds")) if saved and
                                 saved.get("fingerprint") == fingerprints.get(str(base)) else None)
        self._remember_live_base(live, fingerprints)
        live["overlay_indices"] = [index for index in live["overlay_group"] if index != base]
        self._return_to_source()
        self._refresh()
        self.window_api.changed()

    def _live_base_changed(self, position):
        if self._binding or not self.data:
            return
        self._switch_live_base(self.live_base.itemData(position))

    @history_edit("选择同屏流星", scope="clip")
    def _live_overlays_changed(self):
        if self._binding or not self.data:
            return
        selected = [item.data(Qt.ItemDataRole.UserRole) for item in self.live_overlays.selectedItems()]
        live = self._live_state()
        if selected == live["overlay_indices"]:
            return
        self._invalidate_live_prepare()
        self._checkpoint()
        hidden = [live["base_index"]] if live["base_index"] in live["overlay_group"] else []
        live["overlay_group"] = [*hidden, *selected]
        live["overlay_indices"] = selected
        fingerprints = {str(row["index"]): _live_fingerprint(self._live_project(), row)
                        for row in self._live_rows if row["eligible"]}
        live["overlay_group_fingerprints"] = {
            str(index): fingerprints[str(index)] for index in live["overlay_group"]
            if str(index) in fingerprints}
        self._return_to_source()
        self._refresh()
        self.window_api.changed()

    @history_edit("调整同屏起止时间", merge=lambda module, *_: ("live-time", module.current), scope="clip")
    def _live_time_changed(self, *_):
        if self._binding or not self.data:
            return
        live = self._live_state()
        first, last = self.live_first_onset.value(), self.live_last_onset.value()
        if (first, last) == (live["onset_min"], live["onset_max"]):
            return
        self._invalidate_live_prepare()
        self._checkpoint()
        live["onset_min"], live["onset_max"] = first, last
        self._refresh_live_plan()
        self.window_api.changed()

    @history_edit("切换同屏节奏", scope="clip")
    def _live_preset_changed(self, position):
        if self._binding or not self.data:
            return
        from video_live_same_screen import ONSET_DENSITY_PRESETS

        preset = self.live_density_preset.itemData(position)
        if preset == "custom":
            return
        live = self._live_state()
        self._invalidate_live_prepare()
        self._checkpoint()
        live["density_preset"] = preset
        live["density"] = None if preset == "original" else list(ONSET_DENSITY_PRESETS[preset])
        self._refresh_live_plan()
        self.window_api.changed()

    @history_edit("调整同屏流星密度", scope="clip", merge=lambda module, *_: (
        module.live_density_editor.history_gesture or ("live-density", module.current)))
    def _live_density_changed(self, points):
        if self._binding or not self.data:
            return
        live = self._live_state()
        self._invalidate_live_prepare()
        self._checkpoint()
        live["density_preset"] = "custom"
        live["density"] = list(points)
        with QSignalBlocker(self.live_density_preset):
            self.live_density_preset.setCurrentIndex(self.live_density_preset.findData("custom"))
        self._refresh_live_plan()
        self.window_api.changed()

    @history_edit("拖动同屏起点", scope="clip", merge=lambda module, *_: module.live_timeline.history_gesture)
    def _live_bounds_changed(self, bounds):
        if self._binding or not self.data:
            return
        live = self._live_state()
        prior = live["source_bounds"]
        live["source_bounds"] = list(bounds)
        try:
            self._live_request()
        except (ValueError, TypeError) as exc:
            live["source_bounds"] = prior
            self._refresh_live_plan()
            self.live_hint.setText(str(exc))
            self.live_hint.show()
            return
        live["source_bounds"] = prior
        self._invalidate_live_prepare()
        self._checkpoint()
        live["source_bounds"] = list(bounds)
        _, fingerprints = self._live_track_fingerprints()
        self._remember_live_base(live, fingerprints)
        self._refresh_live_plan()
        self.window_api.changed()

    def _refresh_live_tracks(self):
        from video_live_same_screen import list_selected_tracks

        live = self._live_state()
        project = self._live_project() if self.data and (self.data["scan"].get("candidates") or self.data["scan"].get("manual_ranges")) else None
        rows = list_selected_tracks(project) if project else []
        fingerprints = {str(row["index"]): _live_fingerprint(project, row) for row in rows if row["eligible"]}
        saved = live.get("fingerprints") or {}
        valid = {row["index"]: row for row in rows if row["eligible"]}
        original_history = live.get("base_bounds_history") or {}
        history = {str(index): deepcopy(profile) for key, profile in original_history.items()
                   if isinstance(profile, dict) and str(key).lstrip("-").isdigit()
                   for index in (int(key),) if index in valid and
                   profile.get("fingerprint") == fingerprints.get(str(index))}
        live["base_bounds_history"] = history
        order = [index for index in (live.get("base_history_order") or [])
                 if isinstance(index, int) and str(index) in history]
        order.extend(int(index) for index in history if int(index) not in order)
        live["base_history_order"] = order
        base = live["base_index"]
        if (base not in valid or
                (str(base) in saved and saved[str(base)] != fingerprints.get(str(base))) or
                (str(base) in original_history and str(base) not in history)):
            live["base_index"] = None
            live["source_bounds"] = None
        else:
            self._remember_live_base(live, fingerprints)
        group_fingerprints = live.get("overlay_group_fingerprints") or {}
        group = []
        for index in live.get("overlay_group") or []:
            if (not isinstance(index, int) or isinstance(index, bool) or index in group or
                    index not in valid or not valid[index]["overlay_eligible"]):
                continue
            expected = group_fingerprints.get(str(index), saved.get(str(index)))
            if expected is None or expected == fingerprints[str(index)]:
                group.append(index)
        live["overlay_group"] = group
        live["overlay_group_fingerprints"] = {str(index): fingerprints[str(index)] for index in group}
        live["overlay_indices"] = [index for index in group if index != live["base_index"]]
        live["fingerprints"] = {str(index): fingerprints[str(index)] for index in
                                [live["base_index"], *live["overlay_indices"]] if index in valid}
        self._live_rows = rows
        self._live_overlay_rows = [row for row in rows if row["overlay_eligible"] and
                                   row["index"] != live["base_index"]]
        fps = self.info.fps if self.info else 1.
        def caption(row):
            if row["base_only"]:
                kind = "手动保留 · 仅背景"
            else:
                kind = "已调边界" if "已调边界" in row["label"] else "已入选"
                if len(row["members"]) > 1:
                    kind += f" · {len(row['members'])} 段"
            number = f"#{row['index'] + 1} · " if row["index"] >= 0 else ""
            return f"{number}{_time(row['start'], fps)} · {kind}"
        with QSignalBlocker(self.live_base), QSignalBlocker(self.live_overlays), QSignalBlocker(self.live_first_onset), QSignalBlocker(self.live_last_onset), QSignalBlocker(self.live_density_preset):
            self.live_base.clear()
            self.live_base.addItem("选择一颗原片流星…", None)
            used = [valid[index] for index in live["base_history_order"] if index in valid]
            unused = [row for row in rows if row["eligible"] and row["index"] not in live["base_history_order"]]
            for title, choices in (("用过的底片", used), ("其他已入选流星", unused)):
                if not choices:
                    continue
                self.live_base.addItem(title, None)
                self.live_base.model().item(self.live_base.count() - 1).setEnabled(False)
                for row in choices:
                    self.live_base.addItem(caption(row), row["index"])
                    self.live_base.setItemData(self.live_base.count() - 1, row["label"], Qt.ItemDataRole.ToolTipRole)
            self.live_base.setCurrentIndex(max(0, self.live_base.findData(live["base_index"])))
            self.live_overlays.clear()
            for row in self._live_overlay_rows:
                item = QListWidgetItem(caption(row))
                item.setData(Qt.ItemDataRole.UserRole, row["index"])
                item.setToolTip(row["label"])
                self.live_overlays.addItem(item)
                item.setSelected(row["index"] in live["overlay_indices"])
            self.live_first_onset.setValue(float(live["onset_min"]))
            self.live_last_onset.setValue(float(live["onset_max"]))
            self.live_density_preset.setCurrentIndex(max(0, self.live_density_preset.findData(live["density_preset"])))
        base_row = valid.get(live["base_index"])
        self.live_base_detail.setText(f"原片 {_time(base_row['start'], fps)}–{_time(base_row['end'], fps)} · 1×"
                                      if base_row and self.info else "请选择背景流星；原视频将原速播放")
        self.live_count.setText(f"可叠加 {len(self._live_overlay_rows)} 条 · 已选 {len(live['overlay_indices'])} 条")
        self._refresh_live_plan()

    def _refresh_live_plan(self):
        from video_live_same_screen import ONSET_DENSITY_PRESETS

        live = self._live_state()
        points = live["density"] if live["density"] is not None else ONSET_DENSITY_PRESETS["even"]
        try:
            self.live_density_editor.set_points(points, actual_onsets=())
            self.live_density_editor.set_time_range(live["onset_min"], live["onset_max"])
        except (TypeError, ValueError):
            pass
        if self.info is None:
            self.live_hint.setText("正在读取原片信息…" if self.current else "先导入视频或筛选项目")
            self.live_hint.show()
            self.live_preview.setEnabled(False)
            self.live_export.setEnabled(False)
            self.live_timeline.hide()
            self.live_range_readout.hide()
            return
        try:
            _, _, _, _, plan = self._live_request()
        except (ValueError, TypeError, KeyError) as exc:
            self.live_hint.setText(str(exc))
            self.live_hint.show()
            self.live_preview.setEnabled(False)
            self.live_export.setEnabled(False)
            self.live_timeline.hide()
            self.live_range_readout.hide()
            return
        self.live_timeline.show()
        self.live_range_readout.show()
        base = next(row for row in self._live_rows if row["index"] == live["base_index"])
        self.live_timeline.set_plan(fps=self.info.fps, frames=self.info.frames,
                                    base=(base["start"], base["end"]),
                                    bounds=(plan["source_start"], plan["source_end"]),
                                    required_end=plan["required_source_end"])
        self.live_range_readout.setText(f"原片 {_time(plan['source_start'], self.info.fps)}–{_time(plan['source_end'], self.info.fps)} · {(plan['output_frames'] / self.info.fps):.2f} 秒")
        first, last = live["onset_min"], live["onset_max"]
        actual = [max(0., min(1., ((plan["onset"] + delay) / self.info.fps - first) / max(.001, last - first)))
                  for delay in plan["overlay_offsets"].values()]
        self.live_density_editor.set_points(points, actual_onsets=actual)
        self.live_hint.hide()
        self.live_preview.setEnabled(True)
        self.live_export.setEnabled(not self._prepare_pending)

    def _live_cache_for(self, project, indices, base):
        source = Path(project["video_path"])
        stat = source.stat()
        identity = hashlib.sha256(json.dumps(
            [str(source), stat.st_size, stat.st_mtime_ns, project.get("info"),
             project.get("candidates"), project.get("manual_ranges"), indices, base],
            sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()
        if identity != self._live_cache_key:
            self._live_cache_key = identity
            self._live_layer_cache = {}
        return self._live_layer_cache

    def _invalidate_live_prepare(self):
        """Discard a plan when its source, base, or settings change."""
        if self._live_cancel_event is not None:
            self._live_cancel_event.set()
            self.window_api.finish_progress(module=self, phase="准备同屏预览")
        self._live_cancel_event = None
        self._live_request_token += 1
        self._live_ready_batch = None
        self._live_preview_requested = False
        self._prepare_pending = False
        self.live_cancel.hide()
        self.live_progress.hide()
        if self._play_kind == "same":
            self._return_to_source()

    def _cancel_live_preview(self):
        if not self._prepare_pending:
            return
        if self._live_cancel_event is not None:
            self._live_cancel_event.set()
        self._live_cancel_event = None
        self._live_request_token += 1
        self._live_ready_batch = None
        self._live_preview_requested = False
        self._prepare_pending = False
        self.live_cancel.hide()
        self.live_progress.setText("已取消准备 · 当前仅为部分预览；可重新预览或完整导出")
        self.live_progress.show()
        self.window_api.finish_progress("已取消同屏准备，已就绪部分可继续播放",
                                        module=self, phase="准备同屏预览")
        self._refresh()

    def _live_batch_received(self, batch):
        token, source, state, info, clips, suppressed, timing, ready, total = batch
        if token != self._live_request_token or source != self.current or self.stage != 1:
            return
        if state["live"] != self.data["live"] or state["scan"] != self.data["scan"]:
            return
        self._live_ready_batch = batch
        self.live_progress.setText(f"预览准备 {ready}/{total} · 可先观看部分画面")
        self.live_progress.show()
        if self._live_preview_requested and not self._clip_preview_active:
            self._show_live_batch(batch)

    def _live_prepare_progress(self, token, percent, message):
        if token == self._live_request_token and self._prepare_pending:
            self.window_api.show_progress(message, max(0, min(100, round(percent))), 100, module=self,
                                          phase="准备同屏预览", cancel=self._cancel_live_preview)

    def _show_live_batch(self, batch):
        _, source, _, info, clips, suppressed, timing, _, _ = batch
        from video_same_screen_preview import SameScreenPreview

        continuing = self._play_kind == "same" and self._same_preview is not None
        frame = self.timeline.value() if continuing else 0
        playing = self._timer.isActive() if continuing else True
        self._same_timer.stop()
        if self._same_preview is not None:
            self._same_preview.close()
        self._serial += 1
        self._play_kind = "same"
        self._same_source_start = timing["source_start"]
        self._same_preview = SameScreenPreview(
            None, clips, info, False, Path(source), clips[0].start_frame, suppressed,
            overlay_offsets=timing["overlay_offsets"],
            base_source_bounds=(timing["source_start"], timing["source_end"]))
        self.canvas.set_candidates([])
        self._set_timeline(min(frame, self._same_preview.total - 1))
        if playing and not self._timer.isActive():
            self._timer.start(max(15, round(1000 / info.fps)))
        elif not playing:
            self._timer.stop()
        self._update_play_caption()
        self.live_original.show()

    def _live_job_is_current(self, token, source, state):
        return (token == self._live_request_token and source == self.current and self.stage == 1 and
                self.data is not None and state["live"] == self.data["live"] and
                state["scan"] == self.data["scan"])

    def _preview_live_same_screen(self):
        if self.stage != 1 or not self.info or self._operation is not None:
            return
        if self._prepare_pending or self._live_ready_batch is not None:
            self._live_preview_requested = True
            self._clip_preview_active = False
            if self._live_ready_batch is not None:
                self._show_live_batch(self._live_ready_batch)
            return
        from video_live_same_screen import prepare_live_same_screen, live_same_screen_timing

        try:
            project, indices, base, options, _ = self._live_request()
        except (ValueError, TypeError, KeyError) as exc:
            self.window_api.show_error(f"无法预览实拍同屏：{exc}", module=self)
            return
        self._return_to_source()
        state, source = deepcopy(self.data), self.current
        cache = self._live_cache_for(project, indices, base)
        self._live_request_token += 1
        token = self._live_request_token
        cancel_event = Event()
        self._live_cancel_event = cancel_event
        self._live_preview_requested = True
        self._prepare_pending = True
        self.live_cancel.show()
        self.live_progress.setText(f"预览准备 0/{len(indices) - 1} · 正在读取原片")
        self.live_progress.show()
        self._refresh()
        self.window_api.show_progress("正在准备实拍同屏，可先观看已完成部分", 0, 100,
                                      module=self, phase="准备同屏预览", cancel=self._cancel_live_preview)

        def update(percent, message):
            self.livePrepareProgress.emit(token, percent, message)

        def batch(info, clips, suppressed, timing, ready, total):
            self.liveBatchReady.emit((token, source, state, info, clips, suppressed,
                                      timing, ready, total))

        def work():
            info, clips, _, suppressed = prepare_live_same_screen(
                project, indices, base, layer_cache=cache, cancel_event=cancel_event,
                preview_batch=batch, progress=update, **options)
            timing = live_same_screen_timing(project, indices, base, info, **options)
            return token, source, state, info, clips, suppressed, timing, len(indices) - 1, len(indices) - 1

        self._run(("live", token), work)

    def _select_stage(self, stage):
        if self.stage == stage:
            return
        self._invalidate_live_prepare()
        self._clear_manual()
        self._return_to_source()
        self.stage = stage
        self.stage_pages.setCurrentIndex(stage)
        self._refresh()
        self._overlay(self._source_frame)
        self._show_workflow_status()
        self.window_api.changed()

    def _review_enabled(self):
        return self.stage == 0

    def select_photo(self, path):
        if path in self._clip_cards:
            self._play_clip_card(path)
            return
        if path == self.current:
            if self._clip_preview_active:
                self._return_to_source()
                self.canvas.set_candidates([])
                self.refresh_filmstrip()
                self.window_api.show_status("已返回原视频，可播放完整原片", module=self)
            return
        self._invalidate_live_prepare()
        self._filmstrip_focus = path
        self._clip_preview_active = False
        self._selected_interval_frame = None
        self._position_key = None
        super().select_photo(path)
        if self.data and 0 <= self._active() < len(self._rows()):
            self._selected_interval_frame = self._rows()[self._active()]["frame"]

    def _return_to_source(self):
        self._live_preview_requested = False
        self._clip_preview_active = False
        self._filmstrip_focus = self.current
        super()._return_to_source()
        self.play_mode.setCurrentIndex(0)

    def _overlay(self, index):
        if self._review_enabled() and self._show_learning_guide(index):
            return
        if not self.data or not self.data["locator"] or self.stage or not self.info:
            self.canvas.set_candidates([])
            return
        active = self._active()
        if not 0 <= active < len(self._rows()) or self._play_kind == "same":
            self.canvas.set_candidates([])
            return
        row = self._rows()[active]
        if not row["frame"] <= index <= row.get("last_frame", row["frame"]):
            self.canvas.set_candidates([])
            return
        width, height = self.info.width, self.info.height
        segments = [line for line in row.get("lines", ()) if len(line) >= 4]
        if not segments:
            self.canvas.set_candidates([])
            return
        margin = max(6, min(width, height) * .018)
        xs = [line[axis] * width for line in segments for axis in (0, 2)]
        ys = [line[axis] * height for line in segments for axis in (1, 3)]
        left, right = max(0, min(xs) - margin), min(width, max(xs) + margin)
        top, bottom = max(0, min(ys) - margin), min(height, max(ys) + margin)
        corners = [(left, top), (right, top), (right, bottom), (left, bottom), (left, top)]
        guides = [{"points": (a, b), "state": "meteor" if self._review_state(row) == 2 else "pending"}
                  for a, b in zip(corners, corners[1:])]
        self.canvas.set_candidates(guides)

    def _review_context(self):
        from video_live_same_screen import manual_candidate_spans

        return manual_candidate_spans(self.data["scan"].get("manual_ranges")) if self.data else []

    def _review_state(self, item, context=None):
        from video_live_same_screen import candidate_is_retained

        if item.get("decision") == "exclude":
            return 3
        spans = self._review_context() if context is None else context
        return 2 if candidate_is_retained(item, spans) else 1

    def _group_caption(self, group):
        if len(group["members"]) > 1:
            return f"{len(group['members'])} 条 · {group['accepted']} 入选"
        row = self._rows()[group["representative_index"]]
        if row.get("decision") == "edited" and group["accepted"]:
            return "已调边界"
        return ("入选" if group["accepted"] else "排除" if group["excluded"] else
                "待复核" if self._review_state(row) == 1 else "干扰")

    def _refresh_candidates(self):
        fps = self.info.fps if self.info else 25.
        scope = self.candidate_filter.checkedId()
        self._review_groups = review_groups(self.data, fps, scope) if self.data else []
        self._group_by_candidate = {member: group for group in self._review_groups for member in group["members"]}
        active = self._active()
        key, _ = restore_sort_preference((self.data or {}).get("candidate_sort"),
                                         (self.data or {}).get("candidate_descending"))
        scroll = self.candidates.verticalScrollBar().value()
        with QSignalBlocker(self.candidates):
            self.candidates.clear()
            for group in self._review_groups:
                index = group["representative_index"]
                text = f"{_time(group['start'], fps)} · {self._group_caption(group)}"
                value = group["metric"]
                units = {"score": " 分", "visual": " 分", "duration": " 秒", "brightness": " 灰阶",
                         "bright_area": " px²", "length": " px"}
                if key in units and value is not None:
                    text += f" · {value:.2f} 秒" if key == "duration" else f" · {value:.0f}{units[key]}"
                item = QListWidgetItem(text, self.candidates)
                item.setData(Qt.ItemDataRole.UserRole, index)
                item.setForeground(QColor(self._group_color(group)))
                if active in group["members"]:
                    self.candidates.setCurrentItem(item)
            self.candidates.verticalScrollBar().setValue(scroll)
        shown = sum(len(group["members"]) for group in self._review_groups)
        self.candidate_count.setText(f"{shown} 条候选" +
                                     (f" · {len(self._review_groups)} 组" if len(self._review_groups) != shown else ""))

    @staticmethod
    def _group_color(group):
        if group["accepted"]:
            return "#62b88a"
        if group["excluded"] == len(group["members"]):
            return "#b39093"
        return "#c7a368"

    def _mark_timeline(self):
        self.timeline.marks = [] if not self.info or self.stage else [
            (self._timeline_frame(group["start"]), self._timeline_frame(group["end"] - 1),
             self._group_color(group), group["representative_index"], self._active() in group["members"])
            for group in self._review_groups]
        self.timeline.update()

    def _candidate_filter_changed(self):
        if self.data:
            self.data["candidate_filter"] = self.candidate_filter.checkedId()
            self._refresh()
            if self._active() not in self._group_by_candidate:
                self.data["active"] = -1
                self._update_selection_controls()
                self._overlay(self._source_frame)
            self.window_api.changed()

    def _set_candidate_sort(self, _):
        if self.data:
            key = self.candidate_sort.currentData()
            self.data.update(candidate_sort=key, candidate_descending=key != "time")
            self._refresh()
            self.window_api.changed()

    def _toggle_sort_order(self):
        if self.data:
            sort, descending = restore_sort_preference(self.data.get("candidate_sort"),
                                                       self.data.get("candidate_descending"))
            self.data.update(candidate_sort=sort, candidate_descending=not descending)
            self._refresh()
            self.window_api.changed()

    def _select_candidate(self, index, *, locate=True):
        if self._binding or not self.info or not 0 <= index < len(self._rows()):
            return
        self._pause_review()
        self.data["active"] = index
        row = self._rows()[index]
        self._selected_interval_frame = row["frame"]
        group = self._group_by_candidate.get(index)
        self._filmstrip_focus = (f"meteor-clip:{self.current}:{group['representative_index']}"
                                if group else self.current)
        if locate:
            self.timeline.setValue(self._timeline_frame(row.get("thumbnail_frame", row["frame"])))
        self._overlay(self._source_frame)
        self._update_selection_controls()
        self._mark_timeline()
        self.refresh_filmstrip()
        self.window_api.remember_view()

    def _review_candidate(self, index):
        group = self._group_by_candidate.get(index)
        if not group or not self.info or self.stage:
            return
        if self._play_kind == "retime" and not group["accepted"]:
            self._set_play_mode(0)
        self._select_candidate(index, locate=False)
        self._refresh_candidates()
        start, end = group["start"], group["end"]
        pad = round(self.data["transition"] / 10 * self.info.fps)
        neighbors = self._review_groups
        before = max((row["end"] for row in neighbors if row["end"] <= start), default=0)
        after = min((row["start"] - 1 for row in neighbors if row["start"] >= end),
                    default=self.info.frames - 1)
        lead, stop = max(before, start - pad), min(after, end - 1 + pad)
        self.timeline.setValue(self._timeline_frame(lead))
        # Even one-frame clips can be displayed when their preview contains no padding.
        if stop > lead:
            self._review_end = self._timeline_frame(stop)
            self._timer.start(max(15, round(1000 / self.info.fps)))
        self._update_play_caption()

    def _pick_group_member(self, _):
        self._select_candidate(self.group_member.currentData())

    @history_edit(lambda module, keep, **options: module._judgment_caption(keep, **options),
                  label_from_args=True, scope="clip")
    def _judge(self, keep, *, individual=False):
        from video_workflow import apply_group_candidate_decision, set_candidate_decision

        index = self._active()
        if self.stage or self._operation or not self.info or not 0 <= index < len(self._rows()):
            return
        self._checkpoint()
        group = self._group_by_candidate.get(index)
        members = (index,) if individual or not group else group["members"]
        focus = self.candidate_filter.checkedId() == 4
        if len(members) > 1:
            apply_group_candidate_decision(self._rows(), members, keep, [], focus)
        else:
            row = self._rows()[index]
            parent_snapshot = row.pop("group_excluded_restore", None)
            if keep:
                set_candidate_decision(row, True)
                row.pop("focus_after_exclude", None)
            elif row.get("decision") == "exclude":
                prior = row.pop("excluded_restore", None) or parent_snapshot or {}
                previous = prior.get("excluded_restore")
                for key in ("decision", "accepted", "reason", "focus_after_exclude"):
                    row.pop(key, None)
                row.update({key: prior[key] for key in ("decision", "accepted", "reason", "focus_after_exclude")
                            if key in prior})
                row.setdefault("decision", "auto")
                row.setdefault("accepted", False)
                if previous:
                    row["excluded_restore"] = previous
            else:
                row["excluded_restore"] = {key: row[key] for key in
                                           ("decision", "accepted", "reason", "focus_after_exclude") if key in row}
                set_candidate_decision(row, False)
                row["focus_after_exclude"] = focus
        self._after_review_edit()

    def _judgment_caption(self, keep, *, individual=False):
        if keep:
            return "确认实拍流星"
        index = self._active()
        rows = self._rows()
        group = self._group_by_candidate.get(index)
        members = (index,) if individual or not group else group["members"]
        if (0 <= index < len(rows) and all(rows[item].get("decision") == "exclude" and
                                          (len(members) == 1 or "group_excluded_restore" in rows[item])
                                          for item in members)):
            return "恢复实拍候选原判断"
        return "排除实拍流星"

    def _after_review_edit(self):
        self._pause_review()
        self._position_key = None
        if self.info and self._play_kind == "retime":
            source_frame = self._source_frame
            self._positions = self._mapping()
            self._set_timeline(self._timeline_frame(source_frame))
        self._refresh()
        self._overlay(self._source_frame)
        self.window_api.changed()

    def _mapping(self):
        from video_intervals import source_positions

        if not self.info or not self.data:
            return ()
        key = (id(self.data), self.current, self.info.frames, self.info.fps)
        if key != self._position_key:
            self._render_positions = source_positions(_intervals(self.data, self.info), self.info.frames,
                                                      self.info.fps, self.data["transition"] / 10)
            self._position_key = key
        return self._render_positions

    def _set_play_mode(self, index):
        if not self.info or self.stage:
            return
        source = self._source_frame
        if index == 0:
            self.data["frame"] = source
            self._return_to_source()
        elif self._play_kind != "retime":
            self._pause_review()
            self._positions = self._mapping()
            self._play_kind = "retime"
            self._set_timeline(self._timeline_frame(source))
        self._update_play_caption()
        self._refresh()
        self.window_api.remember_view()

    def _seek(self, frame):
        super()._seek(frame)
        if self.info:
            if self._play_kind == "retime":
                self.data["frame"] = self._source_frame
            self._update_dual_time(frame)

    def _update_dual_time(self, frame):
        fps = self.info.fps
        if self._play_kind == "same" and self._same_preview:
            source = self._same_source_start + frame
            output, total = frame, self._same_preview.total
        else:
            source = self._source_frame
            positions = self._mapping()
            total = len(positions)
            output = frame if self._play_kind == "retime" else min(max(0, total - 1),
                                                                  bisect_left(positions, source))
        self.source_time.setText(f"原片 {_time(source, fps)} / {_time(self.info.frames, fps)}")
        self.output_time.setText(f"成片 {_time(output, fps)} / {_time(total, fps)}")

    def _step_frame(self, step):
        if self.info:
            self._pause_review()
            self.timeline.setValue(self.timeline.value() + step)
            self.window_api.remember_view()

    def _go_to_time(self):
        if self.info:
            caption = "成片位置（秒）" if self._play_kind != "source" else "原片位置（秒）"
            maximum = self.timeline.maximum() / self.info.fps
            seconds, ok = QInputDialog.getDouble(self, "跳至指定时间", caption,
                                                self.timeline.value() / self.info.fps, 0, maximum, 3)
            if ok:
                self._pause_review()
                self.timeline.setValue(round(seconds * self.info.fps))
                self.window_api.remember_view()

    def _step_candidate(self, step):
        if not self._review_groups or not self.info or self.stage:
            return False
        groups = self._review_groups
        active = self._group_by_candidate.get(self._active())
        target = (groups.index(active) + step) % len(groups) if active else (0 if step > 0 else -1)
        self._review_candidate(groups[target]["representative_index"])
        return True

    def _pick_timeline_interval(self, position):
        if self.stage or not self.info:
            return
        self._selected_interval_frame = self._source_frame_at(position)
        item = self._selected_interval()
        if item and item.kind == "meteor":
            group = next((group for group in self._review_groups
                          if group["start"] <= self._selected_interval_frame < group["end"]), None)
            if group:
                self._select_candidate(group["representative_index"], locate=False)
                self._refresh_candidates()
                return
        self.data["active"] = -1
        self._filmstrip_focus = self.current
        self._refresh()
        self._overlay(self._source_frame)

    def _selected_interval(self):
        if not self.info or self._selected_interval_frame is None:
            return None
        # A review-only candidate does not select the surrounding fast gap.
        if self._active() >= 0 and self._review_state(self._rows()[self._active()]) != 2:
            return None
        return next((item for item in base_intervals(self.data, self.info)
                     if item.start <= self._selected_interval_frame < item.end), None)

    def _zoom_selected(self):
        group = self._group_by_candidate.get(self._active())
        item = self._selected_interval()
        if group:
            start, end = group["start"], group["end"]
        elif item:
            start, end = item.start, item.end
        else:
            return
        self.timeline.fit_interval(self._timeline_frame(start), self._timeline_frame(end - 1))

    @history_edit("调整单颗流星速度", merge=lambda module, *_: ("local-speed", module.current, (module.data or {}).get("active")), scope="clip")
    def _set_local_speed(self, peak):
        if self._binding or self._operation:
            return
        item = self._selected_interval()
        if item and peak is not None and peak != item.peak:
            self._checkpoint()
            set_interval_speed(self.data, item, peak)
            self._after_review_edit()

    @history_edit(video_setting_caption, label_from_args=True, scope="clip",
                  merge=lambda module, key, value: ("live-speed", module.current, key))
    def _set_value(self, key, value):
        if self._binding or not self.data or self.data[key] == value:
            return
        if key in ("quality", "before", "after", "ignore", "decode_mode", "refine_after_scan", "locator", "output_dir"):
            super()._set_value(key, value)
            if key == "locator":
                self._overlay(self._source_frame)
            return
        self._checkpoint()
        self.data[key] = value
        if key == "background_speed":
            self.data["interval_speeds"] = [row for row in self.data["interval_speeds"] if row["kind"] != "nonmeteor"]
        if key == "sensitivity":
            from video_ground_review import is_ground_review_risk
            for row in self._rows():
                if row.get("decision", "auto") == "auto" and not is_ground_review_risk(row):
                    row["accepted"] = bool(row.get("auto_eligible") and row.get("score", 0) >= value)
        self._after_review_edit()

    @history_edit("添加流星区间", scope="clip")
    def _add_current_meteor(self):
        if self.info and not self.stage and not self._operation:
            start = self._source_frame
            self._selected_interval_frame = start
            end = min(self.info.frames - 1, start + max(1, round(self.info.fps)) - 1)
            self._add_manual({"frame": start, "last_frame": end, "thumbnail_frame": start,
                              "lines": [], "score": 100, "reason": "手动添加流星"})
            self._after_review_edit()

    @history_edit("删除流星区间", scope="clip")
    def _delete_meteor_range(self):
        item = self._selected_interval()
        self._edit_meteor_range(item, None)

    def _apply_times(self):
        if not self.info or self._operation:
            return
        fps = self.info.fps
        start, end = round(self.start_seconds.value() * fps), round(self.end_seconds.value() * fps)
        if not 0 <= start < end <= self.info.frames:
            self.window_api.show_status("结束时间须晚于开始时间，并在原片范围内", module=self)
            return
        self._edit_meteor_range(self._selected_interval(), (start, end))

    @history_edit("修改流星起止边界", scope="clip")
    def _edit_meteor_range(self, item, bounds):
        if item is None or item.kind != "meteor" or self._operation:
            return
        if bounds == (item.start, item.end):
            return
        self._checkpoint()
        project = self.data["scan"]
        ranges = project.get("manual_ranges", [])
        project["manual_ranges"] = [(start, end) for start, end in ranges
                                    if end <= item.start or start >= item.end]
        for row in self._rows():
            if row.get("accepted") and row["frame"] < item.end and row.get("last_frame", row["frame"]) >= item.start:
                row.update(accepted=False, decision="edited" if bounds else "exclude")
        if bounds:
            project["manual_ranges"].append(bounds)
            self._selected_interval_frame = bounds[0]
        else:
            self.data["active"] = -1
        self._after_review_edit()

    def _choose_output_dir(self):
        if self.data:
            folder = QFileDialog.getExistingDirectory(self, "选择实拍视频输出目录",
                                                      self.data["output_dir"] or self.window_api.export_parent())
            if folder:
                self._set_value("output_dir", folder)

    def export_default_directory(self):
        return self.data["output_dir"] if self.data else ""

    def handle_key(self, event):
        if not self.stage and event.modifiers() == Qt.KeyboardModifier.NoModifier:
            if event.key() == Qt.Key.Key_H and self.data:
                if not event.isAutoRepeat():
                    self._set_value("locator", not self.data["locator"])
                return True
            if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
                return self._step_candidate(-1 if event.key() == Qt.Key.Key_Left else 1) or super().handle_key(event)
            if is_delete_key(event.key()) and self._selected_interval():
                if not event.isAutoRepeat():
                    self._delete_meteor_range()
                return True
        return super().handle_key(event)

    def status_message(self):
        if self._scan_pending:
            return "正在扫描流星候选…"
        if not self.paths:
            return "导入相机实拍视频或已筛项目"
        task = "选择背景流星与叠加流星" if self.stage else "扫描流星或标记流星片段"
        return f"已导入 {len(self.paths)} 段实拍视频 · {task}"

    def _refresh_bound(self):
        self.stages.button(self.stage).setChecked(True)
        self.stage_pages.setCurrentIndex(self.stage)
        self.stage_actions.setCurrentIndex(self.stage)
        state = self.data or initial_live_video()
        self.candidate_filter.button(state["candidate_filter"]).setChecked(True)
        self.time_overlay.setVisible(self.info is not None)
        self.play_mode.setEnabled(bool(self.info and not self.stage))
        self.play_mode.setCurrentIndex(int(self._play_kind == "retime"))
        self._update_transport_layout(self._preview_area.width())
        if self.stage == 0:
            self._refresh_review()
            self.manual.setText("标记流星片段终点" if self._start_frame is not None else "标记流星片段起点")
            idle = self._operation is None
            self.manual.setEnabled(bool(self.info and idle))
            self.scan_button.setEnabled(bool(self.info and idle))
            for key in ("background_speed", "before", "after", "merge_gap", "sensitivity"):
                getattr(self, key).setValue(state[key])
            self.transition.setValue(state["transition"] / 10)
            sort, descending = restore_sort_preference(state.get("candidate_sort"),
                                                       state.get("candidate_descending"))
            self.candidate_sort.setCurrentIndex(self.candidate_sort.findData(sort))
            self.sort_order.setText("改为升序" if descending else "改为降序")
            self.merge_nearby.setChecked(state["merge_nearby"])
            self.merge_nearby.setEnabled(idle)
            self.merge_gap.setEnabled(idle and state["merge_nearby"])
            for control in (self.sensitivity, self.ignore, self.decode_mode, self.auto_refine):
                control.setEnabled(idle)
            self.locator.setChecked(state["locator"])
            self.decode_mode.setCurrentIndex(self.decode_mode.findData(state["decode_mode"]))
            self.auto_refine.setChecked(state["refine_after_scan"])
            can_review = bool(self._rows() and self.info and self._operation is None)
            self.refine_button.setEnabled(can_review)
            self.ground_review.setEnabled(can_review)
            from video_ground_review import is_ground_review_risk
            self.reject_risk.setEnabled(can_review and any(
                row.get("decision", "auto") == "auto" and row.get("accepted") and is_ground_review_risk(row)
                for row in self._rows()))
            self.undo_risk.setEnabled(can_review and any(row.get("ground_auto_removed_restore")
                                                         for row in self._rows()))
            self.export_button.setEnabled(self.can_export())
            self.result_button.setVisible(bool(state["result"]))
            self.clip_count.setText(f"独立片段预计 {self._clip_count()} 段")
            self.output_location.setText(state["output_dir"] or "导出时选择输出目录")
        else:
            self._refresh_live_tracks()
            self.live_original.setVisible(self._play_kind == "same")
            self.live_result.setVisible(bool(self.data and self.data["result"]))
        if self.info:
            self._update_dual_time(self.timeline.value())
            self.time_overlay.adjustSize()
            self.time_overlay.raise_()
        super()._refresh_bound()

    def _update_selection_controls(self):
        super()._update_selection_controls()
        index = self._active()
        group = self._group_by_candidate.get(index)
        item = self._selected_interval()
        group_members = group["members"] if group else ()
        busy = self._operation is not None
        self.member_box.setVisible(len(group_members) > 1)
        with QSignalBlocker(self.group_member):
            self.group_member.clear()
            for position, member in enumerate(group_members, 1):
                row = self._rows()[member]
                self.group_member.addItem(f"组内逐条 · {position} / {len(group_members)} · "
                                          f"{_time(row['frame'], self.info.fps if self.info else 25.)}", member)
            if group_members:
                self.group_member.setCurrentIndex(group_members.index(index))
        excluded = index >= 0 and index < len(self._rows()) and self._rows()[index].get("decision") == "exclude"
        self.keep.setText("入选整组 (P)" if len(group_members) > 1 else "入选片段 (P)")
        if len(group_members) > 1:
            restore = all(self._rows()[member].get("group_excluded_restore") and
                          self._rows()[member].get("decision") == "exclude" for member in group_members)
            self.reject.setText("恢复整组 (X)" if restore else "排除整组 (X)")
        else:
            self.reject.setText("恢复候选 (X)" if excluded else "排除候选 (X)")
        self.exclude_one.setText("仅此条恢复" if excluded else "仅此条排除")
        self.confirm_one.setEnabled(not busy)
        self.exclude_one.setEnabled(not busy)
        self.keep.setEnabled(bool(self.info and group and not busy))
        self.reject.setEnabled(bool(self.info and group and not busy))
        self.add_meteor.setEnabled(bool(self.info and not busy))
        self.manual.setEnabled(bool(self.info and not busy))
        has_meteor = item is not None and item.kind == "meteor"
        self.remove_meteor.setEnabled(has_meteor and not busy)
        self.boundaries.setVisible(has_meteor)
        self.boundaries.setEnabled(not busy)
        self.apply_times.setVisible(has_meteor)
        self.apply_times.setEnabled(has_meteor and not busy)
        self.meteor_speed.setVisible(has_meteor)
        self.meteor_speed.setEnabled(not busy)
        self.gap_speed.parentWidget().setVisible(item is not None and item.kind == "nonmeteor")
        self.gap_speed.setEnabled(not busy)
        self.interval_scope.setText("本颗流星 · 恒定速度" if has_meteor else
                                   "本段空档 · 只改该段" if item else "点击时间线选中空档或流星")
        if item:
            fps = self.info.fps
            if has_meteor:
                for field, frame in ((self.start_seconds, item.start), (self.end_seconds, item.end)):
                    with QSignalBlocker(field):
                        field.setRange(0, self.info.frames / fps)
                        field.setSingleStep(1 / fps)
                        field.setValue(frame / fps)
                self.meteor_speed.setCurrentIndex(self.meteor_speed.findData(item.peak))
            else:
                with QSignalBlocker(self.gap_speed):
                    self.gap_speed.setValue(item.peak)
        self.speed_curve.set_interval(item, self.info.fps if self.info else 25.,
                                      self.data["transition"] / 10 if self.data else 1.)

    def _clip_count(self):
        from video_clip_export import selected_clip_ranges

        if not self.info:
            return 0
        state = self.data
        return len(selected_clip_ranges(_ranges(state, self.info), self.info, state["before"], state["after"],
                                        state["merge_nearby"], state["merge_gap"]))

    def _manual_pending(self):
        return self._start_frame is not None

    def _clear_manual(self):
        self._start_frame = None

    def _manual(self):
        if not self.info or not self._review_enabled() or self._operation:
            return
        if self._start_frame is None:
            self._start_frame = self._source_frame
            self.manual.setText("标记流星片段终点")
            self.window_api.show_status("移动时间线，标出流星片段的终点")
        else:
            start, end = sorted((self._start_frame, self._source_frame))
            self._start_frame = None
            self._selected_interval_frame = start
            self._add_manual({"frame": start, "last_frame": end, "thumbnail_frame": start,
                              "lines": [], "score": 100, "reason": "手动标记片段"})
            self._after_review_edit()
            self.window_api.show_status("已标记流星片段并入选", module=self)

    def _source_frame_at(self, frame):
        if self._play_kind == "retime":
            return min(self.info.frames - 1, max(0, round(self._positions[frame])))
        return frame

    def _timeline_frame(self, frame):
        if self._play_kind == "retime":
            return min(len(self._positions) - 1, bisect_left(self._positions, frame))
        return frame

    def _range_max(self):
        if self._play_kind == "retime":
            return len(self._positions) - 1
        return super()._range_max()

    def _hide_return_action(self):
        self.live_original.hide()

    def preview_effect(self):
        if self.stage or not self.can_export():
            return
        self._set_play_mode(1)
        if not self._timer.isActive():
            self._toggle_play()

    def _preview_result(self, kind, result):
        if not (isinstance(kind, tuple) and kind[0] == "live"):
            return
        token, source, state, info, clips, suppressed, timing, ready, total = result
        if not self._live_job_is_current(token, source, state):
            return
        self._prepare_pending = False
        self._live_cancel_event = None
        self.live_cancel.hide()
        self.live_progress.setText(f"预览准备 {ready}/{total} · 完整画面已就绪")
        self.live_progress.show()
        self._live_ready_batch = result
        if self._live_preview_requested and not self._clip_preview_active:
            self._show_live_batch(result)
        self.window_api.finish_progress("实拍同屏完整预览已就绪", module=self, phase="准备同屏预览")
        self._refresh()

    def _job_error(self, key, error, details):
        kind = key[1]
        if isinstance(kind, tuple) and kind[0] == "operation":
            return self._operation_error(key, error, details)
        if isinstance(kind, tuple) and kind[0] == "live":
            if key[0] != self._generation or kind[1] != self._live_request_token:
                return
            self._prepare_pending = False
            self._live_cancel_event = None
            self.live_cancel.hide()
            self.live_progress.setText(f"预览准备中断：{error}")
            self.live_progress.show()
            self._refresh()
            self.window_api.finish_progress(module=self, phase="准备同屏预览")
            self.window_api.show_error(f"实拍同屏预览未完成：{error}", details, module=self)
            return
        super()._job_error(key, error, details)

    def can_export(self):
        if self.stage == 0:
            return self.info is not None and self._operation is None and bool(_ranges(self.data, self.info))
        if self.info is None or self._prepare_pending:
            return False
        try:
            self._live_request()
            return True
        except (ValueError, TypeError, KeyError):
            return False

    def export_outputs(self):
        if self.stage == 1:
            return [("live_same", "实拍流星同屏 MP4", True)]
        return [("retime", "完整变速 MP4", True),
                ("clips", "单独流星片段 MP4", False), ("collection", "流星片段合集 MP4", False)]

    def export_description(self):
        if self.stage == 1:
            return "所选流星叠加到原片背景，背景和每颗流星均保持原速。输出无声。"
        return (f"整段变速使用空档快进和流星慢放，输出无声。"
                f"预计 {self._clip_count()} 段独立片段。片段和合集按原速导出，保留已有原声。")

    def export_summary(self):
        if self.stage == 1 and self.can_export():
            _, indices, _, _, _ = self._live_request()
            return (f"实拍视频 · {len(indices)} 颗同屏流星 · "
                    f"{self.info.width} × {self.info.height} · {self.info.fps:.2f} 帧/秒")
        return super().export_summary()

    def export_snapshot(self):
        if self.stage == 1:
            self._live_request()
        return {**super().export_snapshot(), "stage": self.stage}

    @staticmethod
    def export_copy_preview(snapshot):
        from video_clip_export import selected_clip_ranges
        from video_keyframes import plan_keyframe_cuts
        from video_meteor_core import VideoInfo, ffprobe_executable

        state, source = snapshot["state"], Path(snapshot["source"])
        info = VideoInfo(**snapshot["info"])
        ffprobe = ffprobe_executable()
        plans = {}
        for option, collection in (("clips", False), ("collection", True)):
            ranges = selected_clip_ranges(_ranges(state, info), info, state["before"], state["after"],
                                          state["merge_nearby"], state["merge_gap"], collection)
            plans[option], _ = plan_keyframe_cuts(ffprobe, source, ranges, info.fps, collection=collection)
        return plans

    def export(self, snapshot, directory, options, progress=None, cancel_event=None):
        from video_clip_export import export_ranges
        from video_meteor_core import render_video

        update = export_progress(progress, cancel_event)
        update(0, "正在准备实拍视频")
        state, path = snapshot["state"], Path(snapshot["source"])
        info = VideoInfo(**snapshot["info"])
        quality = self._quality_for(state, options)
        nvenc = bool(options.get("nvenc"))
        destination = export_destination(directory, snapshot, options)
        with staged_video_export(destination, cancel_event) as working:
            if snapshot["stage"] == 1:
                from video_live_same_screen import render_selected_same_screen

                project, indices, base, live_options, _ = self._live_request(state, path, info)
                cache = self._live_cache_for(project, indices, base)
                render_selected_same_screen(project, indices, base, working / f"{path.stem}_实拍同屏.mp4",
                                            progress=update, encoding_quality=quality,
                                            cancel_event=cancel_event, layer_cache=cache,
                                            use_nvenc=nvenc, **live_options)
            else:
                if options.get("retime"):
                    render_video(path, working / f"{path.stem}_变速.mp4", info, [], 1., False, update,
                                 quality, intervals=_intervals(state, info), transition_seconds=state["transition"] / 10,
                                 cancel_event=cancel_event, use_nvenc=nvenc)
                for key, collection in (("clips", False), ("collection", True)):
                    if options.get(key):
                        export_ranges(path, working, info, [], update, quality, state["before"], state["after"],
                                      collection, cancel_event=cancel_event, source_ranges=_ranges(state, info),
                                      merge_nearby=state["merge_nearby"], merge_gap_seconds=state["merge_gap"],
                                      use_nvenc=nvenc, keyframe_copy=bool(options.get("keyframe_copy")),
                                      expected_cuts=options.get("keyframe_cuts", {}).get(key))
        return destination

    def dump_state(self):
        return {**super().dump_state(), "stage": self.stage,
                "candidate_filter": self.candidate_filter.checkedId()}

    def load_state(self, state):
        self._invalidate_live_prepare()
        if self._operation is not None:
            self.cancel_operation()
            self._end_operation()
        self._position_key = None
        self._selected_interval_frame = None
        self.stage = 1 if state.get("stage") == 1 else 0
        state = deepcopy(state)
        for video in state.get("states", {}).values():
            video.setdefault("candidate_filter", state.get("candidate_filter", 4))
            video["candidate_sort"], video["candidate_descending"] = restore_sort_preference(
                video.get("candidate_sort"), video.get("candidate_descending"))
            video["same_screen_sort"], video["same_screen_descending"] = restore_sort_preference(
                video.get("same_screen_sort"), video.get("same_screen_descending"), "visual")
        self._live_cache_key = None
        self._live_layer_cache = {}
        self._clip_cards.clear()
        self._filmstrip_focus = ""
        self._clip_preview_active = False
        super().load_state(state)
        if self.data and 0 <= self._active() < len(self._rows()):
            self._selected_interval_frame = self._rows()[self._active()]["frame"]

    def restore_history_clip(self, state):
        self._invalidate_live_prepare()
        if self._operation is not None:
            self.cancel_operation()
            self._end_operation()
        _, values = state
        rows = values.get("scan", {}).get("candidates", ()) if values else ()
        active = values.get("active", -1) if values else -1
        self._selected_interval_frame = rows[active]["frame"] if 0 <= active < len(rows) else None
        super().restore_history_clip(state)

    def shutdown(self):
        self._invalidate_live_prepare()
        if self._operation is not None:
            self.cancel_operation()
        super().shutdown()
