"""Focused single-video meteor interval editor and curved-speed exporter."""

from __future__ import annotations

import json
import copy
import hashlib
import math
import os
import queue
from collections import OrderedDict
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, font as tkfont, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from error_dialog import append_runtime_log, show_copyable_error
from platform_utils import open_folder
from video_intervals import (VideoInterval, move_boundary, partition_intervals,
                             normalize_meteor_speed, validate_intervals,
                             speed_at, interval_output_frames, source_positions,
                             group_visible_candidates, group_intervals_for_display)
from video_candidate_scoring import (SCORE_VERSION, rescore_candidates,
                                     rescore_project_data, candidate_meteor_ranges)
from video_clip_export import export_ranges, selected_clip_ranges
from video_meteor import (ENCODING_QUALITIES, VIDEO_SUFFIXES, VideoInfo,
                          ffmpeg_executable,
                          probe_video, render_video)
from video_scan import scan_video
from video_metrics import infer_event_metrics
from video_candidate_filmstrip import CandidateFilmstrip
from video_preview_playback import PreviewPlayback
from video_ground_review import (review_ground_candidates, is_ground_review_risk,
                                 apply_auto_ground_rejection, undo_auto_ground_rejection)
from video_timing_refine import (TIMING_VERSION, refine_project_video_timing)
from video_workflow import (candidate_rows, normalize_candidate_metrics, scan_review,
                            set_candidate_decision, apply_group_candidate_decision)
from video_live_same_screen import (list_selected_tracks, prepare_live_same_screen,
                                    render_selected_same_screen, live_same_screen_timing,
                                    onset_range_frames, SameScreenBackgroundTooShort,
                                    candidate_is_retained, manual_candidate_spans, retained_candidate_span)
from video_same_screen_preview import SameScreenPreview


SORT_LABELS = {"recommend": "优先查看", "time": "时间", "score": "流星分",
               "duration": "时长", "brightness": "亮度", "length": "大小"}


def _saved_same_screen_onset_range(data: dict) -> tuple[str, str]:
    def read(*keys: str, default: str) -> str:
        for key in keys:
            value = data.get(key)
            try:
                if isinstance(value, bool):
                    continue
                number = float(value)
                if math.isfinite(number) and number >= 0:
                    return str(value)
            except (TypeError, ValueError, OverflowError):
                continue
        return default

    minimum = read("same_screen_onset_min_seconds", "same_screen_first_onset_seconds", default="0")
    maximum = read("same_screen_onset_max_seconds", "same_screen_last_onset_seconds",
                   "same_screen_stagger_seconds", default="1.2")
    return minimum, maximum if float(maximum) >= float(minimum) else minimum


class VideoIntervalWindow(tk.Toplevel):
    """A separate workflow for finding, marking, and retiming video intervals."""

    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master)
        self.title("星野工具箱 — 视频流星剪辑")
        self.geometry("1380x860")
        self.minsize(1050, 670)
        try:
            self.state("zoomed")
        except tk.TclError:
            try:
                self.attributes("-zoomed", True)
            except tk.TclError:
                pass
        if ttk.Style(self).theme_use() != "clam":
            from ui_theme import apply_theme
            apply_theme(self)
        self.timeline_font = tkfont.nametofont("TkDefaultFont")

        self.video_path = tk.StringVar()
        self.source_path: Path | None = None
        self.output_dir = tk.StringVar()
        self.source_details = tk.StringVar(value="")
        self.status = tk.StringVar(value="")
        self.selected_label = tk.StringVar(value="选择时间轴上的区间")
        self.interval_context = tk.StringVar(value="选择区间查看完整时间范围")
        self.start_seconds = tk.StringVar(value="0.000")
        self.end_seconds = tk.StringVar(value="0.000")
        self.peak = tk.StringVar(value="8")
        self.global_peak = tk.StringVar(value="8")
        self._global_peak_shown = "8"
        self.meteor_speed = tk.StringVar(value="1")
        self.transition_seconds = tk.StringVar(value="1")
        self._applied_transition_seconds = 1.0
        self.seek_seconds = tk.StringVar(value="0.000")
        self.sensitivity = tk.IntVar(value=50)
        self.ignore_bottom = tk.DoubleVar(value=0.0)
        self.decode_mode = tk.StringVar(value="auto")
        self.refine_after_scan = tk.BooleanVar(value=True)
        self.timing_refine_version: str | None = None
        self.before_seconds = tk.StringVar(value="2")
        self.after_seconds = tk.StringVar(value="2")
        self.merge_nearby = tk.BooleanVar(value=True)
        self.merge_gap_seconds = tk.StringVar(value="1")
        self._applied_merge_gap_seconds = 1.0
        self.clip_count = tk.StringVar(value="独立片段预计 0 段")
        self.export_merge_hint = tk.StringVar(value="合并相近：开启 · 间隔严格 < 1 秒（胶片带调整）")
        self.export_merge_effect = tk.StringVar(value="相近候选合成一组；入选片段合并，整段变速时中间不快进。合集始终去重。")
        self.candidates: list[dict] = []
        self.scan_cache_key: tuple | None = None
        self.scan_events: list = []
        self.cache_reuse_count = 0
        self.show_excluded_candidates = tk.BooleanVar(value=False)
        self.candidate_filter = tk.StringVar(value="重点")
        self.candidate_count = tk.StringVar(value="0 条候选")
        self.candidate_sort_key = "recommend"
        self.candidate_sort_desc = True
        self.candidate_sort_label = tk.StringVar(value=SORT_LABELS["recommend"])
        self.selected_candidate_index: int | None = None
        self.visible_candidate_indices: list[int] = []
        self.candidate_groups: dict[int, dict] = {}
        self.candidate_group_by_index: dict[int, int] = {}
        self.effective_intervals: list[VideoInterval] = []
        self.effective_to_base: list[tuple[int, ...]] = []
        self._restoring_candidate_selection = False
        self.manual_ranges: list[tuple[int, int]] = []
        self.scan_started = 0.0
        self.rescore_after: str | None = None
        self.poll_after: str | None = None
        self.thumbnail_after: str | None = None
        self.quality = tk.StringVar(value=ENCODING_QUALITIES[0])
        self.info: VideoInfo | None = None
        self.intervals: list[VideoInterval] = []
        self.selected: int | None = None
        self.view: tuple[int, int] | None = None
        self.drag_boundary: int | None = None
        self.drag_original: list[tuple[int, int, str]] | None = None
        self.current_frame = 0
        self.playing = False
        self.playback_loading = False
        self.playback_started = 0.0
        self.playback_wait_seconds = -1
        self.playhead_label = tk.StringVar(value="播放头 0.000s")
        self.play_mode = tk.StringVar(value="source")
        self.source_time_label = tk.StringVar(value="原片 已播 00:00:00.00 / 总 00:00:00.00")
        self.rendered_time_label = tk.StringVar(value="成片 已播 00:00:00.00 / 总 00:00:00.00")
        self.rendered_positions: np.ndarray | None = None
        self.rendered_output_index: int | None = None
        self.playback_reached_end = False
        self.playback_bounded = False
        self.preview_candidate_index: int | None = None
        self.preview_temporary_intervals: list[VideoInterval] | None = None
        self.preview_stop_source_frame: int | None = None
        self.playback: PreviewPlayback | None = None
        self.timeline_pan_x: int | None = None
        self.timeline_pan_view: tuple[int, int] | None = None
        self.preview_photo: ImageTk.PhotoImage | None = None
        self.preview_array = None
        self.preview_display_rect: tuple[float, float, float, float] | None = None
        self.locator_visible = True
        self._hotkeys_down: set[str] = set()
        self._hotkey_release_after: dict[str, str] = {}
        self._decision_notice_until = 0.0
        self.ground_review_summary = tk.StringVar(value="旧项目可后台复核明确的地景／车灯风险；不会直接改判断或导出。")
        self.preview_pending = False
        self.queued_frame: int | None = None
        self.preview_sequence = 0
        self.busy = False
        self.cancel_event = threading.Event()
        self.messages: queue.Queue = queue.Queue()
        self.preview_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="meteor-seek")
        self.thumbnail_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="meteor-thumbnails")
        self.thumbnail_images: OrderedDict[int, ImageTk.PhotoImage] = OrderedDict()
        self.thumbnail_generation = 0
        self.thumbnail_requested: set[int] = set()
        self.operation_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="meteor-video-interval")
        self.last_output: Path | None = None
        self.autosave_after: str | None = None
        self.autosave_file = self._autosave_path()
        self._compact_layout: bool | None = None
        self._time_row_stacked: bool | None = None
        self._time_layout_after: str | None = None
        self._path_user_expanded = False
        self._judgment_expanded = False
        self._strip_user_hidden = True
        self.same_screen_indices: list[int] = []
        self.same_screen_base_index: int | None = None
        self.same_screen_onset_min_seconds = tk.StringVar(value="0")
        self.same_screen_onset_max_seconds = tk.StringVar(value="1.2")
        self.same_screen_source_bounds: tuple[int, int] | None = None
        self._same_screen_time_loading = False
        self._same_screen_drag_handle: str | None = None
        self._same_screen_view = (0, 1)
        self._same_screen_cache_key: str | None = None
        self._same_screen_layer_cache: dict = {}
        self.same_screen_fingerprints: dict[int, str] = {}
        self._same_screen_rows: list[dict] = []
        self._same_screen_preview_window: tk.Toplevel | None = None
        self._build_ui()
        for variable in (self.same_screen_onset_min_seconds, self.same_screen_onset_max_seconds):
            variable.trace_add("write", lambda *_: self._same_screen_onset_edited())
        self._shortcut_ime_contexts: dict[int, int] = {}
        self._setup_shortcut_ime()
        self.bind("<Configure>", self._update_compact_layout, add="+")
        self.bind("<space>", self._space_toggle_play, add="+")
        self.bind("<KeyPress>", self._candidate_key, add="+")
        self.bind("<KeyRelease>", self._candidate_key_release, add="+")
        self.bind("<FocusOut>", self._clear_candidate_keys, add="+")
        self._select_interval(None)
        self.protocol("WM_DELETE_WINDOW", self._request_close)
        self.poll_after = self.after(60, self._poll)

    @staticmethod
    def _autosave_path() -> Path:
        if sys.platform == "darwin":
            root = Path.home() / "Library" / "Application Support" / "MeteorStudio"
        elif os.name == "nt":
            root = Path(os.environ.get("APPDATA", str(Path.home()))) / "MeteorStudio"
        else:
            root = Path.home() / ".config" / "MeteorStudio"
        root.mkdir(parents=True, exist_ok=True)
        # Older releases can remain open; each release keeps its own autosave.
        return root / "video_intervals_autosave_r39.json"

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=(8, 3))
        root.pack(fill="both", expand=True)
        title = ttk.Frame(root)
        title.pack(fill="x", pady=(0, 4))
        ttk.Label(title, text="流星剪辑", style="Title.TLabel").pack(side="left")
        from action_icons import ActionHint
        def describe(widget, message):
            hint = ActionHint(widget, message)
            widget.bind("<Enter>", lambda _event, item=hint: item.delay(), add=True)
            widget.bind("<ButtonPress-1>", lambda _event, item=hint: item.show(), add=True)
        self.import_video_button = ttk.Button(title, text="导入视频", width=0, command=self.choose_video)
        self.import_video_button.pack(side="left", padx=(10, 5))
        self.source_summary = tk.StringVar(value="尚未导入视频")
        self.source_summary_widget = ttk.Label(title, textvariable=self.source_summary,
                                               style="Muted.TLabel", cursor="hand2")
        self.source_summary_widget.pack(side="left")
        self.source_summary_widget.bind("<Button-1>", lambda _event: self._toggle_path_row())
        files = ttk.Menubutton(title, text="项目")
        menu = tk.Menu(files, tearoff=False)
        menu.add_command(label="保存区间项目…", command=self.save_project)
        menu.add_command(label="载入区间项目…", command=self.load_project)
        menu.add_command(label="恢复上次编辑", command=self.restore_autosave)
        menu.add_command(label="显示/隐藏视频路径", command=self._toggle_path_row)
        menu.add_command(label="取消当前操作", command=self.cancel_operation)
        files.configure(menu=menu)
        files.pack(side="right")
        views = ttk.Menubutton(title, text="视图")
        view_menu = tk.Menu(views, tearoff=False)
        for label, command in (
            ("显示全片", self.full_timeline),
            ("放大选中区间", self.zoom_selected),
            ("上一颗流星", lambda: self.select_meteor(-1)),
            ("下一颗流星", lambda: self.select_meteor(1)),
            ("定位播放头", self.center_timeline_on_playhead),
            ("放大时间线", lambda: self.zoom_timeline(1)),
            ("缩小时间线", lambda: self.zoom_timeline(-1)),
            ("打开流星同屏", self._open_same_screen_tab),
            ("展开/收起候选", self.toggle_candidate_nav),
            ("切换定位框", self.toggle_locator),
            ("展开/收起右栏", self.toggle_side_panel),
        ):
            view_menu.add_command(label=label, command=command)
        views.configure(menu=view_menu)
        views.pack(side="right", padx=(0, 5))

        source = ttk.Frame(root, padding=(0, 2))
        self.source_row = source
        # The editable path is available from Project, but does not consume preview space.
        self.path_entry = ttk.Entry(source, textvariable=self.video_path)
        self.path_entry.pack(side="left", fill="x", expand=True)
        ttk.Button(source, text="打开路径", command=self.open_path).pack(side="left", padx=(6, 0))
        self.video_path.trace_add("write", lambda *_: self._update_source_summary())
        self.source_details_widget = ttk.Label(root, textvariable=self.source_details, style="Muted.TLabel")
        # Detailed media properties are available when the path row is expanded.

        actions = ttk.Frame(title)
        self.actions_bar = actions
        actions.pack(side="left", padx=(12, 0))
        self.candidate_nav_button = ttk.Button(actions, text="看候选", width=0,
                                               command=self.toggle_candidate_nav, state="disabled")
        self.candidate_nav_button.pack(side="left")
        self.candidate_nav_button._action_hint_text = "显示 / 隐藏胶片带"
        self.scan_button = ttk.Button(actions, text="识别流星", width=0, command=self.scan, state="disabled")
        self.scan_button.pack(side="left", padx=(4, 0))
        self.scan_button._action_hint_text = "自动识别流星"
        self.add_button = ttk.Button(actions, text="添加流星", width=0, command=self.add_meteor, state="disabled")
        self.add_button.pack(side="left", padx=(4, 0))
        self.add_button._action_hint_text = "在当前画面添加流星区间"
        self.locator_button = ttk.Button(actions, text="切换定位框", width=0,
                                         command=self.toggle_locator)
        self.locator_button.pack(side="left", padx=(8, 0))
        self.locator_button._action_hint_text = "显示 / 隐藏定位框（H）"
        self.side_toggle_button = ttk.Button(actions, text="收起右栏", width=0, command=self.toggle_side_panel)
        self.side_toggle_button.pack(side="left", padx=(4, 0))
        self.side_toggle_button._action_hint_text = "展开 / 收起右栏"
        self.same_screen_nav_button = ttk.Button(actions, text="打开同屏设置", width=0,
                                                  command=self._open_same_screen_tab)
        self.same_screen_nav_button.pack(side="left", padx=(5, 0), before=self.locator_button)

        body = ttk.Frame(root)
        body.pack(fill="both", expand=True)
        self.body_panel = body
        main = ttk.Frame(body)
        self.main_panel = main
        side_shell = ttk.Frame(body, width=370)
        self.side_shell = side_shell
        side_shell.pack(side="right", fill="y", padx=(10, 0))
        side_shell.pack_propagate(False)
        main.pack(side="left", fill="both", expand=True)
        self.side_source_summary_widget = ttk.Label(side_shell, textvariable=self.source_summary,
                                                    style="Muted.TLabel", cursor="hand2")
        self.side_source_summary_widget.bind("<Button-1>", lambda _event: self._toggle_path_row())
        self.side_tabs = ttk.Notebook(side_shell)
        self.side_tabs.pack(fill="both", expand=True)
        interval_tab = ttk.Frame(self.side_tabs)
        detect_tab = ttk.Frame(self.side_tabs, padding=10)
        export_tab = ttk.Frame(self.side_tabs, padding=10)
        self.side_tabs.add(interval_tab, text="区间")
        self.interval_tab = interval_tab
        self.side_tabs.add(detect_tab, text="识别")
        self.side_tabs.add(export_tab, text="导出")
        same_screen_tab = ttk.Frame(self.side_tabs, padding=10)
        self.side_tabs.add(same_screen_tab, text="同屏")
        self.same_screen_tab = same_screen_tab
        same_screen_actions = ttk.Frame(same_screen_tab)
        same_screen_actions.pack(side="bottom", fill="x")
        ttk.Label(same_screen_tab, text="实拍流星同屏", style="Section.TLabel").pack(anchor="w")
        self.same_screen_count = tk.StringVar(value="尚无可用流星轨迹")
        ttk.Label(same_screen_tab, textvariable=self.same_screen_count).pack(anchor="w", pady=(0, 5))
        ttk.Label(same_screen_tab, text="背景原片段").pack(anchor="w", pady=(5, 2))
        self.same_screen_base_label = tk.StringVar(value="请选择一条保留的背景片段")
        self.same_screen_base_combo = ttk.Combobox(same_screen_tab, textvariable=self.same_screen_base_label,
                                                    state="readonly")
        self.same_screen_base_combo.pack(fill="x")
        self.same_screen_base_combo.bind("<<ComboboxSelected>>", self._same_screen_base_changed)
        self.same_screen_base_detail = tk.StringVar(value="尚未指定背景原片段")
        ttk.Label(same_screen_tab, text="拖动两端调整背景原片范围",
                  style="Muted.TLabel").pack(anchor="w", pady=(7, 2))
        self.same_screen_timeline = tk.Canvas(same_screen_tab, height=62, background="#242424",
                                              highlightthickness=0, cursor="hand2")
        self.same_screen_timeline.pack(fill="x")
        self.same_screen_timeline.bind("<Configure>", lambda _event: self._draw_same_screen_timeline())
        self.same_screen_timeline.bind("<ButtonPress-1>", self._same_screen_timeline_press)
        self.same_screen_timeline.bind("<B1-Motion>", self._same_screen_timeline_drag)
        self.same_screen_timeline.bind("<ButtonRelease-1>", self._same_screen_timeline_release)
        self.same_screen_range_label = tk.StringVar(value="先选择背景流星")
        ttk.Label(same_screen_tab, textvariable=self.same_screen_range_label,
                  style="Muted.TLabel").pack(anchor="w", pady=(2, 0))
        ttk.Label(same_screen_tab, text="叠加其他流星（可多选）").pack(anchor="w", pady=(9, 3))
        self.same_screen_list = tk.Listbox(same_screen_tab, selectmode="extended", exportselection=False,
                                           height=3, activestyle="none")
        self.same_screen_list.pack(fill="both", expand=True)
        self.same_screen_list.bind("<<ListboxSelect>>", self._same_screen_selection_changed)
        ttk.Label(same_screen_tab, text="随机出场区间（秒）").pack(anchor="w", pady=(7, 2))
        onset_row = ttk.Frame(same_screen_tab)
        onset_row.pack(fill="x")
        ttk.Label(onset_row, text="从").pack(side="left", padx=(0, 4))
        self.same_screen_onset_min_entry = ttk.Spinbox(
            onset_row, from_=0, to=3600, increment=0.1, width=6,
            textvariable=self.same_screen_onset_min_seconds)
        self.same_screen_onset_min_entry.pack(side="left")
        ttk.Label(onset_row, text="到").pack(side="left", padx=(8, 4))
        self.same_screen_onset_max_entry = ttk.Spinbox(
            onset_row, from_=0, to=3600, increment=0.1, width=6,
            textvariable=self.same_screen_onset_max_seconds)
        self.same_screen_onset_max_entry.pack(side="left")
        ttk.Label(same_screen_tab, text="从成片开头计时，两值相同则同时出场。",
                  style="Muted.TLabel").pack(anchor="w", pady=(3, 0))
        self.same_screen_hint = tk.StringVar(value="先保留流星片段，再从可用轨迹中选一颗叠加。")
        self.same_screen_preview_button = ttk.Button(same_screen_actions, text="预览所选同屏",
                                                      command=self.preview_selected_same_screen, state="disabled")
        self.same_screen_preview_button.pack(fill="x", pady=(0, 5))
        self.same_screen_export_button = ttk.Button(same_screen_actions, text="导出所选同屏",
                                                     command=self.export_selected_same_screen, state="disabled")
        self.same_screen_export_button.pack(fill="x")
        self.side_tabs.bind("<<NotebookTabChanged>>", self._same_screen_tab_changed, add="+")
        side_scroll = tk.Canvas(interval_tab, width=348, highlightthickness=0, background="#292929")
        side_bar = ttk.Scrollbar(interval_tab, orient="vertical", command=side_scroll.yview)
        side_bar.pack(side="right", fill="y")
        side_scroll.pack(side="left", fill="both", expand=True)
        side_scroll.configure(yscrollcommand=side_bar.set)
        side = ttk.Frame(side_scroll, padding=10)
        side_item = side_scroll.create_window(0, 0, window=side, anchor="nw")
        side.bind("<Configure>", lambda _e: side_scroll.configure(scrollregion=side_scroll.bbox("all")))
        side_scroll.bind("<Configure>", lambda _e: side_scroll.itemconfigure(side_item, width=side_scroll.winfo_width()))

        self.empty = ttk.Frame(main)
        self.empty.pack(fill="both", expand=True)
        empty_content = ttk.Frame(self.empty)
        empty_content.place(relx=.5, rely=.5, anchor="center")
        ttk.Button(empty_content, text="导入视频…", command=self.choose_video).pack(ipadx=22, ipady=7)

        self.viewer = ttk.Frame(main)
        self.canvas = tk.Canvas(self.viewer, height=120, background="#181818", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _e: self._show_frame())
        self.canvas.configure(cursor="hand2")
        self.canvas.bind("<Button-1>", lambda _event: self.toggle_play())
        play_row = ttk.Frame(self.viewer)
        play_row.pack(fill="x", pady=(3, 0))
        mode_row = ttk.Frame(play_row)
        self.mode_row = mode_row
        mode_row.pack(fill="x")
        ttk.Radiobutton(mode_row, text="原片", variable=self.play_mode, value="source",
                        command=self._change_play_mode).pack(side="left")
        ttk.Radiobutton(mode_row, text="成片变速", variable=self.play_mode, value="rendered",
                        command=self._change_play_mode).pack(side="left", padx=(3, 0))
        self.play_button = ttk.Button(mode_row, text="播放", width=0, command=self.toggle_play)
        self.play_button.pack(side="left", padx=(8, 0))
        describe(self.play_button, "播放 / 暂停（空格）")
        self.speed_button = ttk.Button(mode_row, text="设置本段速度", command=self.open_speed_settings)
        # The selected interval has its own controls in the right panel.
        time_row = ttk.Frame(mode_row)
        self.time_row = time_row
        time_row.pack(side="right")
        self.source_time_widget = ttk.Label(time_row, textvariable=self.source_time_label,
                                            style="Section.TLabel")
        self.source_time_widget.pack(side="left")
        self.rendered_time_widget = ttk.Label(time_row, textvariable=self.rendered_time_label,
                                              style="Muted.TLabel")
        self.rendered_time_widget.pack(side="left", padx=(10, 0))
        transport_row = ttk.Frame(play_row)
        transport_row.pack(fill="x", pady=(2, 0))
        global_controls = ttk.Frame(transport_row)
        global_controls.pack(side="right")
        ttk.Label(global_controls, text="空档最高").pack(side="left")
        self.global_peak_entry = ttk.Entry(global_controls, textvariable=self.global_peak, width=5)
        self.global_peak_entry.pack(side="left", padx=(3, 1))
        ttk.Label(global_controls, text="×").pack(side="left", padx=(0, 6))
        ttk.Label(global_controls, text="过渡").pack(side="left")
        self.global_transition_entry = ttk.Entry(global_controls, textvariable=self.transition_seconds, width=5)
        self.global_transition_entry.pack(side="left", padx=(3, 1))
        ttk.Label(global_controls, text="秒").pack(side="left")
        self.global_peak_entry.bind("<Return>", self._commit_global_peak)
        self.global_peak_entry.bind("<FocusOut>", self._commit_global_peak)
        self.global_transition_entry.bind("<Return>", self._commit_transition)
        self.global_transition_entry.bind("<FocusOut>", self._commit_transition)
        previous_frame = ttk.Button(transport_row, text="上一帧", width=0,
                                    command=lambda: self.seek(self.current_frame - 1))
        previous_frame.pack(side="left")
        describe(previous_frame, "上一帧")
        next_frame = ttk.Button(transport_row, text="下一帧", width=0,
                                command=lambda: self.seek(self.current_frame + 1))
        self.next_frame_button = next_frame
        next_frame.pack(side="left", padx=(2, 0))
        describe(next_frame, "下一帧")
        self.seek_scale = ttk.Scale(transport_row, from_=0, to=1, orient="horizontal", command=self._seek_scale_changed)
        # The interval timeline below is the only visible seek track.
        self.seek_label = ttk.Label(transport_row, text="秒数")
        self.seek_label.pack(side="left", padx=(5, 2))
        self.seek_seconds_entry = ttk.Entry(transport_row, textvariable=self.seek_seconds, width=10)
        self.seek_seconds_entry.pack(side="left")
        self.seek_seconds_entry.bind("<Return>", lambda _event: self.seek_to_seconds())
        self.seek_button = ttk.Button(transport_row, text="跳转到时间", width=0,
                                      command=self.seek_to_seconds)
        self.seek_button.pack(side="left", padx=(3, 0))
        describe(self.seek_button, "跳转到输入秒数（回车）")
        self.small_seek_controls = ttk.Frame(mode_row)
        ttk.Label(self.small_seek_controls, text="秒数").pack(side="left")
        self.small_seek_entry = ttk.Entry(self.small_seek_controls,
                                          textvariable=self.seek_seconds, width=10)
        self.small_seek_entry.pack(side="left", padx=(3, 3))
        self.small_seek_entry.bind("<Return>", lambda _event: self.seek_to_seconds())
        self.small_seek_button = ttk.Button(self.small_seek_controls, text="跳转到时间",
                                             width=0, command=self.seek_to_seconds)
        self.small_seek_button.pack(side="left")
        timeline_header = ttk.Frame(self.viewer)
        self.timeline_header = timeline_header
        # Timeline navigation is available in the View menu and by mouse gestures.
        for icon, explanation, command in (
            ("□", "显示全片", self.full_timeline),
            ("◎", "放大选中区间", self.zoom_selected),
            ("≫", "下一颗流星", lambda: self.select_meteor(1)),
            ("≪", "上一颗流星", lambda: self.select_meteor(-1)),
            ("⌖", "定位播放头", self.center_timeline_on_playhead),
            ("＋", "放大时间线", lambda: self.zoom_timeline(1)),
            ("－", "缩小时间线", lambda: self.zoom_timeline(-1)),
        ):
            button = ttk.Button(timeline_header, text=icon, width=2, command=command)
            button.pack(side="right", padx=(2, 0))
            describe(button, explanation)
        ttk.Label(timeline_header, textvariable=self.playhead_label,
                  style="Section.TLabel").pack(side="left", padx=(0, 3))
        self.timeline = tk.Canvas(self.viewer, height=32, background="#242424", highlightthickness=0, cursor="hand2")
        self.timeline.pack(fill="x")
        self.timeline.bind("<Configure>", lambda _e: self._draw_timeline())
        self.timeline.bind("<ButtonPress-1>", self._timeline_press)
        self.timeline.bind("<B1-Motion>", self._timeline_drag)
        self.timeline.bind("<ButtonRelease-1>", self._timeline_release)
        self.timeline.bind("<Double-Button-1>", self._timeline_double_click)
        self.timeline.bind("<MouseWheel>", self._timeline_wheel)
        self.timeline.bind("<Button-4>", lambda event: self._timeline_wheel(event, 1))
        self.timeline.bind("<Button-5>", lambda event: self._timeline_wheel(event, -1))
        self.timeline.bind("<ButtonPress-2>", self._timeline_pan_start)
        self.timeline.bind("<B2-Motion>", self._timeline_pan_drag)
        self.timeline.bind("<ButtonRelease-2>", self._timeline_pan_end)
        self.candidate_strip_shell = ttk.Frame(self.viewer)
        # Candidate browsing is opt-in; the main review decisions stay visible at right.
        # Reserve controls below the preview first; the image canvas receives
        # only the remaining height even when a navigation bar is added above.
        for widget in (self.canvas, play_row, timeline_header, self.timeline, self.candidate_strip_shell):
            widget.pack_forget()
        self.timeline.pack(side="bottom", fill="x")
        play_row.pack(side="bottom", fill="x", pady=(4, 2))
        self.canvas.pack(side="top", fill="both", expand=True)

        ttk.Label(side, textvariable=self.selected_label, wraplength=330, style="Section.TLabel").pack(fill="x", pady=(0, 4))
        self.candidate_status = tk.StringVar(value="导入视频后识别或添加流星")
        self.candidate_status_widget = ttk.Label(side, textvariable=self.candidate_status,
                                                  style="Section.TLabel")
        self.candidate_status_widget.pack(fill="x", pady=(0, 4))
        self.side_candidate_button = ttk.Button(side, text="查看候选", command=self.toggle_candidate_nav,
                                                state="disabled")
        self.side_candidate_button.pack(anchor="w", pady=(0, 4))
        self.side_candidate_controls = ttk.Frame(side)
        ttk.Label(self.side_candidate_controls, text="筛选").grid(row=0, column=0, sticky="w")
        self.side_filter_combo = ttk.Combobox(self.side_candidate_controls,
                                              textvariable=self.candidate_filter,
                                              values=("重点", "入选", "待复核", "干扰/排除", "全部"),
                                              state="readonly", width=13)
        self.side_filter_combo.grid(row=0, column=1, sticky="ew", padx=(6, 0))
        self.side_filter_combo.bind("<<ComboboxSelected>>", lambda _e: self._show_candidates())
        ttk.Label(self.side_candidate_controls, text="排序").grid(row=1, column=0, sticky="w", pady=(3, 0))
        self.side_sort_combo = ttk.Combobox(self.side_candidate_controls,
                                            textvariable=self.candidate_sort_label,
                                            values=tuple(SORT_LABELS.values()), state="readonly", width=13)
        self.side_sort_combo.grid(row=1, column=1, sticky="ew", padx=(6, 0), pady=(3, 0))
        self.side_sort_combo.bind("<<ComboboxSelected>>", self._candidate_sort_chosen)
        self.side_candidate_controls.columnconfigure(1, weight=1)
        self.candidate_review_list = tk.Listbox(side, height=4, exportselection=False)
        self._review_list_indices: list[int] = []
        self.candidate_review_list.bind("<<ListboxSelect>>", self._side_candidate_selected)
        self.candidate_actions = ttk.Frame(side)
        self.candidate_actions.pack(fill="x", pady=(0, 5))
        self.confirm_candidate_button = ttk.Button(self.candidate_actions, text="确认流星 (P)",
                                                   command=lambda: self._decide_candidate(True))
        self.confirm_candidate_button.pack(side="left", fill="x", expand=True)
        self.exclude_candidate_button = ttk.Button(self.candidate_actions, text="排除 (X)",
                                                   command=lambda: self._decide_candidate(False))
        self.exclude_candidate_button.pack(side="left", fill="x", expand=True, padx=(5, 0))
        self.confirm_candidate_button.configure(state="disabled")
        self.exclude_candidate_button.configure(state="disabled")
        ttk.Label(side, textvariable=self.interval_context, wraplength=330, style="Muted.TLabel").pack(fill="x", pady=(0, 4))
        fields = ttk.Frame(side)
        fields.pack(fill="x")
        ttk.Label(fields, text="开始时间（秒）").grid(row=0, column=0, sticky="w", pady=3)
        self.start_entry = ttk.Entry(fields, textvariable=self.start_seconds, width=12)
        self.start_entry.grid(row=0, column=1, sticky="ew", pady=3)
        ttk.Label(fields, text="结束时间（秒）").grid(row=1, column=0, sticky="w", pady=3)
        self.end_entry = ttk.Entry(fields, textvariable=self.end_seconds, width=12)
        self.end_entry.grid(row=1, column=1, sticky="ew", pady=3)
        self.apply_times_button = ttk.Button(side, text="应用起止时间", command=self.apply_times)
        self.apply_times_button.pack(fill="x", pady=(3, 5))
        self.speed_panel = ttk.Frame(side)
        self.speed_panel.pack(fill="x")
        speed_fields = ttk.Frame(self.speed_panel)
        speed_fields.pack(fill="x")
        self.peak_label = tk.StringVar(value="非流星最高倍速")
        ttk.Label(speed_fields, textvariable=self.peak_label).grid(row=0, column=0, sticky="w", pady=3)
        self.peak_widget = ttk.Spinbox(speed_fields, from_=1, to=64, increment=.25, textvariable=self.peak,
                                       command=self.apply_peak, width=10)
        self.peak_widget.grid(row=0, column=1, sticky="ew", pady=3)
        self.peak_widget.bind("<Return>", lambda _e: self.apply_peak())
        self.peak_widget.bind("<FocusOut>", lambda _e: self.apply_peak())
        speed_fields.columnconfigure(1, weight=1)
        fields.columnconfigure(1, weight=1)
        ttk.Label(self.speed_panel, text="本段倍速只影响当前空档。",
                  wraplength=345, style="Muted.TLabel").pack(fill="x", pady=(3, 2))
        self.duration_hint = tk.StringVar(value="选择区间查看原片与导出时长")
        ttk.Label(self.speed_panel, textvariable=self.duration_hint, style="Muted.TLabel").pack(fill="x", pady=(1, 3))
        self.curve_peak_label = tk.StringVar(value="")
        ttk.Label(self.speed_panel, textvariable=self.curve_peak_label,
                  style="Section.TLabel").pack(anchor="center", pady=(1, 0))
        self.curve_canvas = tk.Canvas(self.speed_panel, height=90, background="#242424", highlightthickness=0)
        self.curve_canvas.pack(fill="x")
        self.curve_canvas.bind("<Configure>", lambda _e: self._draw_curve())
        self.meteor_speed_panel = ttk.Frame(side)
        ttk.Label(self.meteor_speed_panel, text="流星恒定速度（不快进）", style="Section.TLabel").pack(anchor="w")
        self.meteor_speed_combo = ttk.Combobox(self.meteor_speed_panel, textvariable=self.meteor_speed,
                                               values=("0.25", "0.5", "0.75", "1"), state="readonly", width=8)
        self.meteor_speed_combo.pack(anchor="w", pady=(3, 1))
        self.meteor_speed_combo.bind("<<ComboboxSelected>>", lambda _event: self.apply_meteor_speed())
        ttk.Label(self.meteor_speed_panel, text="选中此颗后，可改上方起止时间或拖动白线向前后扩展；只调整相邻空档。",
                  wraplength=296, style="Muted.TLabel").pack(fill="x", pady=(2, 1))
        self.meteor_duration_hint = tk.StringVar(value="")
        ttk.Label(self.meteor_speed_panel, textvariable=self.meteor_duration_hint,
                  style="Muted.TLabel").pack(anchor="w", pady=(3, 0))
        self.remove_meteor_button = ttk.Button(side, text="删除选中流星区间", command=self.remove_meteor)
        self.remove_meteor_button.pack(fill="x", pady=(9, 4))
        self.candidate_reason = tk.StringVar(value="选择候选可查看识别依据。")
        self.technical_open = tk.BooleanVar(value=False)
        self.technical_toggle = ttk.Checkbutton(side, text="显示技术详情", variable=self.technical_open,
                                                command=self._toggle_technical_details)
        self.technical_toggle.pack(anchor="w", pady=(5, 0))
        self.technical_details = ttk.Frame(side)
        ttk.Label(self.technical_details, textvariable=self.candidate_reason, wraplength=320,
                  style="Muted.TLabel").pack(fill="x")
        strip_toolbar = ttk.Frame(self.candidate_strip_shell)
        strip_toolbar.pack(fill="x", pady=(0, 3))
        strip_top = ttk.Frame(strip_toolbar)
        strip_top.pack(fill="x")
        strip_actions = ttk.Frame(strip_toolbar)
        self.strip_actions = strip_actions
        strip_actions.pack(fill="x", pady=(2, 0))
        self.compact_candidate_count = tk.StringVar(value="0 条")
        self.candidate_count.trace_add(
            "write", lambda *_args: self.compact_candidate_count.set(f"{len(self.visible_candidate_indices)} 条"))
        self.candidate_count_label = ttk.Label(strip_top, textvariable=self.candidate_count, style="Muted.TLabel")
        self.candidate_count_label.pack(side="left", padx=(0, 8))
        self.filter_caption = ttk.Label(strip_top, text="筛选")
        self.filter_caption.pack(side="left")
        self.candidate_filter_combo = ttk.Combobox(strip_top, textvariable=self.candidate_filter,
                                                   values=("重点", "入选", "待复核", "干扰/排除", "全部"),
                                                   state="readonly", width=9)
        self.candidate_filter_combo.pack(side="left", padx=(4, 8))
        self.candidate_filter_combo.bind("<<ComboboxSelected>>", lambda _e: self._show_candidates())
        self.sort_caption = ttk.Label(strip_top, text="排序")
        self.sort_caption.pack(side="left")
        self.candidate_sort_combo = ttk.Combobox(strip_top, textvariable=self.candidate_sort_label,
                                                 values=tuple(SORT_LABELS.values()), state="readonly", width=9)
        self.candidate_sort_combo.pack(side="left", padx=(4, 3))
        self.candidate_sort_combo.bind("<<ComboboxSelected>>", self._candidate_sort_chosen)
        self.sort_order_button = ttk.Button(strip_top, text="切换排序方向", command=self._toggle_candidate_sort)
        self.sort_order_button.pack(side="left")
        self.sort_time_button = ttk.Button(strip_top, text="按时间", command=lambda: self._set_candidate_sort("time", False))
        self.sort_time_button.pack(side="left", padx=(4, 0))
        self.compact_timeline_controls = ttk.Frame(strip_top)
        for glyph, explanation, command in (
            ("－", "缩小时间线", lambda: self.zoom_timeline(-1)),
            ("＋", "放大时间线", lambda: self.zoom_timeline(1)),
            ("⌖", "定位播放头", self.center_timeline_on_playhead),
        ):
            button = ttk.Button(self.compact_timeline_controls, text=glyph, width=2, command=command)
            button.pack(side="left", padx=(2, 0))
            describe(button, explanation)
        self.compact_timeline_controls.pack(side="right")
        self.compact_timeline_controls.pack_forget()
        self.judgment_button = ttk.Button(strip_top, text="合并设置", command=self._toggle_judgment_row)
        self.judgment_button.pack(side="right")
        self.merge_checkbox = ttk.Checkbutton(strip_actions, text="合并相近", variable=self.merge_nearby,
                                              command=self._merge_settings_changed)
        self.merge_checkbox.pack(side="left", padx=(12, 2))
        ttk.Label(strip_actions, text="间隔<").pack(side="left")
        self.merge_gap_entry = ttk.Entry(strip_actions, textvariable=self.merge_gap_seconds, width=5)
        self.merge_gap_entry.pack(side="left", padx=(2, 1))
        self.merge_gap_entry.bind("<Return>", self._merge_settings_changed)
        self.merge_gap_entry.bind("<FocusOut>", self._merge_settings_changed)
        ttk.Label(strip_actions, text="秒", style="Muted.TLabel").pack(side="left")
        self.group_member_row = ttk.Frame(strip_toolbar)
        self.group_member_label = ttk.Label(self.group_member_row, text="组内逐条")
        self.group_member_label.pack(side="left")
        self.group_member_var = tk.StringVar()
        self.group_member_combo = ttk.Combobox(self.group_member_row, textvariable=self.group_member_var,
                                               state="readonly", width=23)
        self.group_member_combo.pack(side="left", padx=(4, 6))
        self.group_member_combo.bind("<<ComboboxSelected>>", self._group_member_chosen)
        ttk.Button(self.group_member_row, text="仅此条确认",
                   command=lambda: self._decide_candidate(True, individual=True)).pack(side="left")
        ttk.Button(self.group_member_row, text="仅此条排除/恢复",
                   command=lambda: self._decide_candidate(False, individual=True)).pack(side="left", padx=(5, 0))
        self.candidate_filmstrip = CandidateFilmstrip(
            self.candidate_strip_shell, on_select=self._candidate_selected,
            on_visible=self._schedule_thumbnail_refresh,
            on_activate=self._candidate_activated)
        self.candidate_filmstrip.pack(fill="x")
        detect_scroll = tk.Canvas(detect_tab, width=358, highlightthickness=0,
                                  background="#292929")
        self.detect_scroll = detect_scroll
        detect_bar = ttk.Scrollbar(detect_tab, orient="vertical", command=detect_scroll.yview)
        detect_bar.pack(side="right", fill="y")
        detect_scroll.pack(side="left", fill="both", expand=True)
        detect_scroll.configure(yscrollcommand=detect_bar.set)
        self.detect_settings = ttk.Frame(detect_scroll)
        detect_item = detect_scroll.create_window(0, 0, window=self.detect_settings, anchor="nw")
        self.detect_settings.bind("<Configure>", lambda _e: detect_scroll.configure(
            scrollregion=detect_scroll.bbox("all")))
        detect_scroll.bind("<Configure>", lambda _e: detect_scroll.itemconfigure(
            detect_item, width=detect_scroll.winfo_width()))
        ttk.Label(self.detect_settings, text="自动首尾与同轨精修", style="Section.TLabel").pack(anchor="w")
        ttk.Checkbutton(self.detect_settings, text="识别后自动精修入选轨迹（可取消）",
                        variable=self.refine_after_scan,
                        command=self._schedule_autosave).pack(anchor="w", pady=(3, 0))
        self.refine_timing_button = ttk.Button(self.detect_settings, text="后台精修已入选轨迹",
                                               command=self.refine_timing, state="disabled")
        self.refine_timing_button.pack(fill="x", pady=(4, 0))
        ttk.Label(self.detect_settings, text="旧项目可直接精修；只处理可确认的自动入选项。人工边界、慢放和判断保留，原项目文件不覆盖。",
                  wraplength=340, style="Muted.TLabel").pack(anchor="w", pady=(3, 4))
        ttk.Separator(self.detect_settings).pack(fill="x", pady=(3, 4))
        ttk.Label(self.detect_settings, text="自动接受流星分（相对评分，非概率）").pack(anchor="w", pady=(9, 0))
        ttk.Scale(self.detect_settings, from_=1, to=100, variable=self.sensitivity, orient="horizontal").pack(fill="x")
        ttk.Label(self.detect_settings, text="忽略底部比例 (%)").pack(anchor="w", pady=(9, 0))
        ttk.Scale(self.detect_settings, from_=0, to=45, variable=self.ignore_bottom, orient="horizontal").pack(fill="x")
        ttk.Label(self.detect_settings, text="识别解码方式").pack(anchor="w", pady=(9, 0))
        decode_choices = ttk.Frame(self.detect_settings)
        decode_choices.pack(fill="x")
        for index, (label, value) in enumerate((("自动", "auto"), ("CPU", "cpu"),
                                                ("NVIDIA 显卡", "nvidia"),
                                                ("CPU + 显卡并行", "hybrid"))):
            ttk.Radiobutton(decode_choices, text=label, variable=self.decode_mode,
                            value=value).grid(row=index // 2, column=index % 2, sticky="w")
        ttk.Label(self.detect_settings, text="显卡不可用时自动切回 CPU", style="Muted.TLabel").pack(anchor="w")
        ttk.Label(self.detect_settings, text="车灯／扩散风险仅供复核，调低阈值不会自动入选；人工确认仍可保留。",
                  wraplength=340, style="Muted.TLabel").pack(anchor="w")
        ttk.Separator(self.detect_settings).pack(fill="x", pady=(10, 7))
        ttk.Label(self.detect_settings, text="旧项目地景／车灯复核", style="Section.TLabel").pack(anchor="w")
        ttk.Label(self.detect_settings, textvariable=self.ground_review_summary,
                  wraplength=340, style="Muted.TLabel").pack(anchor="w", pady=(3, 5))
        self.ground_review_button = ttk.Button(self.detect_settings, text="后台复核当前候选",
                                               command=self.review_ground, state="disabled")
        self.ground_review_button.pack(fill="x")
        ground_actions = ttk.Frame(self.detect_settings)
        ground_actions.pack(fill="x", pady=(5, 0))
        self.ground_reject_button = ttk.Button(ground_actions, text="移出风险自动入选",
                                               command=self.reject_auto_ground, state="disabled")
        self.ground_reject_button.pack(side="left", fill="x", expand=True)
        self.ground_undo_button = ttk.Button(ground_actions, text="撤回此次移出",
                                             command=self.undo_auto_ground, state="disabled")
        self.ground_undo_button.pack(side="left", fill="x", expand=True, padx=(5, 0))
        def wheel_detect(event) -> None:
            if event.delta:
                detect_scroll.yview_scroll(-3 if event.delta > 0 else 3, "units")
        def bind_detect_scroll(widget) -> None:
            if widget.winfo_class() not in {"TScale", "Scale"}:
                widget.bind("<MouseWheel>", wheel_detect, add="+")
            for child in widget.winfo_children():
                bind_detect_scroll(child)
        bind_detect_scroll(detect_tab)
        self.sensitivity.trace_add("write", lambda *_: self._schedule_autosave())
        self.sensitivity.trace_add("write", lambda *_: self._schedule_rescore())
        self.ignore_bottom.trace_add("write", lambda *_: self._schedule_autosave())
        self.decode_mode.trace_add("write", lambda *_: self._schedule_autosave())
        export_scroll = tk.Canvas(export_tab, width=358, highlightthickness=0,
                                  background="#292929")
        self.export_scroll = export_scroll
        export_bar = ttk.Scrollbar(export_tab, orient="vertical", command=export_scroll.yview)
        export_bar.pack(side="right", fill="y")
        export_scroll.pack(side="left", fill="both", expand=True)
        export_scroll.configure(yscrollcommand=export_bar.set)
        side = ttk.Frame(export_scroll, padding=10)
        export_item = export_scroll.create_window(0, 0, window=side, anchor="nw")
        side.bind("<Configure>", lambda _e: export_scroll.configure(scrollregion=export_scroll.bbox("all")))
        export_scroll.bind("<Configure>", lambda _e: export_scroll.itemconfigure(
            export_item, width=export_scroll.winfo_width()))
        ttk.Label(side, text="输出位置", style="Section.TLabel").pack(anchor="w")
        output_actions = ttk.Frame(side)
        output_actions.pack(fill="x", pady=(3, 0))
        self.output_dir_entry = ttk.Entry(output_actions, textvariable=self.output_dir, width=12)
        self.output_dir_entry.pack(side="left", fill="x", expand=True)
        ttk.Button(output_actions, text="选择…", width=6, command=self.choose_output).pack(side="left", padx=(4, 0))
        self.open_result = ttk.Button(output_actions, text="打开结果", command=self.open_output, state="disabled")
        self.open_result.pack(side="left", padx=(4, 0))
        ttk.Separator(side).pack(fill="x", pady=(8, 5))
        ttk.Label(side, textvariable=self.export_merge_hint, style="Section.TLabel",
                  wraplength=330).pack(anchor="w")
        ttk.Label(side, textvariable=self.export_merge_effect,
                  style="Muted.TLabel", wraplength=330).pack(anchor="w", pady=(2, 0))

        ttk.Separator(side).pack(fill="x", pady=(8, 5))
        self.export_section = ttk.Frame(side)
        self.export_section.pack(fill="x")
        ttk.Label(self.export_section, text="整段变速 · 无声", style="Section.TLabel").pack(anchor="w")
        ttk.Label(self.export_section, text="使用时间线倍速与每端过渡；片段前／后保留不参与。",
                  style="Muted.TLabel", wraplength=330).pack(anchor="w", pady=(2, 4))
        self.export_button = ttk.Button(self.export_section, text="导出整段变速视频",
                                        command=self.export_curved, state="disabled")
        self.export_button.pack(fill="x")

        ttk.Separator(side).pack(fill="x", pady=(8, 5))
        self.clips_section = ttk.Frame(side)
        self.clips_section.pack(fill="x")
        ttk.Label(self.clips_section, text="片段／合集 · 原速、保留原声",
                  style="Section.TLabel").pack(anchor="w")
        ttk.Label(self.clips_section, text="只提取入选与手动流星；前后保留仅用于片段。",
                  style="Muted.TLabel", wraplength=330).pack(anchor="w", pady=(2, 4))
        padding_row = ttk.Frame(self.clips_section)
        padding_row.pack(fill="x")
        before_field = ttk.Frame(padding_row)
        before_field.pack(side="left", fill="x", expand=True, padx=(0, 5))
        ttk.Label(before_field, text="片段前保留（秒）").pack(anchor="w")
        self.before_entry = ttk.Entry(before_field, textvariable=self.before_seconds, width=11)
        self.before_entry.pack(fill="x", pady=(2, 0))
        after_field = ttk.Frame(padding_row)
        after_field.pack(side="left", fill="x", expand=True, padx=(5, 0))
        ttk.Label(after_field, text="片段后保留（秒）").pack(anchor="w")
        self.after_entry = ttk.Entry(after_field, textvariable=self.after_seconds, width=11)
        self.after_entry.pack(fill="x", pady=(2, 0))
        ttk.Label(self.clips_section, textvariable=self.clip_count, style="Muted.TLabel").pack(anchor="w", pady=(5, 3))
        clip_actions = ttk.Frame(self.clips_section)
        clip_actions.pack(fill="x")
        self.clips_button = ttk.Button(clip_actions, text="导出独立片段", command=self.export_clips, state="disabled")
        self.clips_button.pack(side="left", fill="x", expand=True, padx=(0, 3))
        self.collection_button = ttk.Button(clip_actions, text="导出流星合集", command=self.export_collection,
                                            state="disabled")
        self.collection_button.pack(side="left", fill="x", expand=True, padx=(3, 0))
        self.before_seconds.trace_add("write", lambda *_: self._schedule_autosave())
        self.after_seconds.trace_add("write", lambda *_: self._schedule_autosave())
        for setting in (self.before_seconds, self.after_seconds):
            setting.trace_add("write", lambda *_: (self._refresh_clip_count(), self._schedule_autosave()))
        def scroll_side(event) -> str:
            side_scroll.yview_scroll(-3 if event.delta > 0 else 3, "units")
            return "break"
        def bind_scroll(widget) -> None:
            if not isinstance(widget, (ttk.Entry, ttk.Spinbox, ttk.Scale)):
                widget.bind("<MouseWheel>", scroll_side, add=True)
            for child in widget.winfo_children():
                bind_scroll(child)
        bind_scroll(interval_tab)
        def scroll_export(event) -> str:
            if event.delta:
                export_scroll.yview_scroll(-3 if event.delta > 0 else 3, "units")
            return "break"
        def bind_export_scroll(widget) -> None:
            if not isinstance(widget, (ttk.Entry, ttk.Spinbox, ttk.Scale)):
                widget.bind("<MouseWheel>", scroll_export, add=True)
            for child in widget.winfo_children():
                bind_export_scroll(child)
        bind_export_scroll(export_tab)
        self.side_scroll = side_scroll
        bottom = ttk.Frame(root)
        bottom.pack(fill="x", pady=(5, 0))
        ttk.Label(bottom, textvariable=self.status).pack(side="left", fill="x", expand=True)
        self.cancel_button = ttk.Button(bottom, text="取消操作", width=0,
                                        command=self.cancel_operation, state="disabled")
        self.progress = ttk.Progressbar(bottom, length=220, mode="determinate")
        self.progress.pack(side="right")
        # Tk packs in order: reserve footer space before the expanding body.
        for widget in (body, bottom):
            widget.pack_forget()
        bottom.pack(side="bottom", fill="x", pady=(5, 0))
        body.pack(side="top", fill="both", expand=True)

    def _update_source_summary(self) -> None:
        path = self.video_path.get().strip().strip('"')
        name = Path(path).name if path else "尚未导入视频"
        name = name if len(name) <= 18 else name[:15] + "…"
        if self.info is not None:
            name += f" · {self.info.height}p"
        self.source_summary.set(name)

    def choose_video(self) -> None:
        filename = filedialog.askopenfilename(parent=self, filetypes=[("视频文件", "*.mp4 *.mov *.m4v *.avi *.mkv"), ("所有文件", "*.*")])
        if filename:
            self.video_path.set(filename)
            self.open_path()

    def open_path(self) -> bool:
        if self.busy:
            self.status.set("请先取消当前任务，再切换视频")
            return False
        try:
            path = Path(self.video_path.get().strip().strip('"')).expanduser()
            if not path.is_file() or path.suffix.lower() not in VIDEO_SUFFIXES:
                raise ValueError("请选择 MP4、MOV、M4V、AVI 或 MKV 视频")
            info = probe_video(path)
        except Exception as exc:
            show_copyable_error(self.title(), str(exc), parent=self)
            return False
        self._stop_playback(close=True)
        if self._same_screen_preview_window is not None and self._same_screen_preview_window.winfo_exists():
            self._same_screen_preview_window.destroy()
        self.video_path.set(str(path))
        self.source_path = path.resolve()
        self.info = info
        self.playback = PreviewPlayback(self.source_path, info)
        self.intervals = [VideoInterval(0, info.frames, "nonmeteor", 8.0)]
        self._sync_global_peak()
        self._refresh_preview_time_mapping()
        self.candidates = []
        self.same_screen_indices = []
        self.same_screen_base_index = None
        self.same_screen_fingerprints = {}
        self._same_screen_time_loading = True
        self.same_screen_onset_min_seconds.set("0")
        self.same_screen_onset_max_seconds.set("1.2")
        self._same_screen_time_loading = False
        self.same_screen_source_bounds = None
        self._same_screen_cache_key = None
        self._same_screen_layer_cache = {}
        self.visible_candidate_indices = []
        self.scan_cache_key = None
        self.scan_events = []
        self.timing_refine_version = None
        self.selected_candidate_index = None
        self.candidate_sort_key = "recommend"
        self.candidate_sort_desc = True
        self.candidate_sort_label.set(SORT_LABELS["recommend"])
        self.sort_order_button.configure(text="切换排序方向")
        self.manual_ranges = []
        self.thumbnail_images.clear()
        self.thumbnail_requested.clear()
        self.thumbnail_generation += 1
        self.candidate_filmstrip.clear_thumbnails()
        self.candidate_filmstrip.set_items([], selected_index=None)
        self._set_filmstrip_cards_visible(False)
        self.view = None
        self.current_frame = 0
        self.seek_scale.configure(to=max(1, info.frames - 1))
        self.source_details.set(f"{path.name}   ·   {info.width}×{info.height}   ·   {info.fps:g} fps   ·   {info.duration:.2f} 秒")
        self._update_source_summary()
        self.path_entry.icursor("end")
        self.path_entry.xview_moveto(1.0)
        self.output_dir.set(str(path.parent / "MeteorStudio_Output"))
        self.empty.pack_forget()
        if not self.import_video_button.winfo_manager():
            self.import_video_button.pack(side="left", padx=(6, 0))
        if not self.actions_bar.winfo_manager():
            self.actions_bar.pack(side="left", padx=(12, 0))
        if not self.side_shell.winfo_manager():
            self.side_shell.pack(side="right", fill="y", padx=(10, 0), before=self.main_panel)
        self.viewer.pack(fill="both", expand=True)
        self.scan_button.configure(state="normal")
        self.add_button.configure(state="normal")
        self.export_button.configure(state="normal")
        self._select_interval(0)
        self.seek(0)
        self.status.set("已载入视频，可预览并手动标记；自动识别是可选步骤。")
        self._schedule_autosave()
        return True

    def _request_frame(self, frame: int) -> None:
        if self.info is None:
            return
        self.canvas.delete("meteor_locator")
        if time.monotonic() >= self._decision_notice_until:
            self.status.set(f"正在定位原片第 {frame} 帧…")
        self._preview_overlay("正在定位画面…")
        if self.preview_pending:
            self.queued_frame = frame
            return
        self.preview_sequence += 1
        sequence = self.preview_sequence
        self.preview_pending = True
        path = str(self.source_path)

        def decode() -> None:
            capture = cv2.VideoCapture(path)
            try:
                if self.queued_frame is not None and self.queued_frame != frame:
                    raise RuntimeError("该定帧请求已被新的跳转取代")
                if not capture.isOpened() or not capture.set(cv2.CAP_PROP_POS_FRAMES, frame):
                    raise ValueError(f"无法定位第 {frame} 帧")
                ok, image = capture.read()
                if not ok:
                    raise ValueError(f"无法读取第 {frame} 帧")
                scale = min(1.0, 1280 / max(image.shape[1], image.shape[0]))
                if scale < 1:
                    image = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)), interpolation=cv2.INTER_AREA)
                self.messages.put(("frame", sequence, frame, path, image))
            except Exception as exc:
                self.messages.put(("frame_error", sequence, frame, path, str(exc)))
            finally:
                capture.release()
        self.preview_pool.submit(decode)

    @staticmethod
    def _timecode(seconds: float) -> str:
        centiseconds = max(0, round(seconds * 100))
        whole, fraction = divmod(centiseconds, 100)
        hours, remainder = divmod(whole, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{fraction:02d}"

    @staticmethod
    def _preview_timecode(seconds: float) -> str:
        full = VideoIntervalWindow._timecode(seconds)
        return full[3:] if full.startswith("00:") else full

    def _refresh_preview_time_mapping(self) -> None:
        if self.info is None or not self.intervals:
            self.rendered_positions = None
            self.effective_intervals = []
            self.effective_to_base = []
        else:
            try:
                transition = self._transition_value()
                self.effective_intervals, self.effective_to_base = self._effective_interval_view()
                self.rendered_positions = source_positions(self.effective_intervals, self.info.frames,
                                                           self.info.fps, transition)
            except (ValueError, TypeError):
                return
        self.rendered_output_index = None
        self.playback_reached_end = False
        self._update_preview_time_labels()

    def _update_preview_time_labels(self) -> None:
        info = self.info
        if info is None:
            return
        fps = info.fps
        source_total = info.frames / fps
        positions = self.rendered_positions
        rendered_total = len(positions) / fps if positions is not None else source_total
        if self.playback_reached_end:
            source_now = source_total
            rendered_now = rendered_total
        else:
            source_now = self.current_frame / fps
            if positions is None or not len(positions):
                rendered_now = source_now
            elif self.play_mode.get() == "rendered" and self.rendered_output_index is not None:
                rendered_now = self.rendered_output_index / fps
            else:
                rendered_now = min(len(positions), int(np.searchsorted(
                    positions, self.current_frame, side="left"))) / fps
        def compact_time(seconds: float) -> str:
            centiseconds = max(0, round(seconds * 100))
            whole, fraction = divmod(centiseconds, 100)
            minutes, second = divmod(whole, 60)
            if minutes >= 60:
                hour, minutes = divmod(minutes, 60)
                return f"{hour}:{minutes:02d}:{second:02d}.{fraction:02d}"
            return f"{minutes}:{second:02d}.{fraction:02d}"
        self.source_time_label.set(f"原片 {compact_time(source_now)}/{compact_time(source_total)}")
        self.rendered_time_label.set(f"成片 {compact_time(rendered_now)}/{compact_time(rendered_total)}")
        self.source_time_widget.configure(style="Section.TLabel" if self.play_mode.get() == "source" else "Muted.TLabel")
        self.rendered_time_widget.configure(style="Section.TLabel" if self.play_mode.get() == "rendered" else "Muted.TLabel")
        self._queue_time_layout()
        self._draw_preview_time_overlay()

    def _queue_time_layout(self) -> None:
        if self._time_layout_after is None:
            self._time_layout_after = self.after_idle(self._apply_time_layout)

    def _apply_time_layout(self) -> None:
        self._time_layout_after = None
        if self.winfo_exists():
            self._layout_preview_time_row()
            self._draw_preview_time_overlay()

    def _draw_preview_time_overlay(self) -> None:
        if not hasattr(self, "canvas") or not self.canvas.winfo_exists():
            return
        self.canvas.delete("time_overlay")
        if self.info is None or self.winfo_width() > 1280:
            return
        font = tkfont.nametofont("TkDefaultFont")
        source, rendered = self.source_time_label.get(), self.rendered_time_label.get()
        width = max(font.measure(source), font.measure(rendered))
        line_height = font.metrics("linespace")
        first_y, second_y = 12, 15 + line_height
        self.canvas.create_rectangle(8, 8, width + 23, second_y + line_height + 5,
                                     fill="#111820", outline="",
                                     tags=("time_overlay", "time_overlay_bg"))
        self.canvas.create_text(15, first_y, anchor="nw", text=source, fill="#ffffff",
                                font=font, tags=("time_overlay", "time_overlay_text"))
        self.canvas.create_text(15, second_y, anchor="nw", text=rendered, fill="#cbd2db",
                                font=font, tags=("time_overlay", "time_overlay_text"))
        self.canvas.tag_raise("time_overlay")

    def _set_playhead(self, frame: int, request_still: bool, output_index: int | None = None) -> None:
        if self.info is None:
            return
        self.current_frame = max(0, min(self.info.frames - 1, int(frame)))
        self.rendered_output_index = output_index
        self.playback_reached_end = False
        self._update_preview_time_labels()
        self.seek_seconds.set(f"{self.current_frame / self.info.fps:.3f}")
        self.playhead_label.set(f"播放头 {self.current_frame / self.info.fps:.3f}s")
        self.seek_scale.set(self.current_frame)
        view_changed = False
        if request_still:
            self._request_frame(self.current_frame)
        elif self.view and not self.view[0] <= self.current_frame < self.view[1]:
            span = self.view[1] - self.view[0]
            start = max(0, min(self.info.frames - span, self.current_frame - round(span * .25)))
            self.view = start, start + span
            view_changed = True
        if view_changed:
            self._draw_timeline()
        else:
            self._update_timeline_playhead()

    def seek(self, frame: int) -> None:
        if self.info is None:
            return
        frame = max(0, min(self.info.frames - 1, int(frame)))
        if self.playback_bounded and self.preview_candidate_index is not None:
            candidate = self.candidates[self.preview_candidate_index]
            if not int(candidate["frame"]) <= frame <= int(candidate.get("last_frame", candidate["frame"])):
                self.preview_candidate_index = None
        if self.playback is not None:
            self.playback.seek(frame)
            if self.playing:
                self._mark_playback_loading()
        self._set_playhead(frame, request_still=not self.playing)

    def _seek_scale_changed(self, value: str) -> None:
        if self.info is None:
            return
        frame = round(float(value))
        if frame != self.current_frame:
            self.seek(frame)

    def seek_to_seconds(self) -> None:
        if self.info is None:
            return
        try:
            self.seek(round(float(self.seek_seconds.get()) * self.info.fps))
        except ValueError:
            self.status.set("请输入有效的跳转秒数")

    def toggle_play(self) -> None:
        if self.info is None or self.playback is None:
            return
        if self.busy:
            self.status.set("请等待当前扫描或导出完成，再播放预览")
            return
        if self.playing:
            self._stop_playback()
        else:
            try:
                transition = self._transition_value()
                self.playback_bounded = False
                self.preview_candidate_index = None
                self.preview_temporary_intervals = None
                self.preview_stop_source_frame = None
                self.preview_sequence += 1
                self.preview_pending = False
                self.queued_frame = None
                self.playback.play(self.play_mode.get(), self.current_frame,
                                   [VideoInterval(**asdict(item)) for item in self.effective_intervals],
                                   transition)
                self.playing = True
                self.playback_reached_end = False
                self._update_preview_time_labels()
                self.thumbnail_generation += 1
                self.thumbnail_requested = set(self.thumbnail_images)
                self._mark_playback_loading()
            except Exception as exc:
                self.status.set(f"无法开始预览：{exc}")
        self._refresh_play_button()

    def _refresh_play_button(self) -> None:
        self.play_button.configure(text="正在载入" if self.playing and self.playback_loading else
                                   "暂停" if self.playing else "播放")

    def _space_toggle_play(self, event):
        focus = self.focus_get()
        if (event.state & 0x000c) or (focus is not None and
                                      focus.winfo_class() not in ("Canvas", "TFrame", "Frame",
                                                                  "TLabel", "Label", "Toplevel")):
            return None
        self.toggle_play()
        return "break"

    def _mark_playback_loading(self) -> None:
        self.playback_loading = True
        self.playback_started = time.monotonic()
        self.playback_wait_seconds = -1
        self.status.set("正在定位并解码预览画面；再次点击可暂停")
        self._preview_overlay("正在载入预览…")
        self._refresh_play_button()

    def _stop_playback(self, close: bool = False) -> None:
        self.playing = False
        self.playback_loading = False
        self._preview_overlay(None)
        self.playback_bounded = False
        self.preview_candidate_index = None
        self.preview_temporary_intervals = None
        self.preview_stop_source_frame = None
        if self.playback is not None:
            if close:
                self.playback.close()
                self.playback = None
            else:
                self.playback.pause()
                self.status.set("已暂停预览；可从当前原片位置继续播放")
                self._schedule_thumbnail_refresh()
        self._draw_locator()
        self._refresh_play_button()

    def _change_play_mode(self) -> None:
        self.rendered_output_index = None
        self.playback_reached_end = False
        if self.playback is not None and self.playing:
            try:
                active_intervals = self.preview_temporary_intervals or self.effective_intervals
                self.playback.play(self.play_mode.get(), self.current_frame,
                                   [VideoInterval(**asdict(item)) for item in active_intervals],
                                   self._transition_value(),
                                   stop_source_frame=self.preview_stop_source_frame
                                   if self.playback_bounded else None)
                self._mark_playback_loading()
            except Exception as exc:
                self.play_mode.set(self.playback.mode)
                self.status.set(f"无法切换预览模式：{exc}")
        self._refresh_play_button()
        self._update_preview_time_labels()

    def _refresh_playback_mapping(self) -> None:
        if self.info is None:
            return
        try:
            transition = self._transition_value()
        except ValueError:
            return
        self._refresh_preview_time_mapping()
        if self.playback is not None:
            active_intervals = self.preview_temporary_intervals or self.effective_intervals
            self.playback.update_mapping([VideoInterval(**asdict(item)) for item in active_intervals], transition)

    def open_speed_settings(self) -> None:
        if self.info is None:
            self.status.set("请先选择视频")
            return
        candidate_index = self.selected_candidate_index
        if candidate_index is not None and 0 <= candidate_index < len(self.candidates):
            candidate = self.candidates[candidate_index]
            if (not candidate_is_retained(candidate, manual_candidate_spans(self.manual_ranges)) and
                int(candidate["frame"]) <= self.current_frame <= int(candidate.get("last_frame", candidate["frame"]))):
                self.status.set("这条候选尚未确认；先确认流星，或在时间轴选中空档再调速度")
                return
        target = next((i for i, item in enumerate(self.intervals)
                       if item.start <= self.current_frame < item.end), None)
        if target is None:
            self.status.set("请在时间轴选择要调速的区间")
            return
        self._select_interval(target)
        if not self.side_shell.winfo_manager():
            self.toggle_side_panel()
        self.side_tabs.select(self.interval_tab)
        item = self.intervals[target]
        self.status.set("已定位当前流星：可设置单颗慢放" if item.kind == "meteor" else
                        "已定位当前空档：右栏可调本段倍速；时间线旁可调全局倍速与每端过渡")

    def _show_frame(self) -> None:
        if self.preview_array is None or not self.canvas.winfo_exists():
            return
        image = self.preview_array
        width = max(1, self.canvas.winfo_width())
        height = max(1, self.canvas.winfo_height())
        scale = min(width / image.shape[1], height / image.shape[0])
        display = cv2.resize(image, (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        self.preview_display_rect = ((width - display.shape[1]) / 2, (height - display.shape[0]) / 2,
                                     display.shape[1], display.shape[0])
        self.preview_photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(display, cv2.COLOR_BGR2RGB)), master=self.canvas)
        self.canvas.delete("frame")
        self.canvas.create_image(width / 2, height / 2, image=self.preview_photo, tags="frame")
        self._draw_locator()
        self.canvas.tag_raise("frame_loading")
        self._draw_preview_time_overlay()

    def toggle_locator(self) -> None:
        self.locator_visible = not self.locator_visible
        self.locator_button.configure(text="隐藏定位框" if self.locator_visible else "显示定位框")
        self._draw_locator()

    def _candidate_key(self, event) -> None:
        key = self._shortcut_key(event)
        if key not in ("p", "x", "h") or self._candidate_shortcut_modified(event):
            return
        focus = self.focus_get()
        if focus is not None and focus.winfo_class() in {"Entry", "TEntry", "Spinbox", "TSpinbox",
                                                           "Text", "TCombobox"}:
            return
        if key in self._hotkeys_down:
            return
        self._hotkeys_down.add(key)
        if key == "h":
            self.toggle_locator()
        elif not self.busy and self.candidate_filmstrip.get_selection() is not None:
            self._decide_candidate(key == "p")

    def _candidate_shortcut_modified(self, event) -> bool:
        if event.state & 0x0004:  # Control
            return True
        if os.name == "nt":
            # Tk on Windows reports Num Lock as state bit 0x0008. Treating it
            # as Alt silently disables P/X/H on keyboards with Num Lock on.
            # Read the real Alt/Ctrl key state for this window's GUI thread.
            get_key_state = self._user32_ime.GetKeyState
            return bool((get_key_state(0x12) | get_key_state(0x11)) & 0x8000)
        return bool(event.state & (0x0008 | 0x0080))

    def _setup_shortcut_ime(self) -> None:
        if os.name != "nt":
            return
        import ctypes
        self._imm32 = ctypes.WinDLL("imm32", use_last_error=True)
        self._imm32.ImmAssociateContext.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
        self._imm32.ImmAssociateContext.restype = ctypes.c_void_p
        self._user32_ime = ctypes.WinDLL("user32", use_last_error=True)
        self._user32_ime.GetParent.argtypes = (ctypes.c_void_p,)
        self._user32_ime.GetParent.restype = ctypes.c_void_p
        self._user32_ime.GetKeyState.argtypes = (ctypes.c_int,)
        self._user32_ime.GetKeyState.restype = ctypes.c_short
        self._shortcut_ime_after = None
        # Tk's keyboard focus is the toplevel client HWND. Windows also keeps
        # the IME context on its native wrapper HWND, not on the Canvas HWND.
        # The Toplevel bindtag receives descendant focus changes as well.
        self.bind("<FocusIn>", self._shortcut_ime_focus_change, add="+")
        self.bind("<FocusOut>", self._shortcut_ime_focus_change, add="+")
        self._shortcut_ime_focus_change()

    def _shortcut_ime_focus_change(self, _event=None) -> None:
        if self._shortcut_ime_after is not None:
            self.after_cancel(self._shortcut_ime_after)
        self._shortcut_ime_after = self.after_idle(self._sync_shortcut_ime)

    def _sync_shortcut_ime(self) -> None:
        self._shortcut_ime_after = None
        try:
            focus = self.focus_displayof()
        except KeyError:
            # The native combobox popdown has a Tcl path without a Tkinter wrapper.
            focus = None
        text_classes = {"Entry", "TEntry", "Spinbox", "TSpinbox", "Text", "TCombobox"}
        if focus is None or focus.winfo_toplevel() is not self or focus.winfo_class() in text_classes:
            self._restore_shortcut_ime()
            return
        client = int(self.winfo_id())
        wrapper = int(self._user32_ime.GetParent(client) or 0)
        for hwnd in (client, wrapper):
            if not hwnd or hwnd in self._shortcut_ime_contexts:
                continue
            previous = self._imm32.ImmAssociateContext(hwnd, None)
            if previous:
                self._shortcut_ime_contexts[hwnd] = int(previous)

    def _restore_shortcut_ime(self) -> None:
        if os.name != "nt" or not hasattr(self, "_imm32"):
            return
        for hwnd, previous in list(self._shortcut_ime_contexts.items()):
            self._imm32.ImmAssociateContext(hwnd, previous)
        self._shortcut_ime_contexts.clear()

    def _candidate_key_release(self, event) -> None:
        key = self._shortcut_key(event)
        if key not in ("p", "x", "h"):
            return
        previous = self._hotkey_release_after.pop(key, None)
        if previous is not None:
            self.after_cancel(previous)
        # Windows auto-repeat sends synthetic release/press pairs. A short
        # release grace period keeps one physical hold to one decision.
        self._hotkey_release_after[key] = self.after(50, lambda k=key: self._release_candidate_key(k))

    def _release_candidate_key(self, key: str) -> None:
        self._hotkey_release_after.pop(key, None)
        self._hotkeys_down.discard(key)

    def _clear_candidate_keys(self, _event=None) -> None:
        for after_id in self._hotkey_release_after.values():
            self.after_cancel(after_id)
        self._hotkey_release_after.clear()
        self._hotkeys_down.clear()

    @staticmethod
    def _shortcut_key(event) -> str:
        key = str(event.keysym).lower()
        if key not in ("p", "x", "h") and os.name == "nt":
            # Windows IMEs may report an unhelpful keysym while still passing
            # the physical letter virtual-key code to this Tk window.
            key = {80: "p", 88: "x", 72: "h"}.get(int(event.keycode) & 0xff, key)
        return key

    def _draw_locator(self) -> None:
        self.canvas.delete("meteor_locator")
        if not self.locator_visible or self.info is None or self.preview_display_rect is None:
            return
        index = self.preview_candidate_index if self.playback_bounded else self.selected_candidate_index
        if index is None or not 0 <= index < len(self.candidates) or (self.playing and not self.playback_bounded):
            return
        members = getattr(self, "trajectory_members_by_index", {}).get(index)
        if not members:
            members = self._group_members(index) if self.playback_bounded else (index,)
        if not members:
            members = (index,)
        active = [member for member in members
                  if int(self.candidates[member]["frame"]) <= self.current_frame <
                  int(self.candidates[member].get("last_frame", self.candidates[member]["frame"])) + 1]
        if not active and self.playback_bounded:
            active = [min(members, key=lambda member: abs(
                int(self.candidates[member]["frame"]) - self.current_frame))]
        if not active:
            return
        coordinates = []
        for member in active:
            for line in self.candidates[member].get("lines") or []:
                if len(line) < 4:
                    continue
                try:
                    values = [float(value) for value in line[:4]]
                except (TypeError, ValueError):
                    continue
                if all(math.isfinite(value) and 0 <= value <= 1 for value in values):
                    coordinates.extend(((values[0], values[1]), (values[2], values[3])))
        if not coordinates:
            return
        x0, y0, width, height = self.preview_display_rect
        xs = [x0 + x * width for x, _ in coordinates]
        ys = [y0 + y * height for _, y in coordinates]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        half_w = max(18, (max(xs) - min(xs)) / 2 + 12)
        half_h = max(18, (max(ys) - min(ys)) / 2 + 12)
        left, right = max(x0 + 1, cx - half_w), min(x0 + width - 1, cx + half_w)
        top, bottom = max(y0 + 1, cy - half_h), min(y0 + height - 1, cy + half_h)
        if right - left < 10 or bottom - top < 10:
            return
        corner = min(13, (right - left) / 3, (bottom - top) / 3)
        color = "#ffc857" if any(
            int(self.candidates[member]["frame"]) <= self.current_frame <
            int(self.candidates[member].get("last_frame", self.candidates[member]["frame"])) + 1
            for member in active) else "#89b2b6"
        segments = ((left, top, left + corner, top), (left, top, left, top + corner),
                    (right, top, right - corner, top), (right, top, right, top + corner),
                    (left, bottom, left + corner, bottom), (left, bottom, left, bottom - corner),
                    (right, bottom, right - corner, bottom), (right, bottom, right, bottom - corner))
        for segment in segments:
            self.canvas.create_line(*segment, fill="#071017", width=5, tags="meteor_locator")
            self.canvas.create_line(*segment, fill=color, width=2, tags="meteor_locator")

    def _preview_overlay(self, text: str | None) -> None:
        self.canvas.delete("frame_loading")
        if not text:
            return
        x, y = self.canvas.winfo_width() / 2, self.canvas.winfo_height() / 2
        self.canvas.create_rectangle(x - 90, y - 19, x + 90, y + 19,
                                     fill="#071017", outline="#67e8f9",
                                     tags="frame_loading")
        self.canvas.create_text(x, y, text=text, fill="#ffffff", tags="frame_loading")

    def _select_interval(self, index: int | None, preserve_candidate: bool = False) -> None:
        self.selected = index if index is not None and 0 <= index < len(self.intervals) else None
        if not preserve_candidate and hasattr(self, "candidate_filmstrip"):
            self._sync_candidate_to_interval()
        is_meteor = self.selected is not None and self.info is not None and self.intervals[self.selected].kind == "meteor"
        if is_meteor:
            self.speed_panel.pack_forget()
            self.meteor_speed_panel.pack(fill="x")
            self.remove_meteor_button.pack(fill="x", pady=(9, 4))
        elif self.selected is not None:
            self.meteor_speed_panel.pack_forget()
            self.remove_meteor_button.pack_forget()
            self.speed_panel.pack(fill="x")
        else:
            self.meteor_speed_panel.pack_forget()
            self.remove_meteor_button.pack_forget()
            self.speed_panel.pack_forget()
        if self.selected is None or self.info is None:
            self.selected_label.set("选择时间轴上的区间")
            self.interval_context.set("选择区间查看完整时间范围")
            self.start_seconds.set("")
            self.end_seconds.set("")
            for widget in (self.start_entry, self.end_entry, self.apply_times_button):
                widget.configure(state="disabled")
            self.peak_label.set("非流星最高倍速")
            self.peak_widget.configure(state="disabled")
            self.duration_hint.set("选择区间查看原片与导出时长")
        else:
            for widget in (self.start_entry, self.end_entry, self.apply_times_button):
                widget.configure(state="normal")
            item = self.intervals[self.selected]
            name = "流星" if item.kind == "meteor" else "非流星"
            self.selected_label.set(f"{name}区间 {self.selected + 1}/{len(self.intervals)}")
            start_time = item.start / self.info.fps
            end_time = item.end / self.info.fps
            if item.kind == "meteor":
                context = f"流星开始 {start_time:.2f}s → 流星结束 {end_time:.2f}s（此颗恒定 {item.peak:g}×）"
            elif len(self.intervals) == 1:
                context = f"片头 {start_time:.2f}s → 片尾 {end_time:.2f}s（完整非流星段）"
            elif self.selected == 0:
                context = f"片头 {start_time:.2f}s → 首颗流星开始 {end_time:.2f}s（完整空档）"
            elif self.selected == len(self.intervals) - 1:
                context = f"末颗流星结束 {start_time:.2f}s → 片尾 {end_time:.2f}s（完整空档）"
            else:
                context = f"上一段流星结束 {start_time:.2f}s → 下一段流星开始 {end_time:.2f}s（完整空档）"
            self.interval_context.set(context)
            self.start_seconds.set(f"{item.start / self.info.fps:.3f}")
            self.end_seconds.set(f"{item.end / self.info.fps:.3f}")
            if item.kind == "meteor":
                item.peak = min(1.0, max(0.25, item.peak))
                self.meteor_speed.set(f"{item.peak:g}")
            self.peak.set(f"{item.peak:g}")
            self.peak_label.set("流星固定原速" if item.kind == "meteor" else "非流星最高倍速")
            self.peak_widget.configure(state="disabled" if item.kind == "meteor" else "normal")
            if is_meteor:
                span_seconds = (item.end - item.start) / self.info.fps
                output_seconds = interval_output_frames(item, self.info.fps, 0) / self.info.fps
                self.meteor_duration_hint.set(
                    f"原片 {span_seconds:.2f} 秒 → 整段导出约 {output_seconds:.2f} 秒（{item.peak:g}×）")
        self._draw_timeline()
        self._draw_curve()

    def _update_compact_layout(self, event=None) -> None:
        if event is not None and event.widget is not self:
            return
        compact = self.winfo_height() <= 710
        narrow = self.winfo_width() <= 1280
        if narrow:
            for widget in (self.seek_label, self.seek_seconds_entry, self.seek_button):
                widget.pack_forget()
            if not self.small_seek_controls.winfo_manager():
                self.small_seek_controls.pack(side="right")
        else:
            self.small_seek_controls.pack_forget()
            if not self.seek_label.winfo_manager():
                self.seek_label.pack(side="left", padx=(5, 2), after=self.next_frame_button)
                self.seek_seconds_entry.pack(side="left", after=self.seek_label)
                self.seek_button.pack(side="left", padx=(3, 0), after=self.seek_seconds_entry)
        if (self.winfo_height() <= 800 or narrow) and self.candidate_strip_shell.winfo_manager():
            self.candidate_strip_shell.pack_forget()
        if self.winfo_width() <= 1280:
            self.source_summary_widget.pack_forget()
            if not self.side_source_summary_widget.winfo_manager():
                self.side_source_summary_widget.pack(fill="x", padx=8, pady=(1, 3), before=self.side_tabs)
        else:
            self.side_source_summary_widget.pack_forget()
            if not self.source_summary_widget.winfo_manager():
                self.source_summary_widget.pack(side="left", before=self.actions_bar)
        if self.winfo_width() <= 1100:
            if not self.side_candidate_button.winfo_manager():
                self.side_candidate_button.pack(anchor="w", pady=(0, 4), after=self.candidate_status_widget)
        else:
            self.side_candidate_button.pack_forget()
        for button in (self.locator_button, self.side_toggle_button):
            if narrow:
                button.pack_forget()
            elif not button.winfo_manager():
                button.pack(side="left", padx=(4, 0))
        if self.winfo_width() <= 1100:
            self.candidate_nav_button.pack_forget()
        elif not self.candidate_nav_button.winfo_manager():
            self.candidate_nav_button.pack(side="left", before=self.scan_button)
        self._queue_time_layout()
        if not self._path_user_expanded:
            self.source_row.pack_forget()
            self.source_details_widget.pack_forget()
        elif not self.source_row.winfo_manager():
            self.source_row.pack(fill="x", before=self.body_panel)
            self.source_details_widget.pack(fill="x", before=self.body_panel)
        if compact and not self._judgment_expanded:
            self.strip_actions.pack_forget()
            self.judgment_button.pack(side="right")
        elif not self.strip_actions.winfo_manager():
            self.strip_actions.pack(fill="x", pady=(2, 0))
        if not compact:
            self.judgment_button.pack_forget()
        if compact == self._compact_layout:
            return
        self._compact_layout = compact
        if compact:
            self.candidate_count_label.configure(textvariable=self.compact_candidate_count)
            self.filter_caption.pack_forget()
            self.sort_caption.pack_forget()
            self.sort_time_button.pack_forget()
            self.candidate_filter_combo.configure(width=7)
            self.candidate_sort_combo.configure(width=7)
        else:
            self.candidate_count_label.configure(textvariable=self.candidate_count)
            self.filter_caption.pack(side="left", before=self.candidate_filter_combo)
            self.sort_caption.pack(side="left", before=self.candidate_sort_combo)
            self.sort_time_button.pack(side="left", padx=(4, 0), after=self.sort_order_button)
            self.candidate_filter_combo.configure(width=9)
            self.candidate_sort_combo.configure(width=9)
        # A single compact track leaves room for the preview at minimum size.
        self.timeline.configure(height=32)
        self.candidate_filmstrip.set_compact(compact)

    def _toggle_path_row(self) -> None:
        self._path_user_expanded = not self._path_user_expanded
        self._update_compact_layout()

    def _toggle_technical_details(self) -> None:
        if self.technical_open.get():
            self.technical_details.pack(fill="x", pady=(2, 4), after=self.technical_toggle)
            self.technical_toggle.configure(text="收起技术详情")
        else:
            self.technical_details.pack_forget()
            self.technical_toggle.configure(text="显示技术详情")

    def _toggle_judgment_row(self) -> None:
        self._judgment_expanded = not self.strip_actions.winfo_manager()
        self._update_compact_layout()

    def _layout_preview_time_row(self) -> None:
        if not self.winfo_exists() or not self.mode_row.winfo_exists():
            return
        if self.winfo_width() <= 1280:
            self.time_row.pack_forget()
            self._time_row_stacked = None
            return
        if not self.time_row.winfo_manager():
            self.time_row.pack(side="right")
        available = self.mode_row.winfo_width()
        controls = sum(widget.winfo_reqwidth() for widget in self.mode_row.winfo_children()
                       if widget is not self.time_row and widget.winfo_manager() == "pack")
        required = controls + self.time_row.winfo_reqwidth() + 22
        stacked = available < required
        if stacked == self._time_row_stacked:
            return
        self._time_row_stacked = stacked
        self.time_row.pack_forget()
        if stacked:
            self.time_row.pack(side="top", fill="x", before=self.mode_row.winfo_children()[0])
        else:
            self.time_row.pack(side="right")

    def _sync_candidate_to_interval(self) -> None:
        match = None
        if self.selected is not None and self.info is not None and self.intervals[self.selected].kind == "meteor":
            interval = self.intervals[self.selected]
            spans = manual_candidate_spans(self.manual_ranges)
            choices = []
            for index in self.visible_candidate_indices:
                candidate = self.candidates[index]
                bounds = retained_candidate_span(candidate, spans)
                if bounds is not None and bounds[0] < interval.end and interval.start < bounds[1]:
                    choices.append((abs(bounds[0] - interval.start), -float(candidate.get("score") or 0), index))
            if choices:
                match = min(choices)[2]
        self.selected_candidate_index = match
        self.candidate_filmstrip.set_selection(self._group_lead(match), notify=False)
        if match is None:
            self.candidate_reason.set("选择候选可查看识别依据。")
            self.candidate_status.set("选择候选查看判断" if self.candidates else "导入视频后识别或添加流星")
            self.exclude_candidate_button.configure(text="排除 (X)")
            self.confirm_candidate_button.configure(state="disabled")
            self.exclude_candidate_button.configure(state="disabled")
        else:
            self._show_candidate_details(match)

    def _transition_value(self) -> float:
        return self._applied_transition_seconds

    def _sync_global_peak(self) -> None:
        values = {item.peak for item in self.intervals if item.kind == "nonmeteor"}
        shown = f"{next(iter(values)):g}" if len(values) == 1 else "混合" if values else "8"
        self._global_peak_shown = shown
        self.global_peak.set(shown)

    def _commit_global_peak(self, _event=None) -> None:
        raw = self.global_peak.get().strip()
        if raw == self._global_peak_shown:
            return
        try:
            value = float(raw)
            if not math.isfinite(value) or not 1 <= value <= 64:
                raise ValueError()
        except ValueError:
            self.global_peak.set(self._global_peak_shown)
            self.status.set("全局最高倍速需为 1–64 倍；混合空档不会自动覆盖")
            return
        count = 0
        for item in self.intervals:
            if item.kind == "nonmeteor":
                item.peak = value
                count += 1
        self._sync_global_peak()
        if self.selected is not None and self.intervals[self.selected].kind == "nonmeteor":
            self.peak.set(f"{value:g}")
        self._draw_curve()
        self._draw_timeline()
        self._refresh_playback_mapping()
        self._schedule_autosave()
        self.status.set(f"已把最高 {value:g}× 应用到 {count} 段空档；流星慢放保持原值")

    def _commit_transition(self, _event=None) -> None:
        try:
            value = float(self.transition_seconds.get().strip())
            if not math.isfinite(value) or not 0 <= value <= 60:
                raise ValueError()
        except ValueError:
            self.transition_seconds.set(f"{self._applied_transition_seconds:g}")
            self.status.set("每端过渡需为 0–60 秒")
            return
        self.transition_seconds.set(f"{value:g}")
        if value == self._applied_transition_seconds:
            return
        self._applied_transition_seconds = value
        self._draw_curve()
        self._refresh_playback_mapping()
        self._schedule_autosave()
        self.status.set(f"所有空档每端过渡已设为 {value:g} 原片秒；短空档自动限为各半")

    def _draw_curve(self) -> None:
        canvas = self.curve_canvas
        canvas.delete("all")
        if self.selected is None or self.info is None:
            self.curve_peak_label.set("")
            return
        width = max(160, canvas.winfo_width())
        item = self.intervals[self.selected]
        if item.kind == "meteor":
            self.curve_peak_label.set("")
            return
        peak = 1.0 if item.kind == "meteor" else item.peak
        span = item.end - item.start
        try:
            transition = self._transition_value()
            output_frames = interval_output_frames(item, self.info.fps, transition)
        except ValueError as exc:
            self.duration_hint.set(str(exc))
            return
        fraction = min(.5, transition * self.info.fps / span) if item.kind == "nonmeteor" else 0.0
        self.duration_hint.set(f"原片 {span/self.info.fps:.2f} 秒 → 整段导出约 {output_frames/self.info.fps:.2f} 秒")
        canvas.create_line(12, 64, width - 12, 64, fill="#738090")
        points = []
        for step in range(81):
            t = step / 80
            speed = speed_at(t, peak, fraction)
            points.extend((12 + (width - 24) * t, 61 - (speed - 1) / max(1, peak - 1) * 41))
        canvas.create_line(*points, fill="#e5a34f", width=3, smooth=True)
        edge_speed = peak if item.kind == "nonmeteor" and fraction == 0 else 1.0
        canvas.create_text(12, 80, text=f"{item.start/self.info.fps:.1f}s · {edge_speed:g}×", anchor="w", fill="#cbd2db")
        middle_label = ("流星 原速" if item.kind == "meteor" else
                        f"中段恒速 {peak:g}×" if fraction < .5 else f"中点最高 {peak:g}×")
        self.curve_peak_label.set(middle_label)
        canvas.create_text(width - 12, 80, text=f"{item.end/self.info.fps:.1f}s · {edge_speed:g}×", anchor="e", fill="#cbd2db")

    def apply_peak(self) -> None:
        if self.selected is None or self.busy:
            return
        if self.intervals[self.selected].kind == "meteor":
            self.status.set("流星恒定速度请在流星慢放选项调整；空档倍速只适用于非流星段。")
            return
        try:
            value = float(self.peak.get())
            if not math.isfinite(value) or not 1 <= value <= 64:
                raise ValueError()
            self.intervals[self.selected].peak = value
            self._sync_global_peak()
            self._draw_curve()
            self._draw_timeline()
            self._refresh_playback_mapping()
            self._schedule_autosave()
        except ValueError:
            self.status.set("最高倍速需为 1–64 倍")

    def apply_meteor_speed(self) -> None:
        if self.selected is None or self.info is None or self.busy:
            return
        item = self.intervals[self.selected]
        if item.kind != "meteor":
            return
        try:
            value = float(self.meteor_speed.get())
            if value not in (0.25, 0.5, 0.75, 1.0):
                raise ValueError()
        except ValueError:
            self.meteor_speed.set(f"{item.peak:g}")
            self.status.set("流星慢放只可选 0.25×、0.5×、0.75× 或 1×")
            return
        item.peak = value
        self._select_interval(self.selected, preserve_candidate=True)
        self._refresh_playback_mapping()
        self._schedule_autosave()
        self.status.set(f"仅当前流星设为恒定 {value:g}×；片段与合集仍按原速提取")

    def apply_times(self) -> None:
        if self.selected is None or self.info is None or self.busy:
            return
        try:
            index = self.selected
            start = round(float(self.start_seconds.get()) * self.info.fps)
            end = round(float(self.end_seconds.get()) * self.info.fps)
            item = self.intervals[index]
            old_start, old_end = item.start, item.end
            if start >= end or start < 0 or end > self.info.frames:
                raise ValueError("时间超出视频范围或结束不晚于开始")
            if index == 0 and start != 0 or index == len(self.intervals) - 1 and end != self.info.frames:
                raise ValueError("首尾区间必须覆盖整段视频")
            if index > 0 and not self.intervals[index - 1].start < start < item.end:
                raise ValueError("开始时间不能越过相邻区间")
            if index < len(self.intervals) - 1 and not item.start < end < self.intervals[index + 1].end:
                raise ValueError("结束时间不能越过相邻区间")
            if index > 0:
                move_boundary(self.intervals, index - 1, start)
            if index < len(self.intervals) - 1:
                move_boundary(self.intervals, index, end)
            validate_intervals(self.intervals, self.info.frames)
            if item.kind == "meteor":
                self._record_manual_edit(old_start, old_end, item.start, item.end)
            self._select_interval(index)
            self._refresh_playback_mapping()
            self._schedule_autosave()
        except ValueError as exc:
            show_copyable_error(self.title(), str(exc), parent=self)

    def add_meteor(self) -> None:
        if self.info is None or self.source_path is None or self.busy:
            return
        start = min(self.current_frame, self.info.frames - 1)
        end = min(self.info.frames, start + max(1, round(self.info.fps)))
        self.manual_ranges.append((start, end))
        self._rebuild_from_candidates(start)
        self._refresh_all_candidate_rows()
        self.zoom_selected()
        self.status.set("已在当前画面添加流星区间；可拖动边界或输入精确秒数。")

    def remove_meteor(self) -> None:
        if self.selected is None or self.busy or self.intervals[self.selected].kind != "meteor":
            return
        start = self.intervals[self.selected].start
        end = self.intervals[self.selected].end
        self.manual_ranges = [span for span in self.manual_ranges if not (span[0] < end and span[1] > start)]
        for candidate in self.candidates:
            if candidate.get("accepted") and candidate["frame"] < end and candidate.get("last_frame", candidate["frame"]) >= start:
                candidate["accepted"] = False
                candidate["decision"] = "exclude"
        self._rebuild_from_candidates(start)
        self._refresh_all_candidate_rows()
        self.status.set("已删除选中流星区间。")

    def _candidate_selected(self, index: int) -> None:
        if self.info is None:
            return
        if not 0 <= index < len(self.candidates):
            return
        self._focus_candidate(index)

    def _temporary_candidate_intervals(self, start: int, end: int) -> list[VideoInterval]:
        """Overlay a pending track for playback only; preserve the saved project."""
        pieces: list[VideoInterval] = []
        base = self.effective_intervals or self.intervals
        for item in base:
            cuts = sorted({item.start, item.end, max(item.start, min(item.end, start)),
                           max(item.start, min(item.end, end))})
            for left, right in zip(cuts, cuts[1:]):
                if left < right:
                    candidate_part = start <= left and right <= end
                    pieces.append(VideoInterval(left, right,
                                                "meteor" if candidate_part else item.kind,
                                                1.0 if candidate_part and item.kind != "meteor" else item.peak))
        return pieces

    def _candidate_stop_frame(self, index: int | None,
                              intervals: list[VideoInterval]) -> int | None:
        if self.info is None or index is None:
            return None
        candidate = self.candidates[index]
        bounds = retained_candidate_span(candidate, manual_candidate_spans(self.manual_ranges))
        target = self.selected
        end = (bounds[1] if bounds is not None else
               min(self.info.frames, int(candidate.get("last_frame", candidate["frame"])) + 1))
        if bounds is not None and target is not None:
            selected = self.intervals[target]
            if selected.kind == "meteor" and selected.start < bounds[1] and bounds[0] < selected.end:
                end = selected.end if candidate.get("accepted") else max(end, selected.end)
        return self._candidate_stop_after(end, intervals)

    def _candidate_stop_after(self, end: int, intervals: list[VideoInterval]) -> int:
        end = min(end, self.info.frames)
        following = next((item for item in intervals if item.start == end and item.kind == "nonmeteor"), None)
        if following is None:
            return end
        ramp = min((following.end - following.start) / 2.0,
                   self._transition_value() * self.info.fps)
        return min(self.info.frames, end + math.ceil(ramp))

    def _before_meteor_transition(self, intervals: list[VideoInterval],
                                  meteor_index: int) -> int:
        """Start at the preceding gap's end ramp, using the export ramp length."""
        item = intervals[meteor_index]
        if meteor_index == 0 or intervals[meteor_index - 1].kind != "nonmeteor":
            return item.start
        gap = intervals[meteor_index - 1]
        ramp = min((gap.end - gap.start) / 2.0,
                   self._transition_value() * self.info.fps)
        return max(gap.start, item.start - math.ceil(ramp))

    def _candidate_activated(self, index: int) -> None:
        if self.info is None or self.playback is None or self.busy:
            return
        members = self._group_members(index) or (index,)
        spans = manual_candidate_spans(self.manual_ranges)
        intervals = self.effective_intervals or self.intervals
        matched = []
        bounds = []
        for member in members:
            candidate = self.candidates[member]
            retained = retained_candidate_span(candidate, spans)
            if retained is not None:
                matches = [position for position, item in enumerate(intervals) if item.kind == "meteor" and
                           item.start < retained[1] and retained[0] < item.end]
                if matches:
                    matched.append((matches[0], matches[-1]))
            first = int(candidate["frame"])
            bounds.append(retained or (first, int(candidate.get("last_frame", first)) + 1))
        if len(matched) == len(members):
            first = min(left for left, _ in matched)
            start = self._before_meteor_transition(intervals, first)
            end = (self._candidate_stop_frame(index, intervals) if len(members) == 1 else
                   self._candidate_stop_after(intervals[max(right for _, right in matched)].end, intervals))
            self._start_bounded_playback(start, end, intervals, index, False)
            return
        first = max(0, min(left for left, _ in bounds))
        end = min(self.info.frames, max(right for _, right in bounds))
        if len(members) > 1:
            covering = next((i for i, item in enumerate(intervals) if item.kind == "meteor" and
                             item.start <= first and end <= item.end), None)
            if covering is not None:
                self._start_bounded_playback(self._before_meteor_transition(intervals, covering),
                                             self._candidate_stop_after(intervals[covering].end, intervals),
                                             intervals, index, False)
                return
        intervals = self._temporary_candidate_intervals(first, end)
        meteor_index = next((i for i, item in enumerate(intervals)
                             if item.kind == "meteor" and item.start <= first < item.end), None)
        if meteor_index is not None:
            self._start_bounded_playback(self._before_meteor_transition(intervals, meteor_index),
                                         self._candidate_stop_after(end, intervals), intervals, index, True)

    def _start_bounded_playback(self, start: int, stop: int | None,
                                intervals: list[VideoInterval],
                                candidate_index: int | None, temporary: bool) -> None:
        if self.playback is None or self.info is None or stop is None or stop <= start:
            return
        try:
            if self.view is not None and (start < self.view[0] or stop > self.view[1]):
                span = min(self.info.frames, max(self.view[1] - self.view[0], stop - start + 2))
                left = max(0, min(self.info.frames - span, (start + stop - span) // 2))
                self.view = (left, left + span)
                self._draw_timeline()
            self.preview_temporary_intervals = intervals if temporary else None
            self.preview_candidate_index = candidate_index
            self.preview_stop_source_frame = stop
            self.preview_sequence += 1
            self.preview_pending = False
            self.queued_frame = None
            self.playback.play(self.play_mode.get(), start,
                               [VideoInterval(**asdict(item)) for item in intervals],
                               self._transition_value(), stop_source_frame=stop)
            self.playback_bounded = True
            self.playback_reached_end = False
            self.playing = True
            self.thumbnail_generation += 1
            self.thumbnail_requested = set(self.thumbnail_images)
            self._set_playhead(start, request_still=False)
            self._mark_playback_loading()
            scope = "临时预览待复核候选；未改变判断或成片总时长" if temporary else "预览所选流星"
            self.status.set(f"{scope} · 原片范围 {start/self.info.fps:.2f}–{stop/self.info.fps:.2f} 秒")
        except Exception as exc:
            self.status.set(f"无法预览所选流星：{exc}")
            self._stop_playback()
        self._refresh_play_button()

    def _stop_after_meteor_interval(self, index: int,
                                    intervals: list[VideoInterval] | None = None) -> int:
        spans = intervals if intervals is not None else self.intervals
        item = spans[index]
        following = (spans[index + 1] if index + 1 < len(spans) and
                     spans[index + 1].kind == "nonmeteor" else None)
        if following is None:
            return item.end
        ramp = min((following.end - following.start) / 2.0,
                   self._transition_value() * self.info.fps)
        return min(self.info.frames, item.end + math.ceil(ramp))

    def _focus_candidate(self, index: int) -> None:
        assert self.info is not None
        self.selected_candidate_index = index
        self.candidate_filmstrip.set_selection(self._group_lead(index), notify=False)
        candidate = self.candidates[index]
        self._show_candidate_details(index)
        frame = int(candidate.get("thumbnail_frame", candidate["frame"]))
        target = None
        bounds = retained_candidate_span(candidate, manual_candidate_spans(self.manual_ranges))
        if bounds is not None:
            start, end = bounds
            if candidate.get("decision") == "edited":
                frame = min(end - 1, max(start, frame))
            target = next((i for i, item in enumerate(self.intervals) if item.kind == "meteor" and
                           item.start < end and start < item.end), None)
        self._select_interval(target, preserve_candidate=True)
        if target is not None:
            item = self.intervals[target]
            shown_start, shown_end = self.view or (0, self.info.frames)
            if (item.end - item.start) * max(1, self.timeline.winfo_width() - 16) / max(1, shown_end - shown_start) < 12:
                self.zoom_selected()
        else:
            verdict = "已排除" if candidate.get("decision") == "exclude" else "待复核"
            self.selected_label.set(f"{verdict}候选 · 尚无可编辑流星段")
            self.interval_context.set("确认流星后可调整该段起止时间与慢放速度。")
        self.side_tabs.select(0)
        if target is None and self.view is None:
            start = int(candidate["frame"])
            end = int(candidate.get("last_frame", start)) + 1
            pad = max(1, round(self.info.fps * 2))
            self.view = (max(0, start - pad), min(self.info.frames, end + pad))
            self._draw_timeline()
        if self.view is not None and not self.view[0] <= frame < self.view[1]:
            span = self.view[1] - self.view[0]
            left = max(0, min(self.info.frames - span, frame - span // 2))
            self.view = (left, left + span)
            self._draw_timeline()
        self.seek(frame)
        self._draw_locator()
        self._schedule_autosave()

    @staticmethod
    def _finite_metric(value):
        try:
            number = float(value)
            return number if math.isfinite(number) and number >= 0 else None
        except (TypeError, ValueError):
            return None

    def _candidate_metric(self, candidate: dict, metric: str):
        value = self._finite_metric(candidate.get(metric))
        if value is not None or self.info is None:
            return value
        if metric == "duration_s":
            return max(1, int(candidate.get("last_frame", candidate["frame"])) -
                       int(candidate["frame"]) + 1) / self.info.fps
        if metric == "length_px":
            lengths = []
            for line in candidate.get("lines", []):
                if len(line) >= 4:
                    lengths.append(math.hypot((float(line[2]) - float(line[0])) * self.info.width,
                                              (float(line[3]) - float(line[1])) * self.info.height))
            return max(lengths) if lengths else None
        return None

    def _normalise_candidate_metrics(self, candidate: dict) -> None:
        normalize_candidate_metrics(candidate, self.info)

    def _candidate_sort_value(self, candidate: dict, key: str):
        if key == "time":
            return float(candidate["frame"])
        if key == "score":
            return self._finite_metric(candidate.get("score"))
        if key == "duration":
            return self._candidate_metric(candidate, "duration_s")
        if key == "brightness":
            return self._candidate_metric(candidate, "detected_brightness")
        if key == "length":
            return self._candidate_metric(candidate, "length_px")
        priority = self._finite_metric(candidate.get("review_priority"))
        return priority

    def _shown_metric_key(self) -> str:
        return "score" if self.candidate_sort_key == "time" else self.candidate_sort_key

    @staticmethod
    def _metric_text(value: float | None, key: str) -> str:
        if value is None:
            return "—"
        if key == "duration":
            return f"{value:.2f}"
        return f"{value:.0f}"

    def _show_candidate_details(self, index: int) -> None:
        if index >= len(self.candidates):
            return
        self.confirm_candidate_button.configure(state="normal")
        self.exclude_candidate_button.configure(state="normal")
        candidate = self.candidates[index]
        spans = manual_candidate_spans(self.manual_ranges)
        retained = candidate_is_retained(candidate, spans)
        self.exclude_candidate_button.configure(text="恢复 (X)" if candidate.get("decision") == "exclude" else "排除 (X)")
        duration = self._candidate_metric(candidate, "duration_s")
        brightness = self._candidate_metric(candidate, "detected_brightness")
        length = self._candidate_metric(candidate, "length_px")
        parts = [f"流星相对分 {candidate.get('score', '—')}/100（原始强度 {candidate.get('original_score', '—')}，非概率）",
                 f"时长 {duration:.2f} 秒" if duration is not None else "时长 —",
                 f"亮度 +{brightness:.0f} 灰阶" if brightness is not None else "亮度 —",
                 f"长度 {length:.0f} px" if length is not None else "长度 —"]
        priority = self._finite_metric(candidate.get("review_priority"))
        parts.append(f"推荐序 {priority:.0f}" if priority is not None else "推荐序 —")
        context = candidate.get("score_reason") or ""
        if candidate.get("decision") == "meteor":
            context = "已人工确认；按人工判断导出。" + context
        elif candidate.get("decision") == "exclude":
            context = "已人工排除；再按 X 可恢复原判断。" + context
        elif candidate.get("decision") == "edited" and retained:
            context = "已手动保留并调整边界；按当前流星段导出。" + context
        elif retained:
            context = "当前入选；确认流星可锁定人工判断，重筛不再自动改变。" + context
        else:
            context = "待复核；确认流星后纳入导出，也可排除。" + context
        if not retained and candidate.get("decision") != "exclude" and not candidate.get("auto_eligible"):
            context += "；仅供复核，调阈值不会自动入选"
        if is_ground_review_risk(candidate):
            context += ("；地景复核提示：此项仍自动入选，可在识别页显式移出并撤回"
                        if candidate.get("accepted") and candidate.get("decision") == "auto" else
                        "；地景复核提示：默认不自动入选，仍可在干扰／全部中找回")
        reason = candidate.get("review_reason") or candidate.get("detection_reason") or ""
        self.candidate_status.set(self._candidate_status(candidate, retained) + f" · {int(candidate['frame']) / self.info.fps:.2f} 秒")
        self.candidate_reason.set(" · ".join(parts) + ("\n" + context if context else "") +
                                  ("\n" + reason if reason and reason != context else ""))
        members = self._group_members(index)
        if len(members) > 1:
            restoring_group = all(self.candidates[member].get("decision") == "exclude" and
                                  "group_excluded_restore" in self.candidates[member] for member in members)
            self.confirm_candidate_button.configure(text="确认整组 (P)")
            self.exclude_candidate_button.configure(text="恢复整组 (X)" if restoring_group else "排除整组 (X)")
            accepted = sum(candidate_is_retained(self.candidates[member], spans) for member in members)
            excluded = sum(self.candidates[member].get("decision") == "exclude" for member in members)
            self.candidate_reason.set(
                f"本组 {len(members)} 条：{accepted} 入选、{excluded} 排除、{len(members)-accepted-excluded} 待核；"
                f"当前第 {members.index(index)+1} 条。P/X 处理整组，下方可逐条处理。\n" +
                self.candidate_reason.get())
        else:
            self.confirm_candidate_button.configure(text="确认流星 (P)")
        self._sync_group_member_controls()

    def _candidate_sort_chosen(self, _event=None) -> None:
        label = self.candidate_sort_label.get()
        key = next((item for item, text in SORT_LABELS.items() if text == label), "time")
        self._set_candidate_sort(key, key != "time")

    def _sort_candidate_header(self, key: str) -> None:
        self._set_candidate_sort(key, not self.candidate_sort_desc if key == self.candidate_sort_key
                                 else key != "time")

    def _toggle_candidate_sort(self) -> None:
        self._set_candidate_sort(self.candidate_sort_key, not self.candidate_sort_desc)

    def _set_candidate_sort(self, key: str, descending: bool) -> None:
        if key not in SORT_LABELS:
            key = "time"
        self.candidate_sort_key = key
        self.candidate_sort_desc = bool(descending)
        self.candidate_sort_label.set(SORT_LABELS[key])
        self.sort_order_button.configure(text="改为升序" if descending else "改为降序")
        self._apply_candidate_sort()
        self._schedule_autosave()

    def _group_lead(self, index: int | None) -> int | None:
        return self.candidate_group_by_index.get(index) if index is not None else None

    def _group_members(self, index: int | None) -> tuple[int, ...]:
        lead = self._group_lead(index)
        return tuple(self.candidate_groups[lead]["members"]) if lead is not None else ()

    def _sync_group_member_controls(self) -> None:
        members = self._group_members(self.selected_candidate_index)
        if len(members) <= 1:
            self.group_member_row.pack_forget()
            return
        spans = manual_candidate_spans(self.manual_ranges)
        values = [f"{position + 1}/{len(members)}  {self.candidates[index]['frame']/self.info.fps:.2f}s  "
                  f"{self._candidate_status(self.candidates[index], candidate_is_retained(self.candidates[index], spans))}"
                  for position, index in enumerate(members)]
        self.group_member_combo.configure(values=values)
        chosen = members.index(self.selected_candidate_index)
        self.group_member_combo.current(chosen)
        if not self.group_member_row.winfo_manager():
            self.group_member_row.pack(fill="x", pady=(2, 0))

    def _group_member_chosen(self, _event=None) -> None:
        members = self._group_members(self.selected_candidate_index)
        position = self.group_member_combo.current()
        if 0 <= position < len(members):
            self._focus_candidate(members[position])

    def _merge_settings_changed(self, _event=None) -> None:
        try:
            value = float(self.merge_gap_seconds.get())
            if not math.isfinite(value) or not 0 <= value <= 60:
                raise ValueError()
        except ValueError:
            self.merge_gap_seconds.set(f"{self._applied_merge_gap_seconds:g}")
            self.status.set("合并间隔需为 0–60 秒")
            return
        self._applied_merge_gap_seconds = value
        if self.info is not None:
            self._refresh_playback_mapping()
            self._draw_timeline()
            self._show_candidates()
            self._refresh_clip_count()
            self._schedule_autosave()

    def _effective_interval_view(self) -> tuple[list[VideoInterval], list[tuple[int, ...]]]:
        if self.info is None or not self.intervals:
            return [], []
        return group_intervals_for_display(self.intervals, self.info.frames, self.info.fps,
                                           self.merge_nearby.get(), self._applied_merge_gap_seconds)

    def _retained_candidate_indices(self) -> set[int]:
        spans = manual_candidate_spans(self.manual_ranges)
        return {index for index, candidate in enumerate(self.candidates)
                if candidate_is_retained(candidate, spans)}

    def _candidate_group_metric(self, group: dict, key: str) -> float | None:
        if key == "time":
            return group["start"] / self.info.fps
        values = (self._candidate_sort_value(self.candidates[index], key) for index in group["members"])
        return max((value for value in values if value is not None), default=None)

    def _candidate_thumbnail_source(self, group: dict) -> int:
        lead = group["representative_index"]
        trajectory = self.candidates[lead].get("trajectory_group_id")
        if not trajectory:
            return lead
        best, best_brightness = lead, self._candidate_sort_value(self.candidates[lead], "brightness")
        for member in group["members"]:
            candidate = self.candidates[member]
            if candidate.get("trajectory_group_id") != trajectory:
                continue
            brightness = self._candidate_sort_value(candidate, "brightness")
            if brightness is not None and (best_brightness is None or brightness > best_brightness):
                best, best_brightness = member, brightness
        return best

    def _apply_candidate_sort(self, retained_indices: set[int] | None = None) -> None:
        if not hasattr(self, "candidate_filmstrip"):
            return
        if self.info is None:
            return
        if retained_indices is None:
            retained_indices = self._retained_candidate_indices()
        trajectory_members: dict[str, list[int]] = {}
        for index, candidate in enumerate(self.candidates):
            group_id = candidate.get("trajectory_group_id")
            if group_id:
                trajectory_members.setdefault(str(group_id), []).append(index)
        self.trajectory_members_by_index = {
            index: tuple(members)
            for members in trajectory_members.values() for index in members
        }
        groups = group_visible_candidates(self.candidates, self.visible_candidate_indices,
                                          self.info.fps, self.merge_nearby.get(),
                                          self._applied_merge_gap_seconds)
        known, unknown = [], []
        sort_key = self.candidate_sort_key
        for group in groups:
            value = self._candidate_group_metric(group, sort_key)
            if value is None:
                unknown.append(group)
                continue
            brightness = self._candidate_group_metric(group, "brightness") if sort_key == "score" else None
            brightness_key = -brightness if brightness is not None else math.inf
            primary_key = -value if self.candidate_sort_desc else value
            known.append(((primary_key, brightness_key, group["start"], group["representative_index"]), group))
        known.sort(key=lambda row: row[0])
        unknown.sort(key=lambda group: (group["start"], group["representative_index"]))
        ordered_groups = [group for _, group in known] + unknown
        self.candidate_groups = {group["representative_index"]: group for group in ordered_groups}
        self.candidate_group_by_index = {index: group["representative_index"]
                                         for group in ordered_groups for index in group["members"]}
        self.visible_candidate_indices = [index for group in ordered_groups for index in group["members"]]
        items = []
        for group in ordered_groups:
            members = group["members"]
            index = group["representative_index"]
            candidate = self.candidates[index]
            accepted = sum(member in retained_indices for member in members)
            excluded = sum(self.candidates[member].get("decision") == "exclude" for member in members)
            status = (self._candidate_status(candidate, index in retained_indices) if len(members) == 1 else
                      f"{accepted}入选/{excluded}排除/{len(members)-accepted-excluded}待核")
            score = self._candidate_group_metric(group, "score")
            score_text = f"{score:g}分" if score is not None else "—"
            timestamp = f"{group['start']/self.info.fps:.2f}s"
            if len(members) > 1:
                timestamp += f" ×{len(members)}"
            metric_key = self._shown_metric_key()
            metric = score if metric_key == "score" else self._candidate_group_metric(group, metric_key)
            metric_text = self._metric_text(metric, metric_key)
            suffix = {"score": score_text,
                      "duration": f"{metric_text}s" if metric is not None else "—",
                      "brightness": f"+{metric_text}" if metric is not None else "—",
                      "length": f"{metric_text}px" if metric is not None else "—"}.get(sort_key)
            caption = f"{timestamp} · {suffix}" if suffix is not None else timestamp
            thumbnail_index = self._candidate_thumbnail_source(group)
            group["thumbnail_index"] = thumbnail_index
            items.append({"index": index, "thumbnail_index": thumbnail_index, "time": timestamp,
                          "caption": caption, "status": status, "score": score_text, "metric": metric_text})
        selected = self._group_lead(self.selected_candidate_index)
        self.candidate_filmstrip.set_items(items, selected_index=selected)
        candidate_state = "normal" if items else "disabled"
        self.candidate_nav_button.configure(state=candidate_state)
        self.side_candidate_button.configure(state=candidate_state)
        if selected is None:
            self.confirm_candidate_button.configure(state="disabled")
            self.exclude_candidate_button.configure(state="disabled")
            self.candidate_status.set("选择候选查看判断" if items else "识别视频后查看候选")
        elif self.selected_candidate_index is not None:
            self._show_candidate_details(self.selected_candidate_index)
        self._review_list_indices = [int(row["index"]) for row in items]
        self.candidate_review_list.delete(0, "end")
        for row in items:
            self.candidate_review_list.insert("end", f"{row['caption']} · {row['status']}")
        if selected in self._review_list_indices:
            position = self._review_list_indices.index(selected)
            self.candidate_review_list.selection_set(position)
            self.candidate_review_list.see(position)
        self._set_filmstrip_cards_visible(bool(items))
        self.candidate_count.set(f"显示 {len(ordered_groups)} 组 / {len(self.visible_candidate_indices)} 条 · 入选 "
                                 f"{len(retained_indices)}")
        self._sync_group_member_controls()
        self._schedule_thumbnail_refresh()

    def _set_filmstrip_cards_visible(self, visible: bool) -> None:
        """Free preview space until candidates exist; retain explicit user choice."""
        if not self.candidates:
            self.candidate_strip_shell.pack_forget()
            self.candidate_nav_button.configure(text="看候选")
        elif (self.winfo_height() > 800 and self.winfo_width() > 1280 and
              not self._strip_user_hidden and self.side_tabs.select() != str(self.same_screen_tab)
              and not self.candidate_strip_shell.winfo_manager()):
            self.candidate_strip_shell.pack(side="bottom", fill="x", pady=(3, 0), before=self.timeline)
            self.candidate_nav_button.configure(text="收起候选")
        if visible and not self.candidate_filmstrip.winfo_manager():
            self.candidate_filmstrip.pack(fill="x")
        elif not visible and self.candidate_filmstrip.winfo_manager():
            self.candidate_filmstrip.pack_forget()

    def _decide_candidate_group(self, members: tuple[int, ...], accepted: bool) -> None:
        """Apply one explicit decision to a card while retaining every source verdict."""
        assert self.info is not None
        start = min(int(self.candidates[index]["frame"]) for index in members)
        end = max(int(self.candidates[index].get("last_frame", self.candidates[index]["frame"])) + 1
                  for index in members)
        accepted_before = sum(bool(self.candidates[index].get("accepted")) for index in members)
        frames_before = len(self.rendered_positions) if self.rendered_positions is not None else 0
        old = [VideoInterval(**asdict(item)) for item in self.intervals]
        affected = [i for i, item in enumerate(old) if item.start < end and start < item.end]
        near = (range(max(0, min(affected) - 1), min(len(old), max(affected) + 2))
                if affected else ())
        old_speeds = [asdict(old[i]) for i in near]
        if self.playing or self.playback_bounded:
            self._stop_playback()
        restoring, restore_speeds = apply_group_candidate_decision(
            self.candidates, members, accepted, old_speeds,
            self.candidate_filter.get() == "重点")
        self._rebuild_from_candidates(start)
        if restoring:
            for item in self.intervals:
                prior = next((row for row in restore_speeds if row["kind"] == item.kind and
                              row["start"] == item.start and row["end"] == item.end), None)
                if prior is not None:
                    item.peak = prior["peak"]
            self._sync_global_peak()
            self._refresh_playback_mapping()
            self._draw_timeline()
        self.selected_candidate_index = members[0]
        self._show_candidates()
        lead = self._group_lead(members[0])
        if lead is not None:
            self.candidate_filmstrip.set_selection(lead, notify=False)
            self._focus_candidate(members[0])
        action = "恢复整组原判断" if restoring else "确认整组流星" if accepted else "排除整组"
        frames_after = len(self.rendered_positions) if self.rendered_positions is not None else 0
        if frames_before != frames_after:
            effect = (f"成片总时长 {self._timecode(frames_before/self.info.fps)} → "
                      f"{self._timecode(frames_after/self.info.fps)}")
        elif not accepted and not restoring and not accepted_before:
            effect = "原本未入选，成片时长不变"
        elif any(item.kind == "meteor" and item.start < end and start < item.end for item in self.intervals):
            effect = "该时间仍由手动区间或其他入选覆盖，成片时长不变"
        else:
            effect = "成片总时长未变"
        self.status.set(f"已{action}：{len(members)} 条；{effect}；各条原始候选保留")
        self._decision_notice_until = time.monotonic() + 3.0

    def _decide_candidate(self, accepted: bool, individual: bool = False) -> None:
        return self._decide_candidate_with_scope(accepted, individual)

    def _decide_candidate_with_scope(self, accepted: bool, individual: bool = False) -> None:
        index = self.candidate_filmstrip.get_selection()
        if index is None or self.info is None or self.busy:
            return
        if individual and self.selected_candidate_index in self._group_members(index):
            index = self.selected_candidate_index
        members = self._group_members(index)
        if not individual and len(members) > 1:
            self._decide_candidate_group(members, accepted)
            return
        candidate = self.candidates[index]
        if individual:
            candidate.pop("group_excluded_restore", None)
        event_range = (int(candidate["frame"]), min(self.info.frames,
                       int(candidate.get("last_frame", candidate["frame"])) + 1))
        was_accepted = bool(candidate.get("accepted"))
        before_frames = len(self.rendered_positions) if self.rendered_positions is not None else 0
        restoring = not accepted and candidate.get("decision") == "exclude"
        old_intervals = [VideoInterval(**asdict(item)) for item in self.intervals]
        affected = [i for i, item in enumerate(old_intervals)
                    if item.start < event_range[1] and event_range[0] < item.end]
        restore_indices = (range(max(0, min(affected) - 1), min(len(old_intervals), max(affected) + 2))
                           if affected else ())
        if self.playing or self.playback_bounded:
            self._stop_playback()
        if restoring:
            previous = candidate.pop("excluded_restore", None)
            if previous:
                candidate["decision"] = previous.get("decision", "auto")
                candidate["accepted"] = bool(previous.get("accepted", False))
                candidate["reason"] = previous.get("reason", "")
                if "focus_after_exclude" in previous:
                    candidate["focus_after_exclude"] = previous["focus_after_exclude"]
                else:
                    candidate.pop("focus_after_exclude", None)
            else:
                candidate["decision"] = "auto"
                candidate["accepted"] = False
                candidate["reason"] = "已恢复待复核；原判断不可追溯"
        else:
            if not accepted:
                candidate["excluded_restore"] = {"decision": candidate.get("decision", "auto"),
                                                  "accepted": was_accepted,
                                                  "reason": candidate.get("reason", ""),
                                                  **({"focus_after_exclude": candidate["focus_after_exclude"]}
                                                     if "focus_after_exclude" in candidate else {}),
                                                  "intervals": [asdict(old_intervals[i]) for i in restore_indices]}
            else:
                candidate.pop("excluded_restore", None)
                candidate.pop("ground_auto_removed_restore", None)
            set_candidate_decision(candidate, accepted)
            if accepted:
                candidate.pop("focus_after_exclude", None)
            else:
                candidate["focus_after_exclude"] = self.candidate_filter.get() == "重点"
        self._rebuild_from_candidates(event_range[0])
        if restoring and previous:
            merged = previous.get("merged_gap")
            merged_unchanged = bool(merged and any(asdict(item) == merged for item in old_intervals))
            for item in self.intervals:
                original = next((old for old in previous.get("intervals", [])
                                 if old["kind"] == item.kind and old["start"] == item.start
                                 and old["end"] == item.end), None)
                if original and (item.kind == "meteor" or merged_unchanged):
                    item.peak = float(original["peak"])
            self._sync_global_peak()
            self._refresh_playback_mapping()
            self._draw_timeline()
            self._draw_curve()
        if not accepted and not restoring:
            merged = next((item for item in self.intervals if item.kind == "nonmeteor"
                           and item.start <= event_range[0] < item.end), None)
            if merged:
                candidate["excluded_restore"]["merged_gap"] = asdict(merged)
        after_frames = len(self.rendered_positions) if self.rendered_positions is not None else 0
        self.selected_candidate_index = index
        retained = candidate_is_retained(candidate, manual_candidate_spans(self.manual_ranges))
        self._show_candidates()
        if retained:
            if self._group_lead(index) is not None:
                self._focus_candidate(index)
            else:
                action = "已恢复原判断" if restoring else "已确认流星"
                self.status.set(f"{action}，可在‘入选’中查看。")
        else:
            self._select_interval(None, preserve_candidate=True)
            self.selected_label.set("已恢复待复核 · 尚无可编辑流星段" if restoring else
                                    "已排除候选 · 尚无可编辑流星段")
            if restoring:
                self.interval_context.set("可再次确认这条流星；当前未纳入导出。")
                self.candidate_reason.set("已恢复原待复核判断。")
            else:
                self.interval_context.set("再次按 X 可恢复原判断。" if self._group_lead(index) is not None else
                                          "切换到‘干扰/排除’可找回这条候选。")
            self.side_tabs.select(0)
            still_covered = any(item.kind == "meteor" and item.start < event_range[1] and
                                event_range[0] < item.end for item in self.intervals)
            if still_covered:
                effect = "该时间仍被其他流星或手动区间覆盖"
            elif not was_accepted:
                effect = "此候选原本未入选，导出区间未变"
            else:
                gap = next((item for item in self.intervals if item.kind == "nonmeteor" and
                            item.start <= event_range[0] < item.end), None)
                effect = f"该时间现为空档，最高 {gap.peak:g}×" if gap else "区间已更新"
            duration = (f"成片总时长 {self._timecode(before_frames/self.info.fps)} → "
                        f"{self._timecode(after_frames/self.info.fps)}"
                        if before_frames != after_frames else "成片总时长未变")
            action = "已恢复原判断" if restoring else "已排除候选"
            self.status.set(f"{action}；{effect}；{duration}")
        self._decision_notice_until = time.monotonic() + 3.0
        self._draw_locator()

    def _rebuild_from_candidates(self, select_frame: int) -> None:
        assert self.info is not None
        ranges = candidate_meteor_ranges(self.candidates, self.manual_ranges, self.info)
        self._replace_with_ranges(ranges, select_frame)

    def _record_manual_edit(self, old_start: int, old_end: int, new_start: int, new_end: int) -> None:
        self.manual_ranges = [span for span in self.manual_ranges if not (span[0] < old_end and span[1] > old_start)]
        for candidate in self.candidates:
            if candidate.get("accepted") and candidate["frame"] < old_end and candidate.get("last_frame", candidate["frame"]) >= old_start:
                candidate["accepted"] = False
                candidate["decision"] = "edited"
        self.manual_ranges.append((new_start, new_end))
        self._refresh_all_candidate_rows()

    def _refresh_all_candidate_rows(self) -> None:
        self._show_candidates()

    @staticmethod
    def _candidate_status(candidate: dict, retained: bool) -> str:
        names = {"meteor": "流星", "suspected": "疑似", "aircraft": "飞机", "satellite": "卫星",
                 "flash": "闪光", "ground": "地景"}
        return ("已确认" if candidate.get("decision") == "meteor" else
                "已排除" if candidate.get("decision") == "exclude" else
                ("已调边界" if retained else "待复核") if candidate.get("decision") == "edited" else
                "入选·地景风险" if retained and is_ground_review_risk(candidate) else
                "入选" if retained else
                "地景风险" if is_ground_review_risk(candidate) else
                "待复核" if candidate.get("interference_risk") in ("diffuse_light", "recurrent_light", "coincident_lights") else
                names.get(candidate.get("category"), "疑似"))

    def _show_candidates(self) -> None:
        self.visible_candidate_indices = []
        retained_indices = self._retained_candidate_indices()
        for index in range(len(self.candidates)):
            candidate = self.candidates[index]
            accepted = index in retained_indices
            known_light = candidate.get("interference_risk") in (
                "diffuse_light", "recurrent_light", "coincident_lights") or is_ground_review_risk(candidate)
            focus_excluded = (candidate.get("decision") == "exclude" and
                              (not known_light or candidate.get("focus_after_exclude")))
            review = (not accepted and candidate.get("decision") != "exclude" and
                      (candidate.get("decision") == "edited" or
                       candidate.get("category") in ("meteor", "suspected") and not known_light))
            category = self.candidate_filter.get()
            if (category == "重点" and not (accepted or review or focus_excluded) or
                    category == "入选" and not accepted or
                    category == "待复核" and not review or
                    category == "干扰/排除" and (accepted or review)):
                continue
            self.visible_candidate_indices.append(index)
        self._apply_candidate_sort(retained_indices)
        if (self.selected_candidate_index is not None and
                self.candidate_filmstrip.has_index(self._group_lead(self.selected_candidate_index))):
            self.candidate_filmstrip.set_selection(self._group_lead(self.selected_candidate_index), notify=False)
            self._show_candidate_details(self.selected_candidate_index)
        else:
            self.selected_candidate_index = None
            self.candidate_reason.set("选择候选可查看识别依据。")
            self.candidate_status.set("选择候选查看判断")
            self.exclude_candidate_button.configure(text="排除 (X)")
            self.canvas.delete("meteor_locator")
        self._schedule_thumbnail_refresh()

    def _schedule_thumbnail_refresh(self) -> None:
        if self.thumbnail_after:
            self.after_cancel(self.thumbnail_after)
        self.thumbnail_after = self.after(120, self._load_visible_thumbnails)

    def _load_visible_thumbnails(self) -> None:
        self.thumbnail_after = None
        if not self.winfo_exists() or not self.candidates or self.playing or self.preview_pending:
            return
        visible = self.candidate_filmstrip.visible_indices()
        sources = {index: self.candidate_groups[index]["thumbnail_index"] for index in visible}
        for index, source in sources.items():
            if source in self.thumbnail_images:
                self.candidate_filmstrip.set_thumbnail(index, self.thumbnail_images[source])
        pending = [source for source in dict.fromkeys(sources.values()) if source not in self.thumbnail_images and
                   source not in self.thumbnail_requested]
        if not pending:
            return
        self.thumbnail_requested.update(pending)
        generation = self.thumbnail_generation
        path = str(self.source_path)
        frames = [(index, int(self.candidates[index].get("thumbnail_frame", self.candidates[index]["frame"])),
                   self.candidates[index].get("lines", [])) for index in pending]
        def work() -> None:
            capture = cv2.VideoCapture(path)
            try:
                sent = set()
                for index, frame, lines in frames:
                    if (generation != self.thumbnail_generation or self.playing or
                            self.preview_pending):
                        break
                    ok = capture.isOpened() and capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                    ok, picture = capture.read() if ok else (False, None)
                    if ok:
                        preview = self._candidate_thumbnail(picture, lines)
                        self.messages.put(("thumbnail", generation, path, index, preview))
                        sent.add(index)
            finally:
                capture.release()
                if generation == self.thumbnail_generation:
                    self.thumbnail_requested.difference_update(set(pending) - sent)
        self.thumbnail_pool.submit(work)

    def _show_candidate_thumbnail(self, source_index: int, photo: ImageTk.PhotoImage | None) -> None:
        for index in self.candidate_filmstrip.visible_indices():
            if self.candidate_groups[index]["thumbnail_index"] == source_index:
                self.candidate_filmstrip.set_thumbnail(index, photo)

    @staticmethod
    def _candidate_thumbnail(picture, lines):
        height, width = picture.shape[:2]
        if lines and len(lines[0]) >= 4:
            x1, y1, x2, y2 = [float(value) for value in lines[0][:4]]
            normalized = max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.0
            if normalized:
                x1, x2 = x1 * width, x2 * width
                y1, y2 = y1 * height, y2 * height
            else:
                x1, x2 = x1 * width / 640.0, x2 * width / 640.0
                y1, y2 = y1 * width / 640.0, y2 * width / 640.0
            cx, cy = (x1 + x2) * .5, (y1 + y2) * .5
            span = min(width, max(24 * width / 640.0, math.hypot(x2-x1, y2-y1) * 2.5))
            crop_width = min(width, round(span))
            crop_height = min(height, round(crop_width * 54 / 96))
            left = max(0, min(width - crop_width, round(cx - crop_width / 2)))
            top = max(0, min(height - crop_height, round(cy - crop_height / 2)))
            picture = picture[top:top+crop_height, left:left+crop_width]
        else:
            center = width // 2
            crop_width = max(1, width // 3)
            picture = picture[:, max(0, center-crop_width//2):min(width, center+crop_width//2)]
        gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
        black = float(np.percentile(gray, 10))
        bright = float(np.percentile(gray, 99.8))
        gain = min(30.0, 160.0 / max(3.0, bright - black))
        enhanced = np.clip((picture.astype(np.float32) - black) * gain, 0, 255).astype(np.uint8)
        return cv2.resize(enhanced, (96, 54), interpolation=cv2.INTER_AREA)

    def _replace_with_ranges(self, ranges: list[tuple[int, int]], select_frame: int) -> None:
        assert self.info is not None
        old = self.intervals
        selected_old = old[self.selected] if self.selected is not None and self.selected < len(old) else None
        fresh = partition_intervals(ranges, self.info.frames, self.info.fps)
        old_gaps = [item for item in old if item.kind == "nonmeteor"]
        for item in fresh:
            overlaps = [candidate for candidate in old if candidate.kind == item.kind and candidate.start < item.end and candidate.end > item.start]
            if item.kind == "meteor":
                if overlaps:
                    item.peak = (selected_old if selected_old in overlaps else
                                 max(overlaps, key=lambda x: min(x.end, item.end) - max(x.start, item.start))).peak
                item.peak = min(1.0, max(0.25, item.peak))
            elif overlaps:
                item.peak = (selected_old if selected_old in overlaps else min(overlaps, key=lambda x: x.start)).peak
            elif item.kind == "nonmeteor" and old_gaps:
                nearest = min(old_gaps, key=lambda gap: min(abs(item.start - gap.end),
                                                             abs(item.end - gap.start)))
                item.peak = nearest.peak
        self.intervals = fresh
        self._sync_global_peak()
        self._select_interval(next((i for i, item in enumerate(fresh) if item.start <= select_frame < item.end), len(fresh) - 1))
        self._refresh_playback_mapping()
        self._schedule_autosave()
        self._refresh_actions()

    def _source_ranges(self) -> list[tuple[int, int]]:
        if self.candidates or self.manual_ranges:
            return candidate_meteor_ranges(self.candidates, self.manual_ranges, self.info)
        return [(item.start, item.end) for item in self.intervals if item.kind == "meteor"]

    def _refresh_clip_count(self) -> None:
        if self.merge_nearby.get():
            self.export_merge_hint.set(
                f"合并相近：开启 · 间隔严格 < {self._applied_merge_gap_seconds:g} 秒（胶片带调整）")
            self.export_merge_effect.set(
                "相近候选合成一组；入选片段合并，整段变速时中间不快进。合集始终去重。")
        else:
            self.export_merge_hint.set(
                f"合并相近：关闭 · 已设 < {self._applied_merge_gap_seconds:g} 秒（开启后生效）")
            self.export_merge_effect.set("候选逐条显示，片段按原边界提取；合集始终去重。")
        if self.info is None:
            self.clip_count.set("独立片段预计 0 段")
            return
        try:
            ranges = selected_clip_ranges(self._source_ranges(), self.info,
                                          float(self.before_seconds.get()), float(self.after_seconds.get()),
                                          self.merge_nearby.get(), float(self.merge_gap_seconds.get()))
            self.clip_count.set(f"独立片段预计 {len(ranges)} 段")
        except ValueError:
            self.clip_count.set("请输入非负秒数")

    def toggle_detection_settings(self) -> None:
        self.side_tabs.select(1)

    def toggle_candidate_nav(self) -> None:
        if not self._review_list_indices:
            self.status.set("请先识别视频或添加流星区间")
            return
        if self.winfo_height() <= 800 or self.winfo_width() <= 1280:
            if self.candidate_review_list.winfo_manager():
                self.candidate_review_list.pack_forget()
                self.side_candidate_controls.pack_forget()
                self.side_candidate_button.configure(text="查看候选")
                self.candidate_nav_button.configure(text="看候选")
            else:
                if not self.side_shell.winfo_manager():
                    self.toggle_side_panel()
                anchor = (self.side_candidate_button if self.side_candidate_button.winfo_manager()
                          else self.candidate_status_widget)
                self.side_candidate_controls.pack(fill="x", pady=(0, 3), after=anchor)
                self.candidate_review_list.pack(fill="x", pady=(0, 5), after=self.side_candidate_controls)
                self.side_candidate_button.configure(text="收起候选")
                self.candidate_nav_button.configure(text="收起候选")
            return
        if self.candidate_strip_shell.winfo_manager():
            self._strip_user_hidden = True
            self.candidate_strip_shell.pack_forget()
            self.candidate_nav_button.configure(text="看候选")
        else:
            self._strip_user_hidden = False
            self.candidate_strip_shell.pack(side="bottom", fill="x", pady=(3, 0),
                                            before=self.timeline)
            self.candidate_nav_button.configure(text="收起候选")
            self._schedule_thumbnail_refresh()

    def _side_candidate_selected(self, _event=None) -> None:
        selection = self.candidate_review_list.curselection()
        if selection and selection[0] < len(self._review_list_indices):
            index = self._review_list_indices[selection[0]]
            self._candidate_selected(index)
            self._candidate_activated(index)

    def toggle_side_panel(self) -> None:
        if self.side_shell.winfo_manager():
            self.side_shell.pack_forget()
            self.side_toggle_button.configure(text="展开右栏")
        else:
            self.side_shell.pack(side="right", fill="y", padx=(10, 0), before=self.main_panel)
            self.side_toggle_button.configure(text="收起右栏")

    def _timeline_x(self, frame: int) -> float:
        start, end = self.view or (0, self.info.frames if self.info else 1)
        return 8 + (frame - start) / max(1, end - start) * max(1, self.timeline.winfo_width() - 16)

    def _timeline_frame(self, x: int) -> int:
        start, end = self.view or (0, self.info.frames if self.info else 1)
        return round(start + max(0, min(1, (x - 8) / max(1, self.timeline.winfo_width() - 16))) * (end - start))

    def _set_timeline_view(self, start: int, span: int) -> None:
        if self.info is None:
            return
        span = max(min(2, self.info.frames), min(self.info.frames, int(span)))
        start = max(0, min(self.info.frames - span, int(start)))
        self.view = (start, start + span) if span < self.info.frames else None
        self._draw_timeline()

    def zoom_timeline(self, direction: int, anchor_x: float | None = None) -> None:
        if self.info is None:
            return
        start, end = self.view or (0, self.info.frames)
        span = end - start
        fraction = (.5 if anchor_x is None else
                    max(0.0, min(1.0, (anchor_x - 8) / max(1, self.timeline.winfo_width() - 16))))
        anchor = start + fraction * span
        new_span = max(min(2, self.info.frames),
                       min(self.info.frames, round(span * (.8 if direction > 0 else 1.25))))
        if new_span == span:
            if direction < 0 and span < self.info.frames:
                new_span += 1
            elif direction > 0 and span > min(2, self.info.frames):
                new_span -= 1
        self._set_timeline_view(round(anchor - fraction * new_span), new_span)

    def center_timeline_on_playhead(self) -> None:
        if self.info is None:
            return
        span = (self.view[1] - self.view[0]) if self.view else min(
            self.info.frames, max(2, round(self.info.fps * 10)))
        self._set_timeline_view(self.current_frame - span // 2, span)

    def _timeline_wheel(self, event, direction: int | None = None):
        if self.info is None:
            return "break"
        direction = direction if direction is not None else (1 if event.delta > 0 else -1)
        if event.state & 0x0001:
            start, end = self.view or (0, self.info.frames)
            shift = max(1, round((end - start) * .1)) * (-direction)
            self._set_timeline_view(start + shift, end - start)
        else:
            self.zoom_timeline(direction, event.x)
        return "break"

    def _timeline_pan_start(self, event) -> None:
        if self.info is None:
            return
        self.timeline_pan_x = event.x
        self.timeline_pan_view = self.view or (0, self.info.frames)

    def _timeline_pan_drag(self, event) -> None:
        if self.info is None or self.timeline_pan_x is None or self.timeline_pan_view is None:
            return
        start, end = self.timeline_pan_view
        span = end - start
        delta = round((self.timeline_pan_x - event.x) * span / max(1, self.timeline.winfo_width() - 16))
        self._set_timeline_view(start + delta, span)

    def _timeline_pan_end(self, _event) -> None:
        self.timeline_pan_x = None
        self.timeline_pan_view = None

    def _draw_timeline(self) -> None:
        self.timeline.delete("all")
        if self.info is None:
            return
        self.effective_intervals, self.effective_to_base = self._effective_interval_view()
        shown = self.effective_intervals or self.intervals
        shown_map = self.effective_to_base or [(index,) for index in range(len(shown))]
        width = self.timeline.winfo_width()
        start, end = self.view or (0, self.info.frames)
        review_bounds = None
        if self.selected_candidate_index is not None and self.selected_candidate_index < len(self.candidates):
            candidate = self.candidates[self.selected_candidate_index]
            if not candidate_is_retained(candidate, manual_candidate_spans(self.manual_ranges)):
                first = int(candidate["frame"])
                review_bounds = (first, int(candidate.get("last_frame", first)) + 1)
        review_x = self._timeline_x(review_bounds[0]) if review_bounds is not None else None
        short_marks = []
        boundaries = []
        for index, item in enumerate(shown):
            if item.end <= start or item.start >= end:
                continue
            chosen = self.selected in shown_map[index]
            x0 = max(8, self._timeline_x(item.start))
            x1 = min(width - 8, self._timeline_x(item.end))
            if item.kind == "meteor" and x1 - x0 < 4:
                short_marks.append((index, (x0 + x1) / 2))
                continue
            self.timeline.create_rectangle(x0, 5, x1, 27, fill="#e5a34f" if item.kind == "meteor" else "#647a93",
                                           outline="#ffffff" if chosen else "#252a31", width=2)
            labels = ((("流星 原速", "流星 1×") if item.peak == 1 else
                       (f"流星 {item.peak:g}×", f"{item.peak:g}×")) if item.kind == "meteor" else
                      (f"非流星 {item.peak:g}×", f"空档 {item.peak:g}×"))
            for label in labels:
                label_width = self.timeline_font.measure(label)
                if label_width + 12 <= x1 - x0:
                    label_x = (x0 + x1) / 2
                    if (item.kind == "nonmeteor" and review_x is not None and
                            x0 <= review_x <= x1 and abs(label_x - review_x) < label_width / 2 + 10):
                        left_room, right_room = review_x - x0, x1 - review_x
                        if right_room >= left_room and right_room >= label_width + 20:
                            label_x = review_x + right_room / 2
                        elif left_room >= label_width + 20:
                            label_x = x0 + left_room / 2
                        else:
                            continue
                    self.timeline.create_text(label_x, 16, text=label, fill="#15191d")
                    break
            if index < len(shown) - 1 and 8 <= self._timeline_x(item.end) <= width - 8:
                boundaries.append(self._timeline_x(item.end))
        for x in boundaries:
            self.timeline.create_line(x, 2, x, 30, fill="#ffffff", width=2, tags="boundary")
            self.timeline.create_polygon(x - 5, 2, x + 5, 2, x, 9,
                                         fill="#ffffff", tags="boundary")
        for index, x in short_marks:
            self.timeline.create_line(x, 2, x, 30, fill="#e5a34f", width=4,
                                      tags="meteor_mark")
            if self.selected in shown_map[index]:
                self.timeline.create_rectangle(x - 4, 2, x + 4, 30, outline="#ffffff",
                                               tags="meteor_mark")
        if review_bounds is not None and review_bounds[0] < end and review_bounds[1] > start:
            x0 = max(8, self._timeline_x(review_bounds[0]))
            x1 = min(width - 8, self._timeline_x(review_bounds[1]))
            if x1 - x0 < 4:
                self.timeline.create_line((x0 + x1) / 2, 5, (x0 + x1) / 2, 27,
                                          fill="#c9e5ec", width=3, dash=(3, 2), tags="review_mark")
            else:
                self.timeline.create_rectangle(x0, 5, x1, 27, outline="#c9e5ec",
                                               width=2, dash=(4, 2), tags="review_mark")
        self._update_timeline_playhead()
        if self.timeline.winfo_height() > 54:
            self.timeline.create_text(8, 56, text=f"{start / self.info.fps:.2f}s", anchor="w", fill="#cbd2db")
            self.timeline.create_text(width - 8, 56, text=f"{end / self.info.fps:.2f}s", anchor="e", fill="#cbd2db")

    def _update_timeline_playhead(self) -> None:
        if self.info is None:
            return
        x = self._timeline_x(self.current_frame)
        width = self.timeline.winfo_width()
        if not 8 <= x <= width - 8:
            self.timeline.itemconfigure("playhead", state="hidden")
            return
        timecode = f"{self.current_frame / self.info.fps:.3f}s"
        start, end = self.view or (0, self.info.frames)
        badge_half = (self.timeline_font.measure(timecode) + 14) / 2
        left_bound = 20 + self.timeline_font.measure(f"{start / self.info.fps:.2f}s") + badge_half
        right_bound = width - 20 - self.timeline_font.measure(f"{end / self.info.fps:.2f}s") - badge_half
        badge_x = max(left_bound, min(right_bound, x)) if left_bound <= right_bound else width / 2
        items = self.timeline.find_withtag("playhead")
        if not items:
            self.timeline.create_line(x, 3, x, 30, fill="#071017", width=7,
                                      tags=("playhead", "playhead_outline"))
            self.timeline.create_line(x, 3, x, 30, fill="#67e8f9", width=3,
                                      tags=("playhead", "playhead_line"))
            self.timeline.create_polygon(x - 7, 1, x + 7, 1, x, 9,
                                         fill="#67e8f9", outline="#071017", width=2,
                                         tags=("playhead", "playhead_handle"))
            if self.timeline.winfo_height() > 54:
                self.timeline.create_rectangle(badge_x - badge_half, 48,
                                               badge_x + badge_half, 63,
                                               fill="#071017", outline="#67e8f9",
                                               tags=("playhead", "playhead_badge"))
                self.timeline.create_text(badge_x, 55, text=timecode, fill="#ffffff",
                                          tags=("playhead", "playhead_time"))
        else:
            self.timeline.coords("playhead_outline", x, 3, x, 30)
            self.timeline.coords("playhead_line", x, 3, x, 30)
            self.timeline.coords("playhead_handle", x - 7, 1, x + 7, 1, x, 9)
            self.timeline.coords("playhead_badge", badge_x - badge_half, 48,
                                 badge_x + badge_half, 63)
            self.timeline.coords("playhead_time", badge_x, 55)
            self.timeline.itemconfigure("playhead_time", text=timecode)
        self.timeline.itemconfigure("playhead", state="normal")
        self.timeline.tag_raise("boundary")
        self.timeline.tag_raise("meteor_mark")
        self.timeline.tag_raise("review_mark")

    def _timeline_press(self, event) -> None:
        if self.info is None or self.busy:
            return
        target, frame, marker = self._timeline_hit(event.x)
        if marker:
            self._select_interval(target)
            self.seek(frame)
            return
        view_start, view_end = self.view or (0, self.info.frames)
        shown = self.effective_intervals or self.intervals
        shown_map = self.effective_to_base or [(i,) for i in range(len(shown))]
        nearest = min(range(len(shown) - 1), key=lambda i: abs(self._timeline_x(shown[i].end) - event.x), default=None)
        boundary_width = 0.0
        if nearest is not None:
            left = shown[nearest]
            right = shown[nearest + 1]
            boundary_width = min(
                9.0,
                (self._timeline_x(left.end) - self._timeline_x(left.start)) / 4,
                (self._timeline_x(right.end) - self._timeline_x(right.start)) / 4,
            )
        if nearest is not None and boundary_width > 0 and abs(self._timeline_x(shown[nearest].end) - event.x) <= boundary_width:
            self.drag_boundary = shown_map[nearest][-1]
            self.drag_original = [(item.start, item.end, item.kind) for item in self.intervals]
            self._select_interval(shown_map[nearest + 1][0])
            return
        self._select_interval(target)
        self.seek(frame)

    def _timeline_double_click(self, event) -> None:
        if self.info is None or self.busy:
            return
        self.drag_boundary = None
        self.drag_original = None
        target, frame, _marker = self._timeline_hit(event.x)
        self._select_interval(target)
        if target is not None and self.intervals[target].kind == "meteor":
            shown = self.effective_intervals or self.intervals
            shown_map = self.effective_to_base or [(i,) for i in range(len(shown))]
            display_index = next((i for i, source in enumerate(shown_map) if target in source), target)
            self._start_bounded_playback(self._before_meteor_transition(shown, display_index),
                                         self._stop_after_meteor_interval(display_index, shown),
                                         shown, self.selected_candidate_index, False)
        else:
            self.seek(frame)
            if not self.playing:
                self.toggle_play()

    def _timeline_hit(self, x: int) -> tuple[int | None, int, bool]:
        """Resolve the same visible meteor mark for single and double clicks."""
        frame = max(0, min(self.info.frames - 1, self._timeline_frame(x)))
        shown = self.effective_intervals or self.intervals
        shown_map = self.effective_to_base or [(i,) for i in range(len(shown))]
        def base_index(display_index: int) -> int:
            options = shown_map[display_index]
            meteors = [i for i in options if self.intervals[i].kind == "meteor"]
            if meteors:
                return min(meteors, key=lambda i: (0 if self.intervals[i].start <= frame < self.intervals[i].end
                                                   else min(abs(frame - self.intervals[i].start),
                                                            abs(frame - self.intervals[i].end)), i))
            return options[0]
        direct = next((i for i, item in enumerate(shown)
                       if item.start <= frame < item.end), None)
        if direct is not None and shown[direct].kind == "meteor":
            return base_index(direct), frame, False
        view_start, view_end = self.view or (0, self.info.frames)
        nearby = []
        for index, item in enumerate(shown):
            if item.kind != "meteor" or item.end <= view_start or item.start >= view_end:
                continue
            x0, x1 = self._timeline_x(item.start), self._timeline_x(item.end)
            center = (x0 + x1) / 2
            distance = abs(center - x)
            if x1 - x0 < 12 and distance <= 3:
                nearby.append((distance, index, (item.start + item.end - 1) // 2))
        if nearby:
            closest = min(row[0] for row in nearby)
            tied = [row for row in nearby if row[0] <= closest + .5]
            chosen = min(tied, key=lambda row: (self.selected not in shown_map[row[1]],
                                                abs(row[2] - frame), row[1]))
            return base_index(chosen[1]), chosen[2], True
        return base_index(direct) if direct is not None else None, frame, False

    def _timeline_drag(self, event) -> None:
        if self.drag_boundary is None:
            return
        move_boundary(self.intervals, self.drag_boundary, self._timeline_frame(event.x))
        self._select_interval(self.drag_boundary + 1, preserve_candidate=True)

    def _timeline_release(self, _event) -> None:
        if self.drag_boundary is not None:
            original = self.drag_original
            index = self.drag_boundary + 1
            moved = bool(original and any((old_start, old_end) != (item.start, item.end)
                                          for (old_start, old_end, _), item in zip(original, self.intervals)))
            if self.drag_original:
                for (old_start, old_end, kind), item in zip(self.drag_original, self.intervals):
                    if kind == "meteor" and (old_start, old_end) != (item.start, item.end):
                        self._record_manual_edit(old_start, old_end, item.start, item.end)
            self.drag_boundary = None
            self.drag_original = None
            self._select_interval(self.selected)
            if moved:
                self._refresh_playback_mapping()
            if not moved and 0 <= index < len(self.intervals):
                item = self.intervals[index]
                self.seek((item.start + item.end - 1) // 2)
            else:
                self._schedule_autosave()

    def zoom_selected(self) -> None:
        if self.selected is None or self.info is None:
            return
        item = self.intervals[self.selected]
        pad = max(round(self.info.fps * 2), round((item.end - item.start) * .25))
        self.view = max(0, item.start - pad), min(self.info.frames, item.end + pad)
        self._draw_timeline()

    def select_meteor(self, direction: int) -> None:
        if self.info is None:
            return
        meteor_indices = [i for i, item in enumerate(self.intervals) if item.kind == "meteor"]
        if not meteor_indices:
            self.status.set("尚无流星区间")
            return
        if self.selected in meteor_indices:
            position = meteor_indices.index(self.selected)
            target = meteor_indices[(position + direction) % len(meteor_indices)]
        else:
            target = meteor_indices[0] if direction > 0 else meteor_indices[-1]
        self._select_interval(target)
        self.zoom_selected()
        self.seek(self.intervals[target].start)

    def full_timeline(self) -> None:
        self.view = None
        self._draw_timeline()

    def scan(self) -> None:
        if self.info is None or self.source_path is None or self.busy:
            return
        path = self.source_path
        ignore = self.ignore_bottom.get()
        decode_mode = self.decode_mode.get()
        try:
            stat = path.stat()
            key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns, float(ignore),
                   decode_mode, "scan-r26-relative")
        except OSError as exc:
            show_copyable_error(self.title(), str(exc), parent=self)
            return
        if key == self.scan_cache_key:
            started = time.monotonic()
            if self.rescore_after:
                self.after_cancel(self.rescore_after)
                self._rescore_cached()
            self.cache_reuse_count += 1
            self.progress["value"] = 100
            self.status.set(f"复用识别结果 {time.monotonic()-started:.3f} 秒：{len(self.candidates)} 个候选，无需重新解码")
            if self.refine_after_scan.get() and any(
                    row.get("decision") == "auto" and row.get("accepted") and
                    not row.get("timing_refinement") for row in self.candidates):
                self.refine_timing()
            return

        def work() -> tuple:
            info, events, risks, report = scan_review(path, ignore, decode_mode,
                                                      self._progress_callback, self.cancel_event)
            self.cancel_event.is_set() and self._raise_cancelled()
            return "scan", info, events, key, False, time.monotonic(), risks, report
        self._start_operation(work, "正在识别视频中的流星…")

    def review_ground(self) -> None:
        if self.info is None or self.source_path is None or not self.candidates or self.busy:
            return
        project = copy.deepcopy(self._project_data())
        source = self.source_path
        def work() -> tuple:
            reviewed, report = review_ground_candidates(project, source, self._progress_callback)
            self.cancel_event.is_set() and self._raise_cancelled()
            return "ground_review", reviewed, report, str(source)
        self._start_operation(work, "后台复核明确的地景／车灯风险…")

    def refine_timing(self) -> None:
        """Explicitly refine the loaded project's automatic meteor timing."""
        if self.info is None or self.source_path is None or not self.candidates or self.busy:
            return
        project = copy.deepcopy(self._project_data())
        source = self.source_path
        frame_count = self.info.frames
        before = self._timing_refine_guard()

        def work() -> tuple:
            refined, report = refine_project_video_timing(project, source,
                                                          self._progress_callback, self.cancel_event)
            self.cancel_event.is_set() and self._raise_cancelled()
            if (len(refined.get("candidates", [])) != len(project["candidates"]) or
                    refined.get("manual_ranges") != project["manual_ranges"]):
                raise ValueError("精修结果改变了候选数量或手动区间，已取消应用")
            if any((old.get("decision"), old.get("accepted")) !=
                   (new.get("decision"), new.get("accepted"))
                   for old, new in zip(project["candidates"], refined["candidates"])):
                raise ValueError("精修结果改变了用户判断，已取消应用")
            validate_intervals([VideoInterval(**row) for row in refined["intervals"]], frame_count)
            return "timing_refine", refined, report, str(source), before

        self._start_operation(work, "正在精修自动入选流星首尾与同轨断段…")

    def _timing_refine_guard(self) -> tuple:
        return (str(self.source_path),
                tuple((row.start, row.end, row.kind, row.peak) for row in self.intervals),
                tuple((row.get("frame"), row.get("last_frame"), row.get("decision"),
                       row.get("accepted")) for row in self.candidates),
                tuple(tuple(row) for row in self.manual_ranges))

    def _apply_timing_refine(self, refined: dict, report: dict, source: str, guard: tuple) -> None:
        if source != str(self.source_path) or guard != self._timing_refine_guard():
            self.status.set("精修期间项目已变化，结果未应用；可重新运行")
            return
        previous = self.candidates
        self.candidates = list(refined["candidates"])
        if any((old.get("thumbnail_frame", old["frame"]), old.get("lines")) !=
               (new.get("thumbnail_frame", new["frame"]), new.get("lines"))
               for old, new in zip(previous, self.candidates)):
            self.thumbnail_generation += 1
            self.thumbnail_images.clear()
            self.thumbnail_requested.clear()
            self.candidate_filmstrip.clear_thumbnails()
        for candidate in self.candidates:
            self._normalise_candidate_metrics(candidate)
        self.intervals = normalize_meteor_speed([VideoInterval(**row) for row in refined["intervals"]])
        self.timing_refine_version = TIMING_VERSION
        self._sync_global_peak()
        self._refresh_playback_mapping()
        self._draw_timeline()
        self._show_candidates()
        self._refresh_actions()
        self._schedule_autosave()
        changed = sum((old.get("frame"), old.get("last_frame")) !=
                      (new.get("frame"), new.get("last_frame"))
                      for old, new in zip(previous, self.candidates))
        groups = len({row.get("trajectory_group_id") for row in self.candidates
                      if row.get("trajectory_group_id")})
        self.status.set(f"精修完成：{changed} 条自动候选首尾更新，{groups} 个可信同轨组；"
                        "人工设置保留。请审核后另存项目。")

    def reject_auto_ground(self) -> None:
        if self.info is None or self.busy:
            return
        project = copy.deepcopy(self._project_data())
        def work() -> tuple:
            return "ground_apply", apply_auto_ground_rejection(project)
        self._start_operation(work, "正在移出明确风险的自动入选项…")

    def undo_auto_ground(self) -> None:
        if self.info is None or self.busy:
            return
        project = copy.deepcopy(self._project_data())
        def work() -> tuple:
            return "ground_undo", undo_auto_ground_rejection(project)
        self._start_operation(work, "正在撤回风险自动移出…")

    def _update_ground_review_actions(self) -> None:
        if not hasattr(self, "ground_review_button"):
            return
        loaded = self.info is not None and bool(self.candidates) and not self.busy
        risk = sum(is_ground_review_risk(item) for item in self.candidates)
        active = sum(is_ground_review_risk(item) and item.get("decision") == "auto" and
                     item.get("accepted") for item in self.candidates)
        removed = sum(bool(item.get("ground_auto_removed_restore")) for item in self.candidates)
        self.ground_review_button.configure(state="normal" if loaded else "disabled")
        self.ground_reject_button.configure(state="normal" if loaded and active else "disabled")
        self.ground_undo_button.configure(state="normal" if loaded and removed else "disabled")
        if risk or removed:
            self.ground_review_summary.set(
                f"明确风险 {risk} 条；仍自动入选 {active} 条；已移出可撤回 {removed} 条。"
                "人工确认和手动区间不受一键移出影响。")
        else:
            self.ground_review_summary.set("旧项目可后台复核明确的地景／车灯风险；不会直接改判断或导出。")

    def _apply_ground_project(self, project: dict, label: str) -> None:
        assert self.info is not None
        before = sum(bool(row.get("accepted")) for row in self.candidates)
        frames_before = len(self.rendered_positions) if self.rendered_positions is not None else 0
        self.candidates = list(project["candidates"])
        self.intervals = normalize_meteor_speed([VideoInterval(**row) for row in project["intervals"]])
        self._sync_global_peak()
        self._refresh_playback_mapping()
        self._draw_timeline()
        self._show_candidates()
        self._refresh_actions()
        self._schedule_autosave()
        after = sum(bool(row.get("accepted")) for row in self.candidates)
        frames_after = len(self.rendered_positions) if self.rendered_positions is not None else 0
        duration = (f"成片总时长 {self._timecode(frames_before/self.info.fps)} → "
                    f"{self._timecode(frames_after/self.info.fps)}" if frames_before != frames_after else
                    "成片总时长未变（可能仍有手动区间或其他入选覆盖）")
        self.status.set(f"{label}：自动入选 {before} → {after}；{duration}；候选原始记录保留")

    def _schedule_rescore(self) -> None:
        if self.rescore_after:
            self.after_cancel(self.rescore_after)
        self.rescore_after = self.after(100, self._rescore_cached)

    def _rescore_cached(self) -> None:
        self.rescore_after = None
        if not self.candidates or self.info is None or self.busy:
            return
        threshold = self.sensitivity.get()
        for item in self.candidates:
            if item.get("decision") == "auto":
                if item.get("ground_auto_removed_restore"):
                    item["accepted"] = False
                elif not is_ground_review_risk(item):
                    item["accepted"] = bool(item.get("auto_eligible") and item["score"] >= threshold)
                # A reviewed old project keeps its prior auto verdict until
                # the user explicitly removes it. Risk alone never adds a new
                # automatic selection when the threshold moves.
        self._rebuild_from_candidates(self.current_frame)
        self._refresh_all_candidate_rows()
        if self.selected_candidate_index is not None:
            self._show_candidate_details(self.selected_candidate_index)
        self.status.set(f"已按流星分 {threshold} 重新筛选：{sum(item['accepted'] for item in self.candidates)} 条入选；风险项仍待复核，无需重新解码")

    @staticmethod
    def _raise_cancelled() -> None:
        raise RuntimeError("任务已取消")

    def _progress_callback(self, value: float, message: str) -> None:
        if self.cancel_event.is_set():
            self._raise_cancelled()
        self.messages.put(("progress", value, message))

    def _start_operation(self, work, label: str) -> None:
        if self.playing:
            self._stop_playback()
        self.busy = True
        self.scan_started = time.monotonic() if label.startswith(("正在识别", "正在精修")) else 0.0
        self.cancel_event.clear()
        self._refresh_actions()
        self.cancel_button.configure(state="normal")
        self.cancel_button.pack(side="right", padx=(6, 0))
        self.progress["value"] = 0
        self.status.set(label)

        def run() -> None:
            try:
                self.messages.put(work())
            except Exception as exc:
                self.messages.put(("operation_error", str(exc)))
        self.operation_pool.submit(run)

    def cancel_operation(self) -> None:
        if self.busy:
            self.cancel_event.set()
            self.status.set("正在取消…")

    def _output_path(self) -> tuple[Path, Path, VideoInfo]:
        if self.info is None or self.source_path is None:
            raise ValueError("请先选择视频")
        path = self.source_path
        if not path.is_file():
            raise ValueError("源视频文件不存在")
        output = Path(self.output_dir.get().strip()).expanduser()
        if not self.output_dir.get().strip() or output.resolve() == path.parent.resolve():
            raise ValueError("输出文件夹必须与源视频文件夹分开")
        validate_intervals(self.intervals, self.info.frames)
        return path, output, self.info

    def export_curved(self) -> None:
        if self.busy:
            return
        try:
            source, output, info = self._output_path()
            intervals = [VideoInterval(**asdict(item)) for item in self.effective_intervals]
            result_dir = output / f"{source.stem}_curved_{datetime.now():%Y%m%d_%H%M%S}"
            quality = self.quality.get()
            transition = self._transition_value()
            if ffmpeg_executable() is None:
                raise RuntimeError("没有找到 FFmpeg；请先在设置中配置")
        except Exception as exc:
            show_copyable_error(self.title(), str(exc), parent=self)
            return

        def work() -> tuple:
            result = render_video(source, result_dir / f"{source.stem}_curved.mp4", info, [], 1.0, False,
                                  self._progress_callback, quality, intervals, transition)
            return "export", result
        self._start_operation(work, "正在导出整段变速视频（无声）…")

    def export_clips(self) -> None:
        self._export_clips(False)

    def export_collection(self) -> None:
        self._export_clips(True)

    def _export_clips(self, collection: bool) -> None:
        if self.busy:
            return
        try:
            source, output, info = self._output_path()
            intervals = [VideoInterval(**asdict(item)) for item in self.intervals]
            if not any(item.kind == "meteor" for item in intervals):
                raise ValueError("还没有流星区间；请先识别或手动添加")
            before = float(self.before_seconds.get())
            after = float(self.after_seconds.get())
            merge_nearby = self.merge_nearby.get()
            merge_gap = float(self.merge_gap_seconds.get())
            source_ranges = self._source_ranges()
            selected_clip_ranges(source_ranges, info, before, after, merge_nearby, merge_gap, collection)
            result_dir = output / f"{source.stem}_{'collection' if collection else 'clips'}_{datetime.now():%Y%m%d_%H%M%S_%f}"
            quality = self.quality.get()
            if ffmpeg_executable() is None:
                raise RuntimeError("没有找到 FFmpeg；请先在设置中配置")
        except Exception as exc:
            show_copyable_error(self.title(), str(exc), parent=self)
            return

        def work() -> tuple:
            results = export_ranges(source, result_dir, info, intervals, self._progress_callback,
                                    quality, before, after, collection, self.cancel_event,
                                    source_ranges, merge_nearby, merge_gap)
            return "clips", result_dir, len(results)
        self._start_operation(work, "正在导出流星合集…" if collection else "正在提取流星片段…")

    def _poll(self) -> None:
        self.poll_after = None
        if self.playback is not None:
            for kind, payload, generation in self.playback.poll():
                if generation != self.playback.generation:
                    continue
                if kind == "frame" and self.playing:
                    if self.playback_loading:
                        self.playback_loading = False
                        self._refresh_play_button()
                        self.status.set("待复核候选临时预览（不改变判断或成片）" if
                                        self.preview_temporary_intervals is not None else
                                        "正在预览原片（无声）" if self.play_mode.get() == "source" else
                                        "正在预览整段变速效果（无声）")
                    self.preview_array = payload["image"]
                    self._set_playhead(payload["source_frame"], request_still=False,
                                       output_index=payload.get("output_index") if
                                       self.play_mode.get() == "rendered" and
                                       self.preview_temporary_intervals is None else None)
                    self._show_frame()
                    self._preview_overlay(None)
                elif kind == "status":
                    state = payload.get("state")
                    if state in ("ended", "error"):
                        self.playing = False
                        self.playback_loading = False
                        self._preview_overlay(None)
                        self._draw_locator()
                        self._refresh_play_button()
                        self._schedule_thumbnail_refresh()
                        if state == "ended" and not self.playback_bounded:
                            self.playback_reached_end = True
                            self._update_preview_time_labels()
                    if state in ("ended", "error") and payload.get("message"):
                        self.status.set(payload["message"])
        try:
            for _ in range(40):
                item = self.messages.get_nowait()
                kind = item[0]
                if kind == "frame" and item[1] == self.preview_sequence:
                    self.preview_pending = False
                    next_frame = self.queued_frame
                    self.queued_frame = None
                    if next_frame is not None and (next_frame != item[2] or item[3] != str(self.source_path)):
                        self._request_frame(next_frame)
                    elif item[3] == str(self.source_path):
                        self.preview_array = item[4]
                        self._show_frame()
                        self._preview_overlay(None)
                        if not self.playing:
                            if time.monotonic() >= self._decision_notice_until:
                                self.status.set(f"已定位原片 {item[2] / self.info.fps:.3f} 秒")
                            self._schedule_thumbnail_refresh()
                elif kind == "frame_error" and item[1] == self.preview_sequence:
                    self.preview_pending = False
                    next_frame = self.queued_frame
                    self.queued_frame = None
                    if next_frame is not None:
                        self._request_frame(next_frame)
                    else:
                        self.preview_array = None
                        self.preview_photo = None
                        self.canvas.delete("frame")
                        self._preview_overlay(None)
                        self.canvas.create_text(self.canvas.winfo_width() / 2,
                                                self.canvas.winfo_height() / 2,
                                                text="当前帧读取失败；可重试或播放", fill="#ffffff",
                                                tags="frame")
                        self.status.set(f"预览失败：{item[4]}")
                        self._schedule_thumbnail_refresh()
                elif kind == "progress":
                    self.progress["value"] = item[1]
                    elapsed = max(0, time.monotonic() - self.scan_started)
                    remaining = elapsed * (100 - item[1]) / item[1] if self.scan_started and 0 < item[1] < 100 else 0
                    suffix = f" · 预计剩余 {remaining/60:.1f} 分钟" if self.busy and remaining else ""
                    self.status.set(item[2] + suffix)
                elif kind == "scan":
                    self.busy = False
                    _, info, events, key, cached, started = item[:6]
                    risks = item[6] if len(item) > 6 else []
                    ground_report = item[7] if len(item) > 7 else {}
                    # A decode-mode or bottom-ignore change rescans the same
                    # source; keep explicit judgments for matching tracks.
                    previous = self.candidates if self.source_path == Path(key[0]) else []
                    selected_track = None
                    if self.selected_candidate_index is not None and self.selected_candidate_index < len(previous):
                        old = previous[self.selected_candidate_index]
                        selected_track = (old["frame"], old.get("last_frame", old["frame"]),
                                          tuple(tuple(line) for line in old.get("lines", [])))
                    old_decisions = {(x["frame"], x.get("last_frame", x["frame"]),
                                      tuple(tuple(line) for line in x.get("lines", []))): x
                                     for x in previous if x.get("decision") != "auto"}
                    if not self.candidates:
                        self.manual_ranges = [(x.start, x.end) for x in self.intervals if x.kind == "meteor"]
                    self.info = info
                    self.seek_scale.configure(to=max(1, info.frames - 1))
                    self.scan_cache_key = key
                    self.scan_events = events
                    if not cached:
                        self.timing_refine_version = None
                    if not cached:
                        self.thumbnail_generation += 1
                        self.thumbnail_images.clear()
                        self.thumbnail_requested.clear()
                        self.candidate_filmstrip.clear_thumbnails()
                    self.candidates = candidate_rows(events, info, self.sensitivity.get(), risks)
                    self.selected_candidate_index = next((index for index, candidate in enumerate(self.candidates)
                                                          if selected_track == (candidate["frame"], candidate["last_frame"],
                                                                                tuple(tuple(line) for line in candidate.get("lines", [])))), None)
                    for candidate in self.candidates:
                        match = old_decisions.get((candidate["frame"], candidate["last_frame"],
                                                   tuple(tuple(line) for line in candidate.get("lines", []))))
                        if match:
                            candidate["accepted"] = match["accepted"]
                            candidate["decision"] = match["decision"]
                            candidate["reason"] = match["reason"]
                    # The source review is advisory for old manual decisions;
                    # only fresh automatic selections are suppressed here.
                    auto_project = {"info": asdict(info), "intervals": [],
                                    "manual_ranges": self.manual_ranges,
                                    "candidates": self.candidates}
                    self.candidates = apply_auto_ground_rejection(auto_project)["candidates"]
                    detected = [(x["frame"], min(info.frames, x["last_frame"]+1)) for x in self.candidates if x["accepted"]]
                    self._replace_with_ranges(self.manual_ranges + detected, self.current_frame)
                    if cached:
                        self._refresh_all_candidate_rows()
                        if self.selected_candidate_index is not None:
                            self._show_candidate_details(self.selected_candidate_index)
                    else:
                        self._show_candidates()
                    first = next((i for i, interval in enumerate(self.intervals) if interval.kind == "meteor"), None)
                    if (self.selected_candidate_index is not None and
                            self.candidate_filmstrip.has_index(self._group_lead(self.selected_candidate_index))):
                        self._focus_candidate(self.selected_candidate_index)
                    elif first is not None:
                        self._select_interval(first)
                        self.zoom_selected()
                        self.seek(self.intervals[first].start)
                    self.progress["value"] = 100
                    elapsed = time.monotonic() - started
                    prefix = f"复用识别结果 {elapsed:.2f} 秒" if cached else "识别完成"
                    self.status.set(f"{prefix}：{len(events)} 个候选，{sum(x.kind == 'meteor' for x in self.intervals)} 个流星区间；请检查边界。")
                    if ground_report.get("risk_count"):
                        self.status.set(self.status.get() +
                                        f" 明确地景风险 {ground_report['risk_count']} 条，自动入选已保护。")
                    if cached:
                        self.cache_reuse_count += 1
                    if self.refine_after_scan.get() and any(
                            row.get("decision") == "auto" and row.get("accepted") and
                            not row.get("timing_refinement") for row in self.candidates):
                        # First-stage results are already present. Cancelling
                        # the optional local review leaves them intact.
                        self.refine_timing()
                    else:
                        self._finish_operation()
                elif kind == "ground_review":
                    _, reviewed, report, source = item
                    if source == str(self.source_path) and len(reviewed.get("candidates", [])) == len(self.candidates):
                        for candidate, new in zip(self.candidates, reviewed["candidates"]):
                            candidate["ground_review_risk"] = new.get("ground_review_risk")
                            candidate["ground_review_evidence"] = new.get("ground_review_evidence")
                        self._show_candidates()
                        self._schedule_autosave()
                        self.status.set(f"后台复核完成：明确风险 {report.get('risk_count', 0)} 条；"
                                        f"原自动入选风险 {report.get('auto_selected_risk_count', 0)} 条仍保留，"
                                        "可点击‘移出风险自动入选’并随时撤回。")
                    self._finish_operation()
                elif kind == "timing_refine":
                    if self.cancel_event.is_set():
                        self.status.set("首尾精修已取消，当前项目未改")
                    else:
                        self._apply_timing_refine(item[1], item[2], item[3], item[4])
                        self.progress["value"] = 100
                    self._finish_operation()
                elif kind in ("ground_apply", "ground_undo"):
                    self._apply_ground_project(item[1], "已移出风险自动项" if kind == "ground_apply" else
                                               "已撤回自动移出")
                    self._finish_operation()
                elif kind == "export":
                    self.last_output = Path(item[1])
                    self.status.set(f"导出完成：{item[1]}")
                    self.progress["value"] = 100
                    self._finish_operation()
                elif kind == "same_screen_preview":
                    self.progress["value"] = 100
                    self._finish_operation()
                    self._show_same_screen_preview(item[1], item[2], item[3], item[4], item[5], item[6], item[7])
                    self.status.set(f"同屏预览已打开：1 条背景原片段、{len(item[2]) - 1} 条叠加流星")
                elif kind == "same_screen_export":
                    self.last_output = Path(item[1])
                    self.status.set(f"所选流星同屏导出完成：{item[1]}")
                    self.progress["value"] = 100
                    self._finish_operation()
                elif kind == "clips":
                    self.last_output = Path(item[1])
                    self.status.set(f"已提取 {item[2]} 个流星片段：{item[1]}")
                    self.progress["value"] = 100
                    self._finish_operation()
                elif kind == "thumbnail" and item[1] == self.thumbnail_generation and item[2] == str(self.source_path) and item[3] < len(self.candidates):
                    index = item[3]
                    photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(item[4], cv2.COLOR_BGR2RGB)), master=self)
                    self.thumbnail_images[index] = photo
                    self.thumbnail_images.move_to_end(index)
                    self._show_candidate_thumbnail(index, photo)
                    while len(self.thumbnail_images) > 150:
                        old_index, _old_photo = self.thumbnail_images.popitem(last=False)
                        self.thumbnail_requested.discard(old_index)
                        self._show_candidate_thumbnail(old_index, None)
                elif kind == "operation_error":
                    self.status.set(item[1])
                    if not self.cancel_event.is_set():
                        append_runtime_log("视频流星剪辑任务失败", item[1])
                        show_copyable_error(self.title(), item[1], parent=self)
                    self._finish_operation()
        except queue.Empty:
            pass
        if self.playing and self.playback_loading:
            seconds = int(time.monotonic() - self.playback_started)
            if seconds != self.playback_wait_seconds:
                self.playback_wait_seconds = seconds
                if seconds:
                    self.status.set(f"正在定位并解码预览画面（{seconds} 秒）；再次点击可暂停")
        if self.winfo_exists():
            self.poll_after = self.after(12 if self.playing else 60, self._poll)

    def _finish_operation(self) -> None:
        self.busy = False
        self.cancel_button.configure(state="disabled")
        self.cancel_button.pack_forget()
        self.open_result.configure(state="normal" if self.last_output else "disabled")
        self._refresh_actions()

    def _refresh_actions(self) -> None:
        loaded = self.info is not None and not self.busy
        for widget in (self.scan_button, self.add_button, self.export_button):
            widget.configure(state="normal" if loaded else "disabled")
        self.refine_timing_button.configure(state="normal" if loaded and bool(self.candidates) else "disabled")
        exportable = loaded and any(x.kind == "meteor" for x in self.intervals)
        self.clips_button.configure(state="normal" if exportable else "disabled")
        self.collection_button.configure(state="normal" if exportable else "disabled")
        self._update_ground_review_actions()
        self._refresh_clip_count()
        self._refresh_same_screen_tracks()

    def _open_same_screen_tab(self) -> None:
        if not self.side_shell.winfo_manager():
            self.toggle_side_panel()
        self.side_tabs.select(self.same_screen_tab)
        self._refresh_same_screen_tracks()

    def _same_screen_tab_changed(self, _event=None) -> None:
        if self.side_tabs.select() == str(self.same_screen_tab):
            self.candidate_strip_shell.pack_forget()
            self._refresh_same_screen_tracks()
        elif (self.candidates and self.winfo_height() > 800 and self.winfo_width() > 1280 and
              not self._strip_user_hidden and not self.candidate_strip_shell.winfo_manager()):
            self.candidate_strip_shell.pack(side="bottom", fill="x", pady=(3, 0), before=self.timeline)

    def _refresh_same_screen_tracks(self) -> None:
        if not hasattr(self, "same_screen_list"):
            return
        rows = list_selected_tracks(self._project_data()) if self.info is not None else []
        fingerprints = {row["index"]: self._same_screen_fingerprint(row) for row in rows if row["eligible"]}
        valid = set(fingerprints)
        self.same_screen_indices = [index for index in self.same_screen_indices
                                    if index in valid and next((row.get("overlay_eligible", row["eligible"])
                                                                 for row in rows if row["index"] == index), False)
                                    and self.same_screen_fingerprints.get(index, fingerprints[index]) == fingerprints[index]]
        if (self.same_screen_base_index not in valid or
                (self.same_screen_base_index is not None and
                 self.same_screen_fingerprints.get(self.same_screen_base_index, fingerprints[self.same_screen_base_index]) !=
                 fingerprints[self.same_screen_base_index])):
            self.same_screen_base_index = None
        self.same_screen_fingerprints = {index: fingerprints[index] for index in
                                         self.same_screen_indices + ([self.same_screen_base_index] if self.same_screen_base_index is not None else [])}
        self._same_screen_rows = rows
        self._same_screen_base_choices = [row for row in rows if row["eligible"]]
        self.same_screen_base_combo.configure(values=[f"{row['label']} · 候选 {row['index'] + 1}"
                                                       if row["index"] >= 0 else row["label"]
                                                       for row in self._same_screen_base_choices])
        base = next((row for row in self._same_screen_base_choices
                     if row["index"] == self.same_screen_base_index), None)
        self.same_screen_base_label.set(f"{base['label']} · 候选 {base['index'] + 1}" if base and base['index'] >= 0
                                        else base['label'] if base else "请选择一条保留的背景片段")
        self.same_screen_base_detail.set(
            f"背景：{self.source_path.name} 第 {base['start']}–{base['end'] - 1} 帧，原速播放"
            if base is not None and self.source_path is not None else "尚未指定背景原片段")
        self._same_screen_overlay_rows = [row for row in rows
                                          if row["index"] != self.same_screen_base_index and
                                          row.get("overlay_eligible", row["eligible"])]
        self.same_screen_list.delete(0, "end")
        for row in self._same_screen_overlay_rows:
            note = "" if row["eligible"] else f" · 无法同屏：{row['reason']}"
            self.same_screen_list.insert("end", f"{row['label']} · 候选 {row['index'] + 1}{note}")
        for position, row in enumerate(self._same_screen_overlay_rows):
            if row["index"] in self.same_screen_indices:
                self.same_screen_list.selection_set(position)
        self._update_same_screen_controls()
        self._draw_same_screen_timeline()

    def _same_screen_fingerprint(self, row: dict) -> str:
        if row.get("base_only") or not row.get("members"):
            return json.dumps(("manual_background", row["start"], row["end"]))
        evidence = [(self.candidates[index].get("frame"), self.candidates[index].get("last_frame"),
                     self.candidates[index].get("trajectory_group_id"), self.candidates[index].get("lines"))
                    for index in row["members"]]
        return json.dumps(evidence, sort_keys=True, ensure_ascii=False)

    def _same_screen_base_changed(self, _event=None) -> None:
        position = self.same_screen_base_combo.current()
        self.same_screen_base_index = (self._same_screen_base_choices[position]["index"]
                                       if 0 <= position < len(self._same_screen_base_choices) else None)
        if self.same_screen_base_index is not None:
            self.same_screen_source_bounds = None
            self.same_screen_indices = [index for index in self.same_screen_indices
                                        if index != self.same_screen_base_index]
            row = self._same_screen_base_choices[position]
            self.same_screen_fingerprints[self.same_screen_base_index] = self._same_screen_fingerprint(row)
        self._refresh_same_screen_tracks()
        self._schedule_autosave()

    def _same_screen_selection_changed(self, _event=None) -> None:
        self.same_screen_indices = [self._same_screen_overlay_rows[position]["index"]
                                    for position in self.same_screen_list.curselection()
                                    if self._same_screen_overlay_rows[position]["eligible"]]
        self.same_screen_fingerprints.update({row["index"]: self._same_screen_fingerprint(row)
                                              for row in self._same_screen_overlay_rows
                                              if row["index"] in self.same_screen_indices})
        self._update_same_screen_controls()
        self._draw_same_screen_timeline()
        self._schedule_autosave()

    def _update_same_screen_controls(self) -> None:
        eligible = sum(bool(row.get("overlay_eligible", row["eligible"])) for row in self._same_screen_rows)
        selected = len(self.same_screen_indices)
        self.same_screen_count.set(f"可叠加 {eligible} 条 · 背景 {1 if self.same_screen_base_index is not None else 0} 条 · 叠加 {selected} 条")
        if not self._same_screen_base_choices or eligible < 1:
            self.same_screen_hint.set("需要一条保留的背景片段和至少一条带位置的流星轨迹。")
        elif self.same_screen_base_index is None:
            self.same_screen_hint.set("先选择一颗作背景原片段，再选其他流星叠加。")
        elif selected < 1:
            self.same_screen_hint.set("至少选一颗叠加流星；Ctrl/Command 单击可增减。")
        else:
            self.same_screen_hint.set("背景片段原速播放，叠加流星在区间内随机出场。")
        ready = self.same_screen_base_index is not None and selected >= 1 and not self.busy and self.info is not None
        for button in (self.same_screen_preview_button, self.same_screen_export_button):
            button.configure(state="normal" if ready else "disabled")

    def _same_screen_onset_edited(self) -> None:
        if self._same_screen_time_loading:
            return
        self._draw_same_screen_timeline()
        self._schedule_autosave()

    @staticmethod
    def _same_screen_clock(frame: int, fps: float) -> str:
        seconds = frame / fps
        hours = int(seconds // 3600)
        minutes = int(seconds // 60) % 60
        remain = seconds % 60
        return f"{hours:d}:{minutes:02d}:{remain:05.2f}" if hours else f"{minutes:02d}:{remain:05.2f}"

    def _same_screen_onset_values(self) -> tuple[float, float]:
        minimum = float(self.same_screen_onset_min_seconds.get())
        maximum = float(self.same_screen_onset_max_seconds.get())
        onset_range_frames(minimum, maximum, self.info.fps)
        return minimum, maximum

    def _same_screen_display_bounds(self) -> tuple[int, int] | None:
        if self.info is None or self.same_screen_base_index is None:
            return None
        if self.same_screen_source_bounds is not None:
            return self.same_screen_source_bounds
        base = next((row for row in self._same_screen_rows if row["index"] == self.same_screen_base_index), None)
        if base is None:
            return None
        start = max(0, base["start"] - round(.5 * self.info.fps))
        end = min(self.info.frames, max(base["end"], base["start"] + round(self.info.fps)))
        if self.same_screen_indices:
            try:
                minimum, maximum = self._same_screen_onset_values()
                timing = live_same_screen_timing(self._project_data(),
                    [self.same_screen_base_index, *self.same_screen_indices], self.same_screen_base_index,
                    self.info, onset_min_seconds=minimum, onset_max_seconds=maximum)
                end = timing["source_end"]
            except (ValueError, TypeError):
                pass
        return start, end

    def _draw_same_screen_timeline(self, keep_view: bool = False) -> None:
        if not hasattr(self, "same_screen_timeline"):
            return
        canvas = self.same_screen_timeline
        canvas.delete("all")
        bounds = self._same_screen_display_bounds()
        if bounds is None or self.info is None:
            self.same_screen_range_label.set("先选择背景流星")
            return
        start, end = bounds
        base = next((row for row in self._same_screen_rows if row["index"] == self.same_screen_base_index), None)
        if base is None:
            return
        fps = self.info.fps
        if not keep_view:
            left = max(0, min(start - round(8 * fps), base["start"] - round(8 * fps)))
            right = min(self.info.frames, max(end + round(12 * fps), base["end"] + round(12 * fps),
                                              left + round(20 * fps)))
            self._same_screen_view = (left, max(left + 1, right))
        left, right = self._same_screen_view
        width = max(100, canvas.winfo_width())
        def x_of(frame: int) -> float:
            return 16 + (frame - left) / max(1, right - left) * (width - 32)
        x0, x1 = x_of(start), x_of(end)
        canvas.create_line(16, 29, width - 16, 29, fill="#69747b", width=3)
        canvas.create_rectangle(x0, 18, x1, 39, fill="#516e83", outline="#b8d4e7", width=1)
        canvas.create_rectangle(x_of(base["start"]), 22, x_of(base["end"]), 35,
                                fill="#bdcedb", outline="")
        for x in (x0, x1):
            canvas.create_rectangle(x - 4, 13, x + 4, 44, fill="#edf5fa", outline="#263139")
        if self.same_screen_indices:
            try:
                first, last = onset_range_frames(*self._same_screen_onset_values(), fps)
                a = x_of(min(right + 1, start + first))
                b = x_of(min(right + 1, start + last))
                color = "#d9c976"
                if 16 <= a <= width - 16:
                    canvas.create_line(a, 3, a, 12, fill=color, width=2, tags="onset_range")
                if a != b and 16 <= b <= width - 16:
                    canvas.create_line(b, 3, b, 12, fill=color, width=2, tags="onset_range")
                if a != b and a < width - 16 and b > 16:
                    canvas.create_line(max(16, a), 6, min(width - 16, b), 6,
                                       fill=color, width=2, tags="onset_range")
            except (ValueError, TypeError):
                pass
        self.same_screen_range_label.set(
            f"原片 {self._same_screen_clock(start, fps)} → {self._same_screen_clock(end, fps)} · {(end - start) / fps:.2f} 秒")

    def _same_screen_timeline_press(self, event) -> None:
        bounds = self._same_screen_display_bounds()
        if bounds is None:
            return
        left, right = self._same_screen_view
        width = max(100, self.same_screen_timeline.winfo_width()) - 32
        positions = [16 + (frame - left) / max(1, right - left) * width for frame in bounds]
        nearest = min(range(2), key=lambda index: abs(event.x - positions[index]))
        if abs(event.x - positions[nearest]) <= 13:
            self._same_screen_drag_handle = "left" if nearest == 0 else "right"
            self._same_screen_drag_bounds = bounds

    def _same_screen_timeline_drag(self, event) -> None:
        if self._same_screen_drag_handle is None or self.info is None:
            return
        left, right = self._same_screen_view
        width = max(100, self.same_screen_timeline.winfo_width()) - 32
        frame = round(left + (event.x - 16) / width * (right - left))
        start, end = self.same_screen_source_bounds or self._same_screen_drag_bounds
        base = next((row for row in self._same_screen_rows if row["index"] == self.same_screen_base_index), None)
        if base is None:
            return
        if self._same_screen_drag_handle == "left":
            proposed = max(0, min(frame, base["start"], end - 1))
            if self.same_screen_indices:
                try:
                    minimum, maximum = self._same_screen_onset_values()
                    live_same_screen_timing(self._project_data(),
                        [self.same_screen_base_index, *self.same_screen_indices], self.same_screen_base_index,
                        self.info, background_bounds=(proposed, end),
                        onset_min_seconds=minimum, onset_max_seconds=maximum)
                except (ValueError, TypeError) as exc:
                    self.status.set(str(exc))
                    return
            start = proposed
        else:
            required = base["end"]
            end = min(self.info.frames, max(frame, required))
            if self.same_screen_indices:
                try:
                    minimum, maximum = self._same_screen_onset_values()
                    live_same_screen_timing(self._project_data(),
                        [self.same_screen_base_index, *self.same_screen_indices], self.same_screen_base_index,
                        self.info, background_bounds=(start, end),
                        onset_min_seconds=minimum, onset_max_seconds=maximum)
                except SameScreenBackgroundTooShort as exc:
                    required = exc.required_source_end
                    if required > self.info.frames:
                        self.status.set(str(exc))
                        return
                    end = required
                except (ValueError, TypeError) as exc:
                    self.status.set(str(exc))
                    return
            if frame < required:
                self.status.set("背景末端已限制：需播完所选流星")
        self.same_screen_source_bounds = (start, end)
        self._draw_same_screen_timeline(keep_view=True)

    def _same_screen_timeline_release(self, _event) -> None:
        if self._same_screen_drag_handle is not None:
            self._same_screen_drag_handle = None
            self._draw_same_screen_timeline()
            self._schedule_autosave()

    def _same_screen_request(self) -> tuple | None:
        if self.busy:
            return None
        self._refresh_same_screen_tracks()
        base = self.same_screen_base_index
        indices = ([base] if base is not None else []) + list(self.same_screen_indices)
        if base is None or len(indices) < 2:
            self.status.set("请选一颗背景流星和至少一颗叠加流星")
            return None
        try:
            minimum, maximum = self._same_screen_onset_values()
        except ValueError:
            self.status.set("随机出场区间须填非负秒数，结束不能早于开始")
            self.same_screen_onset_min_entry.focus_set()
            return None
        bounds = self.same_screen_source_bounds
        project = copy.deepcopy(self._project_data())
        try:
            timing = live_same_screen_timing(project, indices, base, self.info,
                                             background_bounds=bounds, onset_min_seconds=minimum,
                                             onset_max_seconds=maximum)
            source = Path(project["video_path"])
            source_stat = source.stat()
        except (OSError, ValueError) as exc:
            self.status.set(str(exc))
            return None
        self.same_screen_range_label.set(
            f"原片 {self._same_screen_clock(timing['source_start'], self.info.fps)} → "
            f"{self._same_screen_clock(timing['source_end'], self.info.fps)} · "
            f"{timing['output_frames'] / self.info.fps:.2f} 秒 · 原速")
        identity = (str(source.resolve()), source_stat.st_size, source_stat.st_mtime_ns,
                    project.get("info"), project.get("candidates"), project.get("manual_ranges"),
                    indices, base)
        cache_key = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        if cache_key != self._same_screen_cache_key:
            self._same_screen_cache_key = cache_key
            self._same_screen_layer_cache = {}
        return project, indices, base, bounds, minimum, maximum, timing, self._same_screen_layer_cache

    def preview_selected_same_screen(self) -> None:
        request = self._same_screen_request()
        if request is None:
            return
        project, indices, base, bounds, minimum, maximum, timing, layer_cache = request

        def work() -> tuple:
            info, clips, background, suppressed = prepare_live_same_screen(
                project, indices, base, self._progress_callback, self.cancel_event,
                layer_cache=layer_cache, background_bounds=bounds,
                onset_min_seconds=minimum, onset_max_seconds=maximum)
            offsets = timing["overlay_offsets"]
            return ("same_screen_preview", info, clips, background, suppressed,
                    Path(project["video_path"]), offsets,
                    (timing["source_start"], timing["source_end"]))

        self._start_operation(work, "正在准备已选流星同屏预览…")

    def export_selected_same_screen(self) -> None:
        request = self._same_screen_request()
        if request is None:
            return
        try:
            source, output, _info = self._output_path()
            if ffmpeg_executable() is None:
                raise RuntimeError("没有找到 FFmpeg；请先在设置中配置")
            result_dir = output / f"{source.stem}_same_screen_{datetime.now():%Y%m%d_%H%M%S_%f}"
            destination = result_dir / f"{source.stem}_same_screen.mp4"
        except Exception as exc:
            show_copyable_error(self.title(), str(exc), parent=self)
            return
        project, indices, base, bounds, minimum, maximum, _timing, layer_cache = request
        quality = self.quality.get()

        def work() -> tuple:
            result = render_selected_same_screen(project, indices, base, destination,
                                                 self._progress_callback, quality, self.cancel_event,
                                                 layer_cache=layer_cache,
                                                 background_bounds=bounds,
                                                 onset_min_seconds=minimum,
                                                 onset_max_seconds=maximum)
            return "same_screen_export", result

        self._start_operation(work, "正在导出所选流星同屏视频…")

    def _show_same_screen_preview(self, info: VideoInfo, clips: list, background: np.ndarray | None,
                                  suppressed: list, video_path: Path, offsets: dict[int, int],
                                  source_bounds: tuple[int, int] | None) -> None:
        if self._same_screen_preview_window is not None and self._same_screen_preview_window.winfo_exists():
            self._same_screen_preview_window.destroy()
        producer = SameScreenPreview(background, clips, info, False, video_path,
                                     clips[0].start_frame, suppressed, overlay_offsets=offsets,
                                     base_source_bounds=source_bounds)
        clip_count = len(clips)
        dialog = tk.Toplevel(self)
        self._same_screen_preview_window = dialog
        dialog.title("实拍流星同屏预览")
        dialog.geometry("980x690")
        dialog.minsize(540, 390)
        player = ttk.Frame(dialog, padding=8)
        player.pack(fill="both", expand=True)
        canvas = tk.Canvas(player, background="#181818", highlightthickness=0)
        canvas.pack(fill="both", expand=True)
        controls = ttk.Frame(player)
        controls.pack(fill="x", pady=(5, 0))
        playing = [True]
        index = [0]
        frame_photo = [None]
        tick_after = [None]
        position = tk.StringVar(value="正在准备预览画面…")
        play_button = ttk.Button(controls, text="暂停", command=lambda: toggle())
        play_button.pack(side="left")
        ttk.Label(controls, textvariable=position).pack(side="left", padx=(10, 0))
        ttk.Button(controls, text="关闭预览", command=dialog.destroy).pack(side="right")

        def toggle() -> None:
            playing[0] = not playing[0]
            play_button.configure(text="暂停" if playing[0] else "播放")

        def tick() -> None:
            tick_after[0] = None
            if not dialog.winfo_exists():
                return
            if producer.error is not None:
                position.set(f"预览失败：{producer.error}")
                return
            producer.request(index[0])
            frame = producer.get(index[0])
            if frame is not None:
                width = max(1, canvas.winfo_width())
                height = max(1, canvas.winfo_height())
                scale = min(width / frame.shape[1], height / frame.shape[0], 1.0)
                size = (max(1, round(frame.shape[1] * scale)), max(1, round(frame.shape[0] * scale)))
                shown = cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if size != (frame.shape[1], frame.shape[0]) else frame
                frame_photo[0] = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB)), master=dialog)
                canvas.delete("all")
                canvas.create_image(width // 2, height // 2, image=frame_photo[0])
                position.set(f"同屏 {index[0] / info.fps:.2f} / {producer.total / info.fps:.2f} 秒 · {clip_count} 条")
                if playing[0]:
                    index[0] = (index[0] + 1) % producer.total
            tick_after[0] = dialog.after(max(15, round(1000 / info.fps)), tick)

        def close() -> None:
            if tick_after[0] is not None:
                dialog.after_cancel(tick_after[0])
            producer.close()
            if self._same_screen_preview_window is dialog:
                self._same_screen_preview_window = None

        dialog.bind("<Destroy>", lambda event: close() if event.widget is dialog else None, add="+")
        dialog.after(60, tick)

    def choose_output(self) -> None:
        path = filedialog.askdirectory(parent=self)
        if path:
            self.output_dir.set(path)
            self._schedule_autosave()

    def open_output(self) -> None:
        if self.last_output:
            open_folder(self.last_output)

    def _project_data(self) -> dict:
        return {"version": 3, "workflow": "meteor_intervals", "video_path": str(self.source_path or self.video_path.get()),
                "output_dir": self.output_dir.get(), "info": asdict(self.info) if self.info else None,
                "intervals": [asdict(item) for item in self.intervals],
                "sensitivity": self.sensitivity.get(), "ignore_bottom": self.ignore_bottom.get(),
                "decode_mode": self.decode_mode.get(),
                "refine_after_scan": self.refine_after_scan.get(),
                "timing_refine_version": self.timing_refine_version,
                "quality": self.quality.get(), "before_seconds": self.before_seconds.get(),
                "after_seconds": self.after_seconds.get(), "transition_seconds": f"{self._applied_transition_seconds:g}",
                "candidates": self.candidates,
                "candidate_score_version": SCORE_VERSION,
                "candidate_sort_key": self.candidate_sort_key,
                "candidate_sort_desc": self.candidate_sort_desc,
                "candidate_filter": self.candidate_filter.get(),
                "same_screen_indices": list(self.same_screen_indices),
                "same_screen_base_index": self.same_screen_base_index,
                "same_screen_source_bounds": list(self.same_screen_source_bounds) if self.same_screen_source_bounds else None,
                "same_screen_onset_min_seconds": self.same_screen_onset_min_seconds.get(),
                "same_screen_onset_max_seconds": self.same_screen_onset_max_seconds.get(),
                "same_screen_fingerprints": {str(index): value for index, value in self.same_screen_fingerprints.items()},
                "selected_candidate_index": self.selected_candidate_index,
                "manual_ranges": self.manual_ranges, "merge_nearby": self.merge_nearby.get(),
                "merge_gap_seconds": f"{self._applied_merge_gap_seconds:g}"}

    def _schedule_autosave(self) -> None:
        if self.info is None or not hasattr(self, "autosave_file"):
            return
        if self.autosave_after:
            self.after_cancel(self.autosave_after)
        self.autosave_after = self.after(800, self._write_autosave)

    def _write_autosave(self) -> None:
        self.autosave_after = None
        try:
            self.autosave_file.write_text(json.dumps(self._project_data(), ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            append_runtime_log("视频区间自动保存失败", str(exc))

    def save_project(self) -> None:
        if self.info is None:
            self.status.set("请先选择视频")
            return
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".json", filetypes=[("视频区间项目", "*.json")], initialfile="流星剪辑区间.json")
        if path:
            Path(path).write_text(json.dumps(self._project_data(), ensure_ascii=False, indent=2), encoding="utf-8")
            self.status.set(f"项目已保存：{path}")

    def load_project(self) -> None:
        path = filedialog.askopenfilename(parent=self, filetypes=[("视频区间项目", "*.json"), ("所有文件", "*.*")])
        if path:
            self._load_project(Path(path))

    def restore_autosave(self) -> None:
        if self.autosave_file.is_file():
            self._load_project(self.autosave_file)
        else:
            self.status.set("没有可恢复的区间编辑")

    def _load_project(self, path: Path) -> None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("workflow") != "meteor_intervals":
                raise ValueError("这不是视频流星剪辑的区间项目")
            self.video_path.set(data["video_path"])
            if not self.open_path():
                raise ValueError("项目的源视频无法打开")
            if self.autosave_after:
                self.after_cancel(self.autosave_after)
                self.autosave_after = None
            data["info"] = asdict(self.info)
            data = rescore_project_data(data)
            restored = normalize_meteor_speed([VideoInterval(**item) for item in data["intervals"]])
            validate_intervals(restored, self.info.frames)
            self.intervals = restored
            self._sync_global_peak()
            self.output_dir.set(data.get("output_dir") or self.output_dir.get())
            self.sensitivity.set(int(data.get("sensitivity", 50)))
            if self.rescore_after:
                self.after_cancel(self.rescore_after)
                self.rescore_after = None
            self.ignore_bottom.set(float(data.get("ignore_bottom", 0)))
            mode = data.get("decode_mode", "auto")
            self.decode_mode.set(mode if mode in ("auto", "cpu", "nvidia", "hybrid") else "auto")
            self.refine_after_scan.set(bool(data.get("refine_after_scan", True)))
            self.timing_refine_version = data.get("timing_refine_version")
            self.quality.set(data.get("quality", ENCODING_QUALITIES[0]))
            self.before_seconds.set(str(data.get("before_seconds", 2)))
            self.after_seconds.set(str(data.get("after_seconds", 2)))
            try:
                transition = float(data.get("transition_seconds", 1))
                if not math.isfinite(transition) or not 0 <= transition <= 60:
                    raise ValueError()
            except (TypeError, ValueError):
                transition = 1.0
            self._applied_transition_seconds = transition
            self.transition_seconds.set(f"{transition:g}")
            self.merge_nearby.set(bool(data.get("merge_nearby", True)))
            try:
                merge_gap = float(data.get("merge_gap_seconds", 1))
                if not math.isfinite(merge_gap) or not 0 <= merge_gap <= 60:
                    raise ValueError()
            except (TypeError, ValueError):
                merge_gap = 1.0
            self._applied_merge_gap_seconds = merge_gap
            self.merge_gap_seconds.set(f"{merge_gap:g}")
            self.candidates = list(data.get("candidates", []))
            stored_same_screen = data.get("same_screen_indices")
            if isinstance(stored_same_screen, list):
                self.same_screen_indices = [value for value in stored_same_screen if isinstance(value, int)]
            base_index = data.get("same_screen_base_index")
            self.same_screen_base_index = base_index if isinstance(base_index, int) else None
            minimum, maximum = _saved_same_screen_onset_range(data)
            self._same_screen_time_loading = True
            self.same_screen_onset_min_seconds.set(minimum)
            self.same_screen_onset_max_seconds.set(maximum)
            self._same_screen_time_loading = False
            saved_bounds = data.get("same_screen_source_bounds")
            self.same_screen_source_bounds = (tuple(saved_bounds) if isinstance(saved_bounds, list) and
                len(saved_bounds) == 2 and all(isinstance(value, int) for value in saved_bounds) else None)
            stored_fingerprints = data.get("same_screen_fingerprints") or {}
            if isinstance(stored_fingerprints, dict):
                self.same_screen_fingerprints = {int(index): value for index, value in stored_fingerprints.items()
                                                  if str(index).lstrip("-").isdigit() and isinstance(value, str)}
            for candidate in self.candidates:
                self._normalise_candidate_metrics(candidate)
            sort_key = data.get("candidate_sort_key", "time")
            self.candidate_sort_key = sort_key if sort_key in SORT_LABELS else "time"
            self.candidate_sort_desc = bool(data.get("candidate_sort_desc", False))
            saved_filter = data.get("candidate_filter", "重点")
            self.candidate_filter.set(saved_filter if saved_filter in ("重点", "入选", "待复核", "干扰/排除", "全部") else "重点")
            self.candidate_sort_label.set(SORT_LABELS[self.candidate_sort_key])
            self.sort_order_button.configure(text="改为升序" if self.candidate_sort_desc else "改为降序")
            index = data.get("selected_candidate_index")
            self.selected_candidate_index = index if isinstance(index, int) and 0 <= index < len(self.candidates) else None
            self.manual_ranges = [tuple(x) for x in data.get("manual_ranges", [])]
            if self.same_screen_source_bounds is None:
                try:
                    legacy_length = float(data.get("same_screen_background_seconds", 0))
                    if math.isfinite(legacy_length) and legacy_length > 0 and self.same_screen_base_index is not None:
                        prior_timing = live_same_screen_timing(data,
                            [self.same_screen_base_index, *self.same_screen_indices],
                            self.same_screen_base_index, self.info,
                            float(data.get("same_screen_stagger_seconds", 0)), legacy_length)
                        self.same_screen_source_bounds = (prior_timing["source_start"], prior_timing["source_end"])
                except (TypeError, ValueError):
                    pass
            self._refresh_playback_mapping()
            self._show_candidates()
            if self.selected_candidate_index is not None and self.candidate_filmstrip.has_index(self._group_lead(self.selected_candidate_index)):
                self._focus_candidate(self.selected_candidate_index)
            else:
                self._select_interval(next((i for i, item in enumerate(restored) if item.kind == "meteor"), 0))
            self._refresh_actions()
            self.status.set(f"已载入区间项目：{path.name}；流星可逐颗慢放，已按相对分重新筛选")
            self._schedule_autosave()
        except Exception as exc:
            show_copyable_error(self.title(), f"载入失败：{exc}", parent=self)

    def _request_close(self) -> None:
        if self._same_screen_preview_window is not None and self._same_screen_preview_window.winfo_exists():
            self._same_screen_preview_window.destroy()
        self._restore_shortcut_ime()
        self._stop_playback(close=True)
        self.cancel_event.set()
        self.thumbnail_generation += 1
        if self.autosave_after:
            self.after_cancel(self.autosave_after)
            self._write_autosave()
        if self.rescore_after:
            self.after_cancel(self.rescore_after)
        if self.poll_after:
            self.after_cancel(self.poll_after)
        if self._time_layout_after:
            self.after_cancel(self._time_layout_after)
            self._time_layout_after = None
        if self.thumbnail_after:
            self.after_cancel(self.thumbnail_after)
        self.preview_pool.shutdown(wait=False, cancel_futures=True)
        self.thumbnail_pool.shutdown(wait=False, cancel_futures=True)
        self.operation_pool.shutdown(wait=False, cancel_futures=True)
        self.destroy()
