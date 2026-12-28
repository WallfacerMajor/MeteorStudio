"""Temporal meteor screening without a pre-existing clean base image."""

from __future__ import annotations

import json
import hashlib
import os
import queue
import re
import shutil
import time
import math
import threading
import weakref
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import psutil
import rawpy
import tifffile
import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, ttk
from PIL import Image, ImageOps, ImageTk
from composite_material_list import middle_elide
from threadpoolctl import threadpool_limits
from platform_utils import open_folder
from error_dialog import append_runtime_log, show_copyable_error, show_runtime_log
from meteor_detection import (
    ML_FEATURE_NAMES,
    calibrate_secondary_candidate_scores,
    candidate_feature_vector,
    fixed_position_repeat_ids,
    predict_gradient_boosting,
    prepare_ml_maps,
)
from background_tasks import BackgroundTaskScheduler, CancellationToken
from ui_navigation import keep_tree_row_in_navigation_runway
from screening_selection import (
    candidate_feedback_records, confirmed_track_item, decision_label, keeps_photo,
    label_candidates, retained_results,
    score_cutoff, selection_summary,
)

from meteor_screening_core import *
from screening_selection import (add_manual_track, remove_candidates,
                                 review_candidate_labels, sync_photo_decision_from_candidates)


def _autosave_dataclass_fields(value):
    """Serialize only declared fields, without deep copying the whole batch."""
    if not is_dataclass(value) or isinstance(value, type):
        raise TypeError(f"Not JSON serializable: {type(value).__name__}")
    return {item.name: getattr(value, item.name) for item in fields(value)}

class MeteorScreeningWindow(tk.Toplevel):
    def __init__(
        self, master: tk.Misc,
        return_callback: Callable[[Path], None] | None = None,
    ):
        super().__init__(master)
        self.return_callback = return_callback
        self.title("流星批量筛选（无需底图）")
        self.geometry("1280x820")
        self.minsize(980, 650)
        self.source_dir = tk.StringVar()
        self.output_dir = tk.StringVar()
        self.last_export_dir = tk.StringVar()
        # User-facing sensitivity is intentionally the inverse of the internal
        # score cutoff: moving right always means “show me more candidates”.
        self.sensitivity = tk.IntVar(value=42)
        self.sensitivity_hint = tk.StringVar(value="标准 · 平衡漏检和误选")
        self.analysis_mode = tk.StringVar(value="标准两阶段")
        self.analysis_mode_note = tk.StringVar(value="仔细检查明显流星，适合常规筛选。")
        self.filter_name = tk.StringVar()
        self.filter_status = tk.StringVar(value="全部状态")
        self.filter_label = tk.StringVar(value="全部标签")
        self.filter_score_min = tk.IntVar(value=0)
        self.filter_score_max = tk.IntVar(value=100)
        self.filter_summary = tk.StringVar(value="显示 0/0")
        self.handoff_summary = tk.StringVar(value="将带入 0 张（含自动保留）")
        self.filter_snapshot_hint = tk.StringVar(value="")
        self.filter_snapshot_dirty = False
        self.filter_after_id: str | None = None
        self._review_filter_restore: tuple[str, str, str, int, int] | None = None
        self._review_filter_selected: str | None = None
        self.filtered_result_indices: list[int] = []
        self._filter_hidden_selection: tuple[list[ScreeningResult], str] | None = None
        self._filter_hidden_view: tuple[list[ScreeningResult], str, float, float, float] | None = None
        self._filter_auto_selected_path: str | None = None
        self._filter_see_after: str | None = None
        self._visible_paths_snapshot: tuple[list[int], list[ScreeningResult], list[str]] | None = None
        self._export_eligibility_snapshot: tuple[list[ScreeningResult], dict, int, bool] | None = None
        self._preview_failed_path: str | None = None
        self._proxy_preview_failed: set[str] = set()
        self._proxy_preview_versions: dict[str, int] = {}
        # Tk item updates cross the Tcl boundary. Keep the last rendered row
        # so a repeated filter/sensitivity refresh only touches changed rows.
        self._rendered_review_rows: dict[int, dict] = {}
        self._rendered_review_paths: dict[int, str] = {}
        self.list_sort_key = "time"
        self.list_sort_desc = False
        self.status = tk.StringVar(value="")
        self.status_display = tk.StringVar(value="")
        self.summary = tk.StringVar(value="尚未分析")
        self.files: list[Path] = []
        self._file_membership_snapshot: tuple[list[Path], set[str]] | None = None
        self.results: list[ScreeningResult] = []
        self._results_source_key = ""
        self._review_archives: dict[str, dict] = {}
        self._dirty_review_archives: set[str] = set()
        self._review_restore_after: str | None = None
        self.results_algorithm_version = SCREENING_ALGORITHM_VERSION
        self.decisions: dict[str, str] = {}
        self.decision_sources: dict[str, str] = {}
        self.active_candidates: dict[str, int] = {}
        self.selected_candidates: dict[str, set[int]] = {}
        self.candidate_multi_select_mode = tk.BooleanVar(value=False)
        proxy_budget, full_budget = screening_memory_budgets()
        self.preview_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.preview_cache_bytes = 0
        self.preview_cache_budget = proxy_budget
        # Camera display pixels must not be replaced by an analysis render
        # (e.g. highest-precision LibRaw's automatic exposure).
        self.display_preview_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.proxy_preview_loading: set[str] = set()
        self.proxy_preview_active_path: str | None = None
        self._proxy_preview_lock = threading.Lock()
        self._proxy_preview_pending: list[str] = []
        self._proxy_preview_inflight: str | None = None
        self._proxy_preview_completed: set[str] = set()
        self._proxy_preview_worker_running = False
        self._proxy_preview_epoch = 0
        self.full_preview_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.full_preview_cache_bytes = 0
        self.full_preview_cache_budget = full_budget
        self.full_preview_loading: set[str] = set()
        self.full_preview_active_path: str | None = None
        self.full_preview_window_paths: list[str] = []
        self._full_preview_lock = threading.Lock()
        self._full_preview_pending: list[str] = []
        self._full_preview_inflight: str | None = None
        self._full_preview_epoch = 0
        self._full_preview_worker_running = False
        self._full_preview_failed: set[str] = set()
        self._full_preview_last_index: int | None = None
        self._full_preview_direction = 1
        self.analysis_generation = 0
        self.analysis_running = False
        self.export_running = False
        self.analysis_cancel_pending = False
        self._analysis_pause_requested = False
        self._analysis_token = None
        self._checkpoint_probe_generation = 0
        self._checkpoint_preserve_preview_failure_probe: int | None = None
        self._resume_available = False
        self.export_cancel_pending = False
        self.active_export_dir: Path | None = None
        self.use_original_preview = tk.BooleanVar(value=False)
        self.preview_photo: ImageTk.PhotoImage | None = None
        self.preview_render_rgb: np.ndarray | None = None
        self.preview_path: str | None = None
        self._empty_analysis_overlay_state: tuple[str, str, float | None] | None = None
        self._empty_analysis_overlay_drawn = None
        self.preview_zoom = 1.0
        self.preview_pan_x = 0.0
        self.preview_pan_y = 0.0
        self.preview_drag_start: tuple[int, int] | None = None
        self.preview_drag_origin: tuple[float, float] | None = None
        self.preview_dragged = False
        self.preview_resize_after: str | None = None
        self.show_candidate_marks = tk.BooleanVar(value=True)
        self.candidate_marks_temporarily_hidden = False
        self._review_pressed_keys: set[str] = set()
        self.manual_mark_mode = False
        self.manual_mark_start: tuple[int, int] | None = None
        self.manual_mark_label = tk.StringVar(value="补标流星")
        self.candidate_status = tk.StringVar(value="")
        self.photo_decision_status = tk.StringVar(value="")
        self.autosave_status = tk.StringVar(value="自动保存：等待修改")
        self.autosave_after_id: str | None = None
        self._restoring_autosave = False
        self.work_queue: queue.Queue = queue.Queue()
        self._queue_after_id: str | None = None
        self._queue_after_delay = 120
        self._queue_polling = False
        self._preview_wait_path: str | None = None
        self._preview_wait_started = 0.0
        self.background_tasks = BackgroundTaskScheduler(
            max_workers=3, thread_name_prefix="meteor-screening"
        )
        self._build_ui()
        self.last_export_dir.trace_add("write", lambda *_: self._update_last_export_visibility())
        self.source_dir.trace_add("write", lambda *_: self._update_empty_open())
        self._update_last_export_visibility()
        self.after_idle(self._update_empty_open)
        from action_icons import iconize_actions
        iconize_actions(self)
        self.minsize(980, 650)
        style = ttk.Style(self)
        style.configure("Screening.Filter.Icon.TButton", padding=(4, 3))
        style.map("Screening.Filter.Icon.TButton", background=[
            ("selected", "#38566a"), ("pressed", "#34536a"),
            ("active", "#3b4045"),
        ])
        self.unconfirmed_filter_button.configure(style="Screening.Filter.Icon.TButton")
        for variable in (
            self.filter_name, self.filter_status, self.filter_label,
            self.filter_score_min, self.filter_score_max,
        ):
            variable.trace_add("write", self._filters_changed)
        self.source_dir.trace_add("write", self._source_directory_changed)
        self.analysis_mode.trace_add("write", self._analysis_mode_changed)
        self.output_dir.trace_add("write", lambda *_args: self._schedule_autosave())
        self.protocol("WM_DELETE_WINDOW", self._close_window)
        self._restore_autosave()
        self._schedule_queue_poll(120)
        startup_source = self.source_dir.get()
        startup_mode = self.analysis_mode.get()
        startup_probe = self._checkpoint_probe_generation
        self.after(350, lambda: self._resume_analysis_checkpoint() if (
            self.source_dir.get() == startup_source
            and self.analysis_mode.get() == startup_mode
            and self._checkpoint_probe_generation == startup_probe
        ) else None)

    def destroy(self) -> None:
        from ui_navigation import cancel_widget_timers
        if self._queue_after_id is not None:
            self.after_cancel(self._queue_after_id)
            self._queue_after_id = None
        cancel_widget_timers(self)
        self._stop_full_preview_work()
        scheduler = getattr(self, "background_tasks", None)
        if scheduler is not None:
            scheduler.shutdown(wait=False)
            self.background_tasks = None
        super().destroy()

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)
        header = ttk.Frame(root)
        header.pack(fill="x", pady=(0, 8))
        ttk.Label(header, text="流星批量筛选", style="Title.TLabel").pack(side="left")
        ttk.Button(header, text="打开合成工作区", command=self._return_to_composer).pack(side="right")

        inspector = ttk.Frame(root, width=230)
        self.edit_inspector = inspector
        inspector.pack(side="right", fill="y", padx=(10, 0))
        inspector.pack_propagate(False)
        quick_actions = ttk.Frame(header)
        quick_actions.pack(side="right", padx=(0, 8))
        ttk.Button(quick_actions, text="打开照片", command=self._browse_source).grid(row=0, column=0, sticky="ew")
        self.analyze_button = ttk.Button(quick_actions, text="开始分析", command=self.analyze, style="Primary.TButton")
        self.analyze_button._keep_text_action = True
        self.analyze_button.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        self.export_button = ttk.Button(quick_actions, text="导出已选", command=self.copy_selected)
        self.export_button.grid(row=0, column=2, sticky="ew", padx=(4, 0))
        self.cancel_button = ttk.Button(
            quick_actions, text="暂停分析", width=8,
            command=self.cancel_task, state="disabled",
        )
        self.cancel_button.grid(row=0, column=3, sticky="ew", padx=(4, 0))
        handoff_group = ttk.LabelFrame(inspector, text="交接已选照片到下一步", padding=8)
        self.handoff_group = handoff_group
        handoff_fields = ttk.Frame(handoff_group)
        handoff_fields.pack(fill="x")
        handoff_actions = ttk.Frame(handoff_group)
        align_next = ttk.Button(handoff_actions, text="进入星空对齐", command=self._enter_alignment)
        self.align_next_button = align_next
        align_next._keep_text_action = True
        align_next.grid(row=0, column=0, sticky="ew")
        compose_next = ttk.Button(handoff_actions, text="进入流星合成", command=self._enter_composer)
        self.compose_next_button = compose_next
        compose_next._keep_text_action = True
        compose_next.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        handoff_actions.columnconfigure(0, weight=1)
        handoff_summary_widget = ttk.Label(handoff_group, textvariable=self.handoff_summary)
        settings = ttk.LabelFrame(inspector, text="输入与分析", padding=8)
        self.screening_settings = settings
        settings.pack(fill="x")
        self._path_row(settings, 0, "连续照片文件夹", self.source_dir,
                       self._browse_source, browse=False)
        ttk.Label(settings, text="筛选灵敏度").grid(row=4, column=0, sticky="w", pady=(7, 0))
        ttk.Label(settings, text="候选更少").grid(row=5, column=0, sticky="w")
        ttk.Label(settings, text="候选更多").grid(row=5, column=1, sticky="e")
        sensitivity_scale = ttk.Scale(
            settings, from_=5, to=95, variable=self.sensitivity, orient="horizontal",
            command=self._sensitivity_changed,
        )
        sensitivity_scale.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(3, 0))
        from workspace_layout import enable_slider_editing
        enable_slider_editing(sensitivity_scale)
        ttk.Label(settings, textvariable=self.sensitivity_hint).grid(row=7, column=0, columnspan=2, sticky="w")
        ttk.Label(settings, text="分析模式").grid(row=8, column=0, sticky="w", pady=(6, 0))
        analysis_mode = ttk.Combobox(
            settings, textvariable=self.analysis_mode, state="readonly", width=8,
            values=("快速预筛", "标准两阶段", "标准＋弱迹复核", "最高精度"),
        )
        self.analysis_mode_combo = analysis_mode
        analysis_mode.grid(row=9, column=0, columnspan=2, sticky="ew", pady=(3, 0))
        analysis_mode.bind("<<ComboboxSelected>>", lambda _event: self._schedule_autosave())
        self.analysis_mode_note_label = ttk.Label(
            settings, textvariable=self.analysis_mode_note, wraplength=220,
        )
        self.analysis_mode_note_label.grid(row=10, column=0, columnspan=2, sticky="w", pady=(3, 0))
        self._path_row(handoff_fields, 0, "筛选结果保存位置", self.output_dir, self._browse_output)
        self.last_export_label = ttk.Label(handoff_fields, text="最近导出")
        self.last_export_label.grid(row=2, column=0, columnspan=2, sticky="w", pady=(7, 0))
        self.last_export_entry = ttk.Entry(handoff_fields, textvariable=self.last_export_dir, state="readonly", width=12)
        self.last_export_entry.grid(
            row=3, column=0, columnspan=2, sticky="ew", pady=(3, 0),
        )
        self.open_export_button = ttk.Button(handoff_fields, text="打开文件夹", command=self._open_export_folder, state="disabled")
        self.open_export_button.grid(
            row=4, column=0, columnspan=2, pady=(5, 0), sticky="ew",
        )
        settings.columnconfigure(0, weight=1)
        settings.columnconfigure(1, weight=0)
        handoff_fields.columnconfigure(0, weight=1)
        handoff_actions.pack(fill="x", pady=(6, 0))
        handoff_summary_widget.pack(anchor="w", pady=(2, 6))

        body = ttk.Panedwindow(root, orient="horizontal")
        body.pack(fill="both", expand=True, pady=(4, 6))
        left = ttk.Frame(body, width=200)
        left.pack_propagate(False)
        right = ttk.Frame(body)
        body.add(left, weight=0)
        body.add(right, weight=1)
        filters = ttk.LabelFrame(left, text="列表筛选", padding=5)
        filters.pack(fill="x", pady=(0, 5))
        ttk.Label(filters, text="搜索").grid(row=0, column=0, sticky="w")
        self.filter_name_entry = ttk.Entry(
            filters, textvariable=self.filter_name, width=7,
        )
        self.filter_name_entry.grid(row=0, column=1, sticky="ew", padx=(4, 4))
        self.filter_name_entry.bind("<Escape>", self._escape_filter_search)
        self.bind("<Control-f>", self._focus_filter_search, add=True)
        self.bind("<Command-f>", self._focus_filter_search, add=True)
        self.filter_status_combo = ttk.Combobox(
            filters, textvariable=self.filter_status, state="readonly", width=7,
            values=(
                "全部状态", "自动保留", "自动排除", "人工保留", "人工排除",
                "候选保留", "候选排除",
            ),
        )
        self.filter_status_combo.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        self.filter_label_combo = ttk.Combobox(
            filters, textvariable=self.filter_label, state="readonly", width=6,
            values=(
                "全部标签", "有候选", "无候选", "未确认候选", "优先复核",
                "弱迹待核", "已确认流星", "已确认误选", "需人工复核", "飞机/卫星",
            ),
        )
        self.filter_label_combo.grid(row=1, column=1, sticky="ew", padx=(4, 0), pady=(4, 0))
        score_range = ttk.Frame(filters)
        score_range.grid(row=3, column=0, columnspan=3, sticky="w", pady=(4, 0))
        ttk.Label(score_range, text="评分").pack(side="left", padx=(0, 2))
        ttk.Entry(
            score_range, width=4,
            textvariable=self.filter_score_min,
        ).pack(side="left")
        ttk.Label(score_range, text="–").pack(side="left", padx=2)
        ttk.Entry(
            score_range, width=4,
            textvariable=self.filter_score_max,
        ).pack(side="left")
        score_range.grid_remove()
        from action_icons import ActionHint
        def hint(button, description):
            helper = ActionHint(button, description)
            button.bind("<Enter>", lambda _e, item=helper: item.delay(), add=True)
            button.bind("<ButtonPress-1>", lambda _e, item=helper: item.show(), add=True)
        hint(self.filter_label_combo, "优先复核只列有未判断且达到当前自动保留阈值轨迹的照片；同帧低分轨迹仍可点击查看")
        reset_filters_button = ttk.Button(filters, text="清除筛选", command=self._reset_filters)
        reset_filters_button.grid(row=6, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        hint(reset_filters_button, "清除全部列表筛选")
        self.unconfirmed_filter_button = ttk.Button(
            filters, text="未确认候选", command=self._toggle_unconfirmed_filter,
        )
        self.unconfirmed_filter_button._action_icon_key = "filter"
        self.unconfirmed_filter_button.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        hint(self.unconfirmed_filter_button, "只看有未确认候选的照片；再次点击恢复原筛选。照片保留状态不变")
        score_filter_button = ttk.Button(filters, text="分数", width=4,
                                         command=lambda: score_range.grid_remove() if score_range.winfo_manager() else score_range.grid())
        score_filter_button.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        hint(score_filter_button, "按分数范围筛选；排序请点击列表标题")
        ttk.Label(filters, textvariable=self.filter_summary).grid(
            row=4, column=0, columnspan=3, sticky="w", pady=(4, 0),
        )
        filters.columnconfigure(1, weight=1)
        tree_frame = ttk.Frame(left)
        columns = ("decision", "score", "candidates", "note")
        style = ttk.Style(self)
        style.configure("Screening.Treeview.Heading", background="#30373b",
                        foreground="#c8d2d6", padding=(3, 5), relief="flat")
        style.map("Screening.Treeview.Heading",
                  background=[("pressed", "#35444e"), ("active", "#374248")],
                  foreground=[("pressed", "#ffffff"), ("active", "#ffffff")])
        self.tree = ttk.Treeview(tree_frame, columns=columns, show="tree headings",
                                 selectmode="browse", style="Screening.Treeview")
        self.tree.heading("#0", text="照片", command=lambda: self._sort_results("name"))
        self.tree.heading("decision", text="状态", command=lambda: self._sort_results("decision"))
        self.tree.heading("score", text="分", command=lambda: self._sort_results("score"))
        self.tree.heading("candidates", text="候选", command=lambda: self._sort_results("candidates"))
        self.tree.heading("note", text="提示")
        self.tree.column("#0", width=65, minwidth=55)
        self.tree.column("decision", width=60, minwidth=50, anchor="center")
        self.tree.column("score", width=27, minwidth=24, anchor="center")
        self.tree.column("candidates", width=38, minwidth=35, anchor="center")
        self.tree.column("note", width=1, minwidth=1)
        self.tree.configure(displaycolumns=("decision", "score", "candidates"))
        self._tree_filename_font = tkfont.nametofont("TkDefaultFont", root=self)
        self.tree.tag_configure("manual_accept", background="#273c32", foreground="#c2e7cb")
        self.tree.tag_configure("auto_accept", background="#2b3630", foreground="#b4d7bb")
        self.tree.tag_configure("manual_reject", background="#423034", foreground="#f0bec6")
        self.tree.tag_configure("auto_reject", background="#393134", foreground="#dfbfc5")
        self.tree.tag_configure("candidate_accept", background="#2d3945", foreground="#b7d9f0")
        self.tree.tag_configure("candidate_reject", background="#393246", foreground="#d8c6ed")
        self.tree.tag_configure("warning", background="#40382a", foreground="#f0d5a0")
        scroll = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        tree_frame.pack(fill="both", expand=True)
        horizontal = ttk.Scrollbar(tree_frame, orient="horizontal", command=self.tree.xview)
        horizontal.pack(side="bottom", fill="x")
        def update_horizontal(first, last):
            horizontal.set(first, last)
            if float(first) <= 0 and float(last) >= 1:
                horizontal.pack_forget()
            elif not horizontal.winfo_manager():
                horizontal.pack(side="bottom", fill="x")
        self.tree.configure(xscrollcommand=update_horizontal)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self._show_selected)
        self.tree.bind("<ButtonPress-1>", self._clear_filter_anchor_on_click, add=True)
        self.tree.bind("<KeyPress>", self._clear_filter_anchor_on_navigation, add=True)
        self.tree.bind("<Button-3>", self._tree_context_menu)
        self.tree.bind("<Control-Button-1>", self._tree_context_menu)
        self._tree_name_hint = ActionHint(self.tree, "")
        self.tree.bind("<Motion>", self._hover_tree_name, add=True)
        self._update_sort_headings()

        preview_tools = ttk.Frame(right)
        preview_tools.pack(fill="x", pady=(0, 5))
        ttk.Button(preview_tools, text="适应窗口", command=self._fit_preview).pack(side="left")
        view_options = ttk.Menubutton(preview_tools, text="查看选项")
        view_menu = tk.Menu(view_options, tearoff=0)
        view_menu.add_checkbutton(label="显示候选标记", variable=self.show_candidate_marks,
                                  command=self._candidate_marks_changed)
        view_menu.add_checkbutton(label="使用原图精细预览", variable=self.use_original_preview,
                                  command=self._original_preview_changed)
        view_menu.add_command(label="1:1 原始大小", command=self._actual_size_preview)
        view_menu.add_command(label="重试预览", command=self._retry_current_preview, state="disabled")
        view_options.configure(menu=view_menu)
        view_options.pack(side="left", padx=(5, 0))
        self.preview_view_menu = view_menu
        for widget in preview_tools.winfo_children():
            widget.pack_forget()
        for index, widget in enumerate(preview_tools.winfo_children()):
            widget.grid(row=0, column=index, sticky="w", padx=(0, 5), pady=2)
        self.preview_retry_button = ttk.Button(
            preview_tools, text="重试预览", command=self._retry_current_preview,
        )
        self.preview_retry_button._action_icon_key = "refresh"
        self._preview_retry_hint = ActionHint(self.preview_retry_button, "")
        self.preview_retry_button.bind(
            "<Enter>", lambda _e: self._preview_retry_hint.delay(), add=True,
        )

        self.canvas = tk.Canvas(right, background="#151515", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.empty_open_button = ttk.Button(self.canvas, text="打开照片文件夹", command=self._browse_source)
        self.canvas.bind("<Configure>", self._canvas_configured)
        self.canvas.bind("<MouseWheel>", self._canvas_wheel)
        self.canvas.bind("<Button-4>", lambda event: self._canvas_wheel(event, 1))
        self.canvas.bind("<Button-5>", lambda event: self._canvas_wheel(event, -1))
        self.canvas.bind("<ButtonPress-1>", self._canvas_press)
        self.canvas.bind("<B1-Motion>", self._canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._canvas_release)
        self.canvas.bind("<Button-3>", self._candidate_context_menu)
        self.canvas.bind("<Control-Button-1>", self._candidate_context_menu)
        self.canvas.bind("<Delete>", self._remove_selected_candidates)

        review_group = ttk.LabelFrame(inspector, text="复核当前照片", padding=7)
        self.review_group = review_group
        image_actions = ttk.Frame(review_group)
        self.image_actions = image_actions
        image_actions.pack(fill="x", pady=(0, 4))
        self.photo_decision_label = ttk.Label(
            image_actions, textvariable=self.photo_decision_status, width=1, anchor="w",
        )
        self.photo_decision_label.grid(
            row=0, column=0, columnspan=2, sticky="ew", pady=(0, 3),
        )
        keep_button = ttk.Button(image_actions, text="保留 P", width=1, command=self.accept_selected)
        keep_button.grid(row=1, column=0, sticky="ew")
        drop_button = ttk.Button(image_actions, text="排除 X", width=1, command=self.reject_selected)
        drop_button.grid(row=1, column=1, sticky="ew", padx=(4, 0))
        auto_button = ttk.Button(image_actions, text="自动 U", width=1, command=self.reset_selected)
        auto_button.grid(row=2, column=0, sticky="ew", pady=(4, 0))
        next_button = ttk.Button(image_actions, text="下一张 N", width=1, command=self.next_review_photo)
        next_button.grid(row=2, column=1, sticky="ew", padx=(4, 0), pady=(4, 0))
        self.photo_review_buttons = (keep_button, drop_button, auto_button, next_button)
        image_actions.columnconfigure((0, 1), weight=1)

        candidate_actions = ttk.Frame(review_group)
        self.candidate_actions = candidate_actions
        candidate_actions.pack(fill="x", pady=(0, 3))
        ttk.Label(candidate_actions, text="所选候选 · 是否为流星").pack(anchor="w", pady=(2, 3))
        self.candidate_status_label = ttk.Label(candidate_actions, textvariable=self.candidate_status,
                                                width=1, anchor="w")
        self.candidate_status_label.pack(fill="x", pady=(0, 3))
        self._candidate_status_hint = ActionHint(self.candidate_status_label, "")
        self.candidate_status_label.bind("<Enter>", lambda _e: self._candidate_status_hint.delay(), add=True)
        self.candidate_status.trace_add("write", self._update_candidate_status_hint)
        candidate_labels = ttk.Frame(candidate_actions)
        candidate_labels.pack(fill="x")
        meteor_button = ttk.Button(
            candidate_labels, text="流星 1", width=1,
            command=lambda: self._label_candidate("meteor"),
        )
        meteor_button.grid(row=0, column=0, sticky="ew")
        reject_button = ttk.Button(
            candidate_labels, text="误选 2", width=1,
            command=lambda: self._label_candidate("not_meteor"),
        )
        reject_button.grid(row=0, column=1, sticky="ew", padx=(3, 0))
        clear_button = ttk.Button(
            candidate_labels, text="重置 0", width=1,
            command=lambda: self._label_candidate(""),
        )
        clear_button.grid(row=0, column=2, sticky="ew", padx=(3, 0))
        self._candidate_reset_hint = ActionHint(clear_button, "清除所选候选判断（快捷键 0）")
        clear_button.bind("<Enter>", lambda _e: self._candidate_reset_hint.delay(), add=True)
        self.candidate_label_buttons = (meteor_button, reject_button, clear_button)
        candidate_labels.columnconfigure((0, 1, 2), weight=1, uniform="candidate")
        review_tools = ttk.Frame(review_group)
        review_tools.pack(fill="x", pady=(5, 0))
        ttk.Label(review_tools, text="补标与候选管理").pack(anchor="w")
        manual_actions = ttk.Frame(review_tools)
        manual_actions.pack(fill="x", pady=(5, 0))
        self.manual_mark_button = ttk.Button(
            manual_actions, textvariable=self.manual_mark_label,
            command=self._toggle_manual_mark,
        )
        self.manual_mark_button.pack(side="left")
        ttk.Button(
            manual_actions, text="查看误判",
            command=self._open_diagnostic_folder,
        ).pack(side="right")
        candidate_selection = ttk.Frame(review_tools)
        candidate_selection.pack(fill="x", pady=(5, 0))
        self.candidate_multi_select_button = ttk.Checkbutton(
            candidate_selection, text="多选", variable=self.candidate_multi_select_mode,
            command=self._candidate_selection_mode_changed,
        )
        self.candidate_multi_select_button.grid(row=0, column=0, sticky="w")
        self.select_all_candidates_button = ttk.Button(
            candidate_selection, text="全选", command=self._select_all_candidates,
        )
        self.select_all_candidates_button.grid(row=0, column=1, sticky="ew", padx=(5, 0))
        self.remove_selected_candidates_button = ttk.Button(
            candidate_selection, text="清除选中候选",
            command=self._remove_selected_candidates,
        )
        self.remove_selected_candidates_button.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        self.remove_all_candidates_button = ttk.Button(
            candidate_selection, text="清除全部候选",
            command=self._remove_all_candidates,
        )
        self.remove_all_candidates_button.grid(row=1, column=1, sticky="ew", padx=(5, 0), pady=(4, 0))
        candidate_selection.columnconfigure((0, 1), weight=1)
        image_actions.pack_forget()
        candidate_actions.pack_forget()
        review_tools.pack_forget()
        self.review_tools = review_tools
        review_group.pack_forget()
        handoff_group.pack_forget()

        bottom = ttk.Frame(root)
        bottom.pack(side="bottom", fill="x", before=inspector)
        bottom.columnconfigure(0, weight=1)
        self.status_label = ttk.Label(bottom, textvariable=self.status_display, width=1)
        self.status_label.grid(row=0, column=0, sticky="ew", padx=(4, 8))
        self.status_label.bind("<Configure>", lambda _e: self._refresh_status_display(), add=True)
        self._status_hint = ActionHint(self.status_label, self.status.get())
        self.status_label.bind("<Enter>", lambda _e: self._status_hint.delay(), add=True)
        self.status_label.bind("<Button-1>", self._copy_full_status, add=True)
        self.status.trace_add("write", self._update_status_hint)
        self.progress_group = ttk.Frame(bottom)
        self.progress_group.grid(row=0, column=1, sticky="e", padx=(0, 8))
        self.progress_phase = tk.StringVar(value="")
        self.progress_phase_label = ttk.Label(self.progress_group, textvariable=self.progress_phase, width=17)
        self.progress_phase_label.pack(side="left")
        self._progress_hint = ActionHint(self.progress_phase_label, "")
        self.progress_phase_label.bind("<Enter>", lambda _e: self._progress_hint.delay(), add=True)
        self.progress_extra = tk.StringVar(value="")
        ttk.Label(self.progress_group, textvariable=self.progress_extra).pack(side="left", padx=(0, 5))
        self.progress_elapsed = tk.StringVar(value="")
        ttk.Label(self.progress_group, textvariable=self.progress_elapsed).pack(side="left")
        self.progress = ttk.Progressbar(self.progress_group, length=75, mode="determinate")
        self.progress.pack(side="left", padx=(4, 4))
        self.progress_percent = tk.StringVar(value="总计 0%")
        self.progress_percent_label = ttk.Label(self.progress_group, textvariable=self.progress_percent, width=8)
        self.progress_percent_label.pack(side="left")
        self.progress_group.grid_remove()
        self.autosave_label = ttk.Label(bottom, textvariable=self.autosave_status, width=20)
        self.autosave_label.grid(
            row=0, column=2, sticky="e", padx=(0, 8),
        )
        self._autosave_hint = ActionHint(self.autosave_label, self.autosave_status.get())
        self.autosave_label.bind("<Enter>", lambda _e: self._autosave_hint.delay(), add=True)
        self.autosave_status.trace_add("write", self._update_autosave_hint)
        from workspace_layout import scroll_controls
        scroll_controls(inspector, 240, reflow=False)
        self._sync_review_sections()
        self.bind("<KeyPress-h>", self._hide_candidate_marks)
        self.bind("<KeyRelease-h>", self._show_candidate_marks)
        self.bind("<KeyPress-H>", self._hide_candidate_marks)
        self.bind("<KeyRelease-H>", self._show_candidate_marks)
        self.bind("<Escape>", self._cancel_manual_mark)
        for shortcut in ("p", "x", "u", "n", "1", "2", "0"):
            self.bind(f"<KeyPress-{shortcut}>", self._review_shortcut)
            self.bind(f"<KeyPress-{shortcut.upper()}>", self._review_shortcut)
            self.bind(f"<KeyRelease-{shortcut}>", self._review_shortcut_released)
            self.bind(f"<KeyRelease-{shortcut.upper()}>", self._review_shortcut_released)
        self.bind("<FocusOut>", self._review_focus_out, add=True)

    def _update_last_export_visibility(self) -> None:
        widgets = (self.last_export_label, self.last_export_entry, self.open_export_button)
        if self.last_export_dir.get().strip():
            for widget in widgets:
                widget.grid()
        else:
            for widget in widgets:
                widget.grid_remove()

    def _update_empty_open(self) -> None:
        if not self.empty_open_button.winfo_exists():
            return
        if self.source_dir.get().strip():
            self.empty_open_button.place_forget()
        else:
            self.empty_open_button.place(relx=.5, rely=.5, anchor="center")

    @staticmethod
    def _path_row(parent, row: int, label: str, variable: tk.StringVar,
                  command: Callable, *, browse: bool = True) -> ttk.Button | None:
        ttk.Label(parent, text=label).grid(row=row * 2, column=0, columnspan=2, sticky="w", pady=(3, 0))
        entry = ttk.Entry(parent, textvariable=variable, width=12)
        entry.grid(row=row * 2 + 1, column=0, columnspan=1 if browse else 2, sticky="ew")
        # Show the leaf directory while idle without changing the actual entry
        # value or moving the caret during a user's edit/selection.
        def show_end(_event=None):
            if entry.winfo_exists() and entry.focus_get() is not entry:
                entry.xview_moveto(1.0)

        entry.bind("<FocusOut>", lambda _event: entry.after_idle(show_end), add=True)
        entry.bind("<Configure>", show_end, add=True)
        variable.trace_add("write", lambda *_: entry.after_idle(show_end) if entry.winfo_exists() else None)
        entry.after_idle(show_end)

        tip = {"popup": None, "timer": None}

        def hide_tip(_event=None):
            if tip["timer"] is not None:
                entry.after_cancel(tip["timer"])
                tip["timer"] = None
            if tip["popup"] is not None:
                tip["popup"].destroy()
                tip["popup"] = None

        def show_tip():
            tip["timer"] = None
            value = variable.get()
            if not value or not entry.winfo_exists() or not entry.winfo_ismapped():
                return
            popup = tk.Toplevel(entry)
            popup.withdraw()
            popup.overrideredirect(True)
            popup.configure(background="#202327")
            tk.Label(popup, text=value, justify="left", wraplength=420,
                     background="#30363b", foreground="#e8ecef",
                     padx=9, pady=6).pack()
            popup.update_idletasks()
            x = min(entry.winfo_rootx(), popup.winfo_screenwidth() - popup.winfo_reqwidth() - 8)
            y = entry.winfo_rooty() + entry.winfo_height() + 5
            if y + popup.winfo_reqheight() > popup.winfo_screenheight():
                y = entry.winfo_rooty() - popup.winfo_reqheight() - 5
            popup.geometry(f"+{max(0, x)}+{max(0, y)}")
            popup.deiconify()
            tip["popup"] = popup

        entry.bind("<Enter>", lambda _event: tip.update(timer=entry.after(400, show_tip)), add=True)
        entry.bind("<Leave>", hide_tip, add=True)
        entry.bind("<FocusIn>", hide_tip, add=True)
        entry.bind("<Destroy>", lambda event: hide_tip() if event.widget is entry else None, add=True)
        entry._path_tip = tip
        button = None
        if browse:
            button = ttk.Button(parent, text="选择…", command=command)
            button.grid(row=row * 2 + 1, column=1, padx=(5, 0), sticky="ew")
        return button

    def _autosave_payload(self) -> dict:
        score_min, score_max = self._filter_score_bounds()
        return {
            "format": "meteor-screening-autosave-v1",
            "algorithm_version": getattr(self, "results_algorithm_version", SCREENING_ALGORITHM_VERSION),
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "source_dir": self.source_dir.get(),
            "output_dir": self.output_dir.get(),
            "last_export_dir": self.last_export_dir.get(),
            "sensitivity": int(self.sensitivity.get()),
            "analysis_mode": self.analysis_mode.get(),
            "use_original_preview": bool(self.use_original_preview.get()),
            "filters": {
                "name": self.filter_name.get(),
                "status": self.filter_status.get(),
                "label": self.filter_label.get(),
                "score_min": score_min,
                "score_max": score_max,
            },
            "decisions": self.decisions,
            "decision_sources": self.decision_sources,
            "results": self.results,
        }

    def _current_review_group(self) -> dict:
        return {
            "format": "meteor-screening-review-group-v1",
            "source_dir": self._results_source_key,
            "algorithm_version": self.results_algorithm_version,
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "results": [asdict(result) for result in self.results],
            "decisions": dict(self.decisions),
            "decision_sources": dict(self.decision_sources),
        }

    def _archive_current_reviews(self) -> None:
        key = self._results_source_key
        if key and (self.results or self.decisions):
            self._review_archives[key] = self._current_review_group()
            self._dirty_review_archives.add(key)

    def _flush_review_archives(self) -> None:
        for key in list(self._dirty_review_archives):
            path = screening_review_archive_path(key)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".writing.json")
            temporary.write_text(
                json.dumps(self._review_archives[key], ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
            os.replace(temporary, path)
            self._dirty_review_archives.discard(key)
            self._review_archives.pop(key, None)

    def _read_review_archive(self, key: str) -> dict | None:
        cached = self._review_archives.get(key)
        if cached is not None:
            return cached
        path = screening_review_archive_path(key)
        if not path.is_file():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("format") != "meteor-screening-review-group-v1" or payload.get("source_dir") != key:
            raise ValueError(f"筛选审核存档目录不匹配：{path}")
        return payload

    def _results_from_payload(self, items: list[dict], key: str) -> list[ScreeningResult]:
        restored = []
        for item in items:
            source_path = Path(str(item.get("path", "")))
            if screening_source_key(source_path.parent) != key:
                continue
            result = ScreeningResult(
                str(source_path),
                [self._candidate_from_json(value) for value in item.get("candidates", [])],
                int(item.get("score", 0)),
                plane_count=int(item.get("plane_count", 0)),
                temporal_hits=int(item.get("temporal_hits", 0)),
                fixed_position_repeats=int(item.get("fixed_position_repeats", 0)),
                note=str(item.get("note", "")),
                analysis_width=int(item.get("analysis_width", 0)),
                analysis_height=int(item.get("analysis_height", 0)),
                sequence_index=int(item.get("sequence_index", -1)),
            )
            # The saved result has already passed temporal suppression. A
            # second pass changes automatic photo scores and silently removes
            # previously retained photographs on project reopen.
            restored.append(result)
        return restored

    def _activate_review_archive(self) -> None:
        key = screening_source_key(self.source_dir.get())
        if not key or self.results or self._results_source_key != key:
            return
        try:
            payload = self._read_review_archive(key)
            if payload is None:
                return
            restored = self._results_from_payload(payload.get("results", []), key)
            valid = {item.path for item in restored}
            self.results = restored
            self.files = [Path(item.path) for item in restored]
            self.export_button.configure(state="normal" if restored else "disabled")
            self.decisions = {str(path): value for path, value in payload.get("decisions", {}).items()
                              if str(path) in valid and value in {"accept", "reject"}}
            sources = payload.get("decision_sources", {})
            self.decision_sources = {path: str(sources.get(path, "manual")) for path in self.decisions
                                     if sources.get(path, "manual") in {"manual", "candidate"}}
            self.results_algorithm_version = str(payload.get("algorithm_version", "legacy"))
            self._refresh_tree(False)
            self._show_selected()
            if restored:
                self.status.set(f"已恢复此目录的筛选审核：{len(restored)} 张")
        except Exception as exc:
            self.status.set(f"目录审核恢复失败：{exc}")

    def _clear_review_display(self) -> None:
        self._clear_empty_analysis_overlay()
        self._hide_progress_ui()
        self.manual_mark_mode = False
        self.manual_mark_start = None
        self.results = []
        self.files = []
        self.decisions = {}
        self.decision_sources = {}
        self.active_candidates.clear()
        self.selected_candidates.clear()
        self.preview_cache.clear()
        self.preview_cache_bytes = 0
        self.display_preview_cache.clear()
        self._stop_proxy_preview_work()
        self._proxy_preview_failed.clear()
        self._proxy_preview_versions.clear()
        self._stop_full_preview_work()
        self._full_preview_failed.clear()
        self.full_preview_cache.clear()
        self.full_preview_cache_bytes = 0
        self.preview_path = None
        self._preview_failed_path = None
        self._update_preview_retry()
        self.preview_render_rgb = None
        self.preview_photo = None
        if self.preview_resize_after is not None:
            self.after_cancel(self.preview_resize_after)
            self.preview_resize_after = None
        self.canvas.delete("all")
        self.export_button.configure(state="disabled")
        self.handoff_summary.set("将带入 0 张（含自动保留）")
        self._reset_filters()

    def _restore_review_after_change(self) -> None:
        self._review_restore_after = None
        self._activate_review_archive()
        if not self.results and not self.analysis_running:
            self.status.set("此照片文件夹尚无已完成的筛选结果")

    def _schedule_autosave(self, _event=None) -> None:
        if self._restoring_autosave:
            return
        if self.autosave_after_id is not None:
            try:
                self.after_cancel(self.autosave_after_id)
            except tk.TclError:
                pass
        self.autosave_status.set("自动保存：等待写入…")
        self.autosave_after_id = self.after(900, self._save_autosave)

    def _save_autosave(self) -> bool:
        self.autosave_after_id = None
        try:
            # If an archive write fails, leave the previous main autosave in
            # place; it is the recovery copy of that review group.
            self._flush_review_archives()
            path = screening_autosave_file_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".writing.json")
            temporary.write_text(
                json.dumps(self._autosave_payload(), ensure_ascii=False, separators=(",", ":"),
                           default=_autosave_dataclass_fields),
                encoding="utf-8",
            )
            os.replace(temporary, path)
            self.autosave_status.set("自动保存：" + datetime.now().strftime("%H:%M:%S"))
            return True
        except Exception as exc:
            self.autosave_status.set(f"自动保存失败：{exc}")
            return False

    @staticmethod
    def _candidate_from_json(payload: dict) -> ScreeningCandidate:
        return screening_candidate_from_json(payload)

    def _restore_autosave(self) -> None:
        path = screening_autosave_file_path()
        if not path.is_file():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("format") != "meteor-screening-autosave-v1":
                return
            source_key = screening_source_key(payload.get("source_dir", ""))
            grouped_items: dict[str, list[dict]] = {}
            for item in payload.get("results", []):
                item_path = str(item.get("path", "")).strip()
                if not item_path:
                    continue
                item_key = screening_source_key(Path(item_path).parent)
                if item_key:
                    grouped_items.setdefault(item_key, []).append(item)
            restored = self._results_from_payload(grouped_items.pop(source_key, []), source_key)
            all_decisions = payload.get("decisions", {})
            all_sources = payload.get("decision_sources", {})
            for key, items in grouped_items.items():
                existing = self._read_review_archive(key)
                if existing and str(existing.get("saved_at", "")) > str(payload.get("saved_at", "")):
                    continue
                if existing:
                    merged = {str(item.get("path", "")): item for item in existing.get("results", [])}
                    merged.update({str(item.get("path", "")): item for item in items})
                    items = list(merged.values())
                paths = {str(item.get("path", "")) for item in items}
                decisions = dict(existing.get("decisions", {})) if existing else {}
                decisions.update({str(path): value for path, value in all_decisions.items()
                                  if str(path) in paths and value in {"accept", "reject"}})
                decision_sources = dict(existing.get("decision_sources", {})) if existing else {}
                decision_sources.update({str(path): str(value) for path, value in all_sources.items()
                                         if str(path) in paths and value in {"manual", "candidate"}})
                self._review_archives[key] = {
                    "format": "meteor-screening-review-group-v1",
                    "source_dir": key,
                    "algorithm_version": str(payload.get("algorithm_version", "legacy")),
                    "saved_at": str(payload.get("saved_at", "")),
                    "results": items,
                    "decisions": {path: value for path, value in decisions.items()
                                  if path in paths and value in {"accept", "reject"}},
                    "decision_sources": {path: value for path, value in decision_sources.items()
                                         if path in paths and value in {"manual", "candidate"}},
                }
                self._dirty_review_archives.add(key)
            self._restoring_autosave = True
            self.source_dir.set(str(payload.get("source_dir", "")))
            self.output_dir.set(str(payload.get("output_dir", "")))
            restored_export = Path(str(payload.get("last_export_dir", ""))).expanduser()
            self.last_export_dir.set(str(restored_export) if restored_export.is_dir() else "")
            self.open_export_button.configure(state="normal" if self.last_export_dir.get() else "disabled")
            self.sensitivity.set(int(payload.get("sensitivity", 42)))
            restored_mode = str(payload.get("analysis_mode", "标准两阶段"))
            self.analysis_mode.set(
                restored_mode if restored_mode in {"快速预筛", "标准两阶段", "标准＋弱迹复核", "最高精度"}
                else "标准两阶段"
            )
            self.use_original_preview.set(bool(payload.get("use_original_preview", False)))
            # Candidate marks are a review aid, not a persistent project choice.
            # Always enter the screening workspace with them visible; otherwise
            # one old unchecked autosave makes later analyses look as if no
            # meteors were detected.  The user can still hide them for the
            # current session, or hold H for a temporary clean-image view.
            self.show_candidate_marks.set(True)
            restored_filters = payload.get("filters", {})
            self.filter_name.set(str(restored_filters.get("name", "")))
            status_filter = str(restored_filters.get("status", "全部状态"))
            self.filter_status.set(status_filter if status_filter in {
                "全部状态", "自动保留", "自动排除", "人工保留", "人工排除",
                "候选保留", "候选排除",
            } else "全部状态")
            label_filter = str(restored_filters.get("label", "全部标签"))
            self.filter_label.set(label_filter if label_filter in {
                "全部标签", "有候选", "无候选", "未确认候选", "优先复核",
                "弱迹待核", "已确认流星", "已确认误选", "需人工复核", "飞机/卫星",
            } else "全部标签")
            try:
                restored_score_min = int(restored_filters.get("score_min", 0))
                restored_score_max = int(restored_filters.get("score_max", 100))
            except (TypeError, ValueError):
                restored_score_min, restored_score_max = 0, 100
            self.filter_score_min.set(int(np.clip(restored_score_min, 0, 100)))
            self.filter_score_max.set(int(np.clip(restored_score_max, 0, 100)))
            valid_paths = {item.path for item in restored}
            self.decisions = {
                str(key): str(value) for key, value in all_decisions.items()
                if str(key) in valid_paths and value in {"accept", "reject"}
            }
            self.decision_sources = {
                key: str(all_sources.get(key, "manual"))
                for key in self.decisions
                if all_sources.get(key, "manual") in {"manual", "candidate"}
            }
            self.results_algorithm_version = str(payload.get("algorithm_version", "legacy"))
            self.results = restored
            self.files = [Path(item.path) for item in restored]
            self._results_source_key = source_key
            self._restoring_autosave = False
            self._sensitivity_changed()
            self.export_button.configure(state="normal" if restored else "disabled")
            if self.results:
                self._refresh_tree(False)
                self._show_selected()
                self.status.set(
                    f"已恢复上次筛选结果：{len(self.results)} 张 · "
                    f"保存于 {payload.get('saved_at', '未知时间')}"
                )
            else:
                self._refresh_tree(False)
                self._activate_review_archive()
                if not self.results:
                    self.status.set("此照片文件夹尚无已完成的筛选结果")
            if self.results and self.results_algorithm_version != SCREENING_ALGORITHM_VERSION:
                self.analyze_button.configure(text="重新分析（算法已更新）")
                self.status.set(self.status.get() + "；旧版检测结果，重新分析可使用新版算法")
            self.autosave_status.set("自动保存：已恢复")
            if self._dirty_review_archives:
                self._schedule_autosave()
        except Exception as exc:
            self._restoring_autosave = False
            self.autosave_status.set(f"自动保存恢复失败：{exc}")

    def _close_window(self) -> None:
        if (self.analysis_running or self.export_running) and not messagebox.askyesno(
            "流星批量筛选正在运行",
            "后台分析或导出尚未完成。关闭会取消后续处理；已经复制的文件会保留。确定关闭吗？",
            parent=self,
        ):
            return
        if self.autosave_after_id is not None:
            try:
                self.after_cancel(self.autosave_after_id)
            except tk.TclError:
                pass
            self.autosave_after_id = None
        if self.filter_after_id is not None:
            try:
                self.after_cancel(self.filter_after_id)
            except tk.TclError:
                pass
            self.filter_after_id = None
        self._save_autosave()
        self.analysis_generation += 1
        self._stop_proxy_preview_work()
        self.background_tasks.shutdown(wait=False)
        self.destroy()

    def _return_to_composer(self) -> None:
        master = self.master
        self._close_window()
        if not self.winfo_exists():
            if hasattr(master, "show_composite_workspace"):
                master.show_composite_workspace()

    def _handoff(self, target: str) -> None:
        if self.analysis_running or self.export_running:
            self.status.set("请等待当前分析或导出完成")
            return
        if not self.results:
            self.status.set("请先完成分析，再进入下一步")
            return
        from screening_handoff import build_screening_handoff
        handoff = build_screening_handoff(
            self.results, self.decisions, self.decision_sources, self._score_cutoff(),
        )
        if not handoff["source_paths"]:
            self.status.set("没有实际保留的照片")
            return
        master = self.master
        if not hasattr(master, "accept_screening_handoff"):
            self.status.set("当前窗口无法接收筛选交接")
            return
        self._save_autosave()
        if not master.accept_screening_handoff(handoff, target):
            return
        self._close_window()
        if target == "alignment" and not self.winfo_exists():
            alignment = getattr(master, "alignment_window", None)
            if alignment is not None and alignment.winfo_exists():
                master.withdraw()
                alignment.deiconify()
                alignment.lift()

    def _enter_alignment(self) -> None:
        self._handoff("alignment")

    def _enter_composer(self) -> None:
        self._handoff("composite")

    def _browse_source(self) -> None:
        value = filedialog.askdirectory(title="选择连续拍摄照片文件夹", parent=self)
        if value:
            self.source_dir.set(value)
            if not self.output_dir.get().strip():
                self.output_dir.set(str(Path(value).parent / "MeteorStudio_Output"))

    def _source_directory_changed(self, *_args) -> None:
        self._invalidate_resume()
        if self._restoring_autosave:
            return
        new_key = screening_source_key(self.source_dir.get())
        if new_key == self._results_source_key:
            self._schedule_autosave()
            return
        self._archive_current_reviews()
        self._results_source_key = new_key
        if self._review_restore_after is not None:
            self.after_cancel(self._review_restore_after)
            self._review_restore_after = None
        self.analysis_generation += 1
        scheduler = getattr(self, "background_tasks", None)
        if scheduler is None:
            return
        self._stop_proxy_preview_work()
        self._stop_full_preview_work()
        self._proxy_preview_failed.clear()
        self._proxy_preview_versions.clear()
        self._clear_review_display()
        if self.analysis_running:
            scheduler.cancel("analysis")
            self.analysis_cancel_pending = True
            self.cancel_button.configure(state="disabled", text="暂停分析", image="")
            self.status.set("照片文件夹已变化，正在停止旧分析任务…")
        elif new_key:
            self.status.set("已切换照片文件夹；正在检查此目录的审核记录…")
            source_probe = self._checkpoint_probe_generation
            mode_probe = self.analysis_mode.get()
            self.after(350, lambda: self._resume_analysis_checkpoint(
                automatic=False, preserve_preview_failure=True,
            ) if (
                self._checkpoint_probe_generation == source_probe
                and self.analysis_mode.get() == mode_probe
            ) else None)
        else:
            self.status.set("请选择连续拍摄照片文件夹")
        if new_key:
            self._review_restore_after = self.after(250, self._restore_review_after_change)
        self._schedule_autosave()

    def _analysis_mode_changed(self, *_args) -> None:
        descriptions = {
            "快速预筛": "先快速找出明显流星，适合初看。",
            "标准两阶段": "仔细检查明显流星，适合常规筛选。",
            "标准＋弱迹复核": "再找较暗的轨迹，交给你复核，不自动保留。",
            "最高精度": "检查更细致，分析时间较长。",
        }
        self.analysis_mode_note.set(descriptions.get(self.analysis_mode.get(), ""))
        self.analysis_mode_note_label.grid()
        self._invalidate_resume()
        if self._restoring_autosave:
            return
        if self.analysis_running and not self.analysis_cancel_pending:
            self.analysis_generation += 1
            self._stop_proxy_preview_work()
            if self.preview_path:
                self._ensure_proxy_previews()
            self.analysis_cancel_pending = True
            self.background_tasks.cancel("analysis")
            self.cancel_button.configure(state="disabled", text="暂停分析", image="")
            self.status.set("分析模式已变化，正在停止旧分析任务…")
        self._schedule_autosave()
        if not self.analysis_running:
            self._resume_analysis_checkpoint(automatic=False)

    def _invalidate_resume(self) -> None:
        self._checkpoint_probe_generation += 1
        self._resume_available = False
        if not self.analysis_running:
            self.analyze_button.configure(text="开始分析")

    def cancel_task(self) -> None:
        if self.analysis_running and not self.analysis_cancel_pending:
            self._analysis_pause_requested = True
            if self._analysis_token is not None:
                self._analysis_token.pause_requested = True
            self.analysis_generation += 1
            self._stop_proxy_preview_work()
            if self.preview_path:
                self._ensure_proxy_previews()
            self.analysis_cancel_pending = True
            self.background_tasks.cancel("analysis")
            self.cancel_button.configure(state="disabled", text="暂停分析", image="")
            self.status.set("正在暂停分析并保存断点；已有人工判断会保留…")
            if self._empty_analysis_overlay_state is not None:
                phase, _state, fraction = self._empty_analysis_overlay_state
                self._show_empty_analysis_overlay(phase, "正在暂停并保存进度…", fraction)
        elif self.export_running and not self.export_cancel_pending:
            self.export_cancel_pending = True
            self.background_tasks.cancel("export")
            self.cancel_button.configure(state="disabled", text="暂停分析", image="")
            self.status.set("正在取消复制；已复制的文件保留在本次输出目录…")

    def _browse_output(self) -> None:
        value = filedialog.askdirectory(title="选择筛选结果保存位置", parent=self)
        if value:
            self.output_dir.set(value)

    def _resume_analysis_checkpoint(
        self, automatic: bool = True, *, preserve_preview_failure: bool = False,
    ) -> None:
        """Inspect a checkpoint off Tk; only abnormal interruption auto resumes."""
        if self.analysis_running or self.analysis_cancel_pending:
            return
        source_text = self.source_dir.get().strip()
        if not source_text:
            return
        source = Path(source_text).expanduser()
        if not source.is_dir():
            return
        path = screening_analysis_checkpoint_file_path()
        if not path.is_file():
            if not automatic and not (
                preserve_preview_failure and self._current_fast_preview_failure_active()
            ):
                self.status.set("未找到可继续的分析断点；可以重新开始分析")
            return
        self._checkpoint_probe_generation += 1
        probe = self._checkpoint_probe_generation
        self._checkpoint_preserve_preview_failure_probe = (
            probe if preserve_preview_failure else None
        )
        mode = self.analysis_mode.get()
        self._checkpoint_probe_prior_status = self.status.get()
        if not (preserve_preview_failure and self._current_fast_preview_failure_active()):
            self.status.set("正在后台核对分析断点…")
        self.background_tasks.submit(
            "checkpoint_check",
            lambda token: self._inspect_checkpoint_worker(token, probe, source, mode, path, automatic),
            replace=True, retain_current=False,
        )

    def _inspect_checkpoint_worker(self, token, probe, source, mode, path, automatic) -> None:
        try:
            summary = None if token.cancelled else inspect_screening_checkpoint(path, source, mode)
        except Exception as exc:
            append_runtime_log("核对筛选分析断点失败", str(exc))
            summary = None
        if not token.cancelled:
            self.work_queue.put(("checkpoint_checked", probe, str(source), mode, automatic, summary))

    def analyze(self) -> None:
        if self.analysis_running or self.analysis_cancel_pending or self.export_running or self.background_tasks.active_count("analysis"):
            self.status.set("已有分析任务正在运行，请等待完成")
            return
        source_text = self.source_dir.get().strip()
        source = Path(source_text).expanduser() if source_text else None
        if source is None or not source.is_dir():
            show_copyable_error("流星批量筛选", "请选择有效的照片文件夹", parent=self)
            return
        self._invalidate_resume()
        self._activate_review_archive()
        # Directory enumeration and capture-time sorting open image metadata.
        # A real shoot can contain 1000+ RAW/TIFF files on a removable drive,
        # so doing this before submitting the worker freezes Tk for minutes.
        # Keep existing review data and its file list until successful commit.
        # Cancellation, failure and close/autosave must not erase human labels.
        self.preview_cache.clear()
        self.preview_cache_bytes = 0
        getattr(self, "display_preview_cache", {}).clear()
        self._stop_proxy_preview_work()
        self._proxy_preview_failed.clear()
        self._proxy_preview_versions.clear()
        self.full_preview_cache.clear()
        self.full_preview_cache_bytes = 0
        self._stop_full_preview_work()
        self.progress["value"] = 0
        self._analysis_started_at = time.monotonic()
        self.status.set("正在后台扫描照片和读取拍摄时间…")
        self._set_progress_ui(0, "正在后台扫描照片文件…")
        self.analysis_generation += 1
        generation = self.analysis_generation
        analysis_mode = self.analysis_mode.get()
        self.analysis_running = True
        self._analysis_pause_requested = False
        self._show_empty_analysis_overlay("扫描", "正在分析", None)
        self._tick_analysis_elapsed()
        self.analyze_button.configure(state="disabled", text=f"{analysis_mode}…")
        self.cancel_button.configure(state="normal", text="暂停分析", image="")
        self._analysis_token = self.background_tasks.submit(
            "analysis",
            lambda token: self._analyze_worker(
                source, generation, str(source), token, analysis_mode,
                screening_analysis_checkpoint_file_path(),
            ),
            replace=True,
        )

    def _analyze_worker(
        self, source: Path, generation: int, source_signature: str,
        token: CancellationToken, analysis_mode: str = "标准两阶段",
        checkpoint_path: Path | None = None,
    ) -> None:
        run_screening_analysis(
            source, generation, source_signature, token, analysis_mode,
            checkpoint_path, self.work_queue.put, self.preview_cache_budget,
            append_runtime_log,
        )

    def _automatic_decision(self, result: ScreeningResult) -> bool:
        return result.score >= self._score_cutoff()

    def _score_cutoff(self) -> int:
        return score_cutoff(self.sensitivity.get())

    def _effective_decision(self, result: ScreeningResult) -> bool:
        return keeps_photo(result, self.decisions, self._score_cutoff())

    def _decision_label(self, result: ScreeningResult) -> str:
        return decision_label(result, self.decisions, self.decision_sources,
                              self._score_cutoff())

    def _decision_tag(self, result: ScreeningResult) -> str:
        if "飞机/卫星" in result.note:
            return "warning"
        manual = self.decisions.get(result.path)
        if self.decision_sources.get(result.path) == "candidate":
            return "candidate_accept" if manual == "accept" else "candidate_reject"
        if manual == "accept":
            return "manual_accept"
        if manual == "reject":
            return "manual_reject"
        return "auto_accept" if self._automatic_decision(result) else "auto_reject"

    def _result_matches_filters(self, result: ScreeningResult) -> bool:
        return self._result_matches_filter_values(result, (
            self.filter_name.get().strip().casefold(), self.filter_status.get(),
            self._filter_score_bounds(), self.filter_label.get(),
        ))

    def _result_matches_filter_values(self, result: ScreeningResult, filters: tuple) -> bool:
        name_query, status_filter, (low, high), label_filter = filters
        if name_query and name_query not in Path(result.path).name.casefold():
            return False
        if status_filter != "全部状态" and self._decision_label(result) != status_filter:
            return False
        if not low <= int(result.score) <= high:
            return False
        if label_filter == "全部标签":
            return True
        labels = {candidate.label for candidate in result.candidates}
        model_aircraft = any(candidate.model_label == "PLANE/SATELLITE" and not candidate.label
                             for candidate in result.candidates)
        if label_filter == "有候选" and not result.candidates:
            return False
        if label_filter == "无候选" and result.candidates:
            return False
        if label_filter == "未确认候选" and not any(
            not candidate.label for candidate in result.candidates
        ):
            return False
        if label_filter == "弱迹待核" and not any(
            candidate.temporal_status == "weak_review" and not candidate.label
            for candidate in result.candidates
        ):
            return False
        if label_filter == "优先复核" and self._first_priority_candidate(result) is None:
            return False
        if label_filter == "已确认流星" and "meteor" not in labels:
            return False
        if label_filter == "已确认误选" and "not_meteor" not in labels:
            return False
        if label_filter == "需人工复核" and not (
            "复核" in result.note or "分析失败" in result.note or model_aircraft
        ):
            return False
        motion_evidence = any(candidate.temporal_status in {"possible_motion", "continuous_motion"}
                              for candidate in result.candidates)
        if label_filter == "飞机/卫星" and not (
            "飞机/卫星" in result.note or model_aircraft or motion_evidence
        ):
            return False
        return True

    def _first_priority_candidate(self, result: ScreeningResult) -> int | None:
        cutoff = self._score_cutoff()
        return next((index for index, candidate in enumerate(result.candidates)
                     if not candidate.label and candidate.score >= cutoff), None)

    @staticmethod
    def _first_weak_review_candidate(result: ScreeningResult) -> int | None:
        return next((index for index, candidate in enumerate(result.candidates)
                     if candidate.temporal_status == "weak_review" and not candidate.label), None)

    def _filter_score_bounds(self) -> tuple[int, int]:
        try:
            first = int(self.filter_score_min.get())
            second = int(self.filter_score_max.get())
        except (TypeError, ValueError, tk.TclError):
            first, second = 0, 100
        return tuple(sorted((
            int(np.clip(first, 0, 100)),
            int(np.clip(second, 0, 100)),
        )))

    def _filters_changed(self, *_args) -> None:
        if self._restoring_autosave:
            return
        if self.filter_after_id is not None:
            try:
                self.after_cancel(self.filter_after_id)
            except tk.TclError:
                pass
        self.filter_after_id = self.after(120, self._apply_filters)

    def _toggle_unconfirmed_filter(self) -> None:
        """Temporarily review candidate labels without changing photo decisions."""
        if self._review_filter_restore is None:
            selected = self._selected_result()
            self._review_filter_selected = selected.path if selected else None
            try:
                low, high = self._filter_score_bounds()
            except tk.TclError:
                low, high = 0, 100
            self._review_filter_restore = (
                self.filter_name.get(), self.filter_status.get(),
                self.filter_label.get(), low, high,
            )
            self.filter_name.set("")
            self.filter_status.set("全部状态")
            self.filter_label.set("未确认候选")
            self.filter_score_min.set(0)
            self.filter_score_max.set(100)
            self.unconfirmed_filter_button.state(["selected"])
        else:
            name, status, label, low, high = self._review_filter_restore
            self._review_filter_restore = None
            self.filter_name.set(name)
            self.filter_status.set(status)
            self.filter_label.set(label)
            self.filter_score_min.set(low)
            self.filter_score_max.set(high)
            self.unconfirmed_filter_button.state(["!selected"])
        if self.filter_after_id is not None:
            self.after_cancel(self.filter_after_id)
            self.filter_after_id = None
        self._apply_filters(preserve_selection=False)
        if self._review_filter_restore is None and self._review_filter_selected:
            index = next((i for i in self.filtered_result_indices
                          if self.results[i].path == self._review_filter_selected), None)
            if index is not None:
                self.tree.selection_set(str(index))
                self.tree.focus(str(index))
                self.tree.see(str(index))
            self._review_filter_selected = None
        elif self._review_filter_restore is not None:
            result = self._selected_result()
            if result is not None:
                first_unconfirmed = next(
                    (index for index, candidate in enumerate(result.candidates)
                     if not candidate.label), None,
                )
                if first_unconfirmed is not None:
                    self.active_candidates[result.path] = first_unconfirmed
        self._show_selected()

    def _update_status_hint(self, *_args) -> None:
        if hasattr(self, "_status_hint"):
            self._status_hint.text = self.status.get() or "暂无状态"
            self._status_hint.update_text()
            self._refresh_status_display()

    def _refresh_status_display(self) -> None:
        if not hasattr(self, "status_label"):
            return
        message = self.status.get()
        if self.progress_group.winfo_ismapped() and not message.startswith("正在取消"):
            parts = [part.strip() for part in re.split(r"[：·]", message)]
            message = " · ".join(part for part in parts if part and not re.search(
                r"首轮总进度|精查总进度|整理拍摄序列|核对素材内容|"
                r"正在复制原图|准备复制|已复用|相同输入复用|^总进度", part,
            ))
        available = max(0, self.status_label.winfo_width() - 8)
        font = tkfont.nametofont("TkDefaultFont")
        if font.measure(message) > available:
            ellipsis = "…"
            if font.measure(ellipsis) > available:
                message = ""
            else:
                low, high = 0, len(message)
                while low < high:
                    mid = (low + high + 1) // 2
                    if font.measure(message[:mid] + ellipsis) <= available:
                        low = mid
                    else:
                        high = mid - 1
                message = message[:low] + ellipsis
        self.status_display.set(message)

    def _update_autosave_hint(self, *_args) -> None:
        if hasattr(self, "_autosave_hint"):
            self._autosave_hint.text = self.autosave_status.get()
            self._autosave_hint.update_text()

    def _update_candidate_status_hint(self, *_args) -> None:
        if hasattr(self, "_candidate_status_hint"):
            self._candidate_status_hint.text = getattr(self, "_candidate_status_detail", self.candidate_status.get())
            self._candidate_status_hint.update_text()

    def _set_candidate_status(self, text: str, detail: str | None = None) -> None:
        self._candidate_status_detail = detail if detail is not None else text
        self.candidate_status.set(text)

    @staticmethod
    def _candidate_motion_summary(candidate: ScreeningCandidate) -> tuple[str, str]:
        """Present per-track motion evidence without changing a user's label."""
        status = str(getattr(candidate, "temporal_status", "") or "")
        if status not in {"possible_motion", "continuous_motion", "proxy_only", "weak_review"}:
            return "", ""
        matches = max(0, int(getattr(candidate, "temporal_matches", 0) or 0))
        original = int(getattr(candidate, "detection_score", 0) or 0)
        if status == "weak_review":
            return "差分待核", (
                "前后帧差分提出的弱线，尚未由流星模型确认；只供人工逐轨复核，"
                "不会因这条线自动保留照片。请结合原图与邻帧判断"
            )
        if status == "proxy_only":
            short = "首轮线待核"
            detail = "首轮预览检测到这条轨迹，但原片精查未重现；保留为低优先级候选，请查看原图复核"
        elif status == "continuous_motion":
            short = "疑连续运动"
            detail = f"疑似连续运动目标；邻帧匹配 {matches} 条，建议逐轨复核"
        else:
            short = "邻帧相似"
            detail = f"邻帧匹配 {matches} 条相似轨迹；证据不足以判定连续运动，请逐轨复核"
        if original > candidate.score:
            detail += f"；原检测 {original} 分，时序复核后 {candidate.score} 分"
        return short, detail

    def _copy_full_status(self, _event=None) -> None:
        value = self.status.get()
        if value:
            self.clipboard_clear()
            self.clipboard_append(value)
            self._status_hint.text = value + "（已复制）"
            self._status_hint.show()

    @staticmethod
    def _progress_details(message: str, source_name: str = "") -> tuple[str, str]:
        # Progress events have a fixed leading stage, or a source name followed
        # by a separator and a stage. Never search arbitrary path text.
        prefix = source_name + " · " if source_name else ""
        stage = message[len(prefix):] if prefix and message.startswith(prefix) else message
        for prefix, label in (
            ("正在后台扫描照片文件", "扫描"), ("整理拍摄序列", "整理"),
            ("核对素材内容", "核对"), ("首轮总进度", "初筛"),
            ("精查总进度", "精查"), ("总进度", "初筛"),
            ("首轮完成", "初筛完成"), ("准备导出", "准备导出"),
            ("正在复制原图", "复制"),
        ):
            if stage.startswith(prefix):
                remainder = stage[len(prefix):].strip()
                count = re.match(r"^(\d+/\d+)(?:$|\s|：)", remainder)
                return label + (" " + count.group(1) if count else ""), label
        return "分析", "分析"

    @staticmethod
    def _elapsed_label(seconds: object) -> str:
        try:
            value = float(seconds)
        except (TypeError, ValueError):
            return ""
        if not math.isfinite(value) or value < 0:
            return ""
        total = int(value)
        return f"用时 {total // 3600}:{total // 60 % 60:02d}:{total % 60:02d}" if total >= 3600 else f"用时 {total // 60}:{total % 60:02d}"

    def _set_progress_ui(self, value: float, message: str) -> None:
        # The worker can report 100% before its final report or autosave event.
        # Only the terminal queue event marks the task complete.
        displayed_value = min(99.0, max(0.0, float(value)))
        self.progress_phase_label.configure(width=17)
        if not self.progress.winfo_manager():
            self.progress.pack(side="left", padx=(4, 4))
            self.progress_percent_label.pack(side="left")
        self.progress["value"] = displayed_value
        self.progress_percent.set(f"总计 {displayed_value:.0f}%")
        # Worker messages place the current filename ahead of the stage.
        # Keep the full message in status; reserve the fixed progress area for
        # stage and actual counts, never an estimated time.
        source_name = Path(self.source_dir.get().strip()).name if self.analysis_running else ""
        phase, _stage = self._progress_details(message, source_name)
        self.progress_phase.set(phase)
        self._progress_hint.text = message
        self._progress_hint.update_text()
        detail_text = message
        if source_name and detail_text.startswith(source_name + " · "):
            detail_text = detail_text[len(source_name) + 3:]
        reused = re.search(r"(?:^| · )(?:已复用|相同输入复用)\s*(\d+)(?:$| · )", detail_text)
        self.progress_extra.set("复用 " + reused.group(1) if reused else "")
        if self.analysis_running and not self.export_running:
            started = getattr(self, "_analysis_started_at", None)
            self.progress_elapsed.set(self._elapsed_label(time.monotonic() - started) if started is not None else "")
        else:
            self.progress_elapsed.set("")
        self.progress_group.grid()
        self._refresh_status_display()
        if self.analysis_running and not self.export_running:
            count = re.search(r"(\d+)/(\d+)", phase)
            fraction = (min(1.0, int(count.group(1)) / int(count.group(2)))
                        if count and int(count.group(2)) else None)
            self._show_empty_analysis_overlay(phase, "正在分析", fraction)

    def _set_completed_progress_ui(self, analysis_stats: dict, decode_error_count: int = 0) -> None:
        timings = analysis_stats.get("timings") or {}
        elapsed = self._elapsed_label(timings.get("elapsed_seconds"))
        cache = analysis_stats.get("incremental_cache") or {}
        first_reused = int(cache.get("first_pass_hits", 0))
        refine_reused = int(cache.get("refine_hits", 0))
        reused = first_reused + refine_reused
        has_errors = bool(decode_error_count) or any(analysis_stats.get(key) for key in (
            "analysis_errors", "refine_errors"))
        self.progress_phase_label.configure(width=0)
        self.progress_phase.set("分析完成 · 有失败" if has_errors else "分析完成")
        self.progress_extra.set(f"复用 {reused} 项" if reused else "")
        self.progress_elapsed.set(elapsed)
        details = [self.status.get()]
        if elapsed:
            details.append(elapsed)
        if reused:
            details.append(f"初筛复用 {first_reused} 项，精查复用 {refine_reused} 项")
        stages = []
        for key, name in (
            ("source_scan_wall_seconds", "扫描"),
            ("source_identity_wall_seconds", "核对"),
            ("first_pass_wall_seconds", "初筛"),
            ("refine_wall_seconds", "精查"),
        ):
            try:
                seconds = float(timings[key])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(seconds) and seconds >= 0:
                stages.append(f"{name} {seconds:.1f} 秒")
        if stages:
            details.append("各阶段：" + "，".join(stages))
        self._progress_hint.text = "；".join(part for part in details if part)
        self._progress_hint.update_text()
        self.progress["value"] = 100
        self.progress_percent.set("总计 100%")
        self.progress.pack_forget()
        self.progress_percent_label.pack_forget()
        self.progress_group.grid()
        self._refresh_status_display()

    def _tick_analysis_elapsed(self) -> None:
        after_id = getattr(self, "_analysis_elapsed_after", None)
        if after_id is not None:
            self.after_cancel(after_id)
        self._analysis_elapsed_after = None
        started = getattr(self, "_analysis_started_at", None)
        if self.analysis_running and started is not None:
            self.progress_elapsed.set(self._elapsed_label(time.monotonic() - started))
            self._analysis_elapsed_after = self.after(1000, self._tick_analysis_elapsed)

    def _hide_progress_ui(self) -> None:
        self._progress_hint.text = ""
        self._progress_hint.update_text()
        after_id = getattr(self, "_analysis_elapsed_after", None)
        if after_id is not None:
            self.after_cancel(after_id)
            self._analysis_elapsed_after = None
        self.progress_group.grid_remove()
        self._clear_empty_analysis_overlay()
        self._refresh_status_display()

    def _clear_empty_analysis_overlay(self) -> None:
        had_overlay = self._empty_analysis_overlay_state is not None
        self._empty_analysis_overlay_state = None
        self._empty_analysis_overlay_drawn = None
        if getattr(self, "canvas", None) is not None:
            self.canvas.delete("screening_analysis_empty")
        if had_overlay and not self.results:
            self.filter_summary.set("显示 0/0")

    def _show_empty_analysis_overlay(self, phase: str, state: str, fraction: float | None) -> None:
        if self.preview_path is not None or self.preview_render_rgb is not None:
            self._clear_empty_analysis_overlay()
            return
        data = (phase, state, fraction)
        if data == self._empty_analysis_overlay_drawn:
            return
        self._empty_analysis_overlay_state = data
        self._empty_analysis_overlay_drawn = data
        if not self.results:
            self.filter_summary.set("等待分析结果")
        canvas = self.canvas
        canvas.delete("screening_analysis_empty")
        width = max(1, canvas.winfo_width())
        height = max(1, canvas.winfo_height())
        center_x, center_y = width / 2, height / 2
        name = Path(self.source_dir.get().strip()).name or "照片文件夹"
        title_font = getattr(self, "_empty_analysis_title_font", None)
        if title_font is None:
            family = tkfont.nametofont("TkDefaultFont", root=self).actual("family")
            title_font = self._empty_analysis_title_font = tkfont.Font(
                root=self, family=family, size=11)
            self._empty_analysis_phase_font = tkfont.Font(root=self, family=family, size=13, weight="bold")
            self._empty_analysis_state_font = tkfont.Font(root=self, family=family, size=10)
        # Canvas glyph bounds can extend a couple of pixels past Font.measure.
        available = max(0, width - 60)
        if title_font.measure(name) > available:
            if title_font.measure("…") > available:
                name = ""
            else:
                low, high = 0, len(name)
                while low < high:
                    mid = (low + high + 1) // 2
                    if title_font.measure(name[:mid] + "…") <= available:
                        low = mid
                    else:
                        high = mid - 1
                name = name[:low] + "…"
        tag = "screening_analysis_empty"
        title_height = title_font.metrics("linespace")
        phase_height = self._empty_analysis_phase_font.metrics("linespace")
        state_height = self._empty_analysis_state_font.metrics("linespace")
        total_height = title_height + 10 + phase_height + 17 + 3 + 10 + state_height
        top_y = center_y - total_height / 2
        canvas.create_text(center_x, top_y, anchor="n", text=name, fill="#91a1a8",
                           font=title_font, tags=tag)
        phase_y = top_y + title_height + 10
        canvas.create_text(center_x, phase_y, anchor="n", text=phase, fill="#d4dde0",
                           font=self._empty_analysis_phase_font, tags=tag)
        bar_y = phase_y + phase_height + 17
        if fraction is not None:
            bar_width = min(280, max(100, width * 0.52))
            left = center_x - bar_width / 2
            canvas.create_rectangle(left, bar_y, left + bar_width, bar_y + 3,
                                    fill="#343d41", outline="", tags=tag)
            canvas.create_rectangle(left, bar_y, left + bar_width * fraction, bar_y + 3,
                                    fill="#77989a", outline="", tags=tag)
        canvas.create_text(center_x, bar_y + 13, anchor="n", text=state, fill="#91a1a8",
                           font=self._empty_analysis_state_font, tags=tag)

    def _reset_filters(self) -> None:
        self._review_filter_restore = None
        self._review_filter_selected = None
        self.unconfirmed_filter_button.state(["!selected"])
        self.filter_name.set("")
        self.filter_status.set("全部状态")
        self.filter_label.set("全部标签")
        self.filter_score_min.set(0)
        self.filter_score_max.set(100)
        if self.filter_after_id is not None:
            try:
                self.after_cancel(self.filter_after_id)
            except tk.TclError:
                pass
            self.filter_after_id = None
        self._apply_filters()

    def _sort_results(self, key: str) -> None:
        if key not in {"time", "name", "decision", "score", "candidates"}:
            return
        if self.list_sort_key == key:
            self.list_sort_desc = not self.list_sort_desc
        else:
            self.list_sort_key = key
            self.list_sort_desc = key in {"score", "candidates"}
        self._update_sort_headings()
        self._apply_filters()

    def _update_sort_headings(self) -> None:
        for column, label, key in (("#0", "照片", "name"), ("decision", "状态", "decision"),
                                   ("score", "分", "score"), ("candidates", "候选", "candidates")):
            arrow = ("↓" if self.list_sort_desc else "↑") if self.list_sort_key == key else ""
            self.tree.heading(column, text=label + arrow)

    def _focus_filter_search(self, _event=None) -> str:
        self.filter_name_entry.focus_set()
        self.filter_name_entry.selection_range(0, "end")
        return "break"

    def _escape_filter_search(self, _event=None) -> str:
        if self.filter_name.get():
            self.filter_name.set("")
        else:
            self.tree.focus_set()
        return "break"

    def _clear_filter_anchor_on_click(self, event) -> None:
        if self.tree.identify_region(event.x, event.y) in {"tree", "cell"}:
            self._filter_hidden_selection = None
            self._filter_hidden_view = None
            self._filter_auto_selected_path = None

    def _clear_filter_anchor_on_navigation(self, event) -> None:
        if event.keysym in {"Up", "Down", "Home", "End", "Prior", "Next"}:
            self._filter_hidden_selection = None
            self._filter_hidden_view = None
            self._filter_auto_selected_path = None

    def _apply_filters(self, preserve_selection: bool = True) -> None:
        self.filter_after_id = None
        self.filter_snapshot_dirty = False
        self.filter_snapshot_hint.set("")
        selected_path = None
        selected_index = None
        selection = self.tree.selection()
        if preserve_selection and selection:
            index = int(selection[0])
            if 0 <= index < len(self.results):
                selected_path = self.results[index].path
                selected_index = index
        if preserve_selection and selected_path is None:
            selected_path = self.preview_path
            selected_index = next(
                (i for i, item in enumerate(self.results) if item.path == selected_path), None,
            )
        anchor = self._filter_hidden_selection
        if not preserve_selection:
            anchor = None
            self._filter_hidden_selection = None
            self._filter_hidden_view = None
            self._filter_auto_selected_path = None
        if anchor is not None and anchor[0] is not self.results:
            anchor = None
            self._filter_hidden_selection = None
            self._filter_hidden_view = None
            self._filter_auto_selected_path = None
        if anchor is not None and not any(item.path == anchor[1] for item in self.results):
            anchor = None
            self._filter_hidden_selection = None
            self._filter_hidden_view = None
            self._filter_auto_selected_path = None
        if anchor is not None and selected_path is not None and self._filter_auto_selected_path is not None:
            if selected_path != self._filter_auto_selected_path:
                anchor = None  # The user selected another visible photo.
                self._filter_hidden_selection = None
                self._filter_hidden_view = None
                self._filter_auto_selected_path = None
        if preserve_selection and selected_path is None and anchor is not None:
            selected_path = anchor[1]
            selected_index = next(
                (i for i, item in enumerate(self.results) if item.path == selected_path), None,
            )
        filters = (self.filter_name.get().strip().casefold(), self.filter_status.get(),
                   self._filter_score_bounds(), self.filter_label.get())
        indices = [
            index for index, result in enumerate(self.results)
            if self._result_matches_filter_values(result, filters)
        ]
        if self.list_sort_key != "time":
            def sort_value(index):
                result = self.results[index]
                if self.list_sort_key == "name":
                    return Path(result.path).name.casefold(), index
                if self.list_sort_key == "decision":
                    return self._decision_label(result), index
                if self.list_sort_key == "score":
                    return result.score, index
                return len(result.candidates), index
            indices.sort(key=sort_value, reverse=self.list_sort_desc)
        self.filtered_result_indices = indices
        self._visible_paths_snapshot = None
        current = tuple(self.tree.get_children())
        stale = [index for index, path in self._rendered_review_paths.items()
                 if index >= len(self.results) or self.results[index].path != path]
        if stale:
            self.tree.delete(*(str(index) for index in stale))
            for index in stale:
                self._rendered_review_rows.pop(index, None)
                self._rendered_review_paths.pop(index, None)
        for index in indices:
            result = self.results[index]
            row = self._tree_row(result)
            iid = str(index)
            if self.tree.exists(iid):
                if self._rendered_review_rows.get(index) != row:
                    self.tree.item(iid, **row)
            else:
                self.tree.insert("", "end", iid=iid, **row)
            self._rendered_review_rows[index] = row
            self._rendered_review_paths[index] = result.path
        desired_rows = tuple(str(index) for index in indices)
        order_changed = tuple(self.tree.get_children()) != desired_rows
        if order_changed:
            # A single Tk call changes ordering and detaches filtered rows.
            # Hidden items remain bounded by the current result list.
            self.tree.set_children("", *(str(index) for index in indices))
        fallback = indices[0] if indices else None
        if selected_index is not None and indices:
            fallback = next(
                (i for i in indices if i > selected_index), indices[-1],
            )
        if anchor is None and preserve_selection and selected_path is not None and selected_index not in indices:
            anchor = (self.results, selected_path)
            if self.preview_path == selected_path:
                self._filter_hidden_view = (self.results, selected_path,
                                            self.preview_zoom, self.preview_pan_x, self.preview_pan_y)
        chosen = next((index for index in indices if anchor is not None
                       and self.results[index].path == anchor[1]), None)
        restored_anchor = chosen is not None
        restored_view = self._filter_hidden_view if restored_anchor else None
        if chosen is None:
            chosen = next((index for index in indices if self.results[index].path == selected_path), fallback)
        if chosen is not None:
            self._filter_hidden_selection = None if restored_anchor else anchor
            if restored_anchor:
                self._filter_hidden_view = None
            self._filter_auto_selected_path = self.results[chosen].path if anchor is not None and not restored_anchor else None
            iid = str(chosen)
            if self.tree.selection() != (iid,):
                self.tree.selection_set(iid)
            self.tree.focus(iid)
            if order_changed or selection != (iid,) or iid not in current:
                self.tree.see(iid)
            if self.preview_path != self.results[chosen].path:
                # Reattaching a selected hidden item may preserve Treeview's
                # selection without emitting <<TreeviewSelect>>. Restore the
                # actual preview and review panel after an empty filter.
                self._show_selected()
            if self.filter_label.get() == "优先复核":
                result = self.results[chosen]
                priority = self._first_priority_candidate(result)
                current = self.active_candidates.get(result.path)
                if priority is not None and (
                    current is None or current >= len(result.candidates)
                    or result.candidates[current].label
                    or result.candidates[current].score < self._score_cutoff()
                ):
                    self.active_candidates[result.path] = priority
                    if self.preview_path == result.path:
                        self._rebuild_preview_overlay()
            if restored_view is not None and restored_view[:2] == (self.results, self.results[chosen].path):
                self.preview_zoom, self.preview_pan_x, self.preview_pan_y = restored_view[2:]
                if getattr(self, "preview_render_path", None) == self.results[chosen].path and self.preview_render_rgb is not None:
                    self._render_canvas()
            if order_changed:
                if self._filter_see_after is not None:
                    self.after_cancel(self._filter_see_after)
                self._filter_see_after = self.after(20, self._see_filtered_selection, iid)
        else:
            self._filter_hidden_selection = anchor if preserve_selection else None
            self._filter_auto_selected_path = None
            self.preview_path = None
            self.preview_render_rgb = None
            self.preview_photo = None
            self.canvas.delete("all")
            self._set_candidate_status("当前筛选条件下没有照片。")
        self._sync_review_sections()
        self._update_filter_summary()
        self._schedule_autosave()

    def _see_filtered_selection(self, iid: str) -> None:
        self._filter_see_after = None
        if self.tree.selection() == (iid,) and self.tree.exists(iid):
            self.tree.see(iid)

    def _sync_review_sections(self) -> None:
        if not hasattr(self, "review_group"):
            return
        has_results = bool(self.results)
        # Keyboard review calls this for every photo. Tk's get_children()
        # materializes the entire Tcl list, and retained_results() likewise
        # constructs a list of every kept photo just to answer a yes/no UI
        # question. The filtered index snapshot is already authoritative.
        has_visible = bool(getattr(self, "filtered_result_indices", ()))
        cutoff = self._score_cutoff()
        snapshot = self._export_eligibility_snapshot
        if (snapshot is None or snapshot[0] is not self.results
                or snapshot[1] is not self.decisions or snapshot[2] != cutoff):
            can_export = has_results and any(
                keeps_photo(result, self.decisions, cutoff) for result in self.results
            )
            self._export_eligibility_snapshot = (self.results, self.decisions, cutoff, can_export)
        else:
            can_export = snapshot[3]
        self._set_review_button_enabled(self.export_button, can_export and not self.export_running)
        for button in (self.align_next_button, self.compose_next_button):
            self._set_review_button_enabled(button, can_export)
        for button in self.photo_review_buttons:
            self._set_review_button_enabled(button, has_visible)
        selected = self._selected_result() if has_visible else None
        candidate_ready = selected is not None and self._candidate_frame_ready(selected)
        for button in self.candidate_label_buttons:
            self._set_review_button_enabled(button, bool(candidate_ready and selected.candidates))
        self._set_review_button_enabled(self.manual_mark_button, candidate_ready)
        candidate_tools_enabled = bool(candidate_ready and selected.candidates)
        for button in (
            self.candidate_multi_select_button, self.select_all_candidates_button,
            self.remove_selected_candidates_button, self.remove_all_candidates_button,
        ):
            self._set_review_button_enabled(button, candidate_tools_enabled)
        photo_label = (f"整张照片导出 · {self._decision_label(selected)}"
                       if selected else "整张照片导出 · 未选中")
        if self.photo_decision_status.get() != photo_label:
            self.photo_decision_status.set(photo_label)
        photo_choice = self.decisions.get(selected.path) if selected else None
        for button, active in zip(self.photo_review_buttons,
                                  (photo_choice == "accept", photo_choice == "reject",
                                   selected is not None and photo_choice is None, False)):
            self._set_review_button_selected(button, bool(has_visible and active))
        candidate_label = None
        if candidate_tools_enabled:
            active_index = self.active_candidates.get(selected.path, 0)
            selected_indices = self.selected_candidates.get(selected.path, set())
            if len(selected.candidates) == 1:
                candidate_label = selected.candidates[0].label
            elif selected_indices:
                labels = {selected.candidates[index].label for index in selected_indices
                          if 0 <= index < len(selected.candidates)}
                if len(labels) == 1:
                    candidate_label = labels.pop()
        for button, label in zip(self.candidate_label_buttons, ("meteor", "not_meteor", "")):
            self._set_review_button_selected(button, candidate_label == label and candidate_tools_enabled)
        if has_results:
            content = getattr(self.edit_inspector, "_inspector_content", self.edit_inspector)
            if not self.review_group.winfo_manager():
                self.review_group.pack(in_=content, before=self.screening_settings,
                                       fill="x", pady=(0, 6))
                self.review_group.lift()
            if not self.image_actions.winfo_manager():
                self.image_actions.pack(fill="x", pady=(0, 4))
            if not self.candidate_actions.winfo_manager():
                self.candidate_actions.pack(fill="x", pady=(0, 3))
            if not self.review_tools.winfo_manager():
                self.review_tools.pack(fill="x", pady=(5, 0))
            if not self.handoff_group.winfo_manager():
                self.handoff_group.pack(in_=content, fill="x", pady=(6, 0))
                self.handoff_group.lift()
        else:
            self.review_group.pack_forget()
            self.handoff_group.pack_forget()

    @staticmethod
    def _set_review_button_enabled(button: ttk.Widget, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        if str(button.cget("state")) != state:
            button.configure(state=state)

    @staticmethod
    def _set_review_button_selected(button: ttk.Widget, selected: bool) -> None:
        style = "Accent.TButton" if selected else "TButton"
        if str(button.cget("style")) != style:
            button.configure(style=style)

    def _refresh_review_row(self, result: ScreeningResult) -> None:
        """Update review feedback without changing the current browsing set."""
        self._export_eligibility_snapshot = None
        iid = next((str(index) for index, item in enumerate(self.results)
                    if item.path == result.path), None)
        if iid is not None and int(iid) in self.filtered_result_indices and self.tree.exists(iid):
            row = self._tree_row(result)
            self.tree.item(iid, **row)
            self._rendered_review_rows[int(iid)] = row
            if not self._result_matches_filters(result):
                self.filter_snapshot_dirty = True
                self.filter_snapshot_hint.set("已保留原行，点“重新筛选”更新")
        self._sync_review_sections()
        self._update_filter_summary()
        self._rebuild_preview_overlay()
        self._schedule_autosave()
        self.tree.focus_set()

    def _tree_row(self, result: ScreeningResult) -> dict:
        weak_only = bool(result.candidates) and all(
            candidate.temporal_status == "weak_review" for candidate in result.candidates
        )
        name = Path(result.path).stem
        if hasattr(self, "_tree_filename_font") and hasattr(self, "tree"):
            name = middle_elide(name, max(28, int(self.tree.column("#0", "width")) - 20),
                                self._tree_filename_font)
        return dict(
            text=name,
            values=(
                self._decision_label(result), "—" if weak_only else result.score,
                len(result.candidates), result.note or "—",
            ),
            tags=(self._decision_tag(result),),
        )

    def _hover_tree_name(self, event) -> None:
        iid = self.tree.identify_row(event.y)
        if not iid or self.tree.identify_column(event.x) != "#0":
            self._tree_name_hint.hide()
            return
        index = int(iid)
        if not 0 <= index < len(self.results):
            return
        name = Path(self.results[index].path).name
        if self._tree_name_hint.text != name:
            self._tree_name_hint.text = name
            self._tree_name_hint.delay()

    def _update_filter_summary(self) -> None:
        indices = self.filtered_result_indices
        suffix = " · 原行保留，重筛更新" if self.filter_snapshot_dirty else ""
        self.filter_summary.set(
            "等待分析结果" if not self.results and getattr(self, "_empty_analysis_overlay_state", None) is not None
            else f"显示 {len(indices)}/{len(self.results)}{suffix}"
        )
        counts = selection_summary(self.results, self.decisions,
                                   self.decision_sources, self._score_cutoff())
        self.handoff_summary.set(f"将带入 {counts.kept} 张（含自动保留）")
        self.summary.set(
            f"显示 {len(indices)}/{len(self.results)} · 保留 {counts.kept} · "
            f"照片手动 {counts.manual} · 候选联动 {counts.linked} · 候选确认 {counts.exact}"
        )

    def _refresh_tree(self, preserve_selection: bool = True) -> None:
        self._apply_filters(preserve_selection)

    def _visible_preview_paths(self) -> list[str]:
        indices = self.filtered_result_indices
        if not indices and self.results:
            return []
        snapshot = self._visible_paths_snapshot
        if snapshot is None or snapshot[0] is not indices or snapshot[1] is not self.results:
            paths = [self.results[index].path for index in indices]
            self._visible_paths_snapshot = (indices, self.results, paths)
            return paths
        return snapshot[2]

    def _source_file_membership(self) -> set[str]:
        snapshot = getattr(self, "_file_membership_snapshot", None)
        if snapshot is None or snapshot[0] is not self.files:
            files = {str(path) for path in self.files}
            self._file_membership_snapshot = (self.files, files)
            return files
        return snapshot[1]

    def _sensitivity_changed(self, _value=None) -> None:
        value = int(self.sensitivity.get())
        if value < 30:
            self.sensitivity_hint.set("严格 · 误选更少")
        elif value > 60:
            self.sensitivity_hint.set("宽松 · 尽量不漏")
        else:
            self.sensitivity_hint.set("标准 · 平衡漏检和误选")
        if self.results and getattr(self,'_sensitivity_refresh_after',None) is None:
            self._sensitivity_refresh_after=self.after(45,self._refresh_sensitivity_results)
        self._schedule_autosave()

    def _refresh_sensitivity_results(self):
        self._sensitivity_refresh_after=None
        self._refresh_tree()
        self._show_selected()

    def _selected_result(self) -> ScreeningResult | None:
        selection = self.tree.selection()
        if not selection:
            return None
        index = int(selection[0])
        return self.results[index] if 0 <= index < len(self.results) else None

    def _store_proxy_preview(self, path: str, image: np.ndarray) -> None:
        display_cache = getattr(self, "display_preview_cache", None)
        if display_cache is not None:
            display_cache[path] = image
            display_cache.move_to_end(path)
            trim_array_cache(display_cache, self.preview_cache_budget)
            # Preserve any analysis frame already loaded. Its pixel policy and
            # coordinate dimensions belong to detection, not display rendering.
            if path in self.preview_cache:
                return
        previous = self.preview_cache.pop(path, None)
        if previous is not None:
            self.preview_cache_bytes -= int(previous.nbytes)
        self.preview_cache[path] = image
        self.preview_cache_bytes += int(image.nbytes)
        self.preview_cache.move_to_end(path)
        while self.preview_cache_bytes > self.preview_cache_budget and len(self.preview_cache) > 1:
            _old_path, removed = self.preview_cache.popitem(last=False)
            self.preview_cache_bytes -= int(removed.nbytes)

    def _store_full_preview(self, path: str, image: np.ndarray) -> None:
        previous = self.full_preview_cache.pop(path, None)
        if previous is not None:
            self.full_preview_cache_bytes -= int(previous.nbytes)
        self.full_preview_cache[path] = image
        self.full_preview_cache_bytes += int(image.nbytes)
        self.full_preview_cache.move_to_end(path)
        protected = set(self.full_preview_window_paths)
        while (
            (self.full_preview_cache_bytes > self.full_preview_cache_budget
             or len(self.full_preview_cache) > 5)
            and len(self.full_preview_cache) > 1
        ):
            removable = [
                cached for cached in self.full_preview_cache
                if cached != self.preview_path and cached not in protected
            ]
            if not removable:
                removable = [
                    cached for cached in reversed(self.full_preview_window_paths)
                    if cached in self.full_preview_cache and cached != self.preview_path
                ]
            if not removable:
                break
            removed = self.full_preview_cache.pop(removable[0])
            self.full_preview_cache_bytes -= int(removed.nbytes)

    def _stop_full_preview_work(self) -> None:
        with self._full_preview_lock:
            self._full_preview_epoch += 1
            self._full_preview_pending.clear()
            self._full_preview_inflight = None
            self.full_preview_loading.clear()
            self.full_preview_active_path = None
            self.full_preview_window_paths = []
            self._full_preview_last_index = None
            self._full_preview_worker_running = False
        scheduler = getattr(self, "background_tasks", None)
        if scheduler is not None:
            scheduler.cancel("full_preview")

    def _show_selected(self, _event=None) -> None:
        selection = self.tree.selection()
        if selection:
            # Scroll first, before cache lookup/RAW decoding, so keyboard review
            # never outruns the visible list position.
            self._keep_selected_row_visible(selection[0])
        result = self._selected_result()
        if result is None:
            self._sync_review_sections()
            return
        if self.preview_path != result.path:
            self.preview_path = result.path
            self.preview_zoom = 1.0
            self.preview_pan_x = self.preview_pan_y = 0.0
            self.manual_mark_mode = False
            self.manual_mark_start = None
            self.manual_mark_label.set("补标流星")
            if result.candidates:
                if self.filter_label.get() == "优先复核":
                    priority = self._first_priority_candidate(result)
                    if priority is not None:
                        self.active_candidates[result.path] = priority
                elif self.filter_label.get() == "弱迹待核":
                    weak = self._first_weak_review_candidate(result)
                    if weak is not None:
                        self.active_candidates[result.path] = weak
                elif self._review_filter_restore is not None:
                    first_unconfirmed = next(
                        (index for index, candidate in enumerate(result.candidates)
                         if not candidate.label), None,
                    )
                    if first_unconfirmed is not None:
                        self.active_candidates[result.path] = first_unconfirmed
                else:
                    self.active_candidates.setdefault(result.path, 0)
        self._update_preview_retry()
        display_cache = getattr(self, "display_preview_cache", self.preview_cache)
        image = display_cache.get(result.path)
        if image is None and self.use_original_preview.get():
            image = self.full_preview_cache.get(result.path)
        self._sync_review_sections()
        self._ensure_proxy_previews()
        if self.use_original_preview.get():
            self._ensure_original_preview()
        if image is None:
            self.canvas.delete("candidate-overlay")
            failed = result.path in self._proxy_preview_failed
            if failed:
                self._preview_failed_path = result.path
                self._show_fast_preview_failure(result.path)
            else:
                self._set_preview_badge("正在读取", result.path)
                self._set_candidate_status("等待预览")
            # Keep the last fully rendered frame until the newly selected one
            # is ready. Clearing the canvas here produced a black flash every
            # time keyboard navigation outran RAW/TIFF decoding. Canvas-to-image
            # editing is already guarded by the selected frame's missing cache,
            # so the retained pixels are display-only and cannot be written to
            # the wrong photo.
            suffix = "（暂时保留上一张画面）" if self._retained_previous_preview(result.path) else ""
            if not failed:
                self.status.set(f"正在后台读取预览：{Path(result.path).name}…{suffix}")
            self._request_preview_poll()
            return
        if result.path in display_cache:
            display_cache.move_to_end(result.path)
        self._rebuild_preview_overlay()
        self._request_preview_poll()

    def _retained_previous_preview(self, path: str) -> bool:
        return (self.preview_render_rgb is not None
                and getattr(self, "preview_render_path", None) not in (None, path))

    def _current_fast_preview_failure_active(self) -> bool:
        path = self.preview_path
        return bool(
            path and path in self._proxy_preview_failed
            and path not in self.display_preview_cache
            and not (self.use_original_preview.get() and path in self.full_preview_cache)
        )

    def _show_fast_preview_failure(self, path: str) -> None:
        retained = self._retained_previous_preview(path)
        state = "读取失败 · 仍显示上一张" if retained else "预览读取失败"
        self._set_preview_badge(state, path, filename_first=retained)
        self._set_candidate_status("当前照片预览读取失败")
        if retained:
            previous = Path(self.preview_render_path).name
            self.status.set(
                f"{Path(path).name} 快速预览读取失败 · 点击刷新图标重试 · "
                f"画布仍显示上一张 {previous}；P/X 判断当前选中照片；详情见运行日志"
            )
        else:
            self.status.set(
                f"{Path(path).name} 快速预览读取失败 · 点击刷新图标重试；详情见运行日志"
            )

    def _update_preview_retry(self) -> None:
        button = getattr(self, "preview_retry_button", None)
        if button is None:
            return
        path = self.preview_path
        display_cache = getattr(self, "display_preview_cache", self.preview_cache)
        full_failed = bool(path and self.use_original_preview.get()
                           and path in self._full_preview_failed
                           and path not in self.full_preview_cache)
        fast_failed = bool(path and path in self._proxy_preview_failed
                           and path not in display_cache
                           and not (self.use_original_preview.get()
                                    and path in self.full_preview_cache))
        if full_failed or fast_failed:
            kind = "原图精细预览" if full_failed else "快速预览"
            self._preview_retry_hint.text = f"重试当前照片的{kind}读取"
            self.preview_view_menu.entryconfigure(3, state="normal")
        else:
            self.preview_view_menu.entryconfigure(3, state="disabled")

    def _retry_current_preview(self) -> None:
        result = self._selected_result()
        if result is None or result.path != self.preview_path:
            return
        path = result.path
        if (self.use_original_preview.get() and path in self._full_preview_failed
                and path not in self.full_preview_cache):
            if path in self.full_preview_loading:
                return
            self._full_preview_failed.discard(path)
            self._update_preview_retry()
            self._ensure_original_preview()
            self._rebuild_preview_overlay()
            return
        if (path not in self._proxy_preview_failed
                or path in self.proxy_preview_loading
                or path in self.display_preview_cache):
            return
        self._proxy_preview_failed.discard(path)
        self._proxy_preview_versions[path] = self._proxy_preview_versions.get(path, 0) + 1
        self._preview_failed_path = None
        self._update_preview_retry()
        self._ensure_proxy_previews()
        self._show_selected()

    def _set_preview_badge(self, state: str, path: str, *, filename_first: bool = False) -> None:
        self.canvas.delete("preview-loading")
        name = Path(path).name
        font = tkfont.nametofont("TkDefaultFont", root=self)
        max_width = max(120, min(470, self.canvas.winfo_width() - 36))
        head, tail = name[:(len(name) + 1) // 2], name[(len(name) + 1) // 2:]
        while font.measure(f"{state} · {head}…{tail}") > max_width and len(head) + len(tail) > 12:
            if len(head) >= len(tail) and len(head) > 6:
                head = head[:-1]
            elif len(tail) > 6:
                tail = tail[1:]
            else:
                break
        if filename_first:
            suffix = f" · {state}"
            available = max(0, max_width - font.measure(suffix))
            while font.measure(f"{head}…{tail}") > available and len(head) + len(tail) > 2:
                if len(head) >= len(tail) and len(head) > 1:
                    head = head[:-1]
                elif len(tail) > 1:
                    tail = tail[1:]
                else:
                    break
            shown_name = name if font.measure(name) <= available else f"{head}…{tail}"
            label = f"{shown_name}{suffix}"
        else:
            label = f"{state} · {name}" if font.measure(f"{state} · {name}") <= max_width else f"{state} · {head}…{tail}"
        item = self.canvas.create_text(
            16, 16, anchor="nw", text=label, fill="#ffffff",
            font="TkDefaultFont", tags="preview-loading",
        )
        bounds = self.canvas.bbox(item)
        if bounds:
            backing = self.canvas.create_rectangle(
                bounds[0] - 8, bounds[1] - 6, bounds[2] + 8, bounds[3] + 6,
                fill="#202327", outline="", tags="preview-loading",
            )
            self.canvas.tag_lower(backing, item)

    def _keep_selected_row_visible(self, iid: str) -> None:
        """Avoid flushing all Tk idle work for a row already in the runway."""
        bounds = self.tree.bbox(iid)
        if bounds:
            _x, y, _width, row_height = bounds
            viewport_height = self.tree.winfo_height()
            runway = max(row_height * 3, viewport_height // 4)
            if row_height > 0 and runway <= y and y + row_height <= viewport_height - runway:
                return
        keep_tree_row_in_navigation_runway(self.tree, iid)

    def _candidate_frame_ready(self, result: ScreeningResult) -> bool:
        """Candidate edits require pixels and marks from the selected photo."""
        if not hasattr(self, "canvas"):
            return True  # Logic-only callers without a displayed Tk window.
        return (result.path == self.preview_path
                and result.path == getattr(self, "preview_render_path", None)
                and self.preview_render_rgb is not None
                and self.preview_render_rgb is self._source_preview())

    def _require_candidate_frame(self, result: ScreeningResult) -> bool:
        if self._candidate_frame_ready(result):
            return True
        if self._preview_failed_path == result.path:
            self.status.set(f"{Path(result.path).name} 预览读取失败，无法判断候选")
        else:
            self.status.set(f"正在读取 {Path(result.path).name}，请等待画面显示后判断候选")
        return False

    def _ensure_proxy_previews(self) -> None:
        current = self.preview_path
        if not current:
            return
        paths = self._visible_preview_paths()
        suffix = Path(current).suffix.lower()
        # Embedded RAW previews and JPEGs are cheap enough for a broad
        # navigation runway. TIFF must be fully read before downscaling, so a
        # smaller window avoids speculative I/O overwhelming foreground work.
        radius = 4 if suffix in {".tif", ".tiff"} else 8
        window = preview_window(paths, current, radius)
        missing = [
            path for path in window
            if (path not in getattr(self, "display_preview_cache", self.preview_cache)
                and path not in self._proxy_preview_failed)
        ]
        self.proxy_preview_active_path = current
        generation = self.analysis_generation
        source_signature = str(Path(self.source_dir.get().strip()).expanduser())
        with self._proxy_preview_lock:
            # Completed records remain reserved until Tk consumes the queue.
            # A native RAW decode cannot be interrupted, so keep its path
            # reserved as well while replacing speculative queued work.
            reserved = set(self._proxy_preview_completed)
            if self._proxy_preview_inflight is not None:
                reserved.add(self._proxy_preview_inflight)
            self._proxy_preview_pending = [path for path in missing if path not in reserved]
            self.proxy_preview_loading = reserved.union(self._proxy_preview_pending)
            start_worker = bool(self._proxy_preview_pending) and not self._proxy_preview_worker_running
            if start_worker:
                self._proxy_preview_worker_running = True
            epoch = self._proxy_preview_epoch
        if not start_worker:
            return

        def worker(token: CancellationToken):
            while not token.cancelled:
                with self._proxy_preview_lock:
                    if epoch != self._proxy_preview_epoch or not self._proxy_preview_pending:
                        if epoch == self._proxy_preview_epoch:
                            self._proxy_preview_worker_running = False
                        break
                    path = self._proxy_preview_pending.pop(0)
                    self._proxy_preview_inflight = path
                    version = self._proxy_preview_versions.get(path, 0)
                try:
                    image = screening_fast_preview(Path(path), 1400)
                except Exception as exc:
                    record = ("proxy_preview_error", generation, source_signature, path, str(exc), version)
                else:
                    record = ("proxy_preview", generation, source_signature, path, image, version)
                with self._proxy_preview_lock:
                    if epoch != self._proxy_preview_epoch or token.cancelled:
                        break
                    self._proxy_preview_inflight = None
                    self._proxy_preview_completed.add(path)
                self.work_queue.put(record)
            return None

        self.background_tasks.submit(
            "proxy_preview", worker, replace=True, retain_current=False,
        )

    def _stop_proxy_preview_work(self) -> None:
        with self._proxy_preview_lock:
            self._proxy_preview_epoch += 1
            self._proxy_preview_pending.clear()
            self._proxy_preview_inflight = None
            self._proxy_preview_completed.clear()
            self._proxy_preview_worker_running = False
            self.proxy_preview_loading.clear()
            self.proxy_preview_active_path = None
        scheduler = getattr(self, "background_tasks", None)
        if scheduler is not None:
            scheduler.cancel("proxy_preview")

    def _original_preview_changed(self) -> None:
        if self.use_original_preview.get():
            self._full_preview_failed.discard(self.preview_path)
            self._ensure_original_preview()
        else:
            self._stop_full_preview_work()
        self._rebuild_preview_overlay()
        self._update_preview_retry()
        self._schedule_autosave()

    def _candidate_marks_changed(self) -> None:
        self._rebuild_preview_overlay()
        self._schedule_autosave()

    def _ensure_original_preview(self) -> None:
        current = self.preview_path
        if not current or not self.use_original_preview.get():
            return
        paths = self._visible_preview_paths()
        try:
            current_index = paths.index(current)
        except ValueError:
            return
        if self._full_preview_last_index is not None and current_index != self._full_preview_last_index:
            self._full_preview_direction = 1 if current_index > self._full_preview_last_index else -1
        self._full_preview_last_index = current_index
        current_image = self.full_preview_cache.get(current)
        estimated_bytes = (
            int(current_image.nbytes) if current_image is not None else
            max((int(frame.nbytes) for frame in self.full_preview_cache.values()), default=128 << 20)
        )
        capacity = max(1, min(5, self.full_preview_cache_budget // max(1, estimated_bytes)))
        # Keep the selected frame first. Only reserve memory for neighbors that
        # fit alongside existing frames; never evict a recent frame for speculation.
        next_index = current_index + self._full_preview_direction
        neighbor = paths[next_index] if 0 <= next_index < len(paths) else None
        window = [current]
        # Preload one step in the travel direction only after the selected
        # frame is ready. Sliding the window evicts the farthest older frame,
        # retaining the immediately previous frame for a quick reversal.
        if current in self.full_preview_cache and neighbor and capacity >= 3:
            if neighbor not in self.full_preview_cache and neighbor not in self.full_preview_loading:
                while (len(self.full_preview_cache) >= 5 or
                       self.full_preview_cache_bytes + estimated_bytes > self.full_preview_cache_budget):
                    victims = [path for path in self.full_preview_cache if path != current and path != neighbor]
                    if not victims:
                        break
                    victim = max(victims, key=lambda path: abs(paths.index(path) - current_index)
                                 if path in paths else len(paths))
                    removed = self.full_preview_cache.pop(victim)
                    self.full_preview_cache_bytes -= int(removed.nbytes)
            if (neighbor in self.full_preview_cache or
                    (len(self.full_preview_cache) < 5 and
                     self.full_preview_cache_bytes + estimated_bytes <= self.full_preview_cache_budget)):
                window.append(neighbor)
        self.full_preview_window_paths = window
        self.full_preview_active_path = current
        generation = self.analysis_generation
        source_signature = str(Path(self.source_dir.get().strip()).expanduser())
        with self._full_preview_lock:
            awaiting = self.full_preview_loading.difference(self._full_preview_pending)
            if self._full_preview_inflight is not None:
                awaiting.add(self._full_preview_inflight)
            requested = [path for path in window if path not in self.full_preview_cache
                         and path not in self._full_preview_failed]
            self._full_preview_pending = [path for path in requested if path not in awaiting]
            self.full_preview_loading = awaiting.union(self._full_preview_pending)
            start_worker = not self._full_preview_worker_running and bool(self._full_preview_pending)
            if start_worker:
                self._full_preview_worker_running = True
            epoch = self._full_preview_epoch
        if current not in self.full_preview_cache and current not in self._full_preview_failed:
            self.status.set(f"正在读取原图精细预览：{Path(current).name}…")
        if not start_worker:
            return

        def worker(token: CancellationToken):
            while not token.cancelled:
                with self._full_preview_lock:
                    if epoch != self._full_preview_epoch or not self._full_preview_pending:
                        self._full_preview_worker_running = False
                        break
                    path = self._full_preview_pending.pop(0)
                    self._full_preview_inflight = path
                try:
                    reference = getattr(self, "display_preview_cache", {}).get(path)
                    image = screening_decode_task(read_screening_display_image, Path(path), reference)
                except Exception as exc:
                    record = ("full_preview_error", generation, source_signature, path, str(exc), epoch)
                else:
                    record = ("full_preview", generation, source_signature, path, image, epoch)
                with self._full_preview_lock:
                    if epoch != self._full_preview_epoch or token.cancelled:
                        break
                    self._full_preview_inflight = None
                self.work_queue.put(record)
            return None

        self.background_tasks.submit(
            "full_preview", worker, replace=True, retain_current=False,
        )
        if isinstance(self, MeteorScreeningWindow):
            self._request_preview_poll()

    def _source_preview(self) -> np.ndarray | None:
        if not self.preview_path:
            return None
        if self.use_original_preview.get():
            original = self.full_preview_cache.get(self.preview_path)
            if original is not None:
                self.full_preview_cache.move_to_end(self.preview_path)
                return original
            self._ensure_original_preview()
        return getattr(self, "display_preview_cache", self.preview_cache).get(self.preview_path)

    @staticmethod
    def _draw_candidate_marker(
        canvas, start: np.ndarray, end: np.ndarray, score: int, color: str,
        active: bool, selected: bool = False, candidate_index: int | None = None,
        label_side: float = 1.0, show_score: bool = True,
        state_text: str = "待判断",
        text_override: str | None = None,
    ) -> None:
        direction = end - start
        length = float(np.linalg.norm(direction))
        if length < 2:
            return
        normal = np.asarray((-direction[1], direction[0]), np.float32) / length
        unit = direction / length
        # All decoration is in canvas pixels; image zoom only moves endpoints.
        # Leave the core and the endpoints themselves completely unobscured.
        guide_color = color
        thickness = 2.2 if selected else (1.5 if active else 1)
        tick = min(10.0, length * 0.35)
        tags = ("candidate-overlay", f"candidate:{candidate_index}")
        for sign in (-1.0, 1.0):
            a, b = start + normal * 8 * sign, end + normal * 8 * sign
            segments = [(a, b)] if active else [(a, a + unit * tick), (b - unit * tick, b)]
            for p1, p2 in segments:
                canvas.create_line(*p1, *p2, fill=guide_color, width=thickness,
                                   tags=tags)
        if active and show_score:
            midpoint = (start + end) * 0.5
            label_point = midpoint + normal * 38 * label_side
            width, height = canvas.winfo_width(), canvas.winfo_height()
            if isinstance(width, int) and isinstance(height, int):
                if not (75 <= label_point[0] <= width - 75 and
                        15 <= label_point[1] <= height - 15):
                    other_side = midpoint - normal * 38 * label_side
                    if 75 <= other_side[0] <= width - 75 and 15 <= other_side[1] <= height - 15:
                        label_point = other_side
                label_point[0] = float(np.clip(label_point[0], 70, max(70, width - 70)))
                label_point[1] = float(np.clip(label_point[1], 12, max(12, height - 12)))
            text_item = canvas.create_text(*label_point,
                                           text=text_override or f"{state_text} · {score}",
                                           fill=guide_color, font=("TkDefaultFont", -11), tags=tags)
            bounds = canvas.bbox(text_item)
            if isinstance(bounds, tuple) and len(bounds) == 4:
                background = canvas.create_rectangle(bounds[0] - 3, bounds[1] - 2,
                                                     bounds[2] + 3, bounds[3] + 2,
                                                     fill="#202327", outline="", tags=tags)
                canvas.tag_lower(background, text_item)

    def _candidate_coordinate_size(self, result: ScreeningResult) -> tuple[int, int]:
        width, height = result.analysis_width, result.analysis_height
        if width > 0 and height > 0:
            return width, height
        analysis = self.preview_cache.get(result.path)
        if analysis is not None:
            return analysis.shape[1], analysis.shape[0]
        return self.preview_render_rgb.shape[1], self.preview_render_rgb.shape[0]

    def _candidate_canvas_points(self, candidate: ScreeningCandidate, result: ScreeningResult,
                                 geometry) -> tuple[np.ndarray, np.ndarray]:
        width, height = self._candidate_coordinate_size(result)
        scale, left, top, _cw, _ch = geometry
        shown_height, shown_width = self.preview_render_rgb.shape[:2]
        factor = np.asarray((shown_width * scale / width, shown_height * scale / height))
        origin = np.asarray((left, top))
        return (np.asarray(candidate.start) * factor + origin,
                np.asarray(candidate.end) * factor + origin)

    def _render_candidate_overlay(self) -> None:
        self.canvas.delete("candidate-overlay")
        result = self._selected_result()
        geometry = self._view_geometry()
        if (result is None or result.path != self.preview_path or geometry is None
                or self._source_preview() is not self.preview_render_rgb
                or not self.show_candidate_marks.get() or self.candidate_marks_temporarily_hidden):
            return
        active_index = self.active_candidates.get(result.path, 0)
        selected_indices = self.selected_candidates.get(result.path, set())
        projected = [self._candidate_canvas_points(c, result, geometry) for c in result.candidates]
        for index, candidate in enumerate(result.candidates):
            active = index == active_index
            color = ("#8bea9f" if candidate.label == "meteor" else
                     "#ff9b9b" if candidate.label == "not_meteor" else
                     "#aebfd0" if candidate.temporal_status == "weak_review" else
                     "#e7aa81" if self._candidate_motion_summary(candidate)[0] else
                     "#bfcbd3" if candidate.score < 20 else "#eed793")
            start, end = projected[index]
            label_side = 1.0
            show_score = True
            length = float(np.linalg.norm(end - start))
            if active and length >= 2 and len(projected) > 1:
                delta = end - start
                normal = np.asarray((-delta[1], delta[0])) / length
                midpoint = (start + end) * 0.5
                clearance = [min(self._point_segment_distance(midpoint + normal * 22 * side, a, b)
                                 for j, (a, b) in enumerate(projected) if j != index)
                             for side in (1.0, -1.0)]
                if clearance[0] < 20 and clearance[1] > clearance[0]:
                    label_side = -1.0
                show_score = max(clearance) >= 20
            self._draw_candidate_marker(self.canvas, start, end, candidate.score, color,
                                        active, index in selected_indices, candidate_index=index,
                                        label_side=label_side, show_score=show_score,
                                        state_text=("是流星" if candidate.label == "meteor" else
                                                     "不是流星" if candidate.label == "not_meteor" else "待判断"),
                                         text_override=(
                                             f"{'是流星' if candidate.label == 'meteor' else '不是流星'} · 差分待核"
                                             if candidate.label else "差分待核"
                                         ) if candidate.temporal_status == "weak_review" else None)
        if self.manual_mark_start is not None:
            anchor = ScreeningCandidate(self.manual_mark_start, self.manual_mark_start, 100)
            point, _end = self._candidate_canvas_points(anchor, result, geometry)
            self.canvas.create_oval(point[0] - 5, point[1] - 5, point[0] + 5, point[1] + 5,
                                    outline="#70cbd9", width=1.5, tags="candidate-overlay")

    def _rebuild_preview_overlay(self) -> None:
        source = self._source_preview()
        result = self._selected_result()
        if source is None or result is None:
            return
        if result.path != self.preview_path:
            self._show_selected()
            return
        active_index = self.active_candidates.get(result.path, 0)
        selected_indices = self.selected_candidates.get(result.path, set())
        if self.preview_render_rgb is source and getattr(self, "preview_render_path", None) == result.path:
            self._render_candidate_overlay()
        else:
            self.preview_render_rgb = source
            self.preview_render_path = result.path
            self._render_canvas()
        self.canvas.delete("preview-loading")
        self._sync_review_sections()
        if result.candidates and 0 <= active_index < len(result.candidates):
            candidate = result.candidates[active_index]
            motion_short, motion_detail = self._candidate_motion_summary(candidate)
            if candidate.label == "meteor":
                state = "是流星"
            elif candidate.label == "not_meteor":
                state = "不是流星"
            elif candidate.temporal_status == "weak_review":
                state = "待判断 · 差分待核"
            elif candidate.score < 20:
                state = "待判断 · 低分"
            elif candidate.model_label == "PLANE/SATELLITE":
                state = "待判断 · 疑似飞机/卫星"
            else:
                state = "待判断"
            selected_note = (
                f" · 选{len(selected_indices)}条" if selected_indices else ""
            )
            if len(result.candidates) > 1 and not selected_indices:
                selected_note = " · 请点选轨迹"
            compact_note = f" · 选{len(selected_indices)}条" if selected_indices else ""
            if candidate.temporal_status == "weak_review":
                prefix = f"轨迹{active_index + 1}/{len(result.candidates)} · 差分待核 · "
                judgement = ("是流星" if candidate.label == "meteor" else
                             "不是流星" if candidate.label == "not_meteor" else "待判断")
                text = prefix + judgement + compact_note
                self._set_candidate_status(text, text + f"；{motion_detail}")
            else:
                prefix = f"轨迹{active_index + 1}/{len(result.candidates)} · {candidate.score}分 · "
                full_status = prefix + state + selected_note
                compact_state = ("疑似机/星" if candidate.model_label == "PLANE/SATELLITE"
                                 and not candidate.label else state)
                if motion_short:
                    full_status += f"；{motion_detail}"
                    self._set_candidate_status(prefix + motion_short + compact_note, full_status)
                else:
                    self._set_candidate_status(prefix + compact_state + compact_note, full_status)
        else:
            self._set_candidate_status("无候选 · 可补标")
        if self.use_original_preview.get() and result.path in self.full_preview_cache:
            quality = f"原图 {source.shape[1]}×{source.shape[0]}"
            badge = None
        elif self.use_original_preview.get() and result.path in self._full_preview_failed:
            quality = "原图读取失败（暂显快速预览，点击刷新图标重试）"
            badge = None
        elif self.use_original_preview.get():
            quality = "原图载入中（暂显快速预览）"
            badge = "正在读取原图 · 快速预览"
        else:
            quality = "快速预览"
            badge = None
        self.status.set(
            f"{Path(result.path).name} · {self._decision_label(result)} · "
            f"{quality} · "
            f"{'差分待核不计自动分' if result.candidates and all(c.temporal_status == 'weak_review' for c in result.candidates) else f'候选分数 {result.score}'}"
        )
        if badge and self.show_candidate_marks.get() and not self.candidate_marks_temporarily_hidden:
            self._set_preview_badge(badge, result.path)
        else:
            self.canvas.delete("preview-loading")
        self._update_preview_retry()

    def _view_geometry(self) -> tuple[float, float, float, int, int] | None:
        if self.preview_render_rgb is None:
            return None
        height, width = self.preview_render_rgb.shape[:2]
        canvas_width = max(1, self.canvas.winfo_width())
        canvas_height = max(1, self.canvas.winfo_height())
        fit = min(canvas_width / max(1, width), canvas_height / max(1, height))
        scale = max(0.01, fit * self.preview_zoom)
        scaled_width, scaled_height = width * scale, height * scale
        max_pan_x = max(0.0, (scaled_width - canvas_width) * 0.5)
        max_pan_y = max(0.0, (scaled_height - canvas_height) * 0.5)
        self.preview_pan_x = float(np.clip(self.preview_pan_x, -max_pan_x, max_pan_x))
        self.preview_pan_y = float(np.clip(self.preview_pan_y, -max_pan_y, max_pan_y))
        left = canvas_width * 0.5 + self.preview_pan_x - scaled_width * 0.5
        top = canvas_height * 0.5 + self.preview_pan_y - scaled_height * 0.5
        return scale, left, top, canvas_width, canvas_height

    def _render_canvas(self) -> None:
        geometry = self._view_geometry()
        if geometry is None or self.preview_render_rgb is None:
            return
        scale, left, top, canvas_width, canvas_height = geometry
        height, width = self.preview_render_rgb.shape[:2]
        x0 = int(np.clip(np.floor((0.0 - left) / scale), 0, width - 1))
        y0 = int(np.clip(np.floor((0.0 - top) / scale), 0, height - 1))
        x1 = int(np.clip(np.ceil((canvas_width - left) / scale), x0 + 1, width))
        y1 = int(np.clip(np.ceil((canvas_height - top) / scale), y0 + 1, height))
        crop = self.preview_render_rgb[y0:y1, x0:x1]
        draw_width = max(1, round((x1 - x0) * scale))
        draw_height = max(1, round((y1 - y0) * scale))
        interpolation = cv2.INTER_NEAREST if scale >= 1.0 else cv2.INTER_AREA
        render_key = (id(self.preview_render_rgb), x0, y0, x1, y1,
                      draw_width, draw_height, interpolation)
        image_item = getattr(self, "preview_image_item", None)
        reusable = bool(self.preview_photo is not None and image_item
                        and self.canvas.type(image_item))
        source_ref = getattr(self, "preview_canvas_render_source_ref", None)
        same_source = source_ref is not None and source_ref() is self.preview_render_rgb
        if (not reusable or not same_source
                or getattr(self, "preview_canvas_render_key", None) != render_key):
            shown = cv2.resize(crop, (draw_width, draw_height), interpolation=interpolation)
            if (reusable and self.preview_photo is not None
                    and (self.preview_photo.width(), self.preview_photo.height()) ==
                    (draw_width, draw_height)):
                self.preview_photo.paste(Image.fromarray(shown))
            else:
                self.canvas.delete("all")
                self.preview_photo = ImageTk.PhotoImage(Image.fromarray(shown))
                self.preview_image_item = self.canvas.create_image(
                    0, 0, image=self.preview_photo, anchor="nw")
            self.preview_canvas_render_key = render_key
            self.preview_canvas_render_source_ref = weakref.ref(self.preview_render_rgb)
        self.canvas.coords(self.preview_image_item, left + x0 * scale, top + y0 * scale)
        self._render_candidate_overlay()

    def _canvas_configured(self, _event=None) -> None:
        if self._empty_analysis_overlay_state is not None:
            phase, state, fraction = self._empty_analysis_overlay_state
            self._empty_analysis_overlay_drawn = None
            self._show_empty_analysis_overlay(phase, state, fraction)
        if self.preview_resize_after is not None:
            try:
                self.after_cancel(self.preview_resize_after)
            except tk.TclError:
                pass
        self.preview_resize_after = self.after(30, self._finish_canvas_resize)

    def _finish_canvas_resize(self) -> None:
        self.preview_resize_after = None
        self._render_canvas()

    def _fit_preview(self) -> None:
        self.preview_zoom = 1.0
        self.preview_pan_x = self.preview_pan_y = 0.0
        self._render_canvas()

    def _actual_size_preview(self) -> None:
        source = self._source_preview()
        if source is None:
            return
        self.canvas.update_idletasks()
        fit = min(
            max(1, self.canvas.winfo_width()) / source.shape[1],
            max(1, self.canvas.winfo_height()) / source.shape[0],
        )
        self.preview_zoom = float(np.clip(1.0 / max(fit, 1e-6), 1.0, 16.0))
        self.preview_pan_x = self.preview_pan_y = 0.0
        self._render_canvas()

    def _canvas_wheel(self, event, direction: int | None = None):
        if self.preview_render_rgb is None:
            return "break"
        if direction is None:
            direction = 1 if event.delta > 0 else -1
        old_geometry = self._view_geometry()
        if old_geometry is None:
            return "break"
        factor = 1.18 if direction > 0 else 1.0 / 1.18
        old_zoom = self.preview_zoom
        self.preview_zoom = float(np.clip(old_zoom * factor, 1.0, 16.0))
        actual_factor = self.preview_zoom / max(old_zoom, 1e-6)
        canvas_width = max(1, self.canvas.winfo_width())
        canvas_height = max(1, self.canvas.winfo_height())
        old_center_x = canvas_width * 0.5 + self.preview_pan_x
        old_center_y = canvas_height * 0.5 + self.preview_pan_y
        new_center_x = event.x - (event.x - old_center_x) * actual_factor
        new_center_y = event.y - (event.y - old_center_y) * actual_factor
        self.preview_pan_x = new_center_x - canvas_width * 0.5
        self.preview_pan_y = new_center_y - canvas_height * 0.5
        self._render_canvas()
        return "break"

    def _canvas_to_image(self, x: float, y: float) -> tuple[int, int] | None:
        geometry = self._view_geometry()
        source = self._source_preview()
        result = self._selected_result()
        if (geometry is None or source is None or result is None or result.path != self.preview_path
                or source is not self.preview_render_rgb):
            return None
        width, height = self._candidate_coordinate_size(result)
        scale, left, top, _cw, _ch = geometry
        ix = int(round((x - left) / scale))
        iy = int(round((y - top) / scale))
        if 0 <= ix < source.shape[1] and 0 <= iy < source.shape[0]:
            return (
                int(np.clip(round(ix * width / source.shape[1]), 0, width - 1)),
                int(np.clip(round(iy * height / source.shape[0]), 0, height - 1)),
            )
        return None

    def _canvas_press(self, event) -> None:
        self.canvas.focus_set()
        self.preview_drag_start = (event.x, event.y)
        self.preview_drag_origin = (self.preview_pan_x, self.preview_pan_y)
        self.preview_dragged = False

    def _canvas_drag(self, event) -> None:
        if self.preview_drag_start is None or self.preview_drag_origin is None:
            return
        dx = event.x - self.preview_drag_start[0]
        dy = event.y - self.preview_drag_start[1]
        if abs(dx) + abs(dy) >= 4:
            self.preview_dragged = True
        if self.preview_zoom > 1.0:
            self.preview_pan_x = self.preview_drag_origin[0] + dx
            self.preview_pan_y = self.preview_drag_origin[1] + dy
            self._render_canvas()

    @staticmethod
    def _point_segment_distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
        delta = end - start
        denominator = float(np.dot(delta, delta))
        if denominator <= 1e-6:
            return float(np.linalg.norm(point - start))
        amount = float(np.clip(np.dot(point - start, delta) / denominator, 0.0, 1.0))
        return float(np.linalg.norm(point - (start + amount * delta)))

    def _canvas_release(self, event) -> None:
        dragged = self.preview_dragged
        self.preview_drag_start = None
        self.preview_drag_origin = None
        self.preview_dragged = False
        if dragged:
            return
        result = self._selected_result()
        if result is None or result.path != self.preview_path:
            return
        if self.manual_mark_mode:
            point = self._canvas_to_image(event.x, event.y)
            if point is None:
                return
            if self.manual_mark_start is None:
                self.manual_mark_start = point
                self.manual_mark_label.set("点击流星终点（Esc取消）")
            else:
                added = (add_manual_track(result, self.manual_mark_start, point,
                                          self.decisions, self.decision_sources,
                                          minimum_length=6)
                         if point != self.manual_mark_start else None)
                if added is not None:
                    self.active_candidates[result.path] = added
                    self.selected_candidates[result.path] = {added}
                    self._record_screening_diagnostic(
                        result, added,
                        "false_negative_manual_mark",
                    )
                self.manual_mark_mode = False
                self.manual_mark_start = None
                self.manual_mark_label.set("补标流星")
                self._refresh_review_row(result)
            self._rebuild_preview_overlay()
            return
        if not result.candidates:
            return
        geometry = self._view_geometry()
        if geometry is None or self._source_preview() is not self.preview_render_rgb:
            return
        image_point = np.asarray((event.x, event.y), np.float32)
        distances = [
            self._point_segment_distance(
                image_point, *self._candidate_canvas_points(candidate, result, geometry)
            ) for candidate in result.candidates
        ]
        nearest = int(np.argmin(distances))
        # A click on a real core belongs to that track, even if another
        # candidate's text/guide overlaps it.
        index = nearest if distances[nearest] <= 6.0 else None
        items = () if index is not None else self.canvas.find_overlapping(
            event.x - 1, event.y - 1, event.x + 1, event.y + 1)
        for item in reversed(items):
            for tag in self.canvas.gettags(item):
                if tag.startswith("candidate:"):
                    value = tag.partition(":")[2]
                    if value.isdigit() and 0 <= int(value) < len(result.candidates):
                        index = int(value)
                        break
            if index is not None:
                break
        if index is None:
            if self._canvas_to_image(event.x, event.y) is None or geometry is None:
                return
            index = nearest
            if distances[index] > 18.0:
                return
        if index is not None:
            self.active_candidates[result.path] = index
            selected = self.selected_candidates.setdefault(result.path, set())
            if self.candidate_multi_select_mode.get():
                if index in selected:
                    selected.remove(index)
                else:
                    selected.add(index)
                if not selected:
                    self.selected_candidates.pop(result.path, None)
            else:
                self.selected_candidates[result.path] = {index}
            self._rebuild_preview_overlay()

    def _toggle_manual_mark(self) -> None:
        result = self._selected_result()
        if result is None or not self._require_candidate_frame(result):
            return
        self.manual_mark_mode = not self.manual_mark_mode
        self.manual_mark_start = None
        self.manual_mark_label.set("点击流星起点" if self.manual_mark_mode else "补标流星")
        self._rebuild_preview_overlay()

    def _cancel_manual_mark(self, _event=None) -> None:
        if not self.manual_mark_mode and self.manual_mark_start is None:
            return
        self.manual_mark_mode = False
        self.manual_mark_start = None
        self.manual_mark_label.set("补标流星")
        self._rebuild_preview_overlay()

    def _active_candidate(self) -> ScreeningCandidate | None:
        result = self._selected_result()
        if result is None or not result.candidates:
            return None
        index = self.active_candidates.get(result.path, 0)
        return result.candidates[index] if 0 <= index < len(result.candidates) else None

    def _candidate_indices_for_action(self, result: ScreeningResult) -> list[int]:
        selected = sorted(
            index for index in self.selected_candidates.get(result.path, set())
            if 0 <= index < len(result.candidates)
        )
        if selected:
            return selected
        return [0] if len(result.candidates) == 1 else []

    def _tree_context_menu(self, event):
        iid = self.tree.identify_row(event.y)
        if not iid:
            return "break"
        self.tree.selection_set(iid)
        self.tree.focus(iid)
        result = self._selected_result()
        if result is None:
            return "break"
        menu = tk.Menu(self, tearoff=False)
        if self._candidate_frame_ready(result) and self._candidate_indices_for_action(result):
            menu.add_command(label="当前候选：是流星", command=lambda: self._label_candidate("meteor"))
            menu.add_command(label="当前候选：不是流星", command=lambda: self._label_candidate("not_meteor"))
            menu.add_command(label="当前候选：清除判断", command=lambda: self._label_candidate(""))
            menu.add_separator()
        menu.add_command(label="照片：保留", command=self.accept_selected)
        menu.add_command(label="照片：排除", command=self.reject_selected)
        menu.add_command(label="照片：恢复自动判断", command=self.reset_selected)
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()
        return "break"

    def _candidate_context_menu(self, event):
        result = self._selected_result()
        geometry = self._view_geometry()
        if result is None or not self._candidate_frame_ready(result) or geometry is None or not result.candidates:
            return "break"
        point = np.asarray((event.x, event.y), np.float32)
        distances = [self._point_segment_distance(point, *self._candidate_canvas_points(candidate, result, geometry))
                     for candidate in result.candidates]
        index = int(np.argmin(distances))
        if distances[index] > 18.0:
            return "break"
        self.active_candidates[result.path] = index
        self.selected_candidates[result.path] = {index}
        self._rebuild_preview_overlay()
        menu = tk.Menu(self, tearoff=False)
        menu.add_command(label="是流星", command=lambda: self._label_candidate("meteor"))
        menu.add_command(label="不是流星", command=lambda: self._label_candidate("not_meteor"))
        menu.add_command(label="清除判断", command=lambda: self._label_candidate(""))
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()
        return "break"

    def _candidate_selection_mode_changed(self) -> None:
        if not self.candidate_multi_select_mode.get():
            result = self._selected_result()
            if result is not None:
                selected = self.selected_candidates.get(result.path, set())
                if len(selected) > 1:
                    active = self.active_candidates.get(result.path, min(selected))
                    self.selected_candidates[result.path] = {
                        active if active in selected else min(selected)
                    }
        self._rebuild_preview_overlay()

    def _select_all_candidates(self) -> None:
        result = self._selected_result()
        if result is None or not result.candidates or not self._require_candidate_frame(result):
            return
        self.selected_candidates[result.path] = set(range(len(result.candidates)))
        self.active_candidates[result.path] = 0
        self.candidate_multi_select_mode.set(True)
        self._rebuild_preview_overlay()

    @staticmethod
    def _recalculate_candidate_score(result: ScreeningResult) -> None:
        score = max((candidate.score for candidate in result.candidates), default=0)
        result.score = int(np.clip(score, 0, 100))

    def _remove_candidate_indices(
        self, result: ScreeningResult, indices: set[int],
    ) -> int:
        valid = {
            index for index in indices if 0 <= index < len(result.candidates)
        }
        if not valid:
            return 0
        removed = remove_candidates(result, valid, self.decisions, self.decision_sources)
        self.selected_candidates.pop(result.path, None)
        if result.candidates:
            self.active_candidates[result.path] = 0
        else:
            self.active_candidates.pop(result.path, None)
        return removed

    def _finish_candidate_removal(self, result: ScreeningResult, removed: int) -> None:
        if not removed:
            return
        self._refresh_review_row(result)
        self.status.set(
            f"已从 {Path(result.path).name} 清除 {removed} 条候选；原始照片未修改"
        )

    def _remove_selected_candidates(self, _event=None):
        result = self._selected_result()
        if result is None:
            return "break"
        if not self._require_candidate_frame(result):
            return "break"
        selected = self.selected_candidates.get(result.path, set())
        if not selected:
            messagebox.showinfo(
                "清除候选", "请先点击候选，或使用“全选”。", parent=self,
            )
            return "break"
        removed = self._remove_candidate_indices(result, set(selected))
        self._finish_candidate_removal(result, removed)
        return "break"

    def _remove_all_candidates(self) -> None:
        result = self._selected_result()
        if result is None or not result.candidates or not self._require_candidate_frame(result):
            return
        removed = self._remove_candidate_indices(
            result, set(range(len(result.candidates))),
        )
        self._finish_candidate_removal(result, removed)

    def _sync_photo_decision_from_candidates(self, result: ScreeningResult) -> None:
        sync_photo_decision_from_candidates(result, self.decisions, self.decision_sources)

    def _label_candidate(self, label: str) -> None:
        result = self._selected_result()
        if result is None:
            return
        if not self._require_candidate_frame(result):
            return
        indices = self._candidate_indices_for_action(result)
        if not indices:
            messagebox.showinfo("候选确认", "请先在预览中点击一条候选标记", parent=self)
            return
        review_candidate_labels(result, indices, label, self.decisions, self.decision_sources)
        for index in indices:
            if label == "not_meteor":
                self._record_screening_diagnostic(
                    result, index, "false_positive_rejected_candidate",
                )
            elif label == "meteor" and result.candidates[index].score < self._score_cutoff():
                self._record_screening_diagnostic(
                    result, index, "false_negative_under_ranked_candidate",
                )
        self._refresh_review_row(result)
        action = {
            "meteor": "标记为流星",
            "not_meteor": "标记为误选",
            "": "清除判断（候选仍保留）",
        }[label]
        self.status.set(f"已对 {len(indices)} 条候选执行：{action}")

    def _record_screening_diagnostic(
        self, result: ScreeningResult, candidate_index: int, error_type: str,
    ) -> Path | None:
        """Persist enough state for a developer to reproduce one wrong decision."""
        try:
            candidate = result.candidates[candidate_index]
            result_index = next(
                (index for index, item in enumerate(self.results) if item.path == result.path),
                -1,
            )
            neighbor_paths = []
            if result_index >= 0:
                neighbor_paths = [
                    str(self.files[index])
                    for index in range(
                        max(0, result_index - 3), min(len(self.files), result_index + 4),
                    )
                    if index != result_index
                ]
            recorded_at = datetime.now().isoformat(timespec="milliseconds")
            feature_values = [float(value) for value in candidate.features]
            named_features = {
                name: feature_values[index]
                for index, name in enumerate(ML_FEATURE_NAMES)
                if index < len(feature_values)
            }
            event_identity = (
                f"{recorded_at}|{error_type}|{result.path}|{candidate_index}|"
                f"{candidate.start}|{candidate.end}"
            )
            record = {
                "id": hashlib.sha256(event_identity.encode("utf-8")).hexdigest(),
                "recorded_at": recorded_at,
                "error_type": error_type,
                "suspected_stage": (
                    "candidate_generation"
                    if error_type == "false_negative_manual_mark"
                    else "candidate_ranking_or_suppression"
                    if error_type == "false_negative_under_ranked_candidate"
                    else "candidate_generation_or_classification"
                ),
                "algorithm_version": SCREENING_ALGORITHM_VERSION,
                "analysis_mode": self.analysis_mode.get(),
                "sensitivity": int(self.sensitivity.get()),
                "score_cutoff": int(self._score_cutoff()),
                "source_path": result.path,
                "neighbor_paths": neighbor_paths,
                "source_files_are_read_only_references": True,
                "result_snapshot": {
                    "score": int(result.score),
                    "plane_count": int(result.plane_count),
                    "temporal_hits": int(result.temporal_hits),
                    "note": result.note,
                },
                "reviewed_candidate": {
                    "candidate_index": int(candidate_index),
                    "start": list(candidate.start),
                    "end": list(candidate.end),
                    "classification_start": (list(candidate.classification_start)
                                             if candidate.classification_start is not None else None),
                    "classification_end": (list(candidate.classification_end)
                                           if candidate.classification_end is not None else None),
                    "score": int(candidate.score),
                    "legacy_score": float(candidate.legacy_score),
                    "manual": bool(candidate.manual),
                    "user_label": candidate.label,
                    "features": feature_values,
                    "named_features": named_features,
                },
                "all_candidates": [asdict(item) for item in result.candidates],
            }
            return save_screening_diagnostic_event(record)
        except Exception as exc:
            append_runtime_log("保存筛选误判诊断记录失败", str(exc))
            return None

    def _open_diagnostic_folder(self) -> None:
        path = screening_diagnostics_file_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        open_folder(path.parent)
        self.status.set(f"误判诊断记录：{path}")

    def _hide_candidate_marks(self, _event=None):
        if not self.candidate_marks_temporarily_hidden:
            self.candidate_marks_temporarily_hidden = True
            self._rebuild_preview_overlay()

    def _show_candidate_marks(self, _event=None):
        if self.candidate_marks_temporarily_hidden:
            self.candidate_marks_temporarily_hidden = False
            self._rebuild_preview_overlay()

    def _set_decision(self, value: str | None) -> None:
        result = self._selected_result()
        if result is None:
            return
        if value is None:
            self.decisions.pop(result.path, None)
            self.decision_sources.pop(result.path, None)
        else:
            self.decisions[result.path] = value
            self.decision_sources[result.path] = "manual"
        self._refresh_review_row(result)

    def accept_selected(self) -> None:
        self._set_decision("accept")

    def reject_selected(self) -> None:
        self._set_decision("reject")

    def reset_selected(self) -> None:
        self._set_decision(None)

    def next_review_photo(self) -> None:
        """Move through the visible review set without changing export scope."""
        visible = self.filtered_result_indices
        if not visible:
            self.status.set("当前列表没有可复核照片")
            return
        selection = self.tree.selection()
        current = int(selection[0]) if selection else -1
        start = visible.index(current) + 1 if current in visible else 0
        for offset in range(len(visible)):
            index = visible[(start + offset) % len(visible)]
            result = self.results[index]
            needs_review = (
                any(not candidate.label for candidate in result.candidates)
                if self._review_filter_restore is not None
                else self.decision_sources.get(result.path) != "manual"
            )
            if needs_review:
                iid = str(index)
                self.tree.selection_set(iid)
                self.tree.focus(iid)
                # TreeviewSelect updates the preview and navigation runway in
                # the same Tk event cycle; a direct call duplicated both.
                return
        self.status.set(
            "当前列表中的候选已全部确认；再次点击未确认按钮可恢复原筛选"
            if self._review_filter_restore is not None
            else "当前列表中的照片已全部人工复核"
        )

    def _review_shortcut(self, event) -> None:
        # Tk routes toplevel bindings through child bindtags. Text fields must
        # keep ordinary typing, and modifier chords belong to the OS/widgets.
        if isinstance(event.widget, (tk.Entry, tk.Text, ttk.Entry, ttk.Combobox, ttk.Spinbox)):
            return
        windowing_system = self.tk.call("tk", "windowingsystem")
        modifier_mask = {
            # TkWinGetModifierState reports NumLock as 0x08; Windows Alt is
            # ALT_MASK instead. Keep NumLock and Shift available for review.
            "win32": 0x04 | 0x40 | 0x20000,
            "aqua": 0x04 | 0x08 | 0x10,
        }.get(windowing_system, 0x04 | 0x08 | 0x40 | 0x80)
        if event.state & modifier_mask:
            return
        action = event.keysym.lower()
        if action in self._review_pressed_keys:
            return "break"
        self._review_pressed_keys.add(action)
        if action == "n":
            self.next_review_photo()
        elif self._selected_result() is not None:
            if action == "p":
                self.accept_selected()
            elif action == "x":
                self.reject_selected()
            elif action == "u":
                self.reset_selected()
            elif action in ("1", "2", "0"):
                result = self._selected_result()
                if len(result.candidates) == 1 or self.selected_candidates.get(result.path):
                    self._label_candidate({"1": "meteor", "2": "not_meteor", "0": ""}[action])
        return "break"

    def _review_shortcut_released(self, event) -> None:
        self._review_pressed_keys.discard(event.keysym.lower())

    def _review_focus_out(self, event) -> None:
        self._review_pressed_keys.clear()

    def copy_selected(self) -> None:
        if self.export_running or self.analysis_running:
            self.status.set("导出任务正在运行，请等待完成")
            return
        if not self.results:
            messagebox.showwarning("流星批量筛选", "请先完成分析", parent=self)
            return
        source = Path(self.source_dir.get().strip()).expanduser()
        output_text = self.output_dir.get().strip()
        output = (
            Path(output_text).expanduser()
            if output_text else source.parent / "MeteorStudio_Output"
        )
        if output.resolve() == source.resolve() or source.resolve() in output.resolve().parents:
            show_copyable_error("流星批量筛选", "输出目录必须与输入照片目录分开", parent=self)
            return
        if not output_text:
            self.output_dir.set(str(output))
        try:
            output.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            show_copyable_error("流星批量筛选", f"无法创建输出目录：{exc}", parent=self)
            return
        if not output.is_dir():
            show_copyable_error("流星批量筛选", "请选择有效的筛选结果保存位置", parent=self)
            return
        cutoff = self._score_cutoff()
        selected = retained_results(self.results, self.decisions, cutoff)
        if not selected:
            messagebox.showwarning("流星批量筛选", "当前没有保留的照片", parent=self)
            return
        run_dir = output / ("meteor_selected_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            show_copyable_error("流星批量筛选", f"无法创建本次输出目录：{exc}", parent=self)
            return
        self.active_export_dir = run_dir
        explicit_feedback = candidate_feedback_records(
            self.results, [str(path) for path in self.files])
        selected_snapshot = [
            (
                Path(result.path), asdict(result),
                decision_label(result, self.decisions, self.decision_sources, cutoff),
                self.decision_sources.get(result.path, "automatic"),
            )
            for result in selected
        ]
        # Legacy autosaves may not contain per-result analysis dimensions. The
        # in-memory proxy cache already has the exact screening coordinate size;
        # reuse it instead of reopening and decoding every copied RAW merely to
        # normalize two candidate endpoints for the JSON sidecar.
        fallback_preview_size = next((
            (int(result.analysis_width), int(result.analysis_height))
            for result in self.results
            if result.analysis_width > 1 and result.analysis_height > 1
        ), None)
        if fallback_preview_size is None:
            fallback_preview_size = next((
            (int(image.shape[1]), int(image.shape[0]))
            for image in self.preview_cache.values()
            if image is not None and image.ndim >= 2
            ), None)
        report_header = {
            "source_folder": str(source),
            "screening_sensitivity": int(self.sensitivity.get()),
            "sensitivity_description": self.sensitivity_hint.get(),
            "internal_score_cutoff": cutoff,
            "selected_count": len(selected),
            "candidate_feedback_count": len(explicit_feedback),
            "learning_rule": "Only explicitly labeled candidates train the AI; image keep/reject decisions never do.",
        }
        self.export_running = True
        self.export_button.configure(state="disabled", text="导出中…")
        self.cancel_button.configure(state="normal", text="取消导出", image="")
        self.status.set(f"正在后台导出 {len(selected)} 张原图…")
        self._set_progress_ui(0, f"准备导出 0/{len(selected)}")
        self.background_tasks.submit(
            "export",
            lambda token: self._copy_selected_worker(
                run_dir, selected_snapshot, explicit_feedback, report_header, token,
                fallback_preview_size,
            ),
            replace=True,
        )

    def _copy_selected_worker(
        self, run_dir: Path, selected: list[tuple[Path, dict, str, str]],
        explicit_feedback: list[dict], report_header: dict, token: CancellationToken,
        fallback_preview_size: tuple[int, int] | None = None,
    ) -> None:
        try:
            from screening_export import export_selected_originals
            feedback_path = save_screening_feedback(explicit_feedback)
            result = export_selected_originals(
                run_dir, selected, report_header,
                feedback_path=feedback_path,
                algorithm_version=SCREENING_ALGORITHM_VERSION,
                fallback_preview_size=fallback_preview_size,
                progress=lambda value, message: self.work_queue.put((
                    "export_progress", value, message)),
                cancelled=lambda: token.cancelled,
            )
            if result is not None and not token.cancelled:
                self.work_queue.put((
                    "screening_exported", run_dir, len(selected), len(explicit_feedback)
                ))
        except Exception as exc:
            import traceback
            if not token.cancelled:
                self.work_queue.put(("screening_export_error", str(exc), traceback.format_exc()))

    def _open_export_folder(self) -> None:
        path = self.last_export_dir.get().strip() or self.output_dir.get().strip()
        try:
            open_folder(path)
        except Exception as exc:
            show_copyable_error("打开文件夹", str(exc), parent=self)

    def _queue_poll_delay(self) -> int:
        path = self.preview_path
        proxy_missing = path and path not in self.display_preview_cache
        full_missing = (path and self.use_original_preview.get()
                        and path not in self.full_preview_cache)
        waiting = bool(path and (proxy_missing or full_missing)
                       and self._preview_failed_path != path)
        if not waiting:
            self._preview_wait_path = None
            return 120
        if self._preview_wait_path != path:
            self._preview_wait_path = path
            self._preview_wait_started = time.monotonic()
        return 16 if time.monotonic() - self._preview_wait_started < 0.5 else 120

    def _schedule_queue_poll(self, delay: int) -> None:
        if self._queue_after_id is not None:
            if self._queue_after_delay == delay:
                return
            self.after_cancel(self._queue_after_id)
        self._queue_after_delay = delay
        self._queue_after_id = self.after(delay, self._poll_queue)

    def _request_preview_poll(self) -> None:
        # Called only on Tk's thread; workers only put immutable queue records.
        if hasattr(self, "_queue_after_id") and not self._queue_polling:
            self._schedule_queue_poll(self._queue_poll_delay())

    def _poll_queue(self) -> None:
        after_id = getattr(self, "_queue_after_id", None)
        if after_id is not None:
            self.after_cancel(after_id)
            self._queue_after_id = None
        if getattr(self, "_queue_polling", False):
            return
        self._queue_polling = True
        try:
            MeteorScreeningWindow._drain_queue(self)
        finally:
            self._queue_polling = False
            if self.winfo_exists():
                MeteorScreeningWindow._schedule_queue_poll(
                    self, MeteorScreeningWindow._queue_poll_delay(self),
                )

    def _drain_queue(self) -> None:
        try:
            while True:
                item = getattr(self, "_queue_carried_item", None)
                if item is None:
                    item = self.work_queue.get_nowait()
                else:
                    self._queue_carried_item = None
                if item[0] == "analysis_progress":
                    # Keep only the newest frame in a contiguous run from one
                    # analysis and source. A different event is processed next
                    # in its original order, including completion and errors.
                    while True:
                        try:
                            following = self.work_queue.get_nowait()
                        except queue.Empty:
                            break
                        if (following[0] == "analysis_progress"
                                and following[1:3] == item[1:3]):
                            item = following
                        else:
                            self._queue_carried_item = following
                            break
                if item[0] == "checkpoint_checked":
                    _, probe, source, mode, automatic, summary = item
                    if (probe != self._checkpoint_probe_generation
                            or source != str(Path(self.source_dir.get().strip()).expanduser())
                            or mode != self.analysis_mode.get()
                            or self.analysis_running or self.analysis_cancel_pending or self.export_running
                            or self.background_tasks.active_count("analysis")):
                        continue
                    if summary is None:
                        if not automatic:
                            if not (
                                self._checkpoint_preserve_preview_failure_probe == probe
                                and self._current_fast_preview_failure_active()
                            ):
                                self.status.set("未找到可继续的分析断点；可以重新开始分析")
                        elif self.status.get() == "正在后台核对分析断点…":
                            self.status.set(getattr(self, "_checkpoint_probe_prior_status", "") or "无可用分析断点")
                        continue
                    self._resume_available = True
                    self.analyze_button.configure(state="normal", text="继续分析")
                    if summary["stage"] == "completed":
                        self.status.set(f"分析结果待恢复 · {summary['progress']}；点击继续分析")
                        if automatic:
                            self.analyze()
                    elif summary["paused_by_user"]:
                        self.status.set(f"分析已暂停 · {summary['progress']}；点击继续分析")
                        match = re.search(r"(\d+)/(\d+)", summary["progress"])
                        fraction = (int(match.group(1)) / int(match.group(2))
                                    if match and int(match.group(2)) else None)
                        self._show_empty_analysis_overlay(
                            summary["progress"].replace("首轮", "初筛"),
                            "已暂停", fraction,
                        )
                    elif not automatic:
                        self.status.set(f"发现可用分析断点 · {summary['progress']}；点击继续分析")
                    else:
                        self.status.set(f"检测到异常中断 · {summary['progress']}；正在自动继续…")
                        self.analyze()
                elif item[0] == "analysis_progress":
                    _, generation, source_signature, value, text = item
                    if (
                        self.analysis_cancel_pending
                        or not self.analysis_running
                        or generation != self.analysis_generation
                        or source_signature != str(Path(self.source_dir.get().strip()).expanduser())
                    ):
                        continue
                    self._set_progress_ui(value, text)
                    self.status.set(text)
                elif item[0] == "export_progress":
                    if self.export_cancel_pending:
                        continue
                    _, value, text = item
                    self._set_progress_ui(value, text)
                    self.status.set(text)
                elif item[0] == "analysis_finished":
                    (
                        _, generation, source_signature, results, preview_cache,
                        decode_errors, analysis_stats,
                    ) = item
                    if generation != self.analysis_generation:
                        continue
                    self.analysis_running = False
                    self._analysis_token = None
                    self._hide_progress_ui()
                    if getattr(self, "cancel_button", None) is not None:
                        self.cancel_button.configure(state="disabled", text="暂停分析", image="")
                    self.analyze_button.configure(state="normal", text="开始分析")
                    if source_signature != str(Path(self.source_dir.get().strip()).expanduser()):
                        self.status.set("分析期间照片文件夹已变化，旧结果已丢弃")
                        continue
                    self.decisions, self.decision_sources = merge_screening_user_reviews(
                        results, getattr(self, "results", []), getattr(self, "decisions", {}),
                        getattr(self, "decision_sources", {}), Path(source_signature),
                        [path for path, _message in decode_errors],
                    )
                    getattr(self, "active_candidates", {}).clear()
                    getattr(self, "selected_candidates", {}).clear()
                    self.results_algorithm_version = SCREENING_ALGORITHM_VERSION
                    self.results = results
                    self._preview_failed_path = None
                    self.files = [Path(result.path) for result in results]
                    self._results_source_key = screening_source_key(source_signature)
                    self.export_button.configure(state="normal" if results else "disabled")
                    self.preview_cache = preview_cache
                    self.preview_cache_bytes = trim_array_cache(
                        self.preview_cache, self.preview_cache_budget
                    )
                    self.progress["value"] = 100
                    self._refresh_tree(False)
                    self._show_selected()
                    kept = sum(self._effective_decision(result) for result in self.results)
                    skipped_note = ""
                    if decode_errors:
                        skipped_note = f"；跳过 {len(decode_errors)} 个无法读取文件（详情见运行日志）"
                        append_runtime_log(
                            f"流星批量筛选跳过 {len(decode_errors)} 个无法读取文件",
                            "\n".join(
                                f"{path}\n  {message}" for path, message in decode_errors
                            ),
                        )
                    analysis_errors = analysis_stats.get("analysis_errors", [])
                    if analysis_errors:
                        skipped_note += (
                            f"；{len(analysis_errors)} 张 OpenCV 分析重试后仍失败，"
                            "已默认保留并要求人工复核（详情见运行日志）"
                        )
                        append_runtime_log(
                            f"流星批量筛选分析失败 {len(analysis_errors)} 张",
                            "\n".join(
                                f"{path}\n  {message}" for path, message in analysis_errors
                            ),
                        )
                    refine_errors = analysis_stats.get("refine_errors", [])
                    if refine_errors:
                        skipped_note += (
                            f"；{len(refine_errors)} 张原始素材精确复核失败，"
                            "已保留快速预筛结果（详情见运行日志）"
                        )
                        append_runtime_log(
                            f"流星批量筛选精确复核失败 {len(refine_errors)} 张",
                            "\n".join(
                                f"{path}\n  {message}" for path, message in refine_errors
                            ),
                        )
                    mode_note = f"{analysis_stats.get('analysis_mode', '标准两阶段')}"
                    paired_count = int(analysis_stats.get("paired_count", 0))
                    refined_count = int(analysis_stats.get("refined_count", 0))
                    if paired_count:
                        mode_note += f"，合并 {paired_count} 组同名 RAW/JPG"
                    if refined_count:
                        mode_note += f"，精确复核 {refined_count} 张"
                    fixed_repeat_count = sum(
                        int(getattr(result, "fixed_position_repeats", 0))
                        for result in self.results
                    )
                    fixed_repeat_note = (
                        f"；固定位置重复轨迹已排除 {fixed_repeat_count} 条"
                        if fixed_repeat_count else ""
                    )
                    self.status.set(
                        f"分析完成：{len(self.results)} 张中自动保留 {kept} 张，"
                        f"请逐张复核（{mode_note}）{fixed_repeat_note}{skipped_note}"
                    )
                    self._set_completed_progress_ui(analysis_stats, len(decode_errors))
                    # Persist the completed UI state before removing the more
                    # granular worker checkpoint. If autosave itself fails, the
                    # completed checkpoint remains recoverable on next launch.
                    if self._save_autosave() and not refine_errors:
                        try:
                            screening_analysis_checkpoint_file_path().unlink(missing_ok=True)
                        except OSError as exc:
                            append_runtime_log("清理筛选分析断点失败", str(exc))
                elif item[0] == "proxy_preview":
                    _, generation, source_signature, path, image = item[:5]
                    version = item[5] if len(item) > 5 else 0
                    if (
                        generation != self.analysis_generation
                        or source_signature != str(Path(self.source_dir.get().strip()).expanduser())
                        or path not in MeteorScreeningWindow._source_file_membership(self)
                        or version != self._proxy_preview_versions.get(path, 0)
                    ):
                        continue
                    with self._proxy_preview_lock:
                        self._proxy_preview_completed.discard(path)
                    self.proxy_preview_loading.discard(path)
                    self._proxy_preview_versions[path] = version + 1
                    self._proxy_preview_failed.discard(path)
                    if self._preview_failed_path == path:
                        self._preview_failed_path = None
                    self._store_proxy_preview(path, image)
                    if path == self.preview_path:
                        self._rebuild_preview_overlay()
                        self._update_preview_retry()
                elif item[0] == "proxy_preview_error":
                    _, generation, source_signature, path, message = item[:5]
                    version = item[5] if len(item) > 5 else 0
                    if (
                        generation != self.analysis_generation
                        or source_signature != str(Path(self.source_dir.get().strip()).expanduser())
                        or path not in MeteorScreeningWindow._source_file_membership(self)
                        or version != self._proxy_preview_versions.get(path, 0)
                    ):
                        continue
                    with self._proxy_preview_lock:
                        self._proxy_preview_completed.discard(path)
                    self.proxy_preview_loading.discard(path)
                    self._proxy_preview_versions[path] = version + 1
                    self._proxy_preview_failed.add(path)
                    append_runtime_log(f"快速预览读取失败：{Path(path).name}", message)
                    if path == self.preview_path and self._source_preview() is None:
                        self._preview_failed_path = path
                        self._show_fast_preview_failure(path)
                    if path == self.preview_path:
                        self._update_preview_retry()
                elif item[0] == "full_preview":
                    _, generation, source_signature, path, image = item[:5]
                    epoch = item[5] if len(item) > 5 else getattr(self, "_full_preview_epoch", 0)
                    if (
                        generation != self.analysis_generation
                        or source_signature != str(Path(self.source_dir.get().strip()).expanduser())
                        or path not in MeteorScreeningWindow._source_file_membership(self)
                        or epoch != getattr(self, "_full_preview_epoch", 0)
                        or not self.use_original_preview.get()
                    ):
                        continue
                    self.full_preview_loading.discard(path)
                    self._full_preview_failed.discard(path)
                    self._store_full_preview(path, image)
                    if path == self.preview_path and self.use_original_preview.get():
                        self._rebuild_preview_overlay()
                        self._ensure_original_preview()
                        self.status.set(
                            f"原图精细预览：{Path(path).name} · "
                            f"{image.shape[1]}×{image.shape[0]}"
                        )
                        self._update_preview_retry()
                elif item[0] == "full_preview_error":
                    _, generation, source_signature, path, message = item[:5]
                    epoch = item[5] if len(item) > 5 else getattr(self, "_full_preview_epoch", 0)
                    if (
                        generation != self.analysis_generation
                        or source_signature != str(Path(self.source_dir.get().strip()).expanduser())
                        or epoch != getattr(self, "_full_preview_epoch", 0)
                        or not self.use_original_preview.get()
                    ):
                        continue
                    self.full_preview_loading.discard(path)
                    if not hasattr(self, "_full_preview_failed"):
                        self._full_preview_failed = set()
                    self._full_preview_failed.add(path)
                    append_runtime_log(f"原图精细预览读取失败：{Path(path).name}", message)
                    if path == self.preview_path:
                        self._rebuild_preview_overlay()
                        self.status.set(f"{Path(path).name} 原图精细预览读取失败 · 点击刷新图标重试；详情见运行日志")
                        self._update_preview_retry()
                elif item[0] == "analysis_error":
                    _, generation, _source_signature, message, details = item
                    if generation != self.analysis_generation:
                        continue
                    self.analysis_running = False
                    self._hide_progress_ui()
                    if getattr(self, "cancel_button", None) is not None:
                        self.cancel_button.configure(state="disabled", text="暂停分析", image="")
                    self.analyze_button.configure(state="normal", text=(
                        "重新分析（算法已更新）" if getattr(self, "results_algorithm_version", SCREENING_ALGORITHM_VERSION)
                        != SCREENING_ALGORITHM_VERSION else "开始分析"
                    ))
                    self.status.set("分析失败：" + message)
                    show_copyable_error(
                        "流星批量筛选", message, parent=self, details=details
                    )
                elif item[0] == "screening_exported":
                    if self.export_cancel_pending:
                        continue
                    _, run_dir, count, feedback_count = item
                    self.export_running = False
                    self._hide_progress_ui()
                    self.cancel_button.configure(state="disabled", text="暂停分析", image="")
                    self.export_button.configure(state="normal", text="导出已选")
                    self.progress["value"] = 100
                    self.last_export_dir.set(str(run_dir))
                    self.active_export_dir = None
                    self.open_export_button.configure(state="normal")
                    self._save_autosave()
                    feedback_note = f"；保存 {feedback_count} 条候选级模型反馈" if feedback_count else ""
                    self.status.set(f"已导出 {count} 张；实际导出位置：{run_dir}{feedback_note}")
                elif item[0] == "screening_export_error":
                    if self.export_cancel_pending:
                        continue
                    _, message, details = item
                    self.export_running = False
                    self._hide_progress_ui()
                    self.cancel_button.configure(state="disabled", text="暂停分析", image="")
                    self.export_button.configure(state="normal", text="导出已选")
                    if self.active_export_dir is not None:
                        self.last_export_dir.set(str(self.active_export_dir))
                        self.open_export_button.configure(state="normal")
                        self.active_export_dir = None
                    self.status.set("导出失败：" + message)
                    show_copyable_error(
                        "流星批量筛选 — 导出失败", message, parent=self, details=details
                    )
        except queue.Empty:
            pass
        if getattr(self, "analysis_cancel_pending", False) and self.background_tasks.active_count("analysis") == 0:
            self.analysis_cancel_pending = False
            self.analysis_running = False
            paused = self._analysis_pause_requested
            saved = bool(getattr(self._analysis_token, "pause_checkpoint_saved", False))
            self._analysis_pause_requested = False
            self._analysis_token = None
            self._hide_progress_ui()
            self.analyze_button.configure(state="normal", text="开始分析")
            self.status.set(("分析已停止；正在确认保存的进度…" if saved
                             else "分析已停止；本轮未生成可用断点，可重新开始分析")
                            if paused else "旧分析已停止；已有人工判断已保留")
            if paused and saved:
                self._resume_analysis_checkpoint(automatic=False)
        if getattr(self, "export_cancel_pending", False) and self.background_tasks.active_count("export") == 0:
            self.export_cancel_pending = False
            self.export_running = False
            self._hide_progress_ui()
            self.export_button.configure(state="normal", text="导出已选")
            if self.active_export_dir is not None:
                self.last_export_dir.set(str(self.active_export_dir))
                self.open_export_button.configure(state="normal")
                self.active_export_dir = None
            self.status.set("导出已取消；已复制文件仍在本次输出目录")


def open_screening_workspace(
    master: tk.Misc, return_callback: Callable[[Path], None] | None = None,
) -> MeteorScreeningWindow:
    return MeteorScreeningWindow(master, return_callback)
