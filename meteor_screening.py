"""Temporal meteor screening without a pre-existing clean base image."""

from __future__ import annotations

import json
import hashlib
import os
import queue
import shutil
import time
import threading
import weakref
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import psutil
import rawpy
import tifffile
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageOps, ImageTk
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
        self.filtered_result_indices: list[int] = []
        # Tk item updates cross the Tcl boundary. Keep the last rendered row
        # so a repeated filter/sensitivity refresh only touches changed rows.
        self._rendered_review_rows: dict[int, dict] = {}
        self.list_sort_key = "time"
        self.list_sort_desc = False
        self.status = tk.StringVar(value="")
        self.summary = tk.StringVar(value="尚未分析")
        self.files: list[Path] = []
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
        self.full_preview_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.full_preview_cache_bytes = 0
        self.full_preview_cache_budget = full_budget
        self.full_preview_loading: set[str] = set()
        self.full_preview_active_path: str | None = None
        self.full_preview_window_paths: list[str] = []
        self.analysis_generation = 0
        self.analysis_running = False
        self.export_running = False
        self.analysis_cancel_pending = False
        self.export_cancel_pending = False
        self.active_export_dir: Path | None = None
        self.use_original_preview = tk.BooleanVar(value=False)
        self.preview_photo: ImageTk.PhotoImage | None = None
        self.preview_render_rgb: np.ndarray | None = None
        self.preview_path: str | None = None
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
        self.manual_mark_label = tk.StringVar(value="手动标记漏检流星")
        self.candidate_status = tk.StringVar(value="")
        self.autosave_status = tk.StringVar(value="自动保存：等待修改")
        self.autosave_after_id: str | None = None
        self._restoring_autosave = False
        self.work_queue: queue.Queue = queue.Queue()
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
        for variable in (
            self.filter_name, self.filter_status, self.filter_label,
            self.filter_score_min, self.filter_score_max,
        ):
            variable.trace_add("write", self._filters_changed)
        self.source_dir.trace_add("write", self._source_directory_changed)
        self.output_dir.trace_add("write", lambda *_args: self._schedule_autosave())
        self.protocol("WM_DELETE_WINDOW", self._close_window)
        self._restore_autosave()
        self.after(120, self._poll_queue)
        self.after(350, self._resume_analysis_checkpoint)

    def destroy(self) -> None:
        from ui_navigation import cancel_widget_timers
        cancel_widget_timers(self)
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
        ttk.Button(header, text="返回流星合成功能", command=self._return_to_composer).pack(side="right")

        inspector = ttk.Frame(root, width=240)
        self.edit_inspector = inspector
        inspector.pack(side="right", fill="y", padx=(10, 0))
        inspector.pack_propagate(False)
        quick_actions = ttk.Frame(header)
        quick_actions.pack(side="right", padx=(0, 8))
        ttk.Button(quick_actions, text="打开照片", command=self._browse_source).grid(row=0, column=0, sticky="ew")
        self.analyze_button = ttk.Button(quick_actions, text="开始分析", command=self.analyze)
        self.analyze_button.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        self.export_button = ttk.Button(quick_actions, text="导出", command=self.copy_selected)
        self.export_button.grid(row=0, column=2, sticky="ew", padx=(4, 0))
        self.cancel_button = ttk.Button(quick_actions, text="取消", command=self.cancel_task, state="disabled")
        self.cancel_button.grid(row=0, column=3, sticky="ew", padx=(4, 0))
        handoff_group = ttk.LabelFrame(inspector, text="③ 导出与交接", padding=8)
        self.handoff_group = handoff_group
        handoff_fields = ttk.Frame(handoff_group)
        handoff_fields.pack(fill="x")
        handoff_actions = ttk.Frame(handoff_group)
        align_next = ttk.Button(handoff_actions, text="星空对齐", command=self._enter_alignment)
        self.align_next_button = align_next
        align_next._keep_text_action = True
        align_next.grid(row=0, column=0, sticky="ew")
        compose_next = ttk.Button(handoff_actions, text="流星合成", command=self._enter_composer)
        self.compose_next_button = compose_next
        compose_next._keep_text_action = True
        compose_next.grid(row=0, column=1, sticky="ew", padx=(5, 0))
        handoff_actions.columnconfigure((0, 1), weight=1)
        handoff_summary_widget = ttk.Label(handoff_group, textvariable=self.handoff_summary)
        settings = ttk.LabelFrame(inspector, text="① 输入与分析", padding=8)
        self.screening_settings = settings
        settings.pack(fill="x")
        source_browse = self._path_row(settings, 0, "连续照片文件夹", self.source_dir, self._browse_source)
        source_browse.grid_remove()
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
            values=("快速预筛", "标准两阶段", "最高精度"),
        )
        analysis_mode.grid(row=9, column=0, columnspan=2, sticky="ew", pady=(3, 0))
        analysis_mode.bind("<<ComboboxSelected>>", lambda _event: self._schedule_autosave())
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
        left = ttk.Frame(body, width=250)
        right = ttk.Frame(body)
        body.add(left, weight=0)
        body.add(right, weight=1)
        filters = ttk.LabelFrame(left, text="列表筛选", padding=5)
        filters.pack(fill="x", pady=(0, 5))
        ttk.Label(filters, text="照片名").grid(row=0, column=0, sticky="w")
        self.filter_name_entry = ttk.Entry(
            filters, textvariable=self.filter_name, width=7,
        )
        self.filter_name_entry.grid(row=0, column=1, sticky="ew", padx=(4, 4))
        self.filter_status_combo = ttk.Combobox(
            filters, textvariable=self.filter_status, state="readonly", width=7,
            values=(
                "全部状态", "自动保留", "自动排除", "人工保留", "人工排除",
                "候选保留", "候选排除",
            ),
        )
        self.filter_status_combo.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        self.filter_label_combo = ttk.Combobox(
            filters, textvariable=self.filter_label, state="readonly", width=8,
            values=(
                "全部标签", "有候选", "无候选", "未确认候选",
                "已确认流星", "已确认误选", "需人工复核", "飞机/卫星",
            ),
        )
        self.filter_label_combo.grid(row=1, column=1, sticky="ew", padx=(4, 0), pady=(4, 0))
        score_range = ttk.Frame(filters)
        score_range.grid(row=2, column=0, columnspan=3, sticky="w", pady=(4, 0))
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
        reset_filters_button = ttk.Button(filters, text="×", width=2, command=self._reset_filters)
        reset_filters_button._action_icon = True
        reset_filters_button.grid(row=0, column=2, sticky="e")
        hint(reset_filters_button, "清除全部列表筛选")
        score_filter_button = ttk.Button(filters, text="分数", width=4,
                                         command=lambda: score_range.grid_remove() if score_range.winfo_manager() else score_range.grid())
        score_filter_button.grid(row=1, column=2, sticky="e", pady=(4, 0))
        hint(score_filter_button, "按分数范围筛选；排序请点击列表标题")
        ttk.Label(filters, textvariable=self.filter_summary).grid(
            row=3, column=0, columnspan=3, sticky="w", pady=(4, 0),
        )
        filters.columnconfigure(1, weight=1)
        tree_frame = ttk.Frame(left)
        columns = ("decision", "score", "candidates", "note")
        self.tree = ttk.Treeview(tree_frame, columns=columns, show="tree headings", selectmode="browse")
        self.tree.heading("#0", text="照片", command=lambda: self._sort_results("name"))
        self.tree.heading("decision", text="状态", command=lambda: self._sort_results("decision"))
        self.tree.heading("score", text="评分", command=lambda: self._sort_results("score"))
        self.tree.heading("candidates", text="候选", command=lambda: self._sort_results("candidates"))
        self.tree.heading("note", text="提示")
        self.tree.column("#0", width=90, minwidth=82)
        self.tree.column("decision", width=68, minwidth=64, anchor="center")
        self.tree.column("score", width=36, minwidth=34, anchor="center")
        self.tree.column("candidates", width=42, minwidth=38, anchor="center")
        self.tree.column("note", width=1, minwidth=1)
        self.tree.configure(displaycolumns=("decision", "score", "candidates"))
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
        self.tree.configure(xscrollcommand=horizontal.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self._show_selected)
        self.tree.bind("<Button-3>", self._tree_context_menu)
        self.tree.bind("<Control-Button-1>", self._tree_context_menu)

        preview_tools = ttk.Frame(right)
        preview_tools.pack(fill="x", pady=(0, 5))
        ttk.Button(preview_tools, text="适应窗口", command=self._fit_preview).pack(side="left")
        ttk.Button(preview_tools, text="1:1", command=self._actual_size_preview).pack(side="left", padx=(5, 0))
        ttk.Checkbutton(
            preview_tools, text="候选标记", variable=self.show_candidate_marks,
            command=self._candidate_marks_changed,
        ).pack(side="left", padx=(10, 0))
        ttk.Checkbutton(
            preview_tools, text="原图精细预览", variable=self.use_original_preview,
            command=self._original_preview_changed,
        ).pack(side="left", padx=(10, 0))
        for widget in preview_tools.winfo_children():
            widget.pack_forget()
        for index, widget in enumerate(preview_tools.winfo_children()):
            widget.grid(row=0, column=index, sticky="w", padx=(0, 5), pady=2)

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

        review_group = ttk.LabelFrame(inspector, text="② 判断当前照片", padding=7)
        self.review_group = review_group
        candidate_actions = ttk.Frame(review_group)
        self.candidate_actions = candidate_actions
        candidate_actions.pack(fill="x", pady=(0, 3))
        candidate_labels = ttk.Frame(candidate_actions)
        candidate_labels.pack(fill="x")
        meteor_button = ttk.Button(
            candidate_labels, text="流星 1",
            command=lambda: self._label_candidate("meteor"),
        )
        meteor_button.grid(row=0, column=0, sticky="ew")
        reject_button = ttk.Button(
            candidate_labels, text="误选 2",
            command=lambda: self._label_candidate("not_meteor"),
        )
        reject_button.grid(row=0, column=1, sticky="ew", padx=(3, 0))
        clear_button = ttk.Button(
            candidate_labels, text="重置 0",
            command=lambda: self._label_candidate(""),
        )
        clear_button.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(3, 0))
        self.candidate_label_buttons = (meteor_button, reject_button, clear_button)
        candidate_labels.columnconfigure((0, 1), weight=1)
        manual_actions = ttk.Frame(review_group)
        manual_actions.pack(fill="x", pady=(5, 0))
        self.manual_mark_button = ttk.Button(
            manual_actions, textvariable=self.manual_mark_label,
            command=self._toggle_manual_mark,
        )
        self.manual_mark_button.pack(side="left")
        ttk.Button(
            manual_actions, text="打开误判记录",
            command=self._open_diagnostic_folder,
        ).pack(side="right")
        candidate_selection = ttk.Frame(review_group)
        candidate_selection.pack(fill="x", pady=(5, 0))
        ttk.Checkbutton(
            candidate_selection, text="多选", variable=self.candidate_multi_select_mode,
            command=self._candidate_selection_mode_changed,
        ).grid(row=0, column=0, sticky="w")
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
        ttk.Label(candidate_actions, textvariable=self.candidate_status).pack(fill="x", pady=(2, 0))

        image_actions = ttk.Frame(review_group)
        self.image_actions = image_actions
        image_actions.pack(fill="x", before=candidate_actions, pady=(0, 4))
        keep_button = ttk.Button(image_actions, text="保留 P", command=self.accept_selected)
        keep_button.grid(row=0, column=0, sticky="ew")
        drop_button = ttk.Button(image_actions, text="排除 X", command=self.reject_selected)
        drop_button.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        auto_button = ttk.Button(image_actions, text="自动 U", command=self.reset_selected)
        auto_button.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        next_button = ttk.Button(image_actions, text="下一张 N", command=self.next_review_photo)
        next_button.grid(row=1, column=1, sticky="ew", padx=(4, 0), pady=(4, 0))
        self.photo_review_buttons = (keep_button, drop_button, auto_button, next_button)
        image_actions.columnconfigure((0, 1), weight=1)
        image_actions.pack_forget()
        candidate_actions.pack_forget()
        review_group.pack_forget()
        handoff_group.pack_forget()

        bottom = ttk.Frame(root)
        bottom.pack(side="bottom", fill="x", before=inspector)
        ttk.Label(bottom, textvariable=self.status).pack(side="left", fill="x", expand=True)
        ttk.Label(bottom, textvariable=self.autosave_status).pack(side="right", padx=(8, 10))
        self.progress = ttk.Progressbar(bottom, length=260, mode="determinate")
        self.progress.pack(side="right")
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
    def _path_row(parent, row: int, label: str, variable: tk.StringVar, command: Callable) -> ttk.Button:
        ttk.Label(parent, text=label).grid(row=row * 2, column=0, columnspan=2, sticky="w", pady=(3, 0))
        ttk.Entry(parent, textvariable=variable, width=12).grid(row=row * 2 + 1, column=0, sticky="ew")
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
            "results": [asdict(result) for result in self.results],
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
        self.full_preview_cache.clear()
        self.full_preview_cache_bytes = 0
        self.preview_path = None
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
                json.dumps(self._autosave_payload(), ensure_ascii=False, separators=(",", ":")),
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
                restored_mode if restored_mode in {"快速预筛", "标准两阶段", "最高精度"}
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
                "全部标签", "有候选", "无候选", "未确认候选",
                "已确认流星", "已确认误选", "需人工复核", "飞机/卫星",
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
        scheduler.cancel("proxy_preview")
        scheduler.cancel("full_preview")
        self.proxy_preview_loading.clear()
        self.proxy_preview_active_path = None
        self.full_preview_loading.clear()
        self.full_preview_active_path = None
        self.full_preview_window_paths = []
        self._clear_review_display()
        if self.analysis_running:
            scheduler.cancel("analysis")
            self.analysis_cancel_pending = True
            self.cancel_button.configure(state="disabled")
            self.status.set("照片文件夹已变化，正在停止旧分析任务…")
        elif new_key:
            self.status.set("已切换照片文件夹；正在检查此目录的审核记录…")
        else:
            self.status.set("请选择连续拍摄照片文件夹")
        if new_key:
            self._review_restore_after = self.after(250, self._restore_review_after_change)
        self._schedule_autosave()

    def cancel_task(self) -> None:
        if self.analysis_running and not self.analysis_cancel_pending:
            self.analysis_generation += 1
            self.analysis_cancel_pending = True
            self.background_tasks.cancel("analysis")
            self.cancel_button.configure(state="disabled")
            self.status.set("正在取消照片分析；已有人工判断会保留…")
        elif self.export_running and not self.export_cancel_pending:
            self.export_cancel_pending = True
            self.background_tasks.cancel("export")
            self.cancel_button.configure(state="disabled")
            self.status.set("正在取消复制；已复制的文件保留在本次输出目录…")

    def _browse_output(self) -> None:
        value = filedialog.askdirectory(title="选择筛选结果保存位置", parent=self)
        if value:
            self.output_dir.set(value)

    def _resume_analysis_checkpoint(self) -> None:
        """Automatically continue an interrupted batch after reopening the workspace."""
        if self.analysis_running:
            return
        checkpoint = load_screening_checkpoint(screening_analysis_checkpoint_file_path())
        if not checkpoint:
            return
        source = Path(self.source_dir.get().strip()).expanduser()
        if (
            not source.is_dir()
            or checkpoint.get("source_dir") != os.path.normcase(os.path.abspath(source))
            or checkpoint.get("analysis_mode") != self.analysis_mode.get()
            or checkpoint.get("algorithm_version") != SCREENING_ALGORITHM_VERSION
        ):
            return
        from meteor_composer import load_meteor_ranker
        if checkpoint.get("model_signature") != screening_model_signature(load_meteor_ranker()):
            self.status.set("分析断点的模型无法验证或已变化；已保留断点，请点击分析重新检测")
            return
        self.status.set("检测到未完成的分析断点，正在自动继续…")
        self.analyze()

    def analyze(self) -> None:
        if self.analysis_running or self.export_running:
            self.status.set("已有分析任务正在运行，请等待完成")
            return
        source = Path(self.source_dir.get().strip()).expanduser()
        if not source.is_dir():
            show_copyable_error("流星批量筛选", "请选择有效的照片文件夹", parent=self)
            return
        self._activate_review_archive()
        # Directory enumeration and capture-time sorting open image metadata.
        # A real shoot can contain 1000+ RAW/TIFF files on a removable drive,
        # so doing this before submitting the worker freezes Tk for minutes.
        # Keep existing review data and its file list until successful commit.
        # Cancellation, failure and close/autosave must not erase human labels.
        self.preview_cache.clear()
        self.preview_cache_bytes = 0
        getattr(self, "display_preview_cache", {}).clear()
        self.proxy_preview_loading.clear()
        self.proxy_preview_active_path = None
        self.full_preview_cache.clear()
        self.full_preview_cache_bytes = 0
        self.full_preview_loading.clear()
        self.full_preview_active_path = None
        self.full_preview_window_paths = []
        self.background_tasks.cancel("proxy_preview")
        self.background_tasks.cancel("full_preview")
        self.progress["value"] = 0
        self.status.set("正在后台扫描照片和读取拍摄时间…")
        self.analysis_generation += 1
        generation = self.analysis_generation
        analysis_mode = self.analysis_mode.get()
        self.analysis_running = True
        self.analyze_button.configure(state="disabled", text=f"{analysis_mode}…")
        self.cancel_button.configure(state="normal")
        self.background_tasks.submit(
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
        name_query = self.filter_name.get().strip().casefold()
        if name_query and name_query not in Path(result.path).name.casefold():
            return False
        status_filter = self.filter_status.get()
        if status_filter != "全部状态" and self._decision_label(result) != status_filter:
            return False
        low, high = self._filter_score_bounds()
        if not low <= int(result.score) <= high:
            return False
        label_filter = self.filter_label.get()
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
        if label_filter == "已确认流星" and "meteor" not in labels:
            return False
        if label_filter == "已确认误选" and "not_meteor" not in labels:
            return False
        if label_filter == "需人工复核" and not (
            "复核" in result.note or "分析失败" in result.note or model_aircraft
        ):
            return False
        if label_filter == "飞机/卫星" and "飞机/卫星" not in result.note and not model_aircraft:
            return False
        return True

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

    def _reset_filters(self) -> None:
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
        self._apply_filters()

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
        indices = [
            index for index, result in enumerate(self.results)
            if self._result_matches_filters(result)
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
        unchanged_rows = tuple(self.tree.get_children()) == tuple(map(str, indices))
        if not unchanged_rows:
            self.tree.delete(*self.tree.get_children())
            self._rendered_review_rows.clear()
        for index in indices:
            result = self.results[index]
            row = self._tree_row(result)
            if unchanged_rows:
                if self._rendered_review_rows.get(index) != row:
                    self.tree.item(str(index), **row)
            else:
                self.tree.insert("", "end", iid=str(index), **row)
            self._rendered_review_rows[index] = row
        fallback = indices[0] if indices else None
        if selected_index is not None and indices:
            fallback = next(
                (i for i in indices if i > selected_index), indices[-1],
            )
        chosen = next(
            (index for index in indices if self.results[index].path == selected_path),
            fallback,
        )
        if chosen is not None:
            iid = str(chosen)
            if self.tree.selection() != (iid,):
                self.tree.selection_set(iid)
            self.tree.focus(iid)
            self.tree.see(iid)
        else:
            self.preview_path = None
            self.preview_render_rgb = None
            self.preview_photo = None
            self.canvas.delete("all")
            self.candidate_status.set("当前筛选条件下没有照片。")
        self._sync_review_sections()
        self._update_filter_summary()
        self._schedule_autosave()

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
        can_export = has_results and any(
            keeps_photo(result, self.decisions, cutoff) for result in self.results
        )
        self.export_button.configure(state="normal" if can_export and not self.export_running else "disabled")
        for button in (self.align_next_button, self.compose_next_button):
            button.configure(state="normal" if can_export else "disabled")
        for button in self.photo_review_buttons:
            button.configure(state="normal" if has_visible else "disabled")
        selected = self._selected_result() if has_visible else None
        for button in self.candidate_label_buttons:
            button.configure(state="normal" if selected is not None and selected.candidates else "disabled")
        self.manual_mark_button.configure(state="normal" if selected is not None else "disabled")
        if has_results:
            content = getattr(self.edit_inspector, "_inspector_content", self.edit_inspector)
            if not self.review_group.winfo_manager():
                self.review_group.pack(in_=content, fill="x", pady=(6, 0))
                self.review_group.lift()
            if not self.image_actions.winfo_manager():
                self.image_actions.pack(fill="x", pady=(0, 4))
            if not self.candidate_actions.winfo_manager():
                self.candidate_actions.pack(fill="x", pady=(0, 3))
            if not self.handoff_group.winfo_manager():
                self.handoff_group.pack(in_=content, fill="x", pady=(6, 0))
                self.handoff_group.lift()
        else:
            self.review_group.pack_forget()
            self.handoff_group.pack_forget()

    def _refresh_review_row(self, result: ScreeningResult) -> None:
        """Update review feedback without changing the current browsing set."""
        iid = next((str(index) for index, item in enumerate(self.results)
                    if item.path == result.path), None)
        if iid is not None and self.tree.exists(iid):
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
        return dict(
            text=Path(result.path).name,
            values=(
                self._decision_label(result), result.score,
                len(result.candidates), result.note or "—",
            ),
            tags=(self._decision_tag(result),),
        )

    def _update_filter_summary(self) -> None:
        indices = self.filtered_result_indices
        suffix = " · 原行保留，重筛更新" if self.filter_snapshot_dirty else ""
        self.filter_summary.set(f"显示 {len(indices)}/{len(self.results)}{suffix}")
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
        return [self.results[index].path for index in indices]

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
            self.full_preview_cache_bytes > self.full_preview_cache_budget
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

    def _show_selected(self, _event=None) -> None:
        selection = self.tree.selection()
        self._sync_review_sections()
        if selection:
            # Scroll first, before cache lookup/RAW decoding, so keyboard review
            # never outruns the visible list position.
            keep_tree_row_in_navigation_runway(self.tree, selection[0])
        result = self._selected_result()
        if result is None:
            return
        if self.preview_path != result.path:
            self.preview_path = result.path
            self.preview_zoom = 1.0
            self.preview_pan_x = self.preview_pan_y = 0.0
            self.manual_mark_mode = False
            self.manual_mark_start = None
            self.manual_mark_label.set("手动标记漏检流星")
            if result.candidates:
                self.active_candidates.setdefault(result.path, 0)
        display_cache = getattr(self, "display_preview_cache", self.preview_cache)
        image = display_cache.get(result.path)
        self._ensure_proxy_previews()
        if image is None:
            self.canvas.delete("candidate-overlay")
            # Keep the last fully rendered frame until the newly selected one
            # is ready. Clearing the canvas here produced a black flash every
            # time keyboard navigation outran RAW/TIFF decoding. Canvas-to-image
            # editing is already guarded by the selected frame's missing cache,
            # so the retained pixels are display-only and cannot be written to
            # the wrong photo.
            suffix = "（暂时保留上一张画面）" if self.preview_render_rgb is not None else ""
            self.status.set(
                f"正在后台读取预览：{Path(result.path).name}…{suffix}"
            )
            return
        display_cache.move_to_end(result.path)
        self._rebuild_preview_overlay()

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
            if path not in getattr(self, "display_preview_cache", self.preview_cache)
        ]
        if not missing:
            return
        if (
            self.proxy_preview_active_path == current
            and all(path in self.proxy_preview_loading for path in missing)
        ):
            return
        self.proxy_preview_active_path = current
        self.proxy_preview_loading = set(missing)
        generation = self.analysis_generation
        source_signature = str(Path(self.source_dir.get().strip()).expanduser())

        def worker(token: CancellationToken):
            for path in missing:
                if token.cancelled:
                    break
                try:
                    image = screening_fast_preview(Path(path), 1400)
                except Exception as exc:
                    self.work_queue.put((
                        "proxy_preview_error", generation, source_signature, path, str(exc),
                    ))
                    continue
                # The completed decode is still useful if navigation changed
                # while LibRaw was inside a non-interruptible native call.
                self.work_queue.put((
                    "proxy_preview", generation, source_signature, path, image,
                ))
            return None

        self.background_tasks.submit(
            "proxy_preview", worker, replace=True, retain_current=False,
        )

    def _original_preview_changed(self) -> None:
        if self.use_original_preview.get():
            self._ensure_original_preview()
        self._rebuild_preview_overlay()
        self._schedule_autosave()

    def _candidate_marks_changed(self) -> None:
        self._rebuild_preview_overlay()
        self._schedule_autosave()

    def _ensure_original_preview(self) -> None:
        current = self.preview_path
        if not current:
            return
        paths = self._visible_preview_paths()
        current_image = self.full_preview_cache.get(current)
        estimated_bytes = (
            int(current_image.nbytes) if current_image is not None else 128 << 20
        )
        capacity = int(np.clip(
            self.full_preview_cache_budget // max(1, estimated_bytes), 3, 65,
        ))
        # Preload a wide navigation runway on high-memory machines. Completed
        # frames remain in the larger LRU beyond this window, so reviewing a
        # sequence back and forth normally becomes entirely memory-backed.
        radius = max(1, min(12, (capacity - 1) // 2))
        window = preview_window(paths, current, radius)
        missing = [path for path in window if path not in self.full_preview_cache]
        self.full_preview_window_paths = window
        if not missing:
            return
        if (
            self.full_preview_active_path == current
            and all(path in self.full_preview_loading for path in missing)
        ):
            return
        self.full_preview_active_path = current
        self.full_preview_loading = set(missing)
        self.status.set(f"正在读取原图精细预览：{Path(current).name}…")
        generation = self.analysis_generation
        source_signature = str(Path(self.source_dir.get().strip()).expanduser())

        def worker(token: CancellationToken):
            for path in missing:
                if token.cancelled:
                    break
                try:
                    reference = getattr(self, "display_preview_cache", {}).get(path)
                    image = screening_decode_task(read_screening_display_image, Path(path), reference)
                except Exception as exc:
                    self.work_queue.put((
                        "full_preview_error", generation, source_signature, path, str(exc),
                    ))
                    continue
                self.work_queue.put((
                    "full_preview", generation, source_signature, path, image,
                ))
            return None

        self.background_tasks.submit(
            "full_preview", worker, replace=True, retain_current=False,
        )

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
            text_item = canvas.create_text(*label_point, text=f"{state_text} · {score}",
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
                                                    "不是流星" if candidate.label == "not_meteor" else "待判断"))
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
        if result.candidates and 0 <= active_index < len(result.candidates):
            candidate = result.candidates[active_index]
            if candidate.label == "meteor":
                state = "是流星"
            elif candidate.label == "not_meteor":
                state = "不是流星"
            elif candidate.score < 20:
                state = "待判断 · 低分"
            elif candidate.model_label == "PLANE/SATELLITE":
                state = "待判断 · 疑似飞机/卫星"
            else:
                state = "待判断"
            selected_note = (
                f" · 选中 {len(selected_indices)} 条" if selected_indices else ""
            )
            if len(result.candidates) > 1 and not selected_indices:
                selected_note = " · 请点选轨迹"
            self.candidate_status.set(
                f"轨迹 {active_index + 1}/{len(result.candidates)} · "
                f"{candidate.score} 分 · {state}{selected_note}"
            )
        else:
            self.candidate_status.set("无候选 · 可在右侧手动补标")
        if self.use_original_preview.get() and result.path in self.full_preview_cache:
            quality = f"原图 {source.shape[1]}×{source.shape[0]}"
        elif self.use_original_preview.get():
            quality = "原图载入中（暂显快速预览）"
        else:
            quality = "快速预览"
        self.status.set(
            f"{Path(result.path).name} · {self._decision_label(result)} · "
            f"{quality} · 候选分数 {result.score}"
        )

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
                self.manual_mark_label.set("手动标记漏检流星")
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
        self.manual_mark_mode = not self.manual_mark_mode
        self.manual_mark_start = None
        self.manual_mark_label.set("点击流星起点" if self.manual_mark_mode else "手动标记漏检流星")
        self._rebuild_preview_overlay()

    def _cancel_manual_mark(self, _event=None) -> None:
        if not self.manual_mark_mode and self.manual_mark_start is None:
            return
        self.manual_mark_mode = False
        self.manual_mark_start = None
        self.manual_mark_label.set("手动标记漏检流星")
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
        if self._candidate_indices_for_action(result):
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
        if result is None or result.path != self.preview_path or geometry is None or not result.candidates:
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
        if result is None or not result.candidates:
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
        if result is None or not result.candidates:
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
            if self.decision_sources.get(result.path) != "manual":
                iid = str(index)
                self.tree.selection_set(iid)
                self.tree.focus(iid)
                keep_tree_row_in_navigation_runway(self.tree, iid)
                self._show_selected()
                return
        self.status.set("当前列表中的照片已全部人工复核")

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
        self.cancel_button.configure(state="normal")
        self.status.set(f"正在后台导出 {len(selected)} 张原图…")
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

    def _poll_queue(self) -> None:
        try:
            while True:
                item = self.work_queue.get_nowait()
                if item[0] == "analysis_progress":
                    _, generation, source_signature, value, text = item
                    if (
                        generation != self.analysis_generation
                        or source_signature != str(Path(self.source_dir.get().strip()).expanduser())
                    ):
                        continue
                    self.progress["value"] = value
                    self.status.set(text)
                elif item[0] == "export_progress":
                    if self.export_cancel_pending:
                        continue
                    _, value, text = item
                    self.progress["value"] = value
                    self.status.set(text)
                elif item[0] == "analysis_finished":
                    (
                        _, generation, source_signature, results, preview_cache,
                        decode_errors, analysis_stats,
                    ) = item
                    if generation != self.analysis_generation:
                        continue
                    self.analysis_running = False
                    if getattr(self, "cancel_button", None) is not None:
                        self.cancel_button.configure(state="disabled")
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
                    # Persist the completed UI state before removing the more
                    # granular worker checkpoint. If autosave itself fails, the
                    # completed checkpoint remains recoverable on next launch.
                    if self._save_autosave() and not refine_errors:
                        try:
                            screening_analysis_checkpoint_file_path().unlink(missing_ok=True)
                        except OSError as exc:
                            append_runtime_log("清理筛选分析断点失败", str(exc))
                elif item[0] == "proxy_preview":
                    _, generation, source_signature, path, image = item
                    if (
                        generation != self.analysis_generation
                        or source_signature != str(Path(self.source_dir.get().strip()).expanduser())
                        or path not in {str(value) for value in self.files}
                    ):
                        self.proxy_preview_loading.discard(path)
                        continue
                    self.proxy_preview_loading.discard(path)
                    self._store_proxy_preview(path, image)
                    if path == self.preview_path:
                        self._rebuild_preview_overlay()
                elif item[0] == "proxy_preview_error":
                    _, generation, source_signature, path, message = item
                    self.proxy_preview_loading.discard(path)
                    if (
                        generation == self.analysis_generation
                        and source_signature == str(Path(self.source_dir.get().strip()).expanduser())
                        and path == self.preview_path
                    ):
                        self.status.set(f"预览读取失败：{message}")
                elif item[0] == "full_preview":
                    _, generation, source_signature, path, image = item
                    if (
                        generation != self.analysis_generation
                        or source_signature != str(Path(self.source_dir.get().strip()).expanduser())
                        or path not in {str(value) for value in self.files}
                    ):
                        self.full_preview_loading.discard(path)
                        if self.full_preview_active_path == path:
                            self.full_preview_active_path = None
                        continue
                    self.full_preview_loading.discard(path)
                    self._store_full_preview(path, image)
                    if path == self.preview_path and self.use_original_preview.get():
                        self._rebuild_preview_overlay()
                        self.status.set(
                            f"原图精细预览：{Path(path).name} · "
                            f"{image.shape[1]}×{image.shape[0]}"
                        )
                elif item[0] == "full_preview_error":
                    _, generation, source_signature, path, message = item
                    if (
                        generation != self.analysis_generation
                        or source_signature != str(Path(self.source_dir.get().strip()).expanduser())
                    ):
                        self.full_preview_loading.discard(path)
                        if self.full_preview_active_path == path:
                            self.full_preview_active_path = None
                        continue
                    self.full_preview_loading.discard(path)
                    if path == self.preview_path:
                        self.use_original_preview.set(False)
                        self._rebuild_preview_overlay()
                        self.status.set(f"原图精细预览读取失败：{message}")
                elif item[0] == "analysis_error":
                    _, generation, _source_signature, message, details = item
                    if generation != self.analysis_generation:
                        continue
                    self.analysis_running = False
                    if getattr(self, "cancel_button", None) is not None:
                        self.cancel_button.configure(state="disabled")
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
                    self.cancel_button.configure(state="disabled")
                    self.export_button.configure(state="normal", text="导出已选流星照片")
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
                    self.cancel_button.configure(state="disabled")
                    self.export_button.configure(state="normal", text="导出已选流星照片")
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
            self.analyze_button.configure(state="normal", text="开始分析")
            self.status.set("照片分析已取消；已有人工判断已保留")
        if getattr(self, "export_cancel_pending", False) and self.background_tasks.active_count("export") == 0:
            self.export_cancel_pending = False
            self.export_running = False
            self.export_button.configure(state="normal", text="导出已选流星照片")
            if self.active_export_dir is not None:
                self.last_export_dir.set(str(self.active_export_dir))
                self.open_export_button.configure(state="normal")
                self.active_export_dir = None
            self.status.set("导出已取消；已复制文件仍在本次输出目录")
        if self.winfo_exists():
            self.after(120, self._poll_queue)


def open_screening_workspace(
    master: tk.Misc, return_callback: Callable[[Path], None] | None = None,
) -> MeteorScreeningWindow:
    return MeteorScreeningWindow(master, return_callback)
