from __future__ import annotations

import json
import math
import os
import copy
import queue
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from PIL import Image, ImageDraw, ImageTk
from platform_utils import open_folder
from error_dialog import append_runtime_log, show_copyable_error, show_runtime_log
from background_tasks import (
    BackgroundTaskScheduler, CancellationToken, TaskCancelledError,
)
from video_intervals import (
    VideoInterval, source_positions,
    validate_intervals,
)
from video_retime_prefetch import RetimePrefetchCapture, worth_prefetching
from video_playback_plan import (
    build_playback_plan, same_clip_bounds, same_screen_duration, same_screen_schedule,
)
from video_same_screen_preview import SameScreenPreview

from video_meteor_core import *
from video_meteor_core import _CachedFrameReader

def video_autosave_path() -> Path:
    if sys.platform == "darwin":
        root = Path.home() / "Library" / "Application Support" / "MeteorStudio"
    elif os.name == "nt":
        root = Path(os.environ.get("APPDATA", str(Path.home()))) / "MeteorStudio"
    else:
        root = Path.home() / ".config" / "MeteorStudio"
    root.mkdir(parents=True, exist_ok=True)
    return root / "video_autosave.json"


class VideoMeteorWindow(tk.Toplevel):
    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master)
        self.title("星野工具箱 — 延时流星同屏")
        self.geometry("1420x900")
        self.minsize(1120, 720)

        self.video_path = tk.StringVar()
        self.clean_video_path = tk.StringVar()
        self.output_dir = tk.StringVar()
        self.input_mode_label = tk.StringVar(value=next(iter(INPUT_MODES)))
        self.threshold = tk.IntVar(value=72)
        self.ignore_bottom = tk.DoubleVar(value=15.0)
        self.preview_mode = tk.StringVar(value="original")
        self.edit_mode = tk.StringVar(value="brush")
        self.brush_width = tk.IntVar(value=24)
        self.eraser_width = tk.IntVar(value=42)
        self.brush_feather = tk.IntVar(value=14)
        self.source_offset = tk.IntVar(value=0)
        self.status = tk.StringVar(value="")
        self.advanced_input_open = tk.BooleanVar(value=False)

        self.effect_mode = tk.StringVar(value="慢放并淡出")
        self.local_speed = tk.DoubleVar(value=20.0)
        self.hold_seconds = tk.DoubleVar(value=0.30)
        self.fade_seconds = tk.DoubleVar(value=0.70)
        self.brightness = tk.DoubleVar(value=1.0)
        self.mask_width = tk.IntVar(value=24)
        self.mask_feather = tk.IntVar(value=14)
        self.curve = tk.StringVar(value="渐慢")
        self.curve_start = tk.DoubleVar(value=1.8)
        self.curve_mid = tk.DoubleVar(value=0.8)
        self.curve_end = tk.DoubleVar(value=0.25)
        self.overall_speed = tk.DoubleVar(value=100.0)
        self.encoding_quality = tk.StringVar(value=ENCODING_QUALITIES[0])
        self.keep_audio = tk.BooleanVar(value=False)
        self.playback_mode = tk.StringVar(value=PLAYBACK_MODES[1])
        self.use_base_clip = tk.BooleanVar(value=True)
        self.base_clip_label = tk.StringVar(value="默认：第一颗已确认流星")
        self.base_event_frame: int | None = None
        self.retain_finished = tk.BooleanVar(value=False)

        self.info: VideoInfo | None = None
        self.events: list[VideoEvent] = []
        self.current_event: VideoEvent | None = None
        self.preview_frame: np.ndarray | None = None
        self._source_frame_reader: _CachedFrameReader | None = None
        self._source_frame_identity: tuple[str, int, int, int, int] | None = None
        self._source_reader_idle_after_id: str | None = None
        self._video_path_preview_after_id: str | None = None
        self._preview_video_path: str | None = None
        self.preview_photo: ImageTk.PhotoImage | None = None
        self.display_box = (0, 0, 1, 1)
        self.active_points: list[list[float]] = []
        self.active_canvas_points: list[tuple[int, int]] = []
        self.active_item: int | None = None
        self.shift_anchors: dict[tuple[int, int], list[float]] = {}
        self.history: dict[int, list[list[VideoStroke]]] = {}
        self.redo_history: dict[int, list[list[VideoStroke]]] = {}
        self.alt_previous_mode: str | None = None
        self.mask_visible = True
        self.cursor_item: int | None = None
        self.context_stroke_index: int | None = None
        self.work_queue: queue.Queue = queue.Queue()
        self.background_tasks = BackgroundTaskScheduler(
            max_workers=1, thread_name_prefix="meteor-video"
        )
        self.busy = False
        self.cancel_pending = False
        self.last_output_path: Path | None = None
        self.autosave_file = video_autosave_path()
        self.autosave_after_id: str | None = None
        self._event_tree_rows: dict[str, tuple[str, tuple]] = {}

        self._build_ui()
        self.playback_mode.trace_add("write", lambda *_: self._sync_playback_options())
        self.use_base_clip.trace_add("write", lambda *_: self._sync_playback_options())
        self.video_path.trace_add("write", lambda *_: self._video_path_changed())
        self.clean_video_path.trace_add("write", lambda *_: self._close_same_screen_preview())
        self.input_mode_label.trace_add("write", lambda *_: self._close_same_screen_preview())
        self._sync_playback_options()
        self.after_idle(self._sync_empty_video)
        from action_icons import iconize_actions
        iconize_actions(self)
        self._bind_shortcuts()
        self.protocol("WM_DELETE_WINDOW", self._request_close)
        self.after(150, self._poll_queue)
        self.after(300, self._restore_autosave)

    def destroy(self) -> None:
        if self._video_path_preview_after_id is not None:
            self.after_cancel(self._video_path_preview_after_id)
            self._video_path_preview_after_id = None
        self._close_source_frame_reader()
        from ui_navigation import cancel_widget_timers
        cancel_widget_timers(self)
        scheduler = getattr(self, "background_tasks", None)
        if scheduler is not None:
            scheduler.shutdown(wait=False)
            self.background_tasks = None
        super().destroy()

    def _close_source_frame_reader(self) -> None:
        if self._source_reader_idle_after_id is not None:
            try:
                self.after_cancel(self._source_reader_idle_after_id)
            except tk.TclError:
                pass
            self._source_reader_idle_after_id = None
        if self._source_frame_reader is not None:
            self._source_frame_reader.close()
            self._source_frame_reader = None
        self._source_frame_identity = None

    def _video_path_changed(self) -> None:
        if self._video_path_preview_after_id is not None:
            self.after_cancel(self._video_path_preview_after_id)
        selected = self.video_path.get().strip()
        self._video_path_preview_after_id = self.after(
            350, lambda: self._preview_typed_video_path(selected),
        )
        self._close_same_screen_preview()
        self._close_source_frame_reader()
        self.preview_frame = None
        self.preview_photo = None
        renderer = getattr(self, "_live_renderer", None)
        if renderer is not None:
            renderer.key = object()
            renderer.pending = None
        if hasattr(self, "canvas"):
            item = getattr(self, "_preview_image_item", None)
            if item is not None:
                self.canvas.delete(item)
                self._preview_image_item = None
        if hasattr(self, "_preview_background_cache"):
            self._preview_background_cache = {}
        self._sync_empty_video()

    def _preview_typed_video_path(self, selected: str) -> None:
        self._video_path_preview_after_id = None
        if selected != self.video_path.get().strip():
            return
        video = Path(selected).expanduser()
        if not video.is_file() or video.suffix.lower() not in VIDEO_SUFFIXES:
            return
        if self._preview_video_path != str(video.resolve()):
            self.info = None
            self.events = []
            self.current_event = None
            self.base_event_frame = None
            self.base_clip_label.set("默认：第一颗已确认流星")
            self._populate_tree()
        if self.preview_frame is None:
            self.preview_mode.set("original")
            self._show_first_frame()
            self._schedule_autosave()

    def _close_same_screen_preview(self) -> None:
        previous = getattr(self, "_same_screen_preview_close", None)
        if previous is not None:
            previous()

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)

        header = ttk.Frame(root)
        header.pack(fill="x", pady=(0, 8))
        ttk.Label(header, text="延时流星同屏", style="Title.TLabel").pack(side="left")
        ttk.Button(header, text="返回流星合成工作区", command=self._return_to_composer).pack(side="right", padx=(6, 0))
        ttk.Button(header, text="保存视频项目", command=self.save_project).pack(side="right")
        ttk.Button(header, text="载入视频项目", command=self.load_project).pack(side="right", padx=6)
        self.open_result_button = ttk.Button(header, text="打开结果文件夹", command=self._open_output_folder, state="disabled")
        self.open_result_button.pack(side="right", padx=6)
        self.export_button = ttk.Button(header, text="导出视频", command=self.export)
        self.export_button.pack(side="right", padx=6)

        quick = ttk.Frame(root)
        quick.pack(fill="x", pady=(0, 7))
        ttk.Button(quick, text="打开原片…", command=self._browse_video).pack(side="left", padx=(0, 6))
        self.analyze_button = ttk.Button(quick, text="识别流星", command=self.analyze)
        self.analyze_button.pack(side="left", padx=(0, 6))
        self.quick_same_screen_button = ttk.Button(
            quick, text="同屏预览", command=self._quick_same_screen_preview,
        )
        self.quick_same_screen_button.pack(side="left")

        inspector = ttk.Frame(root, width=305)
        self.edit_inspector = inspector
        inspector.pack(side="right", fill="y", padx=(10, 0))
        inspector.pack_propagate(False)
        paths = ttk.LabelFrame(inspector, text="原片与输入", padding=8)
        paths.pack(fill="x")
        def path_row(parent, label, variable, browse):
            title = ttk.Label(parent, text=label)
            title.pack(anchor="w", pady=(5, 0))
            line = ttk.Frame(parent)
            line.pack(fill="x")
            entry = ttk.Entry(line, textvariable=variable, width=12)
            entry.pack(side="left", fill="x", expand=True)
            button = ttk.Button(line, text="选择…", command=browse, width=4)
            button.pack(side="right", padx=(5, 0))
            return title, entry, button
        path_row(paths, "原片", self.video_path, self._browse_video)
        ttk.Checkbutton(paths, text="更多输入与输出设置", variable=self.advanced_input_open,
                        command=self._sync_advanced_input).pack(anchor="w", pady=(5, 0))
        self.advanced_input_frame = ttk.Frame(paths)
        self.advanced_input_frame.pack(fill="x")
        ttk.Label(self.advanced_input_frame, text="背景来源").pack(anchor="w", pady=(5, 0))
        mode = ttk.Combobox(self.advanced_input_frame, textvariable=self.input_mode_label,
                            values=tuple(INPUT_MODES), state="readonly")
        mode.pack(fill="x")
        mode.bind("<<ComboboxSelected>>", lambda _e: self._mode_changed())
        self.clean_label, self.clean_entry, self.clean_button = path_row(
            self.advanced_input_frame, "干净参考视频", self.clean_video_path, self._browse_clean_video,
        )
        path_row(self.advanced_input_frame, "输出文件夹（可留空）", self.output_dir, self._browse_output)
        ttk.Label(self.advanced_input_frame, text="旧项目播放方式").pack(anchor="w", pady=(5, 0))
        ttk.Combobox(self.advanced_input_frame, textvariable=self.playback_mode,
                     values=PLAYBACK_MODES, state="readonly").pack(fill="x")
        self._sync_advanced_input()
        self._mode_changed()

        playback = ttk.LabelFrame(inspector, text="播放与预览", padding=8)
        playback.pack(fill="x", pady=(7, 0))
        self.same_screen_section = ttk.Frame(playback)
        self.same_screen_section.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.same_screen_preview_button = ttk.Button(self.same_screen_section, text="预览同屏播放",
                                                      command=self.preview_same_screen)
        self.same_screen_preview_button.pack(fill="x", pady=(5, 0))
        ttk.Checkbutton(self.same_screen_section, text="使用流星原片段作背景", variable=self.use_base_clip).pack(
            anchor="w", pady=(5, 0))
        self.base_pick_row = ttk.Frame(self.same_screen_section)
        self.base_pick_row.pack(fill="x", pady=(3, 0))
        ttk.Label(self.base_pick_row, textvariable=self.base_clip_label).pack(side="left", fill="x", expand=True)
        ttk.Button(self.base_pick_row, text="选作底片段", command=self._select_base_clip).pack(side="right")
        ttk.Label(self.same_screen_section, text="其他已确认流星同时起播 · 导出无声",
                  foreground="#aeb5bb").pack(anchor="w", pady=(4, 0))
        playback.columnconfigure(1, weight=1)

        body = ttk.Panedwindow(root, orient="horizontal")
        body.pack(fill="both", expand=True, pady=(10, 6))

        left = ttk.Frame(body, width=285)
        body.add(left, weight=0)
        review = ttk.LabelFrame(inspector, text="候选审核", padding=7)
        review.pack(fill="x")
        ttk.Label(review, text="自动接受分数").grid(row=0, column=0, sticky="w")
        ttk.Scale(review, from_=1, to=100, variable=self.threshold, orient="horizontal", command=self._threshold_changed).grid(row=0, column=1, sticky="ew", padx=5)
        ttk.Label(review, textvariable=self.threshold, width=4).grid(row=0, column=2)
        ttk.Label(review, text="忽略底部(%)").grid(row=1, column=0, sticky="w", pady=(5, 0))
        ttk.Scale(review, from_=0, to=45, variable=self.ignore_bottom, orient="horizontal", command=lambda _v: self._schedule_autosave()).grid(row=1, column=1, sticky="ew", padx=5, pady=(5, 0))
        ttk.Label(review, textvariable=self.ignore_bottom, width=4).grid(row=1, column=2, pady=(5, 0))
        review.columnconfigure(1, weight=1)

        self.tree = ttk.Treeview(left, columns=("time", "score", "state", "lock"), show="tree headings", selectmode="extended")
        self.tree.heading("#0", text="帧")
        self.tree.heading("time", text="时间")
        self.tree.heading("score", text="分数")
        self.tree.heading("state", text="判断")
        self.tree.heading("lock", text="锁定")
        self.tree.column("#0", width=55, anchor="e")
        self.tree.column("time", width=70, anchor="e")
        self.tree.column("score", width=48, anchor="center")
        self.tree.column("state", width=58, anchor="center")
        self.tree.column("lock", width=42, anchor="center")
        self.tree.pack(fill="both", expand=True, pady=6)
        self.tree.bind("<<TreeviewSelect>>", self._tree_selected)
        decision = ttk.Frame(inspector)
        decision.pack(fill="x")
        ttk.Button(decision, text="✓ 保留", command=self.accept_current).pack(side="left", fill="x", expand=True)
        ttk.Button(decision, text="✕ 排除", command=self.reject_current).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(decision, text="锁定/解锁", command=self.toggle_lock).pack(side="left", fill="x", expand=True)
        ttk.Button(inspector, text="＋ 手工添加当前帧", command=self.add_manual_event).pack(fill="x", pady=(5, 0))
        groups = ttk.Frame(inspector)
        groups.pack(fill="x", pady=(5, 0))
        ttk.Button(groups, text="合并所选连续帧", command=self.merge_selected_events).pack(side="left", fill="x", expand=True)
        ttk.Button(groups, text="拆分多帧事件", command=self.split_current_event).pack(side="left", fill="x", expand=True, padx=(4, 0))
        selected = ttk.LabelFrame(inspector, text="选中流星参数", padding=8)
        selected.pack(fill="x", pady=(6, 0))
        self.selected_event_label = tk.StringVar(value="先从左侧选择一条流星")
        ttk.Label(selected, textvariable=self.selected_event_label).grid(row=0, column=0, columnspan=3, sticky="w")
        self.selected_custom_button = ttk.Button(
            selected, text="恢复全部全局参数", command=self._reset_selected_settings,
        )
        self.selected_custom_button.grid(row=1, column=0, columnspan=3, sticky="w", pady=(4, 2))
        self.selected_setting_vars = {
            "effect_mode": tk.StringVar(value=EFFECT_MODES[0]),
            "local_speed": tk.DoubleVar(value=20.0),
            "hold_seconds": tk.DoubleVar(value=0.24),
            "fade_seconds": tk.DoubleVar(value=0.76),
            "brightness": tk.DoubleVar(value=1.0),
            "mask_width": tk.IntVar(value=16),
            "mask_feather": tk.IntVar(value=8),
            "curve": tk.StringVar(value=CURVE_MODES[0]),
            "curve_start": tk.DoubleVar(value=1.8),
            "curve_mid": tk.DoubleVar(value=0.8),
            "curve_end": tk.DoubleVar(value=0.25),
        }
        self.selected_setting_widgets = []
        self.selected_setting_labels = {}
        selected_fields = (
            ("效果模式", "effect_mode", EFFECT_MODES),
            ("局部速度(%)", "local_speed", (5, 100)),
            ("停留(秒)", "hold_seconds", (0, 2)),
            ("淡出(秒)", "fade_seconds", (0, 3)),
            ("亮度", "brightness", (0.25, 3)),
            ("蒙版宽度(px)", "mask_width", (2, 140)),
            ("蒙版羽化(px)", "mask_feather", (0, 100)),
            ("时间曲线", "curve", CURVE_MODES),
            ("起始速度", "curve_start", (0.1, 3)),
            ("中段速度", "curve_mid", (0.1, 3)),
            ("结束速度", "curve_end", (0.1, 3)),
        )
        for row, (label, key, values) in enumerate(selected_fields, start=2):
            source_label = ttk.Label(selected, text=label)
            source_label.grid(row=row, column=0, sticky="w", pady=2)
            self.selected_setting_labels[key] = (source_label, label)
            variable = self.selected_setting_vars[key]
            if key in {"effect_mode", "curve"}:
                control = ttk.Combobox(selected, textvariable=variable, values=values, state="readonly", width=17)
                control.bind("<<ComboboxSelected>>", lambda _event, field=key: self._selected_settings_changed(field))
            else:
                control = ttk.Scale(selected, from_=values[0], to=values[1], variable=variable,
                                    orient="horizontal", command=lambda _value, field=key: self._selected_settings_changed(field))
                ttk.Label(selected, textvariable=variable, width=6).grid(row=row, column=2, sticky="e")
            control.grid(row=row, column=1, sticky="ew", padx=5)
            self.selected_setting_widgets.append(control)
        selected.columnconfigure(1, weight=1)
        self._loading_selected_settings = False
        self._refresh_selected_settings()

        center = ttk.Frame(body)
        body.add(center, weight=1)
        preview_bar = ttk.Frame(center)
        preview_bar.pack(fill="x", pady=(0, 4))
        ttk.Label(preview_bar, text="查看：").pack(side="left")
        for text, value in (("原视频帧", "original"), ("提取的流星层", "residual"), ("融合后效果", "effect")):
            ttk.Radiobutton(preview_bar, text=text, variable=self.preview_mode, value=value, command=self._render_current).pack(side="left", padx=(0, 7))
        self.canvas = tk.Canvas(center, background="#171717", cursor="crosshair", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.empty_canvas_button = ttk.Button(self.canvas, text="打开流星视频…", command=self._browse_video)
        self.canvas.bind("<Configure>", lambda _e: self._render_current())
        self.canvas.bind("<ButtonPress-1>", self._stroke_start)
        self.canvas.bind("<B1-Motion>", self._stroke_move)
        self.canvas.bind("<ButtonRelease-1>", self._stroke_end)
        self.canvas.bind("<Motion>", self._update_brush_cursor)
        self.canvas.bind("<Leave>", self._hide_brush_cursor)
        self.canvas.bind("<Button-3>", self._show_stroke_menu)
        self.canvas.bind("<Control-Button-1>", self._delete_stroke_at)
        self.canvas.bind("<Command-Button-1>", self._delete_stroke_at)
        self.canvas.bind("<Shift-Button-3>", self._delete_stroke_at)

        tools_bar = ttk.Frame(inspector)
        tools_bar.pack(fill="x", pady=(5, 0))
        ttk.Radiobutton(tools_bar, text="画笔 (B)", variable=self.edit_mode, value="brush", command=self._tool_changed).grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(tools_bar, text="橡皮擦 (E)", variable=self.edit_mode, value="eraser", command=self._tool_changed).grid(row=0, column=1, sticky="w")
        ttk.Button(tools_bar, text="撤销", command=self.undo_mask).grid(row=0, column=2, padx=3)
        ttk.Button(tools_bar, text="重做", command=self.redo_mask).grid(row=0, column=3)
        for row, (name, variable, low, high) in enumerate((
            ("画笔宽", self.brush_width, 2, 180),
            ("橡皮宽", self.eraser_width, 2, 240),
            ("羽化", self.brush_feather, 0, 100),
        ), start=1):
            ttk.Label(tools_bar, text=name).grid(row=row, column=0, sticky="w")
            ttk.Scale(tools_bar, from_=low, to=high, variable=variable, orient="horizontal",
                      command=lambda _v: self._tool_changed()).grid(row=row, column=1, columnspan=2, sticky="ew", padx=5)
            ttk.Label(tools_bar, textvariable=variable, width=4).grid(row=row, column=3, sticky="e")
        tools_bar.columnconfigure(1, weight=1)

        frame_bar = ttk.Frame(inspector)
        frame_bar.pack(fill="x", pady=(4, 0))
        ttk.Label(frame_bar, text="事件内流星帧：").pack(side="left")
        ttk.Button(frame_bar, text="◀", width=3, command=lambda: self._change_source_offset(-1)).pack(side="left")
        ttk.Label(frame_bar, textvariable=self.source_offset, width=5, anchor="center").pack(side="left")
        ttk.Button(frame_bar, text="▶", width=3, command=lambda: self._change_source_offset(1)).pack(side="left")

        right = ttk.LabelFrame(inspector, text="全局流星动态参数", padding=8, width=330)
        right.pack(fill="x")
        row = 0
        ttk.Label(right, text="效果模式").grid(row=row, column=0, sticky="w")
        ttk.Combobox(right, textvariable=self.effect_mode, values=EFFECT_MODES, state="readonly", width=18).grid(row=row, column=1, sticky="ew")
        row += 1
        ttk.Checkbutton(right, text="流星播完后留在原位直至视频结束",
                        variable=self.retain_finished).grid(row=row, column=0, columnspan=3, sticky="w", pady=(3, 0))
        row += 1
        self._scale_row(right, row, "流星局部速度(%)", self.local_speed, 5, 100)
        row += 1
        self._scale_row(right, row, "清晰停留(秒)", self.hold_seconds, 0, 2.0)
        row += 1
        self._scale_row(right, row, "淡出时间(秒)", self.fade_seconds, 0, 3.0)
        row += 1
        self._scale_row(right, row, "流星亮度", self.brightness, 0.25, 3.0)
        row += 1
        self._scale_row(right, row, "蒙版宽度(px)", self.mask_width, 2, 140)
        row += 1
        self._scale_row(right, row, "蒙版羽化(px)", self.mask_feather, 0, 100)
        row += 1
        ttk.Separator(right).grid(row=row, column=0, columnspan=3, sticky="ew", pady=8)
        row += 1
        ttk.Label(right, text="流星时间曲线").grid(row=row, column=0, sticky="w")
        ttk.Combobox(right, textvariable=self.curve, values=CURVE_MODES, state="readonly", width=18).grid(row=row, column=1, sticky="ew")
        row += 1
        self._scale_row(right, row, "起始速度", self.curve_start, 0.1, 3.0)
        row += 1
        self._scale_row(right, row, "中段速度", self.curve_mid, 0.1, 3.0)
        row += 1
        self._scale_row(right, row, "结束速度", self.curve_end, 0.1, 3.0)
        row += 1
        ttk.Separator(right).grid(row=row, column=0, columnspan=3, sticky="ew", pady=8)
        row += 1
        self._scale_row(right, row, "背景播放速度(%)", self.overall_speed, 25, 100)
        row += 1
        ttk.Label(right, text="导出质量").grid(row=row, column=0, sticky="w", pady=(6, 0))
        ttk.Combobox(right, textvariable=self.encoding_quality, values=ENCODING_QUALITIES, state="readonly", width=20).grid(row=row, column=1, columnspan=2, sticky="ew", pady=(6, 0))
        row += 1
        row += 1
        right.columnconfigure(1, weight=1)

        bottom = ttk.Frame(root)
        bottom.pack(fill="x")
        ttk.Label(bottom, textvariable=self.status).pack(side="left", fill="x", expand=True)
        self.progress = ttk.Progressbar(bottom, mode="determinate", length=260)
        self.progress.pack(side="left", padx=8)
        self.cancel_button = ttk.Button(bottom, text="取消任务", command=self.cancel_task, state="disabled")
        self.cancel_button.pack(side="right")

        from workspace_layout import scroll_controls
        scroll_controls(inspector, 305)
        bottom.pack_forget()
        bottom.pack(side="bottom", fill="x", before=inspector)

        watched = (
            self.video_path, self.clean_video_path, self.output_dir, self.input_mode_label,
            self.effect_mode, self.local_speed, self.hold_seconds, self.fade_seconds,
            self.brightness, self.mask_width, self.mask_feather, self.curve,
            self.curve_start, self.curve_mid, self.curve_end, self.overall_speed,
            self.edit_mode, self.brush_width, self.eraser_width, self.brush_feather,
            self.encoding_quality, self.playback_mode, self.retain_finished, self.use_base_clip,
        )
        for variable in watched:
            variable.trace_add("write", lambda *_args: self._schedule_autosave())

        self.mask_menu = tk.Menu(self, tearoff=False)
        self.mask_menu.add_command(label="删除整条蒙版", command=self._delete_context_stroke)
        self.mask_menu.add_command(label="锁定/解锁整条蒙版", command=self._toggle_context_stroke_lock)

    def _scale_row(self, parent: ttk.Frame, row: int, text: str, variable: tk.Variable, low: float, high: float) -> None:
        ttk.Label(parent, text=text).grid(row=row, column=0, sticky="w", pady=(6, 0))
        ttk.Scale(parent, from_=low, to=high, variable=variable, orient="horizontal", command=lambda _v: self._global_parameter_changed()).grid(row=row, column=1, sticky="ew", padx=5, pady=(6, 0))
        ttk.Label(parent, textvariable=variable, width=6).grid(row=row, column=2, pady=(6, 0))

    def _bind_shortcuts(self) -> None:
        self.bind("<Control-s>", lambda event: self._window_shortcut(event, self.save_project))
        self.bind("<Command-s>", lambda event: self._window_shortcut(event, self.save_project))
        self.bind("<Control-o>", lambda event: self._window_shortcut(event, self.load_project))
        self.bind("<Command-o>", lambda event: self._window_shortcut(event, self.load_project))
        self.bind("<Return>", lambda event: self._review_shortcut(event, self.accept_current))
        self.bind("<Delete>", lambda event: self._review_shortcut(event, self.reject_current))
        self.bind("<space>", lambda event: self._review_shortcut(event, self.toggle_lock))
        self.bind("<Left>", lambda event: self._review_shortcut(event, lambda: self._select_relative(-1)))
        self.bind("<Right>", lambda event: self._review_shortcut(event, lambda: self._select_relative(1)))
        self.bind("b", lambda event: self._review_shortcut(event, lambda: self._set_tool("brush")))
        self.bind("B", lambda event: self._review_shortcut(event, lambda: self._set_tool("brush")))
        self.bind("e", lambda event: self._review_shortcut(event, lambda: self._set_tool("eraser")))
        self.bind("E", lambda event: self._review_shortcut(event, lambda: self._set_tool("eraser")))
        self.bind("<Control-z>", lambda event: self._review_shortcut(event, self.undo_mask))
        self.bind("<Command-z>", lambda event: self._review_shortcut(event, self.undo_mask))
        self.bind("<Control-y>", lambda event: self._review_shortcut(event, self.redo_mask))
        self.bind("<Command-Shift-z>", lambda event: self._review_shortcut(event, self.redo_mask))
        self.bind("<bracketleft>", lambda event: self._review_shortcut(event, lambda: self._change_tool_width(-2)))
        self.bind("<bracketright>", lambda event: self._review_shortcut(event, lambda: self._change_tool_width(2)))
        self.bind("<Shift-bracketleft>", lambda event: self._review_shortcut(event, lambda: self._change_feather(-2)))
        self.bind("<Shift-bracketright>", lambda event: self._review_shortcut(event, lambda: self._change_feather(2)))
        self.bind("<KeyPress-Alt_L>", lambda event: self._review_shortcut(event, self._temporary_alt_press))
        self.bind("<KeyRelease-Alt_L>", self._temporary_alt_release)
        self.bind("<KeyPress-Alt_R>", lambda event: self._review_shortcut(event, self._temporary_alt_press))
        self.bind("<KeyRelease-Alt_R>", self._temporary_alt_release)
        self.bind("<KeyPress-h>", lambda event: self._review_shortcut(event, self._mask_hold_press))
        self.bind("<KeyRelease-h>", self._mask_hold_release)
        self.bind("<KeyPress-H>", lambda event: self._review_shortcut(event, self._mask_hold_press))
        self.bind("<KeyRelease-H>", self._mask_hold_release)
        self.bind("1", lambda event: self._review_shortcut(event, lambda: self._set_preview_mode("original")))
        self.bind("2", lambda event: self._review_shortcut(event, lambda: self._set_preview_mode("residual")))
        self.bind("3", lambda event: self._review_shortcut(event, lambda: self._set_preview_mode("effect")))
        self.bind("<Escape>", lambda event: self._review_shortcut(event, self._cancel_active_stroke))
        self.bind("<Control-Return>", lambda event: self._window_shortcut(event, self.export))
        self.bind("<Command-Return>", lambda event: self._window_shortcut(event, self.export))
        self.bind("<FocusOut>", self._restore_held_tools, add="+")

    def _review_shortcut(self, event, action) -> str | None:
        if self.current_event is None or event.widget not in (self.tree, self.canvas):
            return None
        return self._window_shortcut(event, action)

    def _window_shortcut(self, event, action) -> str | None:
        if self.busy or event.widget.winfo_class() in {"Entry", "TEntry", "Spinbox", "TSpinbox", "Text", "TCombobox"}:
            return None
        action()
        return "break"

    def _restore_held_tools(self, _event=None) -> None:
        self._temporary_alt_release()
        self._mask_hold_release()

    def _mode_changed(self) -> None:
        enabled = INPUT_MODES.get(self.input_mode_label.get()) == "clean_video"
        if enabled:
            self.clean_entry.master.pack(fill="x")
            self.clean_label.pack(anchor="w", pady=(5, 0), before=self.clean_entry.master)
        else:
            self.clean_label.pack_forget()
            self.clean_entry.master.pack_forget()
        self._schedule_autosave()

    def _sync_advanced_input(self) -> None:
        if self.advanced_input_open.get():
            self.advanced_input_frame.pack(fill="x")
        else:
            self.advanced_input_frame.pack_forget()

    def _quick_same_screen_preview(self) -> None:
        if self.busy:
            return
        self.playback_mode.set(PLAYBACK_MODES[1])
        self._schedule_autosave()
        self.preview_same_screen()

    def _sync_playback_options(self) -> None:
        if self.playback_mode.get() == PLAYBACK_MODES[1]:
            self.same_screen_section.grid()
            if self.use_base_clip.get():
                self.base_pick_row.pack(fill="x", pady=(3, 0))
            else:
                self.base_pick_row.pack_forget()
        else:
            self.same_screen_section.grid_remove()

    def _sync_empty_video(self) -> None:
        if not self.empty_canvas_button.winfo_exists():
            return
        if self.video_path.get().strip():
            self.empty_canvas_button.place_forget()
        else:
            self.empty_canvas_button.place(relx=.5, rely=.5, anchor="center")

    def _browse_video(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("视频", "*.mp4 *.mov *.m4v *.avi *.mkv"), ("所有文件", "*.*")])
        if path:
            if self.video_path.get() != path:
                self.events = []
                self.current_event = None
                self.info = None
                self.base_event_frame = None
                self.base_clip_label.set("默认：第一颗已确认流星")
                self._populate_tree()
            self.input_mode_label.set(next(iter(INPUT_MODES)))
            self._mode_changed()
            self.preview_mode.set("original")
            self.video_path.set(path)
            if not self.output_dir.get():
                self.output_dir.set(str(Path(path).parent / "MeteorStudio_Output"))
            self._show_first_frame(report_error=True)
            self._schedule_autosave()

    def _show_first_frame(self, report_error: bool = False) -> None:
        video = Path(self.video_path.get()).expanduser()
        if not video.is_file():
            self.status.set("原片不存在；请重新选择视频")
            return
        try:
            if self.info is None:
                self.info = probe_video(video)
            self.preview_frame = read_video_frame(video, 0)
            self._preview_video_path = str(video.resolve())
            self._render_current()
            self.status.set(f"已打开原片：{video.name}；可预览首帧，识别流星后可同屏预览")
        except Exception as exc:
            self.status.set("原片预览失败；请查看运行日志")
            append_runtime_log("原片预览失败", str(exc))
            if report_error:
                show_copyable_error(self.title(), str(exc), parent=self)

    def _browse_clean_video(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("视频", "*.mp4 *.mov *.m4v *.avi *.mkv"), ("所有文件", "*.*")])
        if path:
            self.clean_video_path.set(path)

    def _browse_output(self) -> None:
        path = filedialog.askdirectory()
        if path:
            self.output_dir.set(path)

    def _validate_input_paths(self) -> tuple[Path, Path | None]:
        video = Path(self.video_path.get()).expanduser()
        if not video.is_file() or video.suffix.lower() not in VIDEO_SUFFIXES:
            raise ValueError("请选择有效的流星视频")
        clean = None
        if INPUT_MODES.get(self.input_mode_label.get()) == "clean_video":
            clean = Path(self.clean_video_path.get()).expanduser()
            if not clean.is_file():
                raise ValueError("当前模式需要选择干净参考视频")
            if clean.resolve() == video.resolve():
                raise ValueError("流星视频和干净参考视频不能是同一个文件")
        return video, clean

    def _validate_paths(self) -> tuple[Path, Path | None, Path]:
        video, clean = self._validate_input_paths()
        output_text = self.output_dir.get().strip()
        if not output_text:
            output = video.parent / "MeteorStudio_Output"
            self.output_dir.set(str(output))
        else:
            output = Path(output_text).expanduser()
        if output.resolve() == video.parent.resolve() or (clean is not None and output.resolve() == clean.parent.resolve()):
            raise ValueError("输出文件夹需与源视频素材文件夹分开")
        output.mkdir(parents=True, exist_ok=True)
        return video, clean, output

    def _playable_events(self) -> list[VideoEvent]:
        defaults = self._current_settings()
        return [event for event in self.events if event.accepted and
                any(not stroke.erase for stroke in event_strokes_for_view(event, defaults))]

    def _resolve_base_event_frame(self, playable: list[VideoEvent], requested: bool) -> int | None:
        if not requested:
            return None
        if self.base_event_frame is not None:
            if any(event.frame == self.base_event_frame for event in playable):
                self.base_clip_label.set(f"底片段：第 {self.base_event_frame} 帧")
                return self.base_event_frame
            self.base_clip_label.set(f"底片段：第 {self.base_event_frame} 帧不可用")
            raise ValueError("选定的底片段已排除或没有有效蒙版；请重新选择一颗已确认流星，或恢复该候选")
        if self.current_event is not None and any(event.frame == self.current_event.frame for event in playable):
            self.base_clip_label.set(f"底片段：第 {self.current_event.frame} 帧")
            return self.current_event.frame
        self.base_clip_label.set(f"底片段：第 {playable[0].frame} 帧")
        return playable[0].frame

    def _start_worker(self, worker: Callable[[CancellationToken], tuple], label: str) -> None:
        if self.busy:
            messagebox.showwarning(self.title(), "当前任务尚未完成")
            return
        self.busy = True
        self.cancel_pending = False
        self.cancel_button.configure(state="normal")
        self.analyze_button.configure(state="disabled")
        self.export_button.configure(state="disabled")
        self.progress["value"] = 0
        self.status.set(label)

        def failed(exc: Exception, details: str) -> None:
            if not isinstance(exc, TaskCancelledError):
                self.work_queue.put(("error", str(exc), details))

        self.operation_token = self.background_tasks.submit(
            "operation", worker, on_result=self.work_queue.put,
            on_error=failed, replace=True,
        )

    def cancel_task(self) -> None:
        if not self.busy or self.cancel_pending:
            return
        self.cancel_pending = True
        self.operation_token.cancel()
        self.background_tasks.cancel("operation")
        self.cancel_button.configure(state="disabled")
        self.status.set("正在取消；等待当前帧处理或文件写入结束…")

    def analyze(self) -> None:
        if self.busy:
            return
        try:
            video, clean, _output = self._validate_paths()
            ignore_bottom = float(self.ignore_bottom.get())
        except Exception as exc:
            show_copyable_error(self.title(), str(exc), parent=self)
            return

        def worker(token: CancellationToken) -> tuple:
            def progress(value: float, text: str) -> None:
                token.raise_if_cancelled()
                self.work_queue.put(("progress", value, text))

            info, events = analyze_video(
                video,
                clean,
                ignore_bottom,
                progress,
            )
            token.raise_if_cancelled()
            return "analysis_done", info, events

        self._start_worker(worker, "开始分析视频…")

    def _apply_threshold(self) -> None:
        value = int(self.threshold.get())
        for event in self.events:
            if event.locked or event.decision != "auto":
                continue
            event.accepted = event.score >= value
        self._populate_tree()
        self._schedule_autosave()

    def _threshold_changed(self, _value=None) -> None:
        self.after_idle(self._apply_threshold)

    def _populate_tree(self) -> None:
        selected_frame = self.current_event.frame if self.current_event else None
        row_ids = tuple(str(event.frame) for event in self.events)
        same_rows = self.tree.get_children() == row_ids
        if not same_rows:
            self.tree.delete(*self.tree.get_children())
            self._event_tree_rows.clear()
        fps = self.info.fps if self.info else 25.0
        for event in self.events:
            state = "保留" if event.accepted else "排除"
            if event.decision == "auto":
                state = "自动" + state
            iid = str(event.frame)
            row = (iid, (f"{event.frame / fps:.2f}s", event.score, state, "🔒" if event.locked else ""))
            if not same_rows:
                self.tree.insert("", "end", iid=iid, text=row[0], values=row[1])
            elif self._event_tree_rows.get(iid) != row:
                self.tree.item(iid, text=row[0], values=row[1])
            self._event_tree_rows[iid] = row
        if selected_frame is not None and self.tree.exists(str(selected_frame)):
            if self.tree.selection() != (str(selected_frame),):
                self.tree.selection_set(str(selected_frame))
            self.tree.see(str(selected_frame))

    def _tree_selected(self, _event=None) -> None:
        selection = self.tree.selection()
        if not selection:
            return
        frame = int(selection[0])
        self.current_event = next((event for event in self.events if event.frame == frame), None)
        self._refresh_selected_settings()
        if self.current_event:
            offsets = event_offsets(self.current_event, self._current_settings())
            self.source_offset.set(offsets[0] if offsets else 0)
        self._load_current_frame()

    def _load_current_frame(self) -> None:
        if self.current_event is None or not self.video_path.get():
            return
        try:
            actual_frame = self.current_event.frame + int(self.source_offset.get())
            video = Path(self.video_path.get()).expanduser()
            stamp = video.stat()
            identity = (str(video.resolve()), stamp.st_mtime_ns, stamp.st_size,
                        stamp.st_dev, stamp.st_ino)
            if identity != self._source_frame_identity:
                self._close_source_frame_reader()
                reader = _CachedFrameReader(video, capacity=1)
                try:
                    width = int(reader.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(reader.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    if width > 0 and height > 0:
                        frame_bytes = width * height * 3
                        reader.capacity = max(1, min(3, (96 << 20) // frame_bytes))
                except Exception:
                    reader.close()
                    raise
                self._source_frame_reader = reader
                self._source_frame_identity = identity
            self.preview_frame = self._source_frame_reader.read(actual_frame)
            if self._source_reader_idle_after_id is not None:
                self.after_cancel(self._source_reader_idle_after_id)
            self._source_reader_idle_after_id = self.after(3_000, self._close_source_frame_reader)
            self._render_current()
            strokes = event_strokes_for_view(self.current_event, self._current_settings())
            count = sum(stroke.frame_offset == self.source_offset.get() for stroke in strokes)
            self.status.set(
                f"事件第 {self.current_event.frame} 帧，当前素材帧 {actual_frame}，分数 {self.current_event.score}；"
                f"蒙版 {count} 条。"
            )
        except Exception as exc:
            self._close_source_frame_reader()
            self.status.set(str(exc))

    def _refresh_selected_settings(self) -> None:
        event = self.current_event
        self._loading_selected_settings = True
        try:
            self.selected_event_label.set(f"第 {event.frame} 帧" if event else "先从左侧选择一条流星")
            if event:
                resolved = resolve_settings(event, self._current_settings())
                for key, variable in self.selected_setting_vars.items():
                    variable.set(getattr(resolved, key))
            self.selected_custom_button.configure(state="normal" if event and event.use_custom else "disabled")
            for key, (label, title) in self.selected_setting_labels.items():
                overridden = bool(event and event.use_custom and getattr(event, key) is not None)
                label.configure(text=f"{title} · {'单独' if overridden else '全局'}")
            for control in self.selected_setting_widgets:
                control.configure(state=("readonly" if isinstance(control, ttk.Combobox) else "normal")
                                  if event else "disabled")
        finally:
            self._loading_selected_settings = False

    def _selected_settings_changed(self, key: str) -> None:
        if self._loading_selected_settings or self.current_event is None or self.busy:
            return
        event = self.current_event
        event.use_custom = True
        setattr(event, key, self.selected_setting_vars[key].get())
        label, title = self.selected_setting_labels[key]
        label.configure(text=f"{title} · 单独")
        self.selected_custom_button.configure(state="normal")
        self._render_current()
        self._schedule_autosave()

    def _reset_selected_settings(self) -> None:
        if self.busy or self.current_event is None:
            return
        event = self.current_event
        event.use_custom = False
        for key in self.selected_setting_vars:
            setattr(event, key, None)
        self._refresh_selected_settings()
        self._render_current()
        self._schedule_autosave()

    def _current_settings(self) -> EventSettings:
        return EventSettings(
            effect_mode=self.effect_mode.get(),
            local_speed=float(self.local_speed.get()),
            hold_seconds=float(self.hold_seconds.get()),
            fade_seconds=float(self.fade_seconds.get()),
            brightness=float(self.brightness.get()),
            mask_width=int(self.mask_width.get()),
            mask_feather=int(self.mask_feather.get()),
            curve=self.curve.get(),
            curve_start=float(self.curve_start.get()),
            curve_mid=float(self.curve_mid.get()),
            curve_end=float(self.curve_end.get()),
        )

    def _preview_array(self) -> np.ndarray | None:
        if self.preview_frame is None or self.current_event is None:
            return self.preview_frame
        mode = self.preview_mode.get()
        if mode == "original":
            return self.preview_frame.copy()
        try:
            frame = self.current_event.frame + int(self.source_offset.get())
            video = Path(self.video_path.get())
            clean=self.clean_video_path.get()
            paths=(video,Path(clean)) if INPUT_MODES.get(self.input_mode_label.get()) == "clean_video" and clean else (video,)
            identity_parts=[]
            for path in paths:
                stamp=path.stat()
                identity_parts.append((str(path),stamp.st_mtime_ns,stamp.st_size,
                                       stamp.st_dev,stamp.st_ino))
            identity=tuple(identity_parts)
            cache_key=(identity,frame,self.input_mode_label.get())
            background=self._preview_background_cache.get(cache_key)
            if background is None:
                if INPUT_MODES.get(self.input_mode_label.get()) == "clean_video" and self.clean_video_path.get():
                    background = read_video_frame(Path(self.clean_video_path.get()), frame)
                else:
                    reader = _CachedFrameReader(video, capacity=1)
                    try:
                        previous = reader.read(max(0, frame - 1))
                        following = reader.read(min((self.info.frames - 1) if self.info else frame + 1, frame + 1))
                    finally:
                        reader.close()
                    background = ((previous.astype(np.uint16) + following.astype(np.uint16)) // 2).astype(np.uint8)
                if background.nbytes <= 64 << 20:
                    self._preview_background_cache[cache_key]=background
                    while len(self._preview_background_cache)>4 or sum(v.nbytes for v in self._preview_background_cache.values())>64<<20:
                        self._preview_background_cache.pop(next(iter(self._preview_background_cache)))
            settings = resolve_settings(self.current_event, self._current_settings())
            layer = build_residual_layer(self.current_event, self.preview_frame, background, settings, int(self.source_offset.get()))
            if layer is None:
                return self.preview_frame.copy()
            if mode == "residual":
                result = np.zeros_like(self.preview_frame)
                patch = np.clip(layer.residual * 4.0 + 18.0, 0, 255).astype(np.uint8)
                result[layer.y0:layer.y1, layer.x0:layer.x1] = patch
                return result
            result = background.astype(np.float32)
            result[layer.y0:layer.y1, layer.x0:layer.x1] += layer.residual
            return np.clip(result, 0, 255).astype(np.uint8)
        except Exception:
            # The caller reports the read/composite failure in the shared log.
            # Displaying the unmodified frame here made a broken preview look
            # like a blend setting with no effect.
            raise

    def _render_current(self) -> None:
        if self.preview_frame is None or not hasattr(self,'canvas'):return
        from types import SimpleNamespace
        from live_preview import submit
        if not hasattr(self,'_preview_background_cache'):self._preview_background_cache={}
        snapshot=SimpleNamespace(preview_frame=self.preview_frame,current_event=copy.deepcopy(self.current_event),
            mask_visible=self.mask_visible,info=self.info,_preview_background_cache=self._preview_background_cache)
        for name in ('preview_mode','source_offset','video_path','clean_video_path','input_mode_label'):
            value=getattr(self,name).get();setattr(snapshot,name,SimpleNamespace(get=lambda v=value:v))
        settings=self._current_settings();snapshot._current_settings=lambda:settings
        size=(max(1,self.canvas.winfo_width()),max(1,self.canvas.winfo_height()))
        key=(id(self.preview_frame),size,self.preview_mode.get(),self.source_offset.get(),
             self.mask_visible,self.video_path.get(),self.clean_video_path.get(),
             self.input_mode_label.get(),self.current_event.frame if self.current_event else None)
        def work():
            array = VideoMeteorWindow._preview_array(snapshot)
            if array is None :
                return
            rgb = cv2.cvtColor(array, cv2.COLOR_BGR2RGB)
            if snapshot.current_event and snapshot.mask_visible:
                strokes = [
                    stroke for stroke in ensure_event_strokes(snapshot.current_event, snapshot._current_settings())
                    if stroke.frame_offset == int(snapshot.source_offset.get())
                ]
                mask = build_stroke_mask(strokes, rgb.shape[1], rgb.shape[0], snapshot._current_settings())
                alpha = (mask * 0.42)[..., None]
                red = np.zeros_like(rgb, dtype=np.float32)
                red[..., 0] = 255
                rgb = np.uint8(np.clip(rgb.astype(np.float32) * (1.0 - alpha) + red * alpha, 0, 255))
            canvas_width = size[0]
            canvas_height = size[1]
            height, width = rgb.shape[:2]
            scale = min(canvas_width / width, canvas_height / height)
            display_width = max(1, round(width * scale))
            display_height = max(1, round(height * scale))
            x0 = (canvas_width - display_width) // 2
            y0 = (canvas_height - display_height) // 2
            image = Image.fromarray(rgb).resize((display_width, display_height), Image.Resampling.LANCZOS)
            return image,(x0,y0,display_width,display_height)
        def done(result):
            if result is None or self.active_points:return
            image,self.display_box=result
            if self.preview_photo is not None and (self.preview_photo.width(),self.preview_photo.height())==image.size:
                self.preview_photo.paste(image)
            else:self.preview_photo=ImageTk.PhotoImage(image,master=self.canvas)
            item=getattr(self,'_preview_image_item',None)
            if item is None or not self.canvas.type(item):
                self._preview_image_item=self.canvas.create_image(self.display_box[0],self.display_box[1],anchor='nw',image=self.preview_photo)
            else:
                self.canvas.itemconfigure(item,image=self.preview_photo);self.canvas.coords(item,*self.display_box[:2])
            self.canvas.delete('preview_guides')
            self._draw_preview_guides()
        def failed(exc):
            from runtime_log import append_runtime_log
            append_runtime_log('视频预览失败',str(exc));self.status.set('预览失败，请查看运行日志')
        submit(self,key,work,done,failed)

    def _draw_preview_guides(self):
        x0,y0,display_width,display_height=self.display_box
        if self.current_event and self.mask_visible:
            for stroke in ensure_event_strokes(self.current_event, self._current_settings()):
                if stroke.frame_offset != int(self.source_offset.get()) or len(stroke.points) < 1:
                    continue
                coords = [value for point in stroke.points for value in (x0 + point[0] * display_width, y0 + point[1] * display_height)]
                if len(coords) >= 4:
                    self.canvas.create_line(*coords, fill="#75ff8a" if stroke.locked else ("#ff9f0a" if stroke.erase else "#ff453a"), width=2, smooth=True,tags="preview_guides")

    def _canvas_normalized(self, x: int, y: int) -> tuple[float, float] | None:
        x0, y0, width, height = self.display_box
        if not (x0 <= x <= x0 + width and y0 <= y <= y0 + height):
            return None
        return ((x - x0) / max(1, width), (y - y0) / max(1, height))

    def _push_history(self) -> None:
        if self.current_event is None:
            return
        frame = self.current_event.frame
        self.history.setdefault(frame, []).append(copy.deepcopy(ensure_event_strokes(self.current_event, self._current_settings())))
        self.history[frame] = self.history[frame][-50:]
        self.redo_history[frame] = []

    def _stroke_start(self, event) -> None:
        point = self._canvas_normalized(event.x, event.y)
        if self.busy or self.current_event is None or point is None:
            return
        self._push_history()
        key = (self.current_event.frame, int(self.source_offset.get()))
        normalized = [point[0], point[1]]
        if event.state & 0x0001 and key in self.shift_anchors:
            self.active_points = [self.shift_anchors[key], normalized]
        else:
            self.active_points = [normalized]
        self.active_canvas_points = [(event.x, event.y)]
        self.active_item = self.canvas.create_line(event.x, event.y, event.x, event.y, fill="#ff9f0a" if self.edit_mode.get() == "eraser" else "#ff453a", width=3, smooth=True)

    def _stroke_move(self, event) -> None:
        if not self.active_points:
            return
        point = self._canvas_normalized(event.x, event.y)
        if point is None:
            return
        if math.hypot(point[0] - self.active_points[-1][0], point[1] - self.active_points[-1][1]) > 0.001:
            self.active_points.append([point[0], point[1]])
            self.active_canvas_points.append((event.x, event.y))
            if self.active_item and len(self.active_canvas_points) >= 2:
                self.canvas.coords(self.active_item, *[v for p in self.active_canvas_points for v in p])

    def _stroke_end(self, event) -> None:
        if self.current_event is None or not self.active_points:
            return
        point = self._canvas_normalized(event.x, event.y)
        if point is not None and (len(self.active_points) == 1 or point != tuple(self.active_points[-1])):
            self.active_points.append([point[0], point[1]])
        points = self.active_points
        self.active_points = []
        self.active_canvas_points = []
        self.active_item = None
        if not points:
            self._render_current()
            return
        mode = self.edit_mode.get()
        stroke = VideoStroke(
            points=points,
            width=int(self.eraser_width.get() if mode == "eraser" else self.brush_width.get()),
            feather=int(self.brush_feather.get()),
            erase=mode == "eraser",
            frame_offset=int(self.source_offset.get()),
        )
        ensure_event_strokes(self.current_event, self._current_settings()).append(stroke)
        self.shift_anchors[(self.current_event.frame, int(self.source_offset.get()))] = points[-1]
        self.current_event.accepted = True
        self.current_event.decision = "accepted"
        self._populate_tree()
        self._render_current()
        self._schedule_autosave()

    @staticmethod
    def _point_stroke_distance(point: tuple[float, float], stroke: VideoStroke) -> float:
        if not stroke.points:
            return 999.0
        if len(stroke.points) == 1:
            return math.hypot(point[0] - stroke.points[0][0], point[1] - stroke.points[0][1])
        best = 999.0
        for first, second in zip(stroke.points, stroke.points[1:]):
            dx, dy = second[0] - first[0], second[1] - first[1]
            denom = dx * dx + dy * dy
            t = 0.0 if denom == 0 else float(np.clip(((point[0] - first[0]) * dx + (point[1] - first[1]) * dy) / denom, 0, 1))
            best = min(best, math.hypot(point[0] - first[0] - t * dx, point[1] - first[1] - t * dy))
        return best

    def _show_stroke_menu(self, event) -> None:
        point = self._canvas_normalized(event.x, event.y)
        if self.current_event is None or point is None:
            return
        strokes = ensure_event_strokes(self.current_event, self._current_settings())
        candidates = [(self._point_stroke_distance(point, stroke), index) for index, stroke in enumerate(strokes) if stroke.frame_offset == int(self.source_offset.get())]
        if not candidates or min(candidates)[0] > 0.045:
            return
        self.context_stroke_index = min(candidates)[1]
        self.mask_menu.tk_popup(event.x_root, event.y_root)

    def _delete_stroke_at(self, event) -> str:
        point = self._canvas_normalized(event.x, event.y)
        if self.current_event is None or point is None:
            return "break"
        strokes = ensure_event_strokes(self.current_event, self._current_settings())
        candidates = [(self._point_stroke_distance(point, stroke), index) for index, stroke in enumerate(strokes) if stroke.frame_offset == int(self.source_offset.get())]
        if candidates and min(candidates)[0] <= 0.045:
            self.context_stroke_index = min(candidates)[1]
            self._delete_context_stroke()
        return "break"

    def _delete_context_stroke(self) -> None:
        if self.current_event is None or self.context_stroke_index is None:
            return
        strokes = ensure_event_strokes(self.current_event, self._current_settings())
        if 0 <= self.context_stroke_index < len(strokes) and not strokes[self.context_stroke_index].locked:
            self._push_history()
            del strokes[self.context_stroke_index]
            self._render_current()
            self._schedule_autosave()

    def _toggle_context_stroke_lock(self) -> None:
        if self.current_event is None or self.context_stroke_index is None:
            return
        strokes = ensure_event_strokes(self.current_event, self._current_settings())
        if 0 <= self.context_stroke_index < len(strokes):
            strokes[self.context_stroke_index].locked = not strokes[self.context_stroke_index].locked
            self._render_current()
            self._schedule_autosave()

    def undo_mask(self) -> None:
        if self.busy or self.current_event is None:
            return
        frame = self.current_event.frame
        stack = self.history.get(frame, [])
        if not stack:
            return
        self.redo_history.setdefault(frame, []).append(copy.deepcopy(ensure_event_strokes(self.current_event, self._current_settings())))
        self.current_event.strokes = stack.pop()
        self.current_event.lines = []
        self._render_current()
        self._schedule_autosave()

    def redo_mask(self) -> None:
        if self.busy or self.current_event is None:
            return
        frame = self.current_event.frame
        stack = self.redo_history.get(frame, [])
        if not stack:
            return
        self.history.setdefault(frame, []).append(copy.deepcopy(ensure_event_strokes(self.current_event, self._current_settings())))
        self.current_event.strokes = stack.pop()
        self.current_event.lines = []
        self._render_current()
        self._schedule_autosave()

    def _set_tool(self, mode: str) -> None:
        self.edit_mode.set(mode)
        self._tool_changed()

    def _set_preview_mode(self, mode: str) -> None:
        self.preview_mode.set(mode)
        self._render_current()

    def _cancel_active_stroke(self) -> None:
        self.active_points = []
        self.active_canvas_points = []
        self.active_item = None
        self._render_current()

    def _tool_changed(self) -> None:
        self._schedule_autosave()

    def _change_tool_width(self, delta: int) -> None:
        variable = self.eraser_width if self.edit_mode.get() == "eraser" else self.brush_width
        variable.set(int(np.clip(variable.get() + delta, 2, 240)))

    def _change_feather(self, delta: int) -> None:
        self.brush_feather.set(int(np.clip(self.brush_feather.get() + delta, 0, 100)))

    def _temporary_alt_press(self, _event=None) -> None:
        if self.alt_previous_mode is None:
            self.alt_previous_mode = self.edit_mode.get()
            self.edit_mode.set("eraser" if self.alt_previous_mode == "brush" else "brush")

    def _temporary_alt_release(self, _event=None) -> None:
        if self.alt_previous_mode is not None:
            self.edit_mode.set(self.alt_previous_mode)
            self.alt_previous_mode = None

    def _mask_hold_press(self, _event=None) -> None:
        if self.mask_visible:
            self.mask_visible = False
            self._render_current()

    def _mask_hold_release(self, _event=None) -> None:
        if not self.mask_visible:
            self.mask_visible = True
            self._render_current()

    def _update_brush_cursor(self, event) -> None:
        if self._canvas_normalized(event.x, event.y) is None:
            self._hide_brush_cursor()
            return
        if self.cursor_item is not None:
            self.canvas.delete(self.cursor_item)
        x0, _y0, display_width, _display_height = self.display_box
        source_width = self.preview_frame.shape[1] if self.preview_frame is not None else max(1, display_width)
        width = self.eraser_width.get() if self.edit_mode.get() == "eraser" else self.brush_width.get()
        radius = max(2.0, width * display_width / source_width / 2.0)
        color = "#ffb340" if self.edit_mode.get() == "eraser" else "#ffffff"
        self.cursor_item = self.canvas.create_oval(event.x - radius, event.y - radius, event.x + radius, event.y + radius, outline=color, width=2)

    def _hide_brush_cursor(self, _event=None) -> None:
        if self.cursor_item is not None:
            self.canvas.delete(self.cursor_item)
            self.cursor_item = None

    def _change_source_offset(self, delta: int) -> None:
        if self.current_event is None:
            return
        offsets = event_offsets(self.current_event, self._current_settings())
        current = int(self.source_offset.get())
        if current not in offsets:
            target = offsets[0]
        else:
            target = offsets[int(np.clip(offsets.index(current) + delta, 0, len(offsets) - 1))]
        self.source_offset.set(target)
        self._load_current_frame()

    def merge_selected_events(self) -> None:
        if self.busy:
            return
        frames = sorted(int(item) for item in self.tree.selection())
        selected = [event for event in self.events if event.frame in frames]
        if len(selected) < 2:
            messagebox.showinfo(self.title(), "请在左侧用 Ctrl/Shift 选择至少两个连续流星帧")
            return
        if any(second.frame - first.frame > 2 for first, second in zip(selected, selected[1:])):
            messagebox.showwarning(self.title(), "只能合并相邻或间隔一帧的候选")
            return
        start = selected[0].frame
        merged_strokes: list[VideoStroke] = []
        for item in selected:
            for stroke in ensure_event_strokes(item, self._current_settings()):
                copied = copy.deepcopy(stroke)
                copied.frame_offset += item.frame - start
                merged_strokes.append(copied)
        merged = copy.deepcopy(selected[0])
        merged.frame = start
        merged.score = max(event.score for event in selected)
        merged.lines = []
        merged.strokes = merged_strokes
        merged.accepted = True
        merged.decision = "accepted"
        self.events = [event for event in self.events if event not in selected] + [merged]
        self.events.sort(key=lambda event: event.frame)
        self.current_event = merged
        self.source_offset.set(event_offsets(merged, self._current_settings())[0])
        self._populate_tree()
        self.tree.selection_set(str(merged.frame))
        self._load_current_frame()
        self._schedule_autosave()

    def split_current_event(self) -> None:
        if self.busy or self.current_event is None:
            return
        strokes = ensure_event_strokes(self.current_event, self._current_settings())
        offsets = sorted({stroke.frame_offset for stroke in strokes})
        if len(offsets) < 2:
            messagebox.showinfo(self.title(), "当前事件只有一个素材帧，无需拆分")
            return
        original = self.current_event
        split: list[VideoEvent] = []
        for offset in offsets:
            item = copy.deepcopy(original)
            item.frame = original.frame + offset
            item.lines = []
            item.strokes = []
            for stroke in strokes:
                if stroke.frame_offset == offset:
                    copied = copy.deepcopy(stroke)
                    copied.frame_offset = 0
                    item.strokes.append(copied)
            split.append(item)
        self.events = [event for event in self.events if event is not original] + split
        self.events.sort(key=lambda event: event.frame)
        self.current_event = split[0]
        self.source_offset.set(0)
        self._populate_tree()
        self.tree.selection_set(str(split[0].frame))
        self._load_current_frame()
        self._schedule_autosave()

    def accept_current(self) -> None:
        if self.busy or self.current_event is None:
            return
        self.current_event.accepted = True
        self.current_event.decision = "accepted"
        self._populate_tree()
        self._render_current()
        self._schedule_autosave()

    def reject_current(self) -> None:
        if self.busy or self.current_event is None or self.current_event.locked:
            return
        self.current_event.accepted = False
        self.current_event.decision = "rejected"
        self._populate_tree()
        self._render_current()
        self._schedule_autosave()

    def toggle_lock(self) -> None:
        if self.busy or self.current_event is None:
            return
        self.current_event.locked = not self.current_event.locked
        if self.current_event.locked:
            self.current_event.accepted = True
            self.current_event.decision = "accepted"
        self._populate_tree()
        self._render_current()
        self._schedule_autosave()

    def _select_relative(self, delta: int) -> None:
        children = self.tree.get_children()
        if not children:
            return
        current = self.tree.selection()
        index = children.index(current[0]) if current and current[0] in children else 0
        target = children[int(np.clip(index + delta, 0, len(children) - 1))]
        self.tree.selection_set(target)
        self.tree.see(target)
        self._tree_selected()

    def add_manual_event(self) -> None:
        if self.busy:
            return
        if self.info is None:
            messagebox.showwarning(self.title(), "请先分析或载入一个视频项目")
            return
        frame = self.current_event.frame if self.current_event else 0
        value = simpledialog.askinteger("手工添加流星", "帧编号", initialvalue=frame, minvalue=0, maxvalue=self.info.frames - 1, parent=self)
        if value is None:
            return
        existing = next((event for event in self.events if event.frame == value), None)
        if existing is None:
            existing = VideoEvent(value, 100, accepted=True, locked=True, decision="accepted")
            self.events.append(existing)
            self.events.sort(key=lambda event: event.frame)
        self.current_event = existing
        self._populate_tree()
        self.tree.selection_set(str(value))
        self.tree.see(str(value))
        self._load_current_frame()
        self._schedule_autosave()

    def edit_current_settings(self) -> None:
        if self.current_event is None:
            messagebox.showwarning(self.title(), "请先选择一个候选")
            return
        event = self.current_event
        defaults = self._current_settings()
        resolved = resolve_settings(event, defaults)
        dialog = tk.Toplevel(self)
        dialog.title(f"第 {event.frame} 帧 — 单独参数")
        dialog.transient(self)
        dialog.grab_set()
        use_custom = tk.BooleanVar(value=event.use_custom)
        variables = {
            "effect_mode": tk.StringVar(value=resolved.effect_mode),
            "local_speed": tk.DoubleVar(value=resolved.local_speed),
            "hold_seconds": tk.DoubleVar(value=resolved.hold_seconds),
            "fade_seconds": tk.DoubleVar(value=resolved.fade_seconds),
            "brightness": tk.DoubleVar(value=resolved.brightness),
            "mask_width": tk.IntVar(value=resolved.mask_width),
            "mask_feather": tk.IntVar(value=resolved.mask_feather),
            "curve": tk.StringVar(value=resolved.curve),
            "curve_start": tk.DoubleVar(value=resolved.curve_start),
            "curve_mid": tk.DoubleVar(value=resolved.curve_mid),
            "curve_end": tk.DoubleVar(value=resolved.curve_end),
        }
        frame = ttk.Frame(dialog, padding=12)
        frame.pack(fill="both", expand=True)
        ttk.Checkbutton(frame, text="当前流星使用单独参数", variable=use_custom).grid(row=0, column=0, columnspan=2, sticky="w")
        fields = (
            ("效果模式", "effect_mode", EFFECT_MODES),
            ("局部速度(%)", "local_speed", None),
            ("清晰停留(秒)", "hold_seconds", None),
            ("淡出时间(秒)", "fade_seconds", None),
            ("亮度", "brightness", None),
            ("蒙版宽度", "mask_width", None),
            ("蒙版羽化", "mask_feather", None),
            ("时间曲线", "curve", CURVE_MODES),
            ("起始速度", "curve_start", None),
            ("中段速度", "curve_mid", None),
            ("结束速度", "curve_end", None),
        )
        for row, (label, key, choices) in enumerate(fields, start=1):
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=3)
            if choices:
                ttk.Combobox(frame, textvariable=variables[key], values=choices, state="readonly").grid(row=row, column=1, sticky="ew")
            else:
                ttk.Entry(frame, textvariable=variables[key]).grid(row=row, column=1, sticky="ew")
        frame.columnconfigure(1, weight=1)

        def save() -> None:
            event.use_custom = bool(use_custom.get())
            if event.use_custom:
                for key, variable in variables.items():
                    setattr(event, key, variable.get())
            dialog.destroy()
            self._render_current()
            self._schedule_autosave()

        buttons = ttk.Frame(frame)
        buttons.grid(row=len(fields) + 1, column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(buttons, text="取消", command=dialog.destroy).pack(side="right")
        ttk.Button(buttons, text="保存", command=save).pack(side="right", padx=6)
        from action_icons import iconize_actions
        iconize_actions(dialog)

    def _global_parameter_changed(self) -> None:
        self._refresh_selected_settings()
        self._render_current()
        self._schedule_autosave()

    def _project_data(self) -> dict:
        return {
            "version": VIDEO_PROJECT_VERSION,
            "app": "Meteor Studio",
            "video_path": self.video_path.get(),
            "clean_video_path": self.clean_video_path.get(),
            "output_dir": self.output_dir.get(),
            "input_mode": INPUT_MODES.get(self.input_mode_label.get(), "single"),
            "threshold": int(self.threshold.get()),
            "ignore_bottom": float(self.ignore_bottom.get()),
            "info": asdict(self.info) if self.info else None,
            "defaults": asdict(self._current_settings()),
            "overall_speed": float(self.overall_speed.get()),
            "keep_audio": bool(self.keep_audio.get()),
            "encoding_quality": self.encoding_quality.get(),
            "playback_mode": self.playback_mode.get(),
            "use_base_clip": bool(self.use_base_clip.get()),
            "base_event_frame": self.base_event_frame,
            "retain_finished": bool(self.retain_finished.get()),
            "editor": {
                "mode": self.edit_mode.get(),
                "brush_width": int(self.brush_width.get()),
                "eraser_width": int(self.eraser_width.get()),
                "feather": int(self.brush_feather.get()),
            },
            "events": [asdict(event) for event in self.events],
        }

    def _apply_project_data(self, data: dict) -> None:
        self.video_path.set(data.get("video_path", ""))
        self.clean_video_path.set(data.get("clean_video_path", ""))
        self.output_dir.set(data.get("output_dir", ""))
        mode_code = data.get("input_mode", "single")
        self.input_mode_label.set(next((label for label, code in INPUT_MODES.items() if code == mode_code), next(iter(INPUT_MODES))))
        self.threshold.set(int(data.get("threshold", 72)))
        self.ignore_bottom.set(float(data.get("ignore_bottom", 15.0)))
        info = data.get("info")
        self.info = VideoInfo(**info) if info else None
        defaults = data.get("defaults", {})
        for key, variable in (
            ("effect_mode", self.effect_mode), ("local_speed", self.local_speed),
            ("hold_seconds", self.hold_seconds), ("fade_seconds", self.fade_seconds),
            ("brightness", self.brightness), ("mask_width", self.mask_width),
            ("mask_feather", self.mask_feather), ("curve", self.curve),
            ("curve_start", self.curve_start), ("curve_mid", self.curve_mid),
            ("curve_end", self.curve_end),
        ):
            if key in defaults:
                variable.set(defaults[key])
        self.overall_speed.set(float(data.get("overall_speed", 100.0)))
        self.keep_audio.set(bool(data.get("keep_audio", False)))
        self.encoding_quality.set(data.get("encoding_quality", ENCODING_QUALITIES[0]))
        self.playback_mode.set(data.get("playback_mode", PLAYBACK_MODES[0]))
        self.use_base_clip.set(bool(data.get("use_base_clip", True)))
        self.base_event_frame = data.get("base_event_frame")
        self.base_clip_label.set(f"底片段：第 {self.base_event_frame} 帧" if self.base_event_frame is not None else "默认：第一颗已确认流星")
        self.advanced_input_open.set(mode_code == "clean_video")
        self._sync_advanced_input()
        self.retain_finished.set(bool(data.get("retain_finished", False)))
        editor = data.get("editor", {})
        self.edit_mode.set(editor.get("mode", "brush"))
        self.brush_width.set(int(editor.get("brush_width", 24)))
        self.eraser_width.set(int(editor.get("eraser_width", 42)))
        self.brush_feather.set(int(editor.get("feather", 14)))
        self.events = []
        for raw in data.get("events", []):
            item = dict(raw)
            item["strokes"] = [decode_stroke(stroke) for stroke in item.get("strokes", [])]
            self.events.append(VideoEvent(**item))
        self.current_event = None
        self.preview_frame = None
        self._mode_changed()
        self._populate_tree()
        if self.video_path.get().strip():
            self.preview_mode.set("original")
            self._show_first_frame()
        else:
            self.status.set(f"已载入视频项目：{len(self.events)} 个候选")

    def _schedule_autosave(self) -> None:
        if not hasattr(self, "autosave_file"):
            return
        if self.autosave_after_id:
            self.after_cancel(self.autosave_after_id)
        self.autosave_after_id = self.after(900, self._write_autosave)

    def _write_autosave(self) -> None:
        self.autosave_after_id = None
        try:
            data = json.dumps(self._project_data(), ensure_ascii=False, indent=2)
            temporary = self.autosave_file.with_suffix(".writing.json")
            temporary.write_text(data, encoding="utf-8")
            temporary.replace(self.autosave_file)
        except Exception as exc:
            append_runtime_log("视频项目自动保存失败", traceback.format_exc())
            self.status.set(f"自动保存失败：{exc}")

    def _return_to_composer(self) -> None:
        master = self.master
        self._request_close()
        if not self.winfo_exists() and hasattr(master, "show_composite_workspace"):
            master.show_composite_workspace()

    def _request_close(self) -> None:
        if self.busy and not messagebox.askyesno(
            "视频任务正在运行",
            "分析或导出尚未完成。关闭会取消任务，并移除未完成的视频文件。确定关闭吗？",
            parent=self,
        ):
            return
        if self.autosave_after_id is not None:
            try:
                self.after_cancel(self.autosave_after_id)
            except tk.TclError:
                pass
            self.autosave_after_id = None
        self._write_autosave()
        self.background_tasks.shutdown(wait=False)
        self.destroy()

    def _restore_autosave(self) -> None:
        if not self.autosave_file.is_file():
            return
        try:
            self._apply_project_data(json.loads(self.autosave_file.read_text(encoding="utf-8")))
            self.status.set("已自动恢复上次视频项目")
        except Exception:
            append_runtime_log("视频项目自动恢复失败", traceback.format_exc())
            self.status.set("自动恢复失败；可从运行日志复制详细信息")

    def save_project(self) -> None:
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("流星影像项目", "*.json")], initialfile="流星视频项目.json")
        if path:
            Path(path).write_text(json.dumps(self._project_data(), ensure_ascii=False, indent=2), encoding="utf-8")
            self.status.set(f"项目已保存：{path}")

    def load_project(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("流星影像项目", "*.json"), ("所有文件", "*.*")])
        if not path:
            return
        try:
            self._apply_project_data(json.loads(Path(path).read_text(encoding="utf-8")))
        except Exception as exc:
            show_copyable_error(self.title(), f"载入失败：{exc}", parent=self)

    def _select_base_clip(self) -> None:
        if self.current_event is None or not self.current_event.accepted:
            self.status.set("请先在候选列表选中一颗已确认的流星")
            return
        self.base_event_frame = self.current_event.frame
        fps = self.info.fps if self.info else 0
        self.base_clip_label.set(f"底片段：第 {self.base_event_frame} 帧" +
                                 (f"（{self.base_event_frame / fps:.2f} 秒）" if fps else ""))
        self._schedule_autosave()

    def preview_same_screen(self) -> None:
        if self.busy:
            return
        self._close_same_screen_preview()
        try:
            video, clean = self._validate_input_paths()
            defaults = self._current_settings()
            events = copy.deepcopy(self.events)
            retain_finished = bool(self.retain_finished.get())
            playable = self._playable_events()
            if not playable:
                raise ValueError("请先确认至少一颗流星")
            base_requested = bool(self.use_base_clip.get())
            base_frame = self._resolve_base_event_frame(playable, base_requested)
        except Exception as exc:
            show_copyable_error(self.title(), str(exc), parent=self)
            return

        def worker(token: CancellationToken) -> tuple:
            def progress(value: float, message: str) -> None:
                token.raise_if_cancelled()
                self.work_queue.put(("progress", value, message))
            info, clips = prepare_layers(video, clean, events, defaults, progress)
            base_clip = next((clip for clip in clips if clip.start_frame == base_frame), None)
            if base_requested and base_clip is None:
                raise ValueError("选定的底片段没有可用亮度层")
            suppressed = (suppressed_source_clips(video, clean, events, defaults, info,
                          base_clip, clips, progress) if base_requested else [])
            background = fixed_video_background(video, clean, info, clips) if not base_requested else None
            token.raise_if_cancelled()
            return "same_screen_preview", background, clips, info, retain_finished, video, base_frame, suppressed

        self._start_worker(worker, "准备同屏预览…")

    def _show_same_screen_preview(self, background: np.ndarray | None,
                                  clips: list[EventClip], info: VideoInfo,
                                  retain_finished: bool = False,
                                  video: Path | None = None,
                                  base_frame: int | None = None,
                                  suppressed_clips: list[EventClip] | None = None) -> None:
        if not clips:
            raise ValueError("确认的候选中没有可播放的真实流星亮度层")
        previous = getattr(self, "_same_screen_preview_close", None)
        if previous is not None:
            previous()
        producer = SameScreenPreview(background, clips, info, retain_finished,
                                     video, base_frame, suppressed_clips)
        width, height = producer.size
        viewer = tk.Toplevel(self)
        viewer.title("\u6d41\u661f\u540c\u5c4f\u64ad\u653e\u9884\u89c8")
        viewer.geometry(f"{max(width, 440)}x{max(height + 86, 330)}")
        viewer.minsize(360, 280)
        mode = "原片段" if producer.dynamic else "固定底图"
        info_text = tk.StringVar(value=f"{mode} 准备画面…")
        toolbar = ttk.Frame(viewer)
        toolbar.pack(fill="x", padx=6, pady=(3, 0))
        canvas = tk.Canvas(viewer, width=width, height=height,
                           highlightthickness=0, background="#242424")
        canvas.pack(fill="both", expand=True)
        timeline = ttk.Frame(viewer)
        timeline.pack(fill="x", padx=6, pady=(0, 4))
        playing = True
        frame_index = 0
        displayed = -1
        deadline = time.monotonic()
        photo = None
        image_item = None
        timer = None
        closed = False
        failed = False
        scrubbing = False
        position = tk.DoubleVar(value=0)
        last_frame = None

        def button_icon(kind: str) -> ImageTk.PhotoImage:
            art = Image.new("RGBA", (64, 64))
            draw = ImageDraw.Draw(art)
            white = "#dce2e6"
            if kind == "play":
                draw.polygon([(21, 12), (51, 32), (21, 52)], fill=white)
            elif kind == "pause":
                draw.rectangle((15, 13, 25, 51), fill=white)
                draw.rectangle((39, 13, 49, 51), fill=white)
            else:
                draw.rectangle((12, 13, 19, 51), fill=white)
                draw.polygon([(20, 32), (49, 12), (49, 52)], fill=white)
            return ImageTk.PhotoImage(art.resize((20, 20), Image.Resampling.LANCZOS), master=viewer)

        icons = {name: button_icon(name) for name in ("play", "pause", "start")}

        def show_frame(index: int, frame: np.ndarray) -> None:
            nonlocal photo, image_item, last_frame
            last_frame = frame
            display = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            area_w = max(1, canvas.winfo_width())
            area_h = max(1, canvas.winfo_height())
            factor = min(area_w / width, area_h / height)
            drawn = (max(1, round(width * factor)), max(1, round(height * factor)))
            if drawn != (width, height):
                display = display.resize(drawn, Image.Resampling.BILINEAR)
            photo = ImageTk.PhotoImage(display, master=canvas)
            x, y = area_w // 2, area_h // 2
            if image_item is None:
                image_item = canvas.create_image(x, y, anchor="center", image=photo)
            else:
                canvas.coords(image_item, x, y)
                canvas.itemconfigure(image_item, image=photo)
            info_text.set(f"{mode} {index / producer.fps:.2f}/{producer.total / producer.fps:.2f}s"
                          + (" 暂停" if not playing else ""))

        def close() -> None:
            nonlocal closed
            if closed:
                return
            closed = True
            if getattr(self, "_same_screen_preview_close", None) is close:
                self._same_screen_preview_close = None
            if timer is not None:
                try:
                    viewer.after_cancel(timer)
                except tk.TclError:
                    pass
            producer.close()
            if viewer.winfo_exists():
                viewer.destroy()

        def jump(index: int) -> None:
            nonlocal frame_index, deadline, displayed
            if failed:
                return
            frame_index = max(0, min(producer.total - 1, index))
            displayed = -1
            deadline = time.monotonic()
            producer.request(frame_index)

        def toggle() -> None:
            nonlocal playing, deadline, frame_index
            if failed:
                return
            playing = not playing
            if displayed >= 0:
                frame_index = ((displayed + 1) % producer.total if playing else displayed)
            deadline = time.monotonic() + (1.0 / producer.fps if playing else 0)
            play_button.configure(image=icons["pause" if playing else "play"])
            if displayed >= 0 and last_frame is not None:
                show_frame(displayed, last_frame)
            producer.request(frame_index)

        start_button = ttk.Button(toolbar, image=icons["start"], width=3, command=lambda: jump(0))
        start_button.pack(side="right")
        start_button.configure(takefocus=True)
        play_button = ttk.Button(toolbar, image=icons["pause"], width=3, command=toggle)
        play_button.pack(side="right", padx=(0, 3))
        play_button.configure(takefocus=True)
        ttk.Label(toolbar, textvariable=info_text).pack(side="left", fill="x", expand=True)
        seek = ttk.Scale(timeline, from_=0, to=max(0, producer.total - 1),
                         orient="horizontal", variable=position,
                         command=lambda value: scrub_to(value) if scrubbing else None)
        seek.pack(side="left", fill="x", expand=True)
        seek.bind("<ButtonPress-1>", lambda _event: set_scrubbing(True))
        seek.bind("<ButtonRelease-1>", lambda _event: set_scrubbing(False))

        def scrub_to(value: str) -> None:
            jump(round(float(value)))

        def set_scrubbing(active: bool) -> None:
            nonlocal scrubbing
            scrubbing = active
            if active and playing:
                toggle()
            if not active:
                jump(round(float(position.get())))

        def key_control(event: tk.Event) -> str | None:
            if event.keysym == "Escape":
                close()
            elif failed:
                return "break"
            elif event.keysym == "space":
                toggle()
            elif event.keysym in ("Left", "Right"):
                if playing:
                    toggle()
                jump((displayed if displayed >= 0 else frame_index) +
                     (-1 if event.keysym == "Left" else 1))
            else:
                return None
            return "break"

        viewer.bind("<KeyPress>", key_control)
        for control in (seek, play_button, start_button):
            control.bind("<KeyPress>", key_control)
        canvas.bind("<Configure>", lambda _event: show_frame(displayed, last_frame)
                    if last_frame is not None and displayed >= 0 else None)

        def tick() -> None:
            nonlocal timer, frame_index, displayed, deadline, photo, image_item, failed
            if closed:
                return
            if producer.error is not None:
                failed = True
                message = f"{mode}预览失败：{producer.error}"
                info_text.set("预览失败 · 请查看运行日志")
                play_button.configure(state="disabled")
                start_button.configure(state="disabled")
                seek.configure(state="disabled")
                producer.close()
                show_copyable_error(viewer.title(), message, parent=viewer)
                return
            now = time.monotonic()
            if scrubbing:
                producer.request(frame_index)
            if (not scrubbing or displayed < 0) and (displayed < 0 or (playing and now >= deadline)):
                producer.request(frame_index)
                frame = producer.get(frame_index)
                if frame is not None:
                    displayed = frame_index
                    if not scrubbing:
                        position.set(frame_index)
                    show_frame(frame_index, frame)
                    if playing:
                        frame_index = (frame_index + 1) % producer.total
                        # Accumulate ideal presentation times; resync after a
                        # genuinely late decode instead of rushing catch-up frames.
                        interval = 1.0 / producer.fps
                        next_deadline = deadline + interval
                        presented_at = time.monotonic()
                        deadline = (presented_at + interval if
                                    presented_at > next_deadline + interval * .25
                                    else next_deadline)
                        producer.request(frame_index)
            now = time.monotonic()
            delay = (10 if displayed < 0 or scrubbing or (playing and now >= deadline)
                     else max(1, round((deadline - now) * 1000)) if playing else 80)
            timer = viewer.after(delay, tick)

        viewer.protocol("WM_DELETE_WINDOW", close)
        viewer.bind("<Destroy>", lambda event: close() if event.widget is viewer else None)
        self._same_screen_preview_close = close
        producer.request(0)
        tick()

    def export(self) -> None:
        if self.busy:
            return
        try:
            video, clean, output_dir = self._validate_paths()
            accepted = self._playable_events()
            if not accepted:
                raise ValueError("没有已确认的流星候选")
            defaults = self._current_settings()
            speed = float(self.overall_speed.get()) / 100.0
            if speed <= 0:
                raise ValueError("整体速度必须大于0")
            keep_audio = bool(self.keep_audio.get())
            encoding_quality = self.encoding_quality.get()
            same_screen = self.playback_mode.get() == PLAYBACK_MODES[1]
            retain_finished = bool(self.retain_finished.get())
            base_requested = same_screen and bool(self.use_base_clip.get())
            base_frame = self._resolve_base_event_frame(accepted, base_requested)
            if same_screen:
                keep_audio = False
            events_snapshot = [VideoEvent(**json.loads(json.dumps(asdict(event)))) for event in self.events]
        except Exception as exc:
            show_copyable_error(self.title(), str(exc), parent=self)
            return
        if ffmpeg_executable() is None:
            from toolbox import require_software
            if require_software(self, ("ffmpeg",)) is None:
                self.status.set("已取消，配置 FFmpeg 后可重新导出。")
                return
        suffix = "meteor_same_screen" if same_screen else "meteor_dynamic"
        render_dir = unique_path(output_dir / f"{video.stem}_{suffix}_{datetime.now():%Y%m%d_%H%M%S}")
        output_path = render_dir / f"{video.stem}_{suffix}.mp4"

        def worker(token: CancellationToken) -> tuple:
            def progress(value: float, text: str) -> None:
                token.raise_if_cancelled()
                self.work_queue.put(("progress", value, text))

            info, clips = prepare_layers(
                video, clean, events_snapshot, defaults,
                progress,
            )
            if len(clips) != len(accepted):
                self.work_queue.put(("progress", 24.0, f"警告：{len(accepted) - len(clips)} 个候选没有提取到有效亮度层"))
            base_clip = next((clip for clip in clips if clip.start_frame == base_frame), None)
            if base_requested and base_clip is None:
                raise ValueError("选定的底片段没有可用亮度层")
            suppressed = (suppressed_source_clips(video, clean, events_snapshot, defaults,
                          info, base_clip, clips, progress) if base_requested else [])
            background = fixed_video_background(video, clean, info, clips) if same_screen and not base_requested else None
            result = render_video(
                video, output_path, info, clips, speed, keep_audio,
                progress,
                encoding_quality,
                same_screen=same_screen, fixed_background=background,
                retain_finished=retain_finished,
                base_clip_frame=base_frame,
                suppressed_clips=suppressed,
                log_error=append_runtime_log,
            )
            token.raise_if_cancelled()
            return "export_done", result, len(clips)

        self._start_worker(worker, "开始准备流星亮度层…")

    def _poll_queue(self) -> None:
        try:
            while True:
                item = self.work_queue.get_nowait()
                kind = item[0]
                if kind == "progress":
                    if self.cancel_pending:
                        continue
                    _, value, text = item
                    self.progress["value"] = value
                    self.status.set(text)
                elif kind == "analysis_done":
                    if self.cancel_pending:
                        continue
                    _, self.info, self.events = item
                    self.busy = False
                    self.cancel_button.configure(state="disabled")
                    self.analyze_button.configure(state="normal")
                    self.export_button.configure(state="normal")
                    self.current_event = None
                    self.preview_frame = None
                    self._apply_threshold()
                    accepted = sum(event.accepted for event in self.events)
                    self.status.set(f"分析完成：{len(self.events)} 个候选，当前自动保留 {accepted} 个。请逐个审核。")
                    self.progress["value"] = 100
                    self._schedule_autosave()
                elif kind == "export_done":
                    if self.cancel_pending:
                        continue
                    _, result, count = item
                    self.busy = False
                    self.cancel_button.configure(state="disabled")
                    self.analyze_button.configure(state="normal")
                    self.export_button.configure(state="normal")
                    self.progress["value"] = 100
                    self.last_output_path = Path(result)
                    self.open_result_button.configure(state="normal")
                    self.status.set(f"导出完成：{result}")
                elif kind == "same_screen_preview":
                    if self.cancel_pending:
                        continue
                    _, background, clips, info, retain_finished, video, base_frame, suppressed = item
                    self.busy = False
                    self.cancel_button.configure(state="disabled")
                    self.analyze_button.configure(state="normal")
                    self.export_button.configure(state="normal")
                    self._show_same_screen_preview(background, clips, info, retain_finished,
                                                   video, base_frame, suppressed)
                    self.status.set("同屏预览已打开")
                elif kind == "error":
                    if self.cancel_pending:
                        continue
                    _, text, details = item
                    self.busy = False
                    self.cancel_button.configure(state="disabled")
                    self.analyze_button.configure(state="normal")
                    self.export_button.configure(state="normal")
                    self.status.set("处理失败")
                    show_copyable_error(
                        self.title(), text, parent=self, details=details
                    )
        except queue.Empty:
            pass
        if self.cancel_pending and self.background_tasks.active_count("operation") == 0:
            self.cancel_pending = False
            self.busy = False
            self.export_button.configure(state="normal")
            self.analyze_button.configure(state="normal")
            self.status.set("任务已取消；可继续审核或重新执行")
        if self.winfo_exists():
            self.after(150, self._poll_queue)

    def _open_output_folder(self, path: str | Path | None = None) -> None:
        target = path or self.last_output_path or self.output_dir.get().strip()
        try:
            open_folder(target)
        except Exception as exc:
            show_copyable_error(self.title(), str(exc), parent=self)


def open_video_workspace(master: tk.Misc) -> VideoMeteorWindow:
    return VideoMeteorWindow(master)
