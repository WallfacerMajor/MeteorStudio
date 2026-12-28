"""Independent winter Milky Way adjustment experiment."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import queue
import sys
import traceback
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk
from tkinter.scrolledtext import ScrolledText

import numpy as np
from PIL import Image, ImageTk

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.executable).resolve().parents[2] if getattr(sys, "frozen", False) else HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from background_tasks import BackgroundTaskScheduler
from error_dialog import append_runtime_log, show_copyable_error, show_runtime_log
from platform_utils import open_folder
from white_balance import render_view
from workspace_layout import parameter_slider
from action_icons import iconize_actions
from ui_theme import apply_theme
from dpi_support import enable_high_dpi
from ui_navigation import cancel_widget_timers
from engine import DEFAULT_SETTINGS, PRESETS, apply, mask_view, galaxy_view, emission_view, layer_view, validate
from winter_workflow import open_developed, stack_arw_sequence, export_enhanced, recompose_ground
from ground_editor import open_project, apply_polygons, polygon_coverage, view_mask
from ai_handoff import create_task, check_task, restore_mask
from starnet_cli import read_local_license, has_consent, record_consent, run as run_starnet
from winter_mask_ui import RegionMaskUI
from winter_parameter_review_ui import ParameterReviewUI


LABELS = {"strength": "整体强度", "galaxy": "银河强度", "galaxy_hue": "银河色相",
          "galaxy_saturation": "银河饱和度", "galaxy_transition": "银河过渡",
          "galaxy_broad": "宽带云气（50 中性）", "galaxy_detail": "暗纹细节（50 中性）",
          "emission": "星云强度", "emission_transition": "星云过渡",
          "emission_reach": "弱信号范围", "emission_hue": "星云色调",
          "emission_saturation": "星云颜色浓度", "band": "局部层次", "color": "色彩",
          "dust": "暗纹对比", "stars": "星点（50 中性）", "glow": "星晕程度"}
OPEN_PRESET = "自然"


def sample_path():
    """Find prepared review material without bundling user photos."""
    folder = ROOT / "review-artifacts" / "winter-milky-way-20261226-035703"
    preferred = folder / "siril-crop-full.tif"
    if preferred.is_file():
        return preferred
    for pattern in ("*siril*crop*full*.tif*", "*siril*crop*.tif*", "*stack*full*.tif*", "*stack*.tif*", "*叠加*.tif*", "*.tif*", "*.png"):
        hits = sorted(folder.glob(pattern)) if folder.exists() else []
        if hits:
            return hits[0]
    return None


class WinterMilkyWayApp(ParameterReviewUI, RegionMaskUI, tk.Tk):
    def __init__(self, initial=None, starless=None):
        enable_high_dpi()
        super().__init__()
        apply_theme(self)
        self.title("冬季银河增强 · 效果实验版")
        self.geometry(f"{min(1180, self.winfo_screenwidth()-60)}x{min(700, self.winfo_screenheight()-90)}+20+20")
        self.minsize(850, 580)
        self.scheduler = BackgroundTaskScheduler(max_workers=2)
        self.events = queue.Queue()
        self.source = self.levels = self.model = self.photo = self.result = None
        self.prepared = None
        self.starless_source = None
        self.star_required = bool(starless)
        self.view_mode = tk.StringVar(value="enhanced")
        self.initial_starless = starless
        self.star_id = 0
        self.load_id = self.preview_id = self.export_id = 0
        self.stack_id = self.ground_id = 0
        self.displayed_preview_id = 0
        self.preview_after = None
        self.busy = False
        self.zoom, self.center, self.fit_mode = 1., (0., 0.), True
        self.drag = None
        self.vars = {key: tk.DoubleVar(value=PRESETS[OPEN_PRESET].get(key, DEFAULT_SETTINGS.get(key, 0))) for key in LABELS}
        self.scope = tk.StringVar(value="auto")
        self.width = tk.DoubleVar(value=DEFAULT_SETTINGS["width"]*100)
        self.points = []
        self.ground_project = None
        self.ground_mask = None
        self.ground_enhancement_mask = None
        self.ground_base_mask = None
        self.ground_override_base = None
        self.ground_override_mask = None
        self.ground_ops = []
        self.ground_draft = []
        self.ground_revision = 0
        self.ground_previous_source = None
        self.ground_dirty = False
        self.ai_task = None
        self.ai_revision = None
        self.ai_fingerprint = None
        self.ai_poll_after = None
        self.ai_create_id = 0
        self._fingerprint_cache = None
        self.ground_mode = tk.StringVar(value="pan")
        self.ground_show = tk.BooleanVar(value=False)
        self.ground_expanded = tk.BooleanVar(value=False)
        self.reference_choice = tk.StringVar()
        self.branch_strength = tk.DoubleVar(value=0)
        self.ground_denoise = tk.DoubleVar(value=0)
        self.point_mode = tk.BooleanVar(value=False)
        self.show_mask = tk.BooleanVar(value=False)
        self.show_emission = tk.BooleanVar(value=False)
        self.glow_enabled = tk.BooleanVar(value=False)
        self.original = tk.BooleanVar(value=False)
        self.preset = tk.StringVar(value=OPEN_PRESET)
        self.scope_hint = tk.StringVar(value="")
        self.status = tk.StringVar(value="打开已显影的星野照片")
        self.info = tk.StringVar(value="")
        self.destination = tk.StringVar(value="")
        self.parameter_scales = {}
        self.masks = []
        self.selected_mask_id = None
        self.mask_mode = tk.StringVar(value="pan")
        self.mask_radius = tk.DoubleVar(value=18)
        self.mask_draft = []
        self.mask_stroke = []
        self.mask_show = tk.BooleanVar(value=False)
        self.mask_preview_mode = tk.StringVar(value="off")
        self.emission_target = tk.StringVar(value=DEFAULT_SETTINGS.get("emission_target", "#FFFFFF"))
        self.emission_target_mix = tk.DoubleVar(value=DEFAULT_SETTINGS.get("emission_target_mix", 0))
        self.local_target_mix = tk.DoubleVar(value=0)
        self.show_galaxy = tk.BooleanVar(value=False)
        self.mask_listboxes = {}
        self.mask_add_buttons = {}
        self.mask_action_buttons = {}
        self.mask_value_vars = {}
        self.mask_value_scales = {}
        self.mask_undo = {}
        self._mask_syncing = False
        self.mask_ai_task = None
        self.mask_ai_poll_after = None
        self.mask_ai_previous = None
        self.mask_ai_revision = 0
        self._build()
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.after(60, self.poll)
        if initial:
            self.after(120, lambda: self.load_image(initial, starless_source=starless))

    def _build(self):
        root = ttk.Frame(self, padding=(12, 10))
        root.pack(fill="both", expand=True)
        top = ttk.Frame(root)
        top.pack(fill="x", pady=(0, 8))
        ttk.Label(top, text="冬季银河", style="Title.TLabel").pack(side="left")
        self.open_button = ttk.Button(top, text="打开照片…", command=self.open_image)
        self.open_button._action_icon_key = "open"
        self.open_button.pack(side="right")
        self.sample_button = ttk.Button(top, text="打开样片", command=self.open_sample)
        self.sample_button._action_icon_key = "spark"
        self.sample_button.pack(side="right", padx=4)
        self.folder_button = ttk.Button(top, text="打开结果", command=self.open_result, state="disabled")
        self.folder_button._action_icon_key = "folder"
        self.folder_button.pack(side="right", padx=4)
        self.export_button = ttk.Button(top, text="导出 16 位 TIFF", command=self.export, state="disabled")
        self.export_button._action_icon_key = "export"
        self.export_button.pack(side="right", padx=4)
        self.ps_export_button = ttk.Button(top, text="导出 PS 素材", command=self.export_photoshop, state="disabled")
        self.ps_export_button.pack(side="right", padx=4)
        self.log_button = ttk.Button(top, text="运行日志", command=lambda: show_runtime_log(self))
        self.log_button._action_icon_key = "history"
        self.log_button.pack(side="right", padx=4)

        area = ttk.Frame(root)
        area.pack(fill="both", expand=True)
        sidebar = ttk.Frame(area, width=308)
        sidebar.pack(side="right", fill="y", padx=(10, 0))
        sidebar.pack_propagate(False)
        scroller = tk.Canvas(sidebar, background="#292929", highlightthickness=0, width=285)
        self.control_scroller = scroller
        scrollbar = ttk.Scrollbar(sidebar, orient="vertical", command=scroller.yview)
        scrollbar.pack(side="right", fill="y")
        scroller.pack(side="left", fill="both", expand=True)
        scroller.configure(yscrollcommand=scrollbar.set)
        controls = ttk.Frame(scroller, padding=(0, 4, 6, 8))
        self.controls_frame = controls
        item = scroller.create_window(0, 0, window=controls, anchor="nw")
        controls.bind("<Configure>", lambda _: scroller.configure(scrollregion=scroller.bbox("all")))
        scroller.bind("<Configure>", lambda e: scroller.itemconfigure(item, width=e.width))
        self.stack_button = ttk.Button(controls, text="Siril 叠加裁边 · 冻结地景…", command=self.stack_sequence)
        self.stack_button._action_icon_key = "stack"
        self.stack_button.pack(fill="x", pady=(0, 6))
        ttk.Label(controls, text="去星底图 · StarNet2", style="Section.TLabel").pack(anchor="w")
        star_actions = ttk.Frame(controls)
        star_actions.pack(fill="x", pady=(3, 4))
        self.star_run_button = ttk.Button(star_actions, text="运行 StarNet2…", command=self.run_star_removal)
        self.star_run_button.pack(side="left")
        self.star_import_button = ttk.Button(star_actions, text="导入 TIFF…", command=self.import_starless)
        self.star_import_button.pack(side="left", padx=4)
        self.star_cancel_button = ttk.Button(star_actions, text="取消", command=self.cancel_star_removal,
                                             state="disabled")
        self.star_cancel_button.pack(side="left")
        ttk.Label(controls, text="导入去星图需同尺寸 sRGB RGB16；未配对时只看原图。", style="Muted.TLabel",
                  wraplength=270).pack(anchor="w", pady=(0, 6))
        ttk.Label(controls, text="风格", style="Section.TLabel").pack(anchor="w")
        styles = ttk.Frame(controls)
        styles.pack(fill="x", pady=4)
        for index, name in enumerate(PRESETS):
            ttk.Radiobutton(styles, text=name, style="Toolbutton", variable=self.preset, value=name,
                            command=lambda n=name: self.apply_preset(n)).grid(row=index//2, column=index%2, sticky="ew", padx=2, pady=2)
        styles.columnconfigure(0, weight=1)
        styles.columnconfigure(1, weight=1)
        actions = ttk.Frame(controls)
        actions.pack(fill="x", pady=(2, 4))
        for label, key, command in (("复位全部参数", "reset", self.reset_all),
                                    ("保存参数…", "save", self.save_settings),
                                    ("载入参数…", "load", self.load_settings)):
            button = ttk.Button(actions, text=label, command=command)
            button._action_icon_key = key
            button.pack(side="left", padx=(0, 4))
        def add_slider(parent, key):
            scale = parameter_slider(parent, LABELS[key], self.vars[key], 0, 100)
            self.parameter_scales[key] = scale
            title = scale.master.winfo_children()[0].winfo_children()[0]
            for sequence in ("<ButtonPress-1>", "<B1-Motion>", "<ButtonRelease-1>"):
                title.unbind(sequence)
            title.bind("<Double-Button-1>", lambda _, k=key: self.vars[k].set(DEFAULT_SETTINGS.get(k, 0)))
            self.vars[key].trace_add("write", lambda *_: self.changed())
            return scale
        self._add_parameter_slider = add_slider
        self._parameter_slider = parameter_slider
        add_slider(controls, "strength")
        layer_tabs = ttk.Notebook(controls)
        self.layer_tabs = layer_tabs
        layer_tabs.pack(fill="x", pady=4)
        for layer in ("galaxy", "emission"):
            page = ttk.Frame(layer_tabs)
            layer_tabs.add(page, text="银河" if layer == "galaxy" else "发射星云")
            self._build_region_controls(page, layer)
        layer_tabs.bind("<<NotebookTabChanged>>", self._region_tab_changed)
        self.emission_view_check = self.emission_range_check
        add_slider(controls, "emission_reach")
        ttk.Label(controls, text="基于照片已有的宽带弥散信号；不代表 Hα 提取。",
                  wraplength=270, style="Muted.TLabel").pack(anchor="w")
        self._build_region_tools(controls)
        self._build_parameter_review_controls(controls)
        self._build_assist_controls(controls)
        ttk.Separator(controls).pack(fill="x", pady=(10, 5))
        for key in ("band", "color", "dust", "stars"):
            add_slider(controls, key)
        ttk.Label(controls, text="暗纹对比默认关闭，过高可能使云气失真。",
                  wraplength=270, style="Muted.TLabel").pack(anchor="w")
        ttk.Separator(controls).pack(fill="x", pady=(10, 5))
        ttk.Label(controls, text="星晕（可选）", style="Section.TLabel").pack(anchor="w")
        self.glow_check = ttk.Checkbutton(controls, text="启用轻微星晕", variable=self.glow_enabled,
                                          command=self._glow_changed)
        self.glow_check.pack(anchor="w", pady=(5, 0))
        self.glow_scale = add_slider(controls, "glow")
        self._sync_glow_slider()
        ttk.Label(controls, text="关闭时保留程度数值；勾选后才作用。",
                  wraplength=270, style="Muted.TLabel").pack(anchor="w")
        ttk.Label(controls, text="双击参数名称复位", style="Muted.TLabel").pack(anchor="w", pady=(6, 0))
        ttk.Separator(controls).pack(fill="x", pady=10)
        ttk.Label(controls, text="作用范围", style="Section.TLabel").pack(anchor="w")
        ttk.Radiobutton(controls, text="自动天空（SkySeg）", variable=self.scope, value="auto", command=self.changed).pack(anchor="w")
        ttk.Radiobutton(controls, text="整图有效像素", variable=self.scope, value="full", command=self.changed).pack(anchor="w")
        ttk.Label(controls, textvariable=self.scope_hint, wraplength=270).pack(anchor="w", pady=4)
        ttk.Checkbutton(controls, text="点选银河带中心线", variable=self.point_mode, command=self.point_mode_changed).pack(anchor="w", pady=(5, 0))
        width_scale = parameter_slider(controls, "带宽（短边 %）", self.width, 3, 100)
        width_title = width_scale.master.winfo_children()[0].winfo_children()[0]
        for sequence in ("<ButtonPress-1>", "<B1-Motion>", "<ButtonRelease-1>"):
            width_title.unbind(sequence)
        width_title.bind("<Double-Button-1>", lambda _: self.width.set(DEFAULT_SETTINGS["width"]*100))
        self.width.trace_add("write", lambda *_: self.changed())
        row = ttk.Frame(controls)
        row.pack(fill="x", pady=4)
        ttk.Button(row, text="撤销点", command=self.undo_point).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="清除范围", command=self.clear_points).pack(side="left", fill="x", expand=True, padx=3)
        ttk.Checkbutton(controls, text="显示银河带中心线限定范围", variable=self.show_mask, command=self.schedule_preview).pack(anchor="w")
        ttk.Label(controls, text="至少两个点形成银河带；完成后关闭点选，可干净查看成片。", wraplength=270).pack(anchor="w", pady=4)
        self._build_ground_controls(controls)
        ttk.Separator(controls).pack(fill="x", pady=10)
        ttk.Label(controls, text="导出位置", style="Section.TLabel").pack(anchor="w", pady=(9, 3))
        ttk.Entry(controls, textvariable=self.destination).pack(fill="x")
        ttk.Button(controls, text="选择输出位置…", command=self.choose_output).pack(fill="x", pady=4)
        def scroll_wheel(event):
            delta = -1 if getattr(event, "num", 0) == 4 or getattr(event, "delta", 0) > 0 else 1
            scroller.yview_scroll(delta*3, "units")
            return "break"
        def bind_scroll(widget):
            if not isinstance(widget, ttk.Scale):
                for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                    widget.bind(sequence, scroll_wheel, add=True)
            for child in widget.winfo_children():
                bind_scroll(child)
        bind_scroll(controls)

        viewer = ttk.Frame(area)
        viewer.pack(fill="both", expand=True)
        bar = ttk.Frame(viewer)
        bar.pack(fill="x", pady=(0, 5))
        ttk.Button(bar, text="适合窗口", command=self.fit).pack(side="left")
        ttk.Button(bar, text="1:1", command=self.actual).pack(side="left", padx=4)
        ttk.Checkbutton(bar, text="查看原图", variable=self.original, command=self.schedule_preview).pack(side="left", padx=4)
        self.star_views = []
        for title, mode in (("成片", "enhanced"), ("去星底图", "starless"), ("星点层", "stars")):
            button = ttk.Radiobutton(bar, text=title, variable=self.view_mode, value=mode,
                                     command=self.schedule_preview)
            button.pack(side="left", padx=2)
            if mode != "enhanced":
                button.configure(state="disabled")
                self.star_views.append(button)
        ttk.Label(bar, text="按住空格看原图", style="Muted.TLabel").pack(side="left", padx=5)
        self.canvas = tk.Canvas(viewer, background="#242424", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.image_item = self.canvas.create_image(0, 0, anchor="nw")
        self.empty_button = ttk.Button(self.canvas, text="打开一张照片", command=self.open_image)
        self.empty_item = self.canvas.create_window(0, 0, window=self.empty_button)
        self.canvas.bind("<Configure>", self.resize)
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.pan)
        self.canvas.bind("<ButtonRelease-1>", self.release_canvas)
        self.canvas.bind("<MouseWheel>", lambda e: self.wheel(e, 1 if e.delta > 0 else -1))
        self.canvas.bind("<Button-4>", lambda e: self.wheel(e, 1))
        self.canvas.bind("<Button-5>", lambda e: self.wheel(e, -1))
        self.bind_all("<KeyPress-space>", self.compare_press)
        self.bind_all("<KeyRelease-space>", self.compare_release)
        self.bind("<FocusOut>", self.compare_release)
        ttk.Label(viewer, textvariable=self.info).pack(fill="x", pady=(4, 0))
        ttk.Label(root, textvariable=self.status).pack(fill="x", pady=(5, 0))
        iconize_actions(self)
        # iconize_actions applies shared DPI scaling to the completed tree and
        # scales Tk's window minimum too. This inspector scrolls, so its own
        # physical-pixel minimum can stay below the normal 1180x700 viewport.
        self.minsize(850, 580)
        self.geometry(f"{min(1180, self.winfo_screenwidth()-60)}x{min(700, self.winfo_screenheight()-90)}+20+20")

    def _build_ground_controls(self, parent):
        self.ground_toggle = ttk.Checkbutton(parent, text="冻结地景 · 选择范围", variable=self.ground_expanded,
                                             command=self.toggle_ground_panel)
        self.ground_toggle.pack(anchor="w", pady=(8, 3))
        self.ground_panel = ttk.Frame(parent)
        ttk.Label(self.ground_panel, text="蒙版白色保留参考地景、黑色使用叠加天空；预览用青色标出白区。", wraplength=270,
                  style="Muted.TLabel").pack(anchor="w", pady=(0, 5))
        ttk.Label(self.ground_panel, text="地景参考照片").pack(anchor="w")
        self.reference_combo = ttk.Combobox(self.ground_panel, textvariable=self.reference_choice, state="readonly")
        self.reference_combo.pack(fill="x", pady=(2, 5))
        self.reference_combo.bind("<<ComboboxSelected>>", self.reference_changed)
        modes = ttk.Frame(self.ground_panel)
        modes.pack(fill="x")
        for text, mode in (("平移", "pan"), ("保留地景", "ground"), ("释放天空", "sky")):
            ttk.Radiobutton(modes, text=text, value=mode, variable=self.ground_mode, style="Toolbutton",
                            command=self.ground_mode_changed).pack(side="left", fill="x", expand=True, padx=2)
        ttk.Checkbutton(self.ground_panel, text="查看地景蒙版", variable=self.ground_show,
                        command=self.schedule_preview).pack(anchor="w", pady=4)
        for label, variable in (("枝缝天空过渡", self.branch_strength), ("地景降噪", self.ground_denoise)):
            line = ttk.Frame(self.ground_panel)
            line.pack(fill="x", pady=(2, 0))
            ttk.Label(line, text=label).pack(side="left")
            value = ttk.Label(line, width=4, anchor="e")
            value.pack(side="right")
            scale = ttk.Scale(self.ground_panel, from_=0, to=100, variable=variable,
                              command=lambda raw, v=variable, display=value: self._ground_strength_changed(v, display))
            scale.pack(fill="x")
            value.configure(text=f"{variable.get():.0f}%")
        self.ground_recommend_button = ttk.Button(self.ground_panel, text="推荐过渡 70% · 降噪 35%",
                                                   command=self.recommend_ground)
        self.ground_recommend_button.pack(anchor="w")
        ttk.Label(self.ground_panel, text="旧项目默认 0%；手绘保留地景／释放天空优先。", wraplength=270,
                  style="Muted.TLabel").pack(anchor="w")
        row = ttk.Frame(self.ground_panel)
        row.pack(fill="x")
        self.ground_finish_button = ttk.Button(row, text="完成多边形", command=self.finish_ground_polygon)
        self.ground_finish_button.pack(side="left", fill="x", expand=True, padx=2)
        for text, command in (("撤点/撤回", self.undo_ground), ("恢复自动", self.restore_ground_auto)):
            ttk.Button(row, text=text, command=command).pack(side="left", fill="x", expand=True, padx=2)
        self.ground_apply_button = ttk.Button(self.ground_panel, text="重融地景（复用 Siril 天空）", command=self.apply_ground)
        self.ground_apply_button.pack(fill="x", pady=(5, 2))
        self.ground_cancel_button = ttk.Button(self.ground_panel, text="取消重融", command=self.cancel_ground,
                                                state="disabled")
        self.ground_cancel_button.pack(anchor="w")
        self.ground_undo_image_button = ttk.Button(self.ground_panel, text="撤回上次重融", command=self.undo_ground_image,
                                                    state="disabled")
        self.ground_undo_image_button.pack(fill="x", pady=(0, 3))
        ttk.Label(self.ground_panel, text="AI 精修地景", style="Section.TLabel").pack(anchor="w", pady=(7, 2))
        ai_row = ttk.Frame(self.ground_panel)
        ai_row.pack(fill="x", pady=(4, 2))
        self.ai_button = ttk.Button(ai_row, text="复制给 AI（只生成本地任务）", command=self.create_ai_request)
        self.ai_button._action_icon_key = "copy"
        self.ai_button.pack(side="left", padx=(0, 4))
        self.ai_import_button = ttk.Button(ai_row, text="导入 AI 结果…", command=self.import_ai_result)
        self.ai_import_button._action_icon_key = "load"
        self.ai_import_button.pack(side="left")
        self.ai_feedback = ttk.Label(self.ground_panel, text="", wraplength=270, style="Muted.TLabel")
        self.ai_feedback.pack(fill="x")
        self.ground_feedback = ttk.Label(self.ground_panel, text="打开本工具生成的叠图后可编辑", wraplength=270,
                                         style="Muted.TLabel")
        self.ground_feedback.pack(fill="x")

    def toggle_ground_panel(self):
        if self.ground_expanded.get():
            self.ground_panel.pack(fill="x", pady=(0, 8), after=self.ground_toggle)
        else:
            self.ground_panel.pack_forget()
            self.ground_mode.set("pan")
            self.ground_draft.clear()
            self.draw_points()

    def _ground_strength_changed(self, variable, label):
        label.configure(text=f"{variable.get():.0f}%")
        self._mark_ground_dirty()

    def recommend_ground(self):
        self.branch_strength.set(70)
        self.ground_denoise.set(35)
        self._mark_ground_dirty()

    def ground_mode_changed(self):
        if self.ground_mode.get() != "pan":
            self.point_mode.set(False)
            self.mask_mode.set("pan")
            self.canvas.configure(cursor="crosshair")
            self.status.set("沿地景边界点选多边形，选择完成后重融；平移与选点互斥")
        else:
            self.canvas.configure(cursor="")
        self.draw_points()

    def reference_changed(self, _event=None):
        self.ground_revision += 1
        self._mark_ground_dirty()
        self._invalidate_ai("参考照片已改变，旧 AI 结果不会自动覆盖")

    def _mark_ground_dirty(self):
        if self.ground_project is not None:
            self.ground_dirty = True
            self.export_button.configure(state="disabled")
            self.export_button._disabled_reason = "请先重融地景，再导出当前成片"

    def _ground_fingerprint(self):
        if self.ground_project is None or self.ground_mask is None:
            return ""
        sidecar = self.ground_project.folder / "winter-stack.json"
        try:
            stat = sidecar.stat()
            sidecar_identity = (stat.st_size, stat.st_mtime_ns)
        except OSError:
            sidecar_identity = ("missing", 0)
        try:
            source_stat = self.ground_project.image.stat()
            source_identity = (source_stat.st_size, source_stat.st_mtime_ns)
        except OSError:
            source_identity = ("missing", 0)
        key = (self.ground_revision, self.ground_project.image, self.reference_choice.get(), sidecar_identity, source_identity)
        if self._fingerprint_cache is not None and self._fingerprint_cache[0] == key:
            return self._fingerprint_cache[1]
        digest = hashlib.sha256()
        digest.update(self.ground_mask.tobytes())
        digest.update(str(self.ground_project.image).encode("utf-8"))
        digest.update(str(sidecar_identity).encode())
        digest.update(str(source_identity).encode())
        digest.update(self.ground_project.fingerprint.encode("utf-8"))
        digest.update(self.reference_choice.get().encode("utf-8"))
        value = digest.hexdigest()
        self._fingerprint_cache = key, value
        return value

    def _invalidate_ai(self, message):
        if self.ai_task:
            self.ai_feedback.configure(text=message)
            if self.ai_poll_after is not None:
                self.after_cancel(self.ai_poll_after)
                self.ai_poll_after = None

    def settings(self):
        result = {key: float(var.get()) for key, var in self.vars.items()}
        result.update(scope=self.scope.get(), points=list(self.points), width=self.width.get()/100,
                      glow_enabled=bool(self.glow_enabled.get()), masks=copy.deepcopy(self.masks),
                      emission_target=self.emission_target.get(), emission_target_mix=float(self.emission_target_mix.get()))
        return result

    def _build_assist_controls(self, parent):
        """Independent optional assistant panel for astronomy review and parameter advice."""
        try:
            from winter_assist_ui import build_assist_controls
        except ImportError as exc:
            if exc.name != "winter_assist_ui":
                raise
            return
        build_assist_controls(self, parent)

    def changed(self):
        self.preset.set("自定")
        self.schedule_preview()

    def _sync_glow_slider(self):
        self.glow_scale.state(["!disabled"] if self.glow_enabled.get() else ["disabled"])

    def _glow_changed(self):
        self._sync_glow_slider()
        self.changed()

    def apply_preset(self, name):
        for key, value in PRESETS[name].items():
            if key in self.vars:
                self.vars[key].set(value)
        self.glow_enabled.set(bool(PRESETS[name].get("glow_enabled", False)))
        self._sync_glow_slider()
        self.preset.set(name)
        self.schedule_preview()

    def reset_all(self):
        for key, var in self.vars.items():
            var.set(DEFAULT_SETTINGS.get(key, 0))
        self.scope.set("auto")
        self.points.clear()
        self.width.set(DEFAULT_SETTINGS["width"]*100)
        self.point_mode.set(False)
        self.show_mask.set(False)
        self.show_emission.set(False)
        self.show_galaxy.set(False)
        self.mask_preview_mode.set("off")
        self.mask_show.set(False)
        self.emission_target.set(DEFAULT_SETTINGS.get("emission_target", "#FFFFFF"))
        self.emission_target_mix.set(DEFAULT_SETTINGS.get("emission_target_mix", 0))
        self.masks.clear()
        self.selected_mask_id = None
        self.mask_undo.clear()
        self.mask_ai_task = None
        self.mask_ai_previous = None
        self._sync_mask_lists()
        self.glow_enabled.set(False)
        self._sync_glow_slider()
        self.point_mode_changed()
        self.preset.set("默认")
        self.status.set("已恢复默认参数与自动天空范围")
        self.schedule_preview()

    def open_image(self):
        path = filedialog.askopenfilename(parent=self, filetypes=[("已显影照片", "*.tif *.tiff *.png *.jpg *.jpeg")])
        if path:
            self.star_required = False
            self.load_image(path)

    def open_sample(self):
        path = sample_path()
        if path:
            self.star_required = False
            self.load_image(path)
        else:
            self.status.set("尚未找到准备好的样片；可打开自己的已显影照片")

    def import_starless(self):
        if not self.source or self.busy:
            self.status.set("先打开要配对的已显影照片")
            return
        path = filedialog.askopenfilename(parent=self, title="选择同尺寸 sRGB RGB16 去星 TIFF",
                                          filetypes=[("16 位 TIFF", "*.tif *.tiff")])
        if path:
            self.star_required = True
            self.starless_source = None
            self.original.set(True)
            self.export_button.configure(state="disabled")
            self.load_image(self.source, starless_source=path, preserve_view=True, preserve_settings=True)

    def _confirm_starnet_license(self, info):
        if has_consent(info):
            return True
        dialog = tk.Toplevel(self)
        dialog.title("StarNet2 · 本机许可")
        dialog.geometry("780x620")
        dialog.transient(self)
        dialog.grab_set()
        ttk.Label(dialog, text="StarNet2 是单独安装的第三方工具。请阅读以下本机完整许可。",
                  wraplength=730).pack(fill="x", padx=12, pady=10)
        viewer = ScrolledText(dialog, wrap="word", height=24)
        viewer.pack(fill="both", expand=True, padx=12)
        viewer.insert("1.0", info.text)
        viewer.configure(state="disabled")
        accepted = tk.BooleanVar(value=False)
        result = {"accepted": False}
        check = ttk.Checkbutton(dialog, text="我已阅读并明确同意以上本机 StarNet2 完整许可",
                                variable=accepted)
        check.pack(anchor="w", padx=12, pady=10)
        row = ttk.Frame(dialog)
        row.pack(fill="x", padx=12, pady=(0, 12))
        def confirm():
            if not accepted.get():
                return
            record_consent(info)
            result["accepted"] = True
            dialog.destroy()
        ttk.Button(row, text="同意并使用 StarNet2", command=confirm).pack(side="right")
        ttk.Button(row, text="取消", command=dialog.destroy).pack(side="right", padx=8)
        dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
        self.wait_window(dialog)
        return result["accepted"]

    def run_star_removal(self):
        if not self.source or self.busy:
            self.status.set("先打开要处理的已显影 RGB16 TIFF")
            return
        self.star_required = True
        self.starless_source = None
        self.original.set(True)
        self.export_button.configure(state="disabled")
        self.schedule_preview()
        try:
            info = read_local_license()
            if not self._confirm_starnet_license(info):
                self.status.set("尚未授权 StarNet2；保留原图，不进行去星增强")
                return
        except Exception as exc:
            show_copyable_error("StarNet2 许可", str(exc), parent=self)
            self.status.set("StarNet2 不可用；未启用去星")
            return
        self.star_id += 1
        identity = self.star_id
        source = self.source
        self.busy = True
        self.star_cancel_button.configure(state="normal")
        self.status.set("正在通过独立进程运行本机 StarNet2；原片只读…")
        self.scheduler.submit("starnet", lambda token: run_starnet(source, token=token,
            progress=lambda *data: self.events.put(("starnet_progress", identity, data))),
            on_result=lambda path: self.events.put(("starnet_ready", identity, (source, path))),
            on_error=lambda exc, detail: self.events.put(("starnet_error", identity, (str(exc), detail))))

    def cancel_star_removal(self):
        if self.star_cancel_button.instate(["disabled"]):
            return
        self.star_id += 1
        self.scheduler.cancel("starnet")
        self.star_cancel_button.configure(state="disabled")
        self.busy = False
        self.original.set(True)
        self.export_button.configure(state="disabled")
        self.status.set("已取消 StarNet2；可查看原图，增强导出暂停")
        self.schedule_preview()

    def _auto_starnet(self):
        """Start the external tool only when this user accepted the exact local license."""
        try:
            info = read_local_license()
        except Exception as exc:
            self.status.set(f"只显示原图；StarNet2 不可用：{exc}。可导入同尺寸去星 TIFF。")
            return
        if has_consent(info):
            source = self.source
            self.after_idle(lambda: self.run_star_removal() if self.source == source and not self.busy else None)
        else:
            self.status.set("只显示原图；请启用 StarNet2 并阅读许可，或导入同尺寸去星 TIFF。")

    def load_image(self, path, *, starless_source=None, preserve_view=False, preserve_settings=False):
        self.star_id += 1
        self.scheduler.cancel("starnet")
        self.star_cancel_button.configure(state="disabled")
        if starless_source is not None:
            self.star_required = True
        self.load_id += 1
        identity = self.load_id
        if not preserve_view and not preserve_settings:
            self.ground_previous_source = None
        self.result = None
        self.folder_button.configure(state="disabled")
        self.busy = True
        self.status.set("正在读取与分析照片…")
        self.open_button.configure(state="disabled")
        self.export_button.configure(state="disabled")
        self.stack_button.configure(state="disabled")
        def work(token):
            prepared = open_developed(path, starless_source=starless_source, token=token)
            project = open_project(prepared.source, prepared.levels[0].shape[:2])
            return prepared, project, preserve_view, preserve_settings
        self.scheduler.submit("load", work,
            on_result=lambda data: self.events.put(("loaded", identity, data)),
            on_error=lambda exc, detail: self.events.put(("load_error", identity, (str(exc), detail))))

    def stack_sequence(self):
        if self.busy:
            return
        sources = filedialog.askopenfilenames(parent=self, title="多选连续 Sony ARW（Shift 连选，Ctrl+A 全选）",
                                              filetypes=[("Sony ARW", "*.arw *.ARW")])
        if not sources:
            return
        if len(sources) < 3:
            self.status.set("至少选择三张同尺寸、固定机位的连续 ARW")
            return
        sources = tuple(sorted((Path(path) for path in sources), key=lambda path: path.name.lower()))
        output_root = self.destination.get().strip()
        if not output_root:
            output_root = filedialog.askdirectory(parent=self, title="选择可写输出根目录（自动创建独立时间戳子目录）")
        if not output_root:
            return
        self.stack_id += 1
        identity = self.stack_id
        self.busy = True
        self.stack_button.configure(state="disabled")
        self.open_button.configure(state="disabled")
        self.export_button.configure(state="disabled")
        self.status.set(f"Siril 只叠加天空、地景取自参考帧：{len(sources)} 张；原始 ARW 保持只读…")
        def work(token):
            return stack_arw_sequence(sources, output_root, token=token,
                                      progress=lambda percent, message: self.events.put(("stack_progress", identity, (percent, message))))
        self.scheduler.submit("stack", work,
            on_result=lambda path: self.events.put(("stacked", identity, Path(path))),
            on_error=lambda exc, detail: self.events.put(("stack_error", identity, (str(exc), detail))))

    def fit(self):
        if self.levels:
            h, w = self.levels[0].shape[:2]
            self.zoom = min(self.canvas.winfo_width()/w, self.canvas.winfo_height()/h)
            self.center, self.fit_mode = (w/2, h/2), True
            self.schedule_preview()

    def actual(self):
        if self.levels:
            self.zoom, self.fit_mode = 1., False
            self.clamp()
            self.schedule_preview()

    def clamp(self):
        if self.levels:
            h, w = self.levels[0].shape[:2]
            hx, hy = self.canvas.winfo_width()/(2*self.zoom), self.canvas.winfo_height()/(2*self.zoom)
            self.center = (w/2 if hx >= w/2 else max(hx, min(w-hx, self.center[0])),
                           h/2 if hy >= h/2 else max(hy, min(h-hy, self.center[1])))

    def resize(self, event):
        self.canvas.coords(self.empty_item, event.width/2, event.height/2)
        if self.fit_mode:
            self.fit()
        else:
            self.clamp()
            self.schedule_preview()

    def image_position(self, x, y):
        return (self.center[0]+(x-self.canvas.winfo_width()/2)/self.zoom,
                self.center[1]+(y-self.canvas.winfo_height()/2)/self.zoom)

    def press(self, event):
        if not self.levels:
            return
        if self.mask_mode.get() != "pan":
            self._region_press(event)
            return
        if self.ground_project is not None and self.ground_mode.get() in ("ground", "sky"):
            x, y = self.image_position(event.x, event.y)
            h, w = self.levels[0].shape[:2]
            if 0 <= x < w and 0 <= y < h:
                self.ground_draft.append((x/w, y/h))
                self.ground_revision += 1
                self._invalidate_ai("手动范围已改变，旧 AI 结果不会自动覆盖")
                self.status.set(f"地景多边形：{len(self.ground_draft)} 个点；完成后可重融")
                self.draw_points()
            return
        if self.point_mode.get():
            x, y = self.image_position(event.x, event.y)
            h, w = self.levels[0].shape[:2]
            if 0 <= x < w and 0 <= y < h:
                self.points.append((x/w, y/h))
                self.status.set(f"银河带中心线：{len(self.points)} 个点；关闭点选完成")
                self.schedule_preview()
        else:
            self.drag = (event.x, event.y, self.center)

    def pan(self, event):
        if self.mask_mode.get() in ("brush", "erase") and self.mask_stroke:
            self._region_drag(event)
            return
        if self.drag:
            x, y, center = self.drag
            self.center = (center[0]-(event.x-x)/self.zoom, center[1]-(event.y-y)/self.zoom)
            self.fit_mode = False
            self.clamp()
            self.schedule_preview()

    def release_canvas(self, event):
        self.drag = None
        if self.mask_stroke:
            self._region_release(event)

    def wheel(self, event, steps):
        if not self.levels:
            return
        anchor = self.image_position(event.x, event.y)
        self.zoom = max(.01, min(8., self.zoom*1.25**steps))
        self.center = (anchor[0]-(event.x-self.canvas.winfo_width()/2)/self.zoom,
                       anchor[1]-(event.y-self.canvas.winfo_height()/2)/self.zoom)
        self.fit_mode = False
        self.clamp()
        self.schedule_preview()

    def point_mode_changed(self):
        if self.point_mode.get():
            self.ground_mode.set("pan")
            self.mask_mode.set("pan")
        self.canvas.configure(cursor="crosshair" if self.point_mode.get() else "")
        self.status.set("在银河带上依次点选中心线，至少两个点" if self.point_mode.get() else "已完成范围点选")
        self.schedule_preview()

    def undo_point(self):
        if self.points:
            self.points.pop()
            self.schedule_preview()

    def clear_points(self):
        self.points.clear()
        self.schedule_preview()

    def _refresh_ground_mask(self):
        if self.ground_project is not None:
            self.ground_mask = apply_polygons(self.ground_base_mask, self.ground_ops)
            coverage = polygon_coverage(self.ground_mask.shape, self.ground_ops)
            self.ground_override_mask = np.maximum(self.ground_override_base, coverage)
            self.ground_revision += 1
            self._mark_ground_dirty()
            self._invalidate_ai("地景蒙版已改变，旧 AI 结果不会自动覆盖")
            self.schedule_preview()

    def finish_ground_polygon(self):
        if self.ground_project is None or self.ground_mode.get() == "pan":
            return
        if len(self.ground_draft) < 3:
            self.status.set("地景范围至少需要三个点")
            return
        self.ground_ops.append((self.ground_mode.get(), list(self.ground_draft)))
        self.ground_draft.clear()
        self._refresh_ground_mask()
        self.status.set(f"已记录 {len(self.ground_ops)} 处地景修改；点击重融更新成片")

    def undo_ground(self):
        if self.ground_draft:
            self.ground_draft.pop()
            self.ground_revision += 1
            self._invalidate_ai("手动范围已改变，旧 AI 结果不会自动覆盖")
            self.draw_points()
        elif self.ground_ops:
            self.ground_ops.pop()
            self._refresh_ground_mask()

    def restore_ground_auto(self):
        if self.ground_project is not None:
            self.ground_draft.clear()
            self.ground_ops.clear()
            self.ground_base_mask = self.ground_project.auto_mask.copy()
            self.ground_mask = self.ground_base_mask.copy()
            self.ground_override_base = np.zeros_like(self.ground_mask)
            self.ground_override_mask = self.ground_override_base.copy()
            self.ground_revision += 1
            self._mark_ground_dirty()
            self._invalidate_ai("地景蒙版已恢复自动，旧 AI 结果不会自动覆盖")
            self.schedule_preview()
            self.status.set("已恢复自动地景范围；点击重融应用")

    def apply_ground(self):
        if self.ground_project is None or self.busy:
            return
        if self.ground_draft:
            self.status.set("请先完成或撤回当前多边形")
            return
        choices = self.reference_combo.cget("values")
        try:
            index = list(choices).index(self.reference_choice.get())+1
        except ValueError:
            index = self.ground_project.reference_index
        self.ground_id += 1
        identity = self.ground_id
        project, mask = self.ground_project, self.ground_mask.copy()
        override = self.ground_override_mask.copy()
        transition_strength = self.branch_strength.get()/100
        ground_denoise_strength = self.ground_denoise.get()/100
        self.busy = True
        self.ground_apply_button.configure(state="disabled")
        self.ground_cancel_button.configure(state="normal")
        self.export_button.configure(state="disabled")
        self.status.set("正在复用 Siril 天空层处理枝缝与地景…")
        self.scheduler.submit("ground", lambda token: recompose_ground(project.folder, mask, reference_index=index,
                              transition_strength=transition_strength, ground_denoise_strength=ground_denoise_strength,
                              manual_override=override,
                              token=token, progress=lambda percent, message: self.events.put(("ground_progress", identity, (percent, message)))),
            on_result=lambda path: self.events.put(("grounded", identity, path)),
            on_error=lambda exc, detail: self.events.put(("ground_error", identity, (str(exc), detail))))

    def cancel_ground(self):
        if self.ground_cancel_button.instate(["disabled"]):
            return
        self.ground_id += 1
        self.scheduler.cancel("ground")
        self.ground_cancel_button.configure(state="disabled")
        self.ground_apply_button.configure(state="normal")
        self.busy = False
        self.status.set("已取消重融；当前画面与版本记录未改变")

    def undo_ground_image(self):
        if self.ground_previous_source and not self.busy:
            previous = self.ground_previous_source
            self.ground_previous_source = None
            self.load_image(previous, preserve_view=True, preserve_settings=True)
            self.status.set("正在恢复上次重融前的成片…")

    def create_ai_request(self):
        if self.ground_project is None or self.ground_mask is None or self.ground_draft:
            self.status.set("请先打开可编辑叠图并完成当前地景多边形")
            return
        if self.busy:
            return
        self.ai_create_id += 1
        identity = self.ai_create_id
        revision, fingerprint = self.ground_revision, self._ground_fingerprint()
        image, mask = self.levels[0], self.ground_mask.copy()
        root = self.ground_project.folder / "ai-tasks"
        self.ai_button.configure(state="disabled")
        self.ai_feedback.configure(text="正在生成本地交接任务…")
        self.scheduler.submit("ai_create", lambda token: create_task(root, "refine_ground_mask", image, mask,
                              revision, fingerprint, instructions="请只精修冻结地景边界。白色保留参考地景，黑色使用叠加天空，灰色柔和过渡；保护树枝和灯光。"),
            on_result=lambda task: self.events.put(("ai_created", identity, (task, revision, fingerprint, self.source))),
            on_error=lambda exc, detail: self.events.put(("ai_create_error", identity, (str(exc), detail))))

    def _schedule_ai_poll(self):
        if self.ai_poll_after is None and self.ai_task:
            self.ai_poll_after = self.after(1800, self._poll_ai_file)

    def _poll_ai_file(self):
        self.ai_poll_after = None
        if not self.ai_task or self.ground_project is None:
            return
        if self.ground_revision != self.ai_revision or self._ground_fingerprint() != self.ai_fingerprint:
            self._invalidate_ai("原图或手动蒙版已改变，旧 AI 结果不会自动覆盖")
            return
        # Pending polling touches only the tiny receipt file's directory entry.
        if (self.ai_task / "result.json").is_file():
            self.import_ai_result(auto=True)
        else:
            self.ai_feedback.configure(text="等待 AI 结果；也可点导入重新检查")
            self._schedule_ai_poll()

    def import_ai_result(self, auto=False):
        folder = self.ai_task
        if folder is None and not auto:
            selected = filedialog.askdirectory(parent=self, title="选择 AI 地景任务文件夹")
            folder = Path(selected) if selected else None
        if folder is None or self.ground_project is None:
            return
        revision, fingerprint = self.ground_revision, self._ground_fingerprint()
        self.scheduler.submit("ai_check", lambda token: check_task(folder, revision, fingerprint),
            on_result=lambda result: self.events.put(("ai_checked", self.ai_create_id, (folder, result, revision, fingerprint))),
            on_error=lambda exc, detail: self.events.put(("ai_check_error", self.ai_create_id, (str(exc), detail))))

    def _resume_ai_task(self):
        self.ai_task = None
        self.ai_revision = self.ai_fingerprint = None
        if self.ground_project is None:
            self.ai_feedback.configure(text="")
            return
        root = self.ground_project.folder / "ai-tasks"
        for folder in sorted(root.glob("ai-refine_ground_mask-*") if root.exists() else (), reverse=True):
            try:
                request = json.loads((folder / "request.json").read_text(encoding="utf-8"))
                revision = int(request["revision"])
                fingerprint = self._ground_fingerprint()
                result = check_task(folder, revision, fingerprint)
            except (OSError, ValueError, KeyError):
                continue
            if result.status == "stale":
                continue
            self.ai_task, self.ai_revision, self.ai_fingerprint = folder, revision, fingerprint
            self.ground_revision = revision
            if result.status == "complete":
                self.import_ai_result(auto=True)
            elif result.status == "pending":
                self.ai_feedback.configure(text="已恢复等待中的 AI 地景任务")
                self._schedule_ai_poll()
            else:
                self.ai_feedback.configure(text=result.message)
            return
        self.ai_feedback.configure(text="")

    def compare_press(self, event):
        if event.widget.winfo_class() not in ("Entry", "TEntry") and self.levels and not self.original.get():
            self._held_compare = True
            self.original.set(True)
            self.schedule_preview()

    def compare_release(self, event):
        if getattr(self, "_held_compare", False):
            self._held_compare = False
            self.original.set(False)
            self.schedule_preview()

    def schedule_preview(self):
        self.preview_id += 1
        if self.preview_after is None:
            self.preview_after = self.after(35, self.render)

    def render(self):
        self.preview_after = None
        if not self.levels or self.model is None:
            return
        identity = self.preview_id
        levels, model, settings = self.levels, self.model, self.settings()
        zoom, center = self.zoom, self.center
        size = (max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height()))
        view_mode = self.view_mode.get()
        original = self.original.get() or (view_mode in ("starless", "stars") and self.starless_source is None)
        show_mask, show_galaxy, show_emission = self.show_mask.get(), self.show_galaxy.get(), self.show_emission.get()
        overlay_mode = self.mask_preview_mode.get()
        selected_overlay = copy.deepcopy(self._selected_region_mask()) if overlay_mode != "off" else None
        ground_mask = self.ground_mask if self.ground_dirty else self.ground_enhancement_mask
        show_ground = self.ground_show.get()
        def processor(view, x0, y0, z):
            step = 1/z
            if view_mode in ("starless", "stars") and self.starless_source is not None:
                return layer_view(view, model, kind=view_mode, origin=(x0, y0), step=step,
                                  ground_mask=ground_mask)
            enhanced = apply(view, model, settings, origin=(x0, y0), step=step, ground_mask=ground_mask)
            if show_mask:
                mask = mask_view(model, settings, view.shape[:2], origin=(x0, y0), step=step)
                alpha = mask.astype(np.float32)[..., None]/255*.28
                tint = np.array([65535, 9000, 9000], dtype=np.float32)
                enhanced = np.rint(enhanced*(1-alpha)+tint*alpha).astype(np.uint16)
            if show_galaxy:
                signal = galaxy_view(model, settings, view.shape[:2], origin=(x0, y0), step=step,
                                     ground_mask=ground_mask)
                alpha = signal.astype(np.float32)[..., None]/255*.48
                tint = np.array([22000, 45000, 65535], dtype=np.float32)
                enhanced = np.rint(enhanced*(1-alpha)+tint*alpha).astype(np.uint16)
            if show_emission:
                signal = emission_view(model, settings, view.shape[:2], origin=(x0, y0), step=step,
                                       ground_mask=ground_mask)
                alpha = signal.astype(np.float32)[..., None]/255*.6
                tint = np.array([65535, 28000, 4000], dtype=np.float32)
                enhanced = np.rint(enhanced*(1-alpha)+tint*alpha).astype(np.uint16)
            if selected_overlay is not None:
                if overlay_mode == "effective":
                    from engine import effective_mask_view
                    selection = effective_mask_view(model, settings, selected_overlay, view.shape[:2],
                                                    origin=(x0, y0), step=step, ground_mask=ground_mask,
                                                    depth=32)
                    selection = np.asarray(selection, np.float32)
                    if selection.max(initial=0) > 1:
                        selection /= 65535 if selection.max() > 255 else 255
                else:
                    from region_masks import rasterize
                    selection = rasterize(selected_overlay, view.shape[:2], origin=(x0, y0), step=step)
                alpha = np.clip(selection, 0, 1)[..., None]*.48
                tint = np.array([59000, 17000, 57000], dtype=np.float32)
                enhanced = np.rint(enhanced*(1-alpha)+tint*alpha).astype(np.uint16)
            if show_ground and ground_mask is not None:
                mask = view_mask(self.ground_mask, (x0, y0), z, view.shape[:2])
                alpha = mask.astype(np.float32)[..., None]/255*.25
                tint = np.array([10000, 58000, 56000], dtype=np.float32)
                enhanced = np.rint(enhanced*(1-alpha)+tint*alpha).astype(np.uint16)
            return enhanced
        def work(token):
            token.raise_if_cancelled()
            result = render_view(levels, {}, zoom, center, size, original, processor)
            token.raise_if_cancelled()
            return result
        self.scheduler.submit("preview", work,
            on_result=lambda data: self.events.put(("preview", identity, data)),
            on_error=lambda exc, detail: self.events.put(("preview_error", identity, (str(exc), detail))))

    def choose_output(self):
        path = filedialog.askdirectory(parent=self)
        if path:
            self.destination.set(path)

    def save_settings(self):
        if not self._review_export_allowed():
            return
        if self.mask_ai_previous is not None:
            self.status.set("请先确认或撤回 AI 蒙版预览，再保存参数")
            return
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".json", filetypes=[("银河增强参数", "*.json")])
        if path:
            data = self.settings()
            data["source_identity"] = self._settings_source_identity()
            if self.mask_ai_task is not None:
                folder, mask_id, revision, fingerprint = self.mask_ai_task
                data["pending_region_ai"] = {"folder": str(folder), "mask_id": mask_id,
                                             "revision": revision, "fingerprint": fingerprint}
            if self.review_task is not None:
                data["pending_parameter_review"] = str(self.review_task)
            Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            self.status.set("参数已保存")

    def _settings_source_identity(self):
        if self.source is None:
            return None
        try:
            stat = self.source.stat()
            return {"path": str(self.source.resolve()), "size": stat.st_size, "modified_ns": stat.st_mtime_ns}
        except OSError:
            return None

    def load_settings(self):
        path = filedialog.askopenfilename(parent=self, filetypes=[("银河增强参数", "*.json")])
        if not path:
            return
        try:
            document = json.loads(Path(path).read_text(encoding="utf-8"))
            if not isinstance(document, dict):
                raise ValueError("参数文件须为 JSON 对象")
            if "settings" in document:
                saved = document["settings"]
                saved_identity = document.get("source_identity")
                if not isinstance(saved, dict):
                    raise ValueError("导出记录中的 settings 无效")
            else:
                saved = document
                saved_identity = saved.get("source_identity")
            if not any(key in saved for key in ("strength", "galaxy", "emission", "masks", "points")):
                raise ValueError("文件不包含冬季银河参数")
            data = validate(saved)
            same_source = saved_identity is not None and saved_identity == self._settings_source_identity()
            size = self._region_size()
            same_size = size is not None and all(tuple(mask.get("geometry", {}).get("size", ())) == size
                                                for mask in data.get("masks", []))
            for key, var in self.vars.items():
                var.set(data[key])
            self.emission_target.set(data.get("emission_target", "#FFFFFF"))
            self.emission_target_mix.set(data.get("emission_target_mix", 0))
            self.glow_enabled.set(data["glow_enabled"])
            self._sync_glow_slider()
            self.scope.set(data["scope"])
            self.width.set(max(3, data["width"]*100))
            self.points = [(float(x), float(y)) for x, y in data["points"]] if same_source else []
            self._restore_region_settings(data if same_source and same_size else {"masks": []})
            self.review_task = None
            if same_source and same_size and isinstance(saved.get("pending_parameter_review"), str):
                pending_review = Path(saved["pending_parameter_review"])
                if pending_review.parent == self._review_task_root() and pending_review.is_dir():
                    self.review_task = pending_review
            if self.source is not None:
                pending = saved.get("pending_region_ai") if same_source and same_size else None
                if isinstance(pending, dict):
                    try:
                        self.mask_ai_task = (Path(pending["folder"]), str(pending["mask_id"]),
                                             int(pending["revision"]), str(pending["fingerprint"]))
                        self.check_region_ai_result()
                    except (KeyError, TypeError, ValueError):
                        self.mask_ai_task = None
                if self.mask_ai_task is None:
                    self._resume_region_ai_task()
                if self.review_task is None:
                    self._review_resume()
            self.preset.set("已载入")
            self.schedule_preview()
            self.status.set("参数已载入" if same_source and same_size else "已载入整层参数；其他照片的蒙版和中心线未移入")
        except Exception as exc:
            show_copyable_error("载入参数", str(exc), parent=self)

    def export(self):
        if not self.source or not self.model or self.busy:
            return
        if not self._review_export_allowed():
            return
        if self.mask_ai_previous is not None:
            self.status.set("请先确认或撤回 AI 蒙版预览")
            return
        if self.star_required and self.starless_source is None:
            self.status.set("去星图尚未成功载入；请重新选择 TIFF 或运行 StarNet2，再导出")
            return
        if self.ground_dirty or self.ground_draft:
            self.status.set("请先完成并重融地景，再导出当前成片")
            return
        dest = self.destination.get().strip()
        if not dest:
            self.choose_output()
            dest = self.destination.get().strip()
        if not dest:
            return
        self.export_id += 1
        identity = self.export_id
        self.busy = True
        self.export_button.configure(state="disabled")
        self.status.set("正在按原始尺寸导出 16 位 TIFF…")
        prepared, settings, ground_mask = self.prepared, self.settings(), self.ground_enhancement_mask
        self.scheduler.submit("export", lambda token: export_enhanced(prepared, dest, settings, token=token,
                              progress=lambda *data: self.events.put(("progress", identity, data)), ground_mask=ground_mask),
            on_result=lambda data: self.events.put(("exported", identity, data)),
            on_error=lambda exc, detail: self.events.put(("export_error", identity,
                         (f"无法写入输出目录：{dest}。请选择可写位置。" if isinstance(exc, PermissionError) else str(exc), detail))))

    def export_photoshop(self):
        if not self.source or not self.model or self.busy:
            return
        if not self._review_export_allowed():
            return
        if self.mask_ai_previous is not None:
            self.status.set("请先确认或撤回 AI 蒙版预览")
            return
        if self.starless_source is None or self.ground_dirty or self.ground_draft:
            self.status.set("请先配对去星图并完成地景重融")
            return
        dest = self.destination.get().strip()
        if not dest:
            self.choose_output()
            dest = self.destination.get().strip()
        if not dest:
            return
        from winter_ps import export_photoshop
        self.export_id += 1
        identity = self.export_id
        self.busy = True
        self.export_button.configure(state="disabled")
        self.ps_export_button.configure(state="disabled")
        self.status.set("正在导出 Photoshop 原图与分层蒙版…")
        prepared, settings, ground_mask = self.prepared, self.settings(), self.ground_enhancement_mask
        self.scheduler.submit("export", lambda token: export_photoshop(prepared, dest, settings, token=token,
                              progress=lambda *data: self.events.put(("progress", identity, data)), ground_mask=ground_mask),
            on_result=lambda data: self.events.put(("ps_exported", identity, data)),
            on_error=lambda exc, detail: self.events.put(("ps_export_error", identity, (str(exc), detail))))

    def poll(self):
        for _ in range(50):
            try:
                kind, identity, data = self.events.get_nowait()
            except queue.Empty:
                break
            current = (self.load_id if kind.startswith("load") else
                       self.preview_id if kind.startswith("preview") else
                       self.stack_id if kind.startswith("stack") else self.export_id)
            if kind.startswith("ground"):
                current = self.ground_id
            if kind.startswith("ai_"):
                current = self.ai_create_id
            if kind.startswith("region_ai"):
                current = self.load_id
            if kind.startswith("starnet"):
                current = self.star_id
            if identity != current:
                continue
            if kind == "loaded":
                prepared, project, preserve_view, preserve_settings = data
                self.prepared = prepared
                self.source, self.levels, self.model = prepared.source, prepared.levels, prepared.model
                self.starless_source = prepared.starless_source
                self.star_required = True
                self.original.set(self.starless_source is None)
                for button in self.star_views:
                    button.configure(state="normal" if self.starless_source else "disabled")
                if not self.starless_source:
                    self.view_mode.set("enhanced")
                if not preserve_settings:
                    self.scope.set("auto")
                    self.points.clear()
                    self.point_mode.set(False)
                    self.show_mask.set(False)
                    self.show_emission.set(False)
                    self.show_galaxy.set(False)
                    self._restore_region_settings({"masks": []})
                    self.mask_mode.set("pan")
                    self.glow_enabled.set(False)
                    self._sync_glow_slider()
                    for key, value in PRESETS[OPEN_PRESET].items():
                        if key in self.vars:
                            self.vars[key].set(value)
                    self.preset.set(OPEN_PRESET)
                self.ground_project = project
                self.branch_strength.set(round(project.transition_strength*100) if project else 0)
                self.ground_denoise.set(round(project.ground_denoise_strength*100) if project else 0)
                self.ground_mask = project.mask.copy() if project else None
                self.ground_enhancement_mask = (project.protection_mask.copy() if project and project.protection_mask is not None
                                                else self.ground_mask.copy() if project else None)
                self.ground_base_mask = project.mask.copy() if project else None
                self.ground_override_base = (project.override_mask.copy() if project and project.override_mask is not None
                                             else np.zeros_like(project.mask) if project else None)
                self.ground_override_mask = self.ground_override_base.copy() if project else None
                self.ground_ops.clear()
                self.ground_draft.clear()
                self.ground_mode.set("pan")
                self.canvas.configure(cursor="")
                self.ground_dirty = False
                self.ground_revision += 1
                if project:
                    values = tuple(f"{i+1:02d} · {name}" for i, name in enumerate(project.sources))
                    self.reference_combo.configure(values=values)
                    self.reference_choice.set(values[project.reference_index-1] if 1 <= project.reference_index <= len(values) else "")
                    self.ground_feedback.configure(text="可多边形保留地景或释放天空；重融不重跑 Siril")
                    self.ground_apply_button.configure(state="normal")
                else:
                    self.reference_combo.configure(values=())
                    self.reference_choice.set("")
                    self.ground_feedback.configure(text="打开本工具生成的叠图后可编辑")
                    self.ground_apply_button.configure(state="disabled")
                self.scope_hint.set("SkySeg 未给出天空范围；自动模式不增强。可选整图并用银河带限制。" if not self.model.sky_available else "")
                self.busy = False
                self.open_button.configure(state="normal")
                self.stack_button.configure(state="normal")
                self.export_button.configure(state="normal" if self.starless_source else "disabled")
                self.ps_export_button.configure(state="normal" if self.starless_source else "disabled")
                self.export_button._disabled_reason = ""
                self.canvas.itemconfigure(self.empty_item, state="hidden")
                if preserve_view:
                    self.clamp()
                    self.schedule_preview()
                else:
                    self.fit()
                self.status.set(f"{self.source.name} · {self.model.status} · " +
                                ("已配对去星底图" if self.starless_source else "原图可查看，待配对去星底图"))
                if self.starless_source is None:
                    self._auto_starnet()
                if not self.destination.get().strip():
                    self.destination.set(str(ROOT / "review-artifacts" / "winter-milky-way-output"))
                self._review_source_changed()
                assist_loaded = getattr(self, "_assist_source_changed", None)
                if callable(assist_loaded):
                    assist_loaded()
                self.ground_undo_image_button.configure(state="normal" if self.ground_previous_source else "disabled")
                self._resume_ai_task()
                self._resume_region_ai_task()
            elif kind == "preview" and data is not None:
                self.displayed_preview_id = identity
                pixels, position, _ = data
                if self.photo is not None and (self.photo.width(), self.photo.height()) == (pixels.shape[1], pixels.shape[0]):
                    self.photo.paste(Image.fromarray(pixels))
                else:
                    self.photo = ImageTk.PhotoImage(Image.fromarray(pixels), master=self.canvas)
                self.canvas.itemconfigure(self.image_item, image=self.photo)
                self.canvas.coords(self.image_item, *position)
                display_name = ("原图" if self.original.get() else
                                "去星底图" if self.view_mode.get() == "starless" else
                                "星点层" if self.view_mode.get() == "stars" else "增强效果")
                self.info.set(f"{display_name} · {self.zoom*100:.1f}% · 强度 {self.vars['strength'].get():.0f}")
                self.draw_points()
            elif kind == "exported":
                self.busy = False
                self.result = Path(data)
                self.export_button.configure(state="normal")
                self.ps_export_button.configure(state="normal")
                self.folder_button.configure(state="normal")
                self.status.set(f"已导出：{self.result}")
            elif kind == "ps_exported":
                self.busy = False
                self.result = Path(data)
                self.export_button.configure(state="normal")
                self.ps_export_button.configure(state="normal")
                self.folder_button.configure(state="normal")
                self.status.set(f"Photoshop 素材已导出：{self.result}")
            elif kind == "progress":
                self.status.set("正在导出：" + " ".join(map(str, data)))
            elif kind == "starnet_progress":
                self.status.set("StarNet2：" + " ".join(map(str, data)))
            elif kind == "starnet_ready":
                source, starless = data
                self.busy = False
                self.star_cancel_button.configure(state="disabled")
                if source == self.source:
                    self.status.set("去星 TIFF 已验证，正在配对分析…")
                    self.load_image(source, starless_source=starless, preserve_view=True,
                                    preserve_settings=True)
            elif kind == "stack_progress":
                self.status.set(f"Siril 叠图裁边 {data[0]:.0f}% · {data[1]}")
            elif kind == "stacked":
                self.busy = False
                self.stack_button.configure(state="normal")
                self.status.set(f"叠图完成，正在打开：{data.name}")
                self.load_image(data)
                self.result = data.parent
                self.folder_button.configure(state="normal")
            elif kind == "ground_progress":
                self.status.set(f"冻结地景重融 {data[0]:.0f}% · {data[1]}")
            elif kind == "grounded":
                self.busy = False
                self.ground_apply_button.configure(state="normal")
                self.ground_cancel_button.configure(state="disabled")
                self.ground_previous_source = self.source
                self.status.set(f"地景重融完成，正在打开：{Path(data).name}")
                self.load_image(data, preserve_view=True, preserve_settings=True)
                self.result = Path(data).parent
                self.folder_button.configure(state="normal")
            elif kind == "ai_created":
                self.ai_button.configure(state="normal")
                task, revision, fingerprint, source = data
                if source != self.source or revision != self.ground_revision or fingerprint != self._ground_fingerprint():
                    self.ai_feedback.configure(text="任务已生成，但当前图或蒙版已变化；请重新发起")
                    continue
                self.ai_task, self.ai_revision, self.ai_fingerprint = task.folder, revision, fingerprint
                prompt = task.prompt_path.read_text(encoding="utf-8")
                self.clipboard_clear()
                self.clipboard_append(prompt + "\n本地任务目录：" + str(task.folder))
                self.ai_feedback.configure(text="已复制任务说明与本地目录；等待 AI 结果，不阻塞编辑")
                self.status.set("AI 地景任务已复制到剪贴板；未自动发送")
                self._schedule_ai_poll()
            elif kind == "ai_checked":
                folder, result, revision, fingerprint = data
                if revision != self.ground_revision or fingerprint != self._ground_fingerprint():
                    self.ai_feedback.configure(text="图像或蒙版已变化；结果不会覆盖当前工作")
                    continue
                if result.status == "pending":
                    self.ai_task, self.ai_revision, self.ai_fingerprint = folder, revision, fingerprint
                    self.ai_feedback.configure(text="等待 AI 结果；也可点导入重新检查")
                    self._schedule_ai_poll()
                elif result.status == "complete":
                    self.ai_task = None
                    self.ground_mask = restore_mask(result, self.ground_mask)
                    self.ground_base_mask = self.ground_mask.copy()
                    self.ground_override_base = np.maximum(self.ground_override_mask,
                        (self.ground_mask != self.ground_project.auto_mask).astype(np.uint8)*255)
                    self.ground_override_mask = self.ground_override_base.copy()
                    self.ground_ops.clear()
                    self.ground_draft.clear()
                    self.ground_revision += 1
                    self._mark_ground_dirty()
                    self.ground_show.set(True)
                    self.ai_feedback.configure(text="AI 蒙版已校验，正在复用天空层重融…")
                    self.schedule_preview()
                    self.apply_ground()
                else:
                    self.ai_feedback.configure(text=result.message)
                    self.status.set(result.message)
                    if result.status == "failed":
                        append_runtime_log("AI 地景回传失败：" + result.message)
            elif kind == "region_ai_created":
                self.region_ai_copy_button.configure(state="normal")
                task, mask_id, revision, fingerprint = data
                mask = next((m for m in self.masks if m["id"] == mask_id), None)
                if mask is None or self._region_fingerprint(mask) != fingerprint:
                    self.region_ai_feedback.configure(text="蒙版已改变；请重新创建任务")
                    continue
                self.mask_ai_task = (task.folder, mask_id, revision, fingerprint)
                prompt = task.prompt_path.read_text(encoding="utf-8")
                self.clipboard_clear()
                self.clipboard_append(prompt + "\n本地任务目录：" + str(task.folder))
                self.region_ai_feedback.configure(text="任务已复制；等待 AI 回传，不会自动发送")
                self._schedule_region_ai_poll()
            elif kind == "region_ai_checked":
                result, mask_id, fingerprint = data
                self._receive_region_ai_result(result, mask_id, fingerprint)
            elif kind == "region_ai_error":
                self.region_ai_copy_button.configure(state="normal")
                self.region_ai_feedback.configure(text=f"局部蒙版 AI 任务失败：{data[0]}")
                append_runtime_log(f"冬季银河局部 AI：{data[0]}\n{data[1]}")
            elif kind.endswith("error"):
                if kind != "preview_error":
                    self.busy = False
                    self.star_cancel_button.configure(state="disabled")
                    self.open_button.configure(state="normal")
                    self.stack_button.configure(state="normal")
                    self.ground_apply_button.configure(state="normal" if self.ground_project else "disabled")
                    self.ground_cancel_button.configure(state="disabled")
                    self.ai_button.configure(state="normal")
                    self.export_button.configure(state="normal" if self.source else "disabled")
                    self.ps_export_button.configure(state="normal" if self.starless_source else "disabled")
                    if kind in ("starnet_error", "load_error") and self.star_required:
                        self.original.set(True)
                        self.export_button.configure(state="disabled")
                        self.status.set("去星未完成；原图可查看，增强导出暂停。请选择去星图或重试。")
                append_runtime_log(f"冬季银河 {kind}: {data[0]}\n{data[1]}")
                self.status.set(f"操作失败：{data[0]}")
                if kind in ("starnet_error", "load_error") and self.star_required:
                    self.status.set(f"去星未完成，原图可查看，增强导出暂停：{data[0]}")
                show_copyable_error("冬季银河增强", data[0], parent=self, details=data[1])
        if self.winfo_exists():
            self.after(60, self.poll)

    def draw_points(self):
        self.canvas.delete("range_points")
        self.canvas.delete("ground_points")
        self.canvas.delete("region_points")
        if self.original.get() or not self.levels:
            return
        self._draw_region_points()
        h, w = self.levels[0].shape[:2]
        def screen(points):
            coords = []
            for nx, ny in points:
                coords.extend((self.canvas.winfo_width()/2+(nx*w-self.center[0])*self.zoom,
                               self.canvas.winfo_height()/2+(ny*h-self.center[1])*self.zoom))
            return coords
        if self.point_mode.get():
            coords = screen(self.points)
            for x, y in zip(coords[::2], coords[1::2]):
                self.canvas.create_oval(x-4,y-4,x+4,y+4,fill="#f0c568",outline="#2c2c2c",tags="range_points")
            if len(coords) >= 4:
                self.canvas.create_line(*coords,fill="#f0c568",width=2,tags="range_points")
        if self.ground_project and self.ground_mode.get() != "pan":
            for mode, points in self.ground_ops:
                coords = screen(points)
                self.canvas.create_polygon(*coords, outline="#80dfd1" if mode == "ground" else "#dca1e8",
                                           fill="", width=2, tags="ground_points")
            coords = screen(self.ground_draft)
            for x, y in zip(coords[::2], coords[1::2]):
                self.canvas.create_oval(x-4,y-4,x+4,y+4,fill="#80dfd1" if self.ground_mode.get()=="ground" else "#dca1e8",
                                        tags="ground_points")
            if len(coords) >= 4:
                self.canvas.create_line(*coords, fill="#80dfd1" if self.ground_mode.get()=="ground" else "#dca1e8",
                                        width=2, tags="ground_points")

    def open_result(self):
        if self.result:
            open_folder(self.result.parent if self.result.is_file() else self.result)

    def close(self):
        assist_close = getattr(self, "_assist_close", None)
        if callable(assist_close):
            assist_close()
        self.scheduler.shutdown(wait=False)
        if self.preview_after is not None:
            self.after_cancel(self.preview_after)
        if self.ai_poll_after is not None:
            self.after_cancel(self.ai_poll_after)
        if self.mask_ai_poll_after is not None:
            self.after_cancel(self.mask_ai_poll_after)
        cancel_widget_timers(self)
        self.destroy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", nargs="?", help="已显影 TIFF/PNG/JPEG 路径")
    parser.add_argument("--sample", action="store_true", help="打开准备好的验证样片")
    parser.add_argument("--starless", metavar="TIFF", help="与打开的照片同尺寸的外部 RGB16 sRGB 去星 TIFF")
    parser.add_argument("--smoke-report", metavar="JSON", help="运行打包版 Tk 专项并写入报告")
    parser.add_argument("--winter-smoke-report", metavar="JSON", help="用明确配对的合成图运行隔离 Tk 蒙版专项")
    args = parser.parse_args()
    if args.winter_smoke_report:
        if not args.image or not args.starless:
            parser.error("--winter-smoke-report 需要合成原图路径和 --starless 配对路径")
        from winter_ui_smoke import run as run_winter_ui_smoke
        try:
            run_winter_ui_smoke(Path(args.image), Path(args.starless), args.winter_smoke_report)
        except Exception as exc:
            Path(args.winter_smoke_report).write_text(json.dumps({
                "status": "failed", "error_type": type(exc).__name__,
                "error": str(exc), "traceback": traceback.format_exc(),
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            raise SystemExit(1)
        return
    if args.smoke_report:
        from smoke import run
        run(args.smoke_report)
        return
    initial = sample_path() if args.sample else args.image
    if args.starless and not initial:
        parser.error("--starless 需要照片路径或 --sample")
    WinterMilkyWayApp(initial, starless=args.starless).mainloop()


if __name__ == "__main__":
    main()
