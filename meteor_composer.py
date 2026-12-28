from __future__ import annotations
# PyInstaller's spawn worker must branch before GUI and model imports. This
# also keeps the packaged SkySeg child from opening another application window.
import multiprocessing as _meteor_multiprocessing
_meteor_multiprocessing.freeze_support()
import os as _meteor_os
if __name__ == "__mp_main__":
    # Spawn imports this module before calling the child target. Keep NumPy's
    # OpenBLAS reservation local to the named SkySeg process.
    from skyseg_child_env import configure_skyseg_child_openblas
    configure_skyseg_child_openblas()
if __name__ == "__main__" and _meteor_os.environ.get("METEOR_SKYSEG_PROCESS_SMOKE_REPORT"):
    from screening_skyseg_process import run_packaged_smoke
    raise SystemExit(run_packaged_smoke(
        _meteor_os.environ["METEOR_SKYSEG_PROCESS_SMOKE_REPORT"],
        _meteor_os.environ["METEOR_SKYSEG_PROCESS_SMOKE_INPUT"],
    ))
from meteor_blending import BLEND_MODES, blend_kind, blend_signal, remove_mask_stars
from meteor_stroke_groups import connected_components_for_paints, directly_touching_paints, union_group_mask

import json
import os
import queue
import shutil
import sys
import threading
import uuid
import time
import traceback
import gc
import tempfile
import weakref
from collections import OrderedDict, deque
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from dataclasses import dataclass, asdict, replace
from pathlib import Path
from types import SimpleNamespace, MethodType
from typing import Iterable

import cv2
import numpy as np
import psutil
import tifffile
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageOps, ImageTk
from incremental_parameters import NO_VISIBLE_PIXEL_UPDATE
from alignment_workspace import open_alignment_workspace
from meteor_screening import open_screening_workspace
from video_meteor import open_video_workspace
from platform_utils import open_folder
from error_dialog import show_copyable_error, show_runtime_log
from background_tasks import BackgroundTaskScheduler, CancellationToken
from meteor_detection import (
    ML_FEATURE_NAMES,
    calibrate_secondary_candidate_scores,
    candidate_feature_vector,
    fixed_position_repeat_ids,
    predict_gradient_boosting,
    prepare_ml_maps,
)
from preview_viewer import ExactPreviewViewer
from ui_navigation import keep_tree_row_in_navigation_runway
from toolbox import PRODUCT_NAME, build_home, tool_menu_button, settings_menu_button
from ui_theme import apply_theme


APP_NAME = PRODUCT_NAME
APP_VERSION = "0.3.5"
# Legacy module names stay available to the editor and existing integrations.
# Pixel algorithms and the Stroke type live in the Tk-free core.
from meteor_composer_core import *


class MeteorComposer(tk.Tk):
    def __init__(self) -> None:
        from dpi_support import enable_high_dpi
        enable_high_dpi()
        super().__init__()
        apply_theme(self)
        self.title(f"{APP_NAME} — {APP_VERSION}")
        width = min(1280, int(self.winfo_screenwidth() * .9))
        height = min(820, int(self.winfo_screenheight() * .85))
        self.geometry(f"{width}x{height}+{(self.winfo_screenwidth()-width)//2}+{max(20, (self.winfo_screenheight()-height)//2-20)}")
        self.minsize(min(660, width), min(500, height))

        self.source_dir = tk.StringVar()
        self.base_dir = tk.StringVar()
        self.output_dir = tk.StringVar()
        self.output_mode = tk.StringVar(value="combined")
        self.base_selection_summary = tk.StringVar(value="")
        self.brush_width = tk.IntVar(value=18)
        self.eraser_width = tk.IntVar(value=40)
        self.feather = tk.IntVar(value=10)
        self.match_exposure = tk.BooleanVar(value=False)
        self.default_match_exposure = tk.BooleanVar(value=False)
        self.match_exposure_policy = tk.StringVar(value="跟随全局")
        self.curve_enabled = tk.BooleanVar(value=False)
        self.curve_shadows = tk.IntVar(value=15)
        self.curve_highlights = tk.IntVar(value=25)
        self.default_preserve_brightness = tk.BooleanVar(value=True)
        self.default_meteor_brightness = tk.IntVar(value=100)
        self.meteor_brightness = tk.IntVar(value=100)
        self.brightness_override = tk.BooleanVar(value=False)
        self.default_background_cleanup = tk.IntVar(value=70)
        self.batch_brightness = tk.IntVar(value=100)
        self.batch_cleanup = tk.IntVar(value=70)
        # A slider gesture has one immutable target set.  Material filters are
        # deliberately live for navigation, but changing one mid-drag must
        # never redirect the remainder of that drag to different meteors.
        self.batch_adjustment_gesture_field: str | None = None
        self.batch_adjustment_gesture_refs: list[tuple[str, int]] = []
        self.auto_optimize = tk.BooleanVar(value=True)
        self.auto_optimize_strength = tk.StringVar(value="标准")
        self.selected_auto_summary = tk.StringVar(value="自动参数：尚未分析")
        self.base_exposure_tenths = tk.IntVar(value=0)
        self.base_exposure_label = tk.StringVar(value="+0.0 EV")
        self.exact_preview_status = tk.StringVar(value="精准预览：自动")
        self.preview_quality_status = tk.StringVar(value="当前画布：原始像素")
        self.selected_object_summary = tk.StringVar(value="尚未选择流星")
        self.selected_source_labels = {
            name: tk.StringVar(value=name) for name in (
                "亮度%", "背景净化", "饱和度%", "蒙版内去星%", "蒙版收缩%",
                "黑场", "保持亮部", "局部曝光/颜色匹配", "混合方式", "羽化px",
            )
        }
        self.selected_brightness = tk.IntVar(value=100)
        self.selected_cleanup = tk.IntVar(value=70)
        self.selected_saturation = tk.IntVar(value=100)
        self.selected_preserve = tk.BooleanVar(value=True)
        self.selected_match = tk.BooleanVar(value=False)
        self.selected_blend = tk.StringVar(value="线性减淡（添加）")
        self.selected_star_removal = tk.IntVar(value=0)
        self.selected_mask_choke = tk.IntVar(value=0)
        self.selected_black_point = tk.DoubleVar(value=0.0)
        self.selected_black_point_text = tk.StringVar(value="0.00")
        self.selected_feather = tk.IntVar(value=10)
        self.selected_source_mode = tk.StringVar(value="对齐图")
        self.loading_selected_adjustments = False
        self.candidate_threshold = tk.IntVar(value=55)
        self.candidate_summary = tk.StringVar(value="当前图尚未分析候选")
        self.ai_model_status = tk.StringVar()
        self.autosave_status = tk.StringVar(value="自动保存：等待更改")
        self.export_tiff = tk.BooleanVar(value=False)
        self.blend_mode = tk.StringVar(value="线性减淡（添加）")
        self.edit_mode = tk.StringVar(value="paint")
        # A restored/opened project should immediately show its result, not an
        # empty source canvas that requires the user to discover view button 3.
        self.view_mode = tk.StringVar(value="blend")
        self.source_state_label = tk.StringVar(value="当前素材：自动对齐图")
        self.blend_preview_label = tk.StringVar(value="显示融合")
        self.source_preview_label = tk.StringVar(value="显示来源")
        # The material browser is the navigation authority.  This text is
        # deliberately independent from the source filename: it tells the
        # user where the current photo sits in the *visible* filtered list.
        self.canvas_navigation_label = tk.StringVar(value="0 / 0")
        self.canvas_toolbar_compact = False
        self.show_mask = tk.BooleanVar(value=True)
        self.h_mask_held = False
        self.status = tk.StringVar(value="")

        self.files: list[Path] = []
        self.selected_base_files: list[Path] = []
        self.pairs: dict[str, Path] = {}
        self.pairing_signature: str | None = None
        self.original_sources: dict[str, Path] = {}
        self.use_original_sources: set[str] = set()
        self.alignment_statuses: dict[str, str] = {}
        # Presentation-only labels for material navigation. They never gate
        # compositing or export, and older projects simply start colourless.
        self.material_color_tags: dict[str, str] = {}
        # Project-only removals are tombstones, never filesystem operations.
        # They keep a re-scan from silently reintroducing a deliberately
        # removed source until the user explicitly restores it with undo.
        self.removed_materials: set[str] = set()
        self.project_remove_undo: list[dict] = []
        self.project_remove_redo: list[dict] = []
        self.strokes: dict[str, list[Stroke]] = {}
        self.candidates: dict[str, list[Stroke]] = {}
        self.candidate_thresholds: dict[str, int] = {}
        self.adjustment_defaults = {
            "match_exposure": False, "curve_enabled": False,
            "curve_shadows": 15, "curve_highlights": 25,
            "preserve_brightness": True, "meteor_brightness": 100,
            "background_cleanup": 70,
            "auto_optimize": True,
        }
        self.image_adjustments: dict[str, dict] = {}
        self.loading_adjustments = False
        self.setting_candidate_threshold = False
        self.edit_history: dict[str, list[tuple[str, int, object]]] = {}
        self.edit_redo: dict[str, list[tuple[str, int, object]]] = {}
        self.last_edit_key: str | None = None
        self.history_ui_updating = False
        self.history_batch_navigation = False
        self.current_path: Path | None = None
        self.preview_rgb: np.ndarray | None = None
        self.preview_source: np.ndarray | None = None
        self.preview_aligned_source: np.ndarray | None = None
        self.preview_original_source: np.ndarray | None = None
        self.preview_base: np.ndarray | None = None
        self.preview_photo: ImageTk.PhotoImage | None = None
        self.preview_image_item: int | None = None
        self.preview_cache: OrderedDict[tuple[str, ...], tuple] = OrderedDict()
        self.base_preview_cache: OrderedDict[tuple[str, int, int, int], np.ndarray] = OrderedDict()
        self.layer_preview_cache: OrderedDict[tuple[str, int, int, int, int], np.ndarray] = OrderedDict()
        self.preview_cache_lock = threading.Lock()
        display_budget, precision_budget, viewport_budget = preview_memory_budgets()
        # These legacy caches also retain full-resolution arrays. Bound them by
        # bytes so they cannot silently defeat the decoded-image LRU budget.
        self.preview_cache_bytes = 0
        self.layer_preview_cache_bytes = 0
        self.preview_cache_budget = max(192 << 20, display_budget // 3)
        self.layer_preview_cache_budget = max(256 << 20, display_budget // 2)
        self.full_display_cache: OrderedDict[tuple[str, int, int], np.ndarray] = OrderedDict()
        self.full_precision_cache: OrderedDict[tuple[str, int, int], np.ndarray] = OrderedDict()
        self.full_display_cache_bytes = 0
        self.full_precision_cache_bytes = 0
        self.full_display_cache_budget = display_budget
        self.full_precision_cache_budget = precision_budget
        self.full_cache_inflight: dict[tuple[str, str, int, int], _FullImageFlight] = {}
        self.full_decode_inflight: dict[tuple[str, int, int], _FullImageFlight] = {}
        self.full_cache_pinned_paths: set[str] = set()
        self.prefetch_generation = 0
        self.prefetch_active_count = 0
        self.viewport_cache: OrderedDict[tuple, tuple[Image.Image, int]] = OrderedDict()
        self.viewport_cache_bytes = 0
        self.viewport_cache_budget = viewport_budget
        self.preview_frame_serial = 0
        self.preview_mask_overlay: tuple[np.ndarray, tuple[int, int, int, int]] | None = None
        # Source-mask editing can contain dozens of strokes spread across an 8K
        # frame.  Keep only the displayed viewport's alpha here; constructing
        # one union rectangle for every stroke can otherwise allocate a whole
        # 8K float mask merely to tint one screen-sized area.
        self.source_mask_overlay_strokes: tuple[Stroke, ...] = ()
        self.source_mask_overlay_revision = 0
        self.source_mask_viewport_cache: tuple[tuple, tuple[np.ndarray, tuple[int, int, int, int]] | None] | None = None
        self.preview_request_id = 0
        self.preview_selection_after_id: str | None = None
        self.tree_blank_pointer_active = False
        self.tree_selection_suppress_until = 0.0
        self.tree_selection_suppress_iid: str | None = None
        self.preview_display_size: tuple[int, int] | None = None
        self.canvas_zoom = 1.0
        self.canvas_zoom_reason = "initial-default"
        self.canvas_fit_mode = True
        self.canvas_preserve_fit_once = False
        self.canvas_fit_after_id: str | None = None
        self.canvas_last_allocation: tuple[int, int] | None = None
        self.canvas_center_x = 0.0
        self.canvas_center_y = 0.0
        self.canvas_image_shape: tuple[int, int] | None = None
        self.canvas_pan_start: tuple[int, int, float, float] | None = None
        self.canvas_pan_with_left = False
        self.canvas_pan_button: int | None = None
        self.space_pan_held = False
        self.hand_tool = tk.BooleanVar(value=False)
        self.canvas_interactive_after_id: str | None = None
        self.canvas_refine_after_id: str | None = None
        self.last_viewport_render_source = "none"
        self.canvas_zoom_label = tk.StringVar(value="适合窗口")
        self.global_preview_rgb: np.ndarray | None = None
        self.global_labeled_preview_rgb: np.ndarray | None = None
        self.global_preview_signature: str | None = None
        self.global_preview_loading_signature: str | None = None
        self.global_preview_failed_signature: str | None = None
        self.global_preview_pending_signature: str | None = None
        self.global_preview_request_after_id: str | None = None
        self.global_preview_generation = 0
        self.last_incremental_box: tuple[int, int, int, int] | None = None
        self.realtime_label_after_id: str | None = None
        self.shared_base_loading_signature: str | None = None
        self.global_exact_after_id: str | None = None
        self.exact_preview_rgb: np.ndarray | None = None
        self.exact_labeled_preview_rgb: np.ndarray | None = None
        self.exact_preview_full_rgb: np.ndarray | None = None
        self.exact_labeled_preview_full_rgb: np.ndarray | None = None
        self.exact_preview_signature: str | None = None
        self.export_running = False
        self.exact_preview_loading_signature: str | None = None
        self.exact_preview_failed_signature: str | None = None
        self.exact_preview_pending_signature: str | None = None
        self.exact_preview_request_after_id: str | None = None
        self.exact_preview_open_when_ready = False
        self.exact_preview_window: ExactPreviewViewer | None = None
        self.exact_preview_generation = 0
        self.candidate_batch_active = False
        self.candidate_batch_start_after_id: str | None = None
        self.current_dims = (1, 1)
        self.display_box = (0, 0, 1, 1)
        self.active_points: list[tuple[float, float]] = []
        self.active_canvas_line: int | None = None
        self.active_shift_line = False
        self.active_tool_mode: str | None = None
        self.active_tool_width = 0
        self.active_tool_feather = 0
        self.live_erase_stroke: Stroke | None = None
        self.last_live_render = 0.0
        self.shift_anchors: dict[str, tuple[float, float]] = {}
        self.pending_batch_source: tuple[int, str, str] | None = None
        self.cursor_position: tuple[float, float] | None = None
        self.cursor_items: list[int] = []
        self.last_candidate_hover_time = 0.0
        self.last_candidate_hover_position: tuple[float, float] | None = None
        self.alt_previous_mode: str | None = None
        self.alt_pressed_keys: set[str] = set()
        self.alt_focus_after_id: str | None = None
        self.last_alt_press_time = 0.0
        # Tk's event.state uses a different Alt/Option bit on each windowing
        # system: Windows ALT_MASK, Aqua Mod2, X11 usually Mod1. On Windows
        # 0x0008 is NumLock, not Alt (TkWinGetModifierState).
        windowing_system = self.tk.call("tk", "windowingsystem")
        self.alt_state_mask = {"win32": 0x20000, "aqua": 0x0010}.get(windowing_system, 0x0008)
        # (selected tool, starting width, starting screen x, mouse button).
        # Alt temporarily reverses edit_mode, so size adjustment must retain
        # the tool selected before Alt was pressed.
        self.size_drag: tuple[str, int, int, int] | None = None
        self.size_drag_origin: tuple[float, float] | None = None
        self.active_action_index = -1
        self.context_stroke_index: int | None = None
        self.context_highlight: int | None = None
        self.selected_object: tuple[str, int] | None = None
        # The first click selects a meteor; later drags edit its mask.  The
        # inspector exposes a separate move tool for deliberate transforms.
        self.selected_canvas_tool = tk.StringVar(value="move")
        # A final-composite-only rectangle gesture which removes whole logical
        # meteors only after the user chooses the explicit region-menu action.
        self.region_clear_start: tuple[float, float] | None = None
        self.region_clear_selection: tuple[float, float, float, float] | None = None
        self.region_clear_item: int | None = None
        # A press in the region tool always starts a marquee.  Remember its
        # initial object only so a release without a drag can become a normal
        # single-meteor selection.
        self.region_clear_press_object: tuple[str, int] | None = None
        self.region_clear_press_canvas: tuple[float, float] | None = None
        self.region_clear_dragged = False
        # Region actions live in the canvas instead of an override-redirect
        # Toplevel.  On Windows that popup can lose focus before it paints.
        self.region_clear_menu_items: dict[str, int] = {}
        self.region_clear_menu_actions: dict[int, str] = {}
        self.region_clear_roi_queue: list[tuple[tuple[str, int], list[Stroke], list[Stroke]]] = []
        self.region_clear_roi_scheduling = False
        self.force_refresh_active = False
        self.active_selected_mask: tuple[str, int] | None = None
        self.object_drag_mode: str | None = None
        self.object_drag_start: tuple[float, float] | None = None
        self.object_drag_original: Stroke | None = None
        self.object_drag_live_source: np.ndarray | None = None
        self.object_drag_live_background: np.ndarray | None = None
        self.object_drag_live_frame: np.ndarray | None = None
        self.object_drag_live_box: tuple[int, int, int, int] | None = None
        self.object_drag_live_background_patch: np.ndarray | None = None
        self.object_drag_live_background_box: tuple[int, int, int, int] | None = None
        self.object_drag_live_last_patch: np.ndarray | None = None
        self.object_drag_live_last_patch_box: tuple[int, int, int, int] | None = None
        self.object_drag_live_last_patches: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
        self.object_drag_live_full_width = 1
        self.object_drag_live_settings: tuple | None = None
        self.object_drag_last_render = 0.0
        self.object_handle_centers: dict[str, tuple[float, float]] = {}
        self.object_overlay_items: list[int] = []
        self.mask_choke_preview_item: int | None = None
        self.mask_choke_preview_photo: ImageTk.PhotoImage | None = None
        self.mask_choke_preview_after_id: str | None = None
        self.hover_candidate_index: int | None = None
        self.hover_candidate_items: list[int] = []
        self.work_queue: queue.Queue = queue.Queue()
        self.background_tasks = BackgroundTaskScheduler(
            max_workers=4, thread_name_prefix="meteor-background"
        )
        self.background_task_sequence = 0
        self.ranker_model = load_meteor_ranker()
        self.ai_model_status.set(meteor_model_status(self.ranker_model))
        self.autosave_path = autosave_file_path()
        self.autosave_after_id: str | None = None
        self.autosave_suspended = True
        self.active_project_path: Path | None = None
        self.project_context = tk.StringVar(value="未命名项目 · 自动保存到恢复记录")
        self.video_window = None
        self.video_interval_window = None
        self.alignment_window = None
        self.screening_window = None
        self.screening_source_paths: list[str] = []
        self.screening_reviews: dict[str, dict] = {}
        self.pending_screening_summary = tk.StringVar(value="")
        self.last_export_path: Path | None = None

        self._build_ui()
        from action_icons import iconize_actions
        iconize_actions(self)
        # Keep the declared minimum usable in physical client pixels at high DPI.
        self.minsize(660, 500)
        self.composite_workflow.refresh()
        self._bind_shortcuts()
        self._setup_autosave()
        self.after(150, self._poll_queue)
        # Restore before the user can interact. The former 350 ms callback
        # could run immediately after an unrelated click, collapse panels and
        # reload the current image twice, which looked exactly like click-to-zoom.
        if not os.environ.get("METEOR_REAL_POINTER_SMOKE_REPORT"):
            self._restore_autosave()

    def destroy(self) -> None:
        if getattr(self, "canvas_fit_after_id", None) is not None:
            try:
                self.after_cancel(self.canvas_fit_after_id)
            except tk.TclError:
                pass
            self.canvas_fit_after_id = None
        if getattr(self, "autosave_after_id", None) is not None and not self.autosave_suspended:
            self._flush_pending_autosave()
        from ui_navigation import cancel_widget_timers
        cancel_widget_timers(self)
        scheduler = getattr(self, "background_tasks", None)
        if scheduler is not None:
            scheduler.shutdown(wait=False)
            self.background_tasks = None
        super().destroy()

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=10)
        self.composite_panel = root
        self.toolbox_home = None
        root.pack(fill="both", expand=True)

        header = ttk.Frame(root)
        self.header_panel = header
        header.pack(fill="x", pady=(0, 4))
        ttk.Button(header, text="← 流星工具", command=lambda: self.show_toolbox(("meteor",))).pack(side="left")
        self.tool_menu_button = tool_menu_button(header, self)
        self.tool_menu_button.pack(side="left", padx=(6, 0))
        self.settings_button = settings_menu_button(header)
        self.settings_button.pack(side="left", padx=6)
        self.workspace_title_label = ttk.Label(header, text="流星合成", style="Heading.TLabel")
        self.workspace_title_label.pack(side="left", padx=12)
        self.project_context_label = ttk.Label(header, textvariable=self.project_context,
                                               style="Muted.TLabel")
        self.project_context_label.pack(side="left", padx=(2, 0))
        header.bind("<Configure>", lambda event: self._reflow_file_actions(event.width), add=True)
        header.bind("<Configure>", lambda _event: self.after_idle(self._refresh_project_context), add=True)
        from action_icons import ActionHint
        self.project_context_hint = ActionHint(self.project_context_label)
        self.material_toggle_button = ttk.Button(header, text="隐藏素材栏", command=self._toggle_material_panel)
        self.material_toggle_button._action_icon_key = "layers"
        self.inspector_toggle_button = ttk.Button(header, text="隐藏参数栏", command=self._toggle_inspector_panel)
        self.inspector_toggle_button._action_icon_key = "sliders"
        self.paths_toggle_button = ttk.Button(header, text="素材与底图", command=self._toggle_paths_panel)
        self.paths_toggle_button.pack(side="right", padx=(0, 6), before=header.winfo_children()[0])
        from composite_workflow import FileActions
        file_header = header
        self.file_actions = FileActions(file_header)
        self.file_actions.pack(side="right", padx=(4, 6), before=header.winfo_children()[0])
        self.load_project_button = self.file_actions.add("载入项目", self.load_project)
        self.recent_projects_button, self.recent_projects_menu = self.file_actions.add_menu(
            "最近项目", self._populate_recent_projects_menu
        )
        self.recent_projects_button.pack_forget()
        self.save_project_button = self.file_actions.add("保存项目", self.save_project)
        self.export_button = self.file_actions.add("导出合成结果", self.export)
        self.export_button.configure(style="Primary.TButton")
        self.file_more_button = ttk.Menubutton(self.file_actions, text="更多")
        self.file_more_menu = tk.Menu(self.file_more_button, tearoff=0,
                                      postcommand=self._refresh_file_menu)
        self.recent_projects_menu.configure(postcommand=self._populate_recent_projects_menu)
        self.file_more_menu.add_cascade(label="最近项目", menu=self.recent_projects_menu)
        self.file_more_menu.add_command(label="打开导出文件夹", command=lambda: self.open_output_button.invoke())
        self.file_more_menu.add_command(label="查看快捷键（F1）", command=self.show_shortcuts)
        self.file_more_button.configure(menu=self.file_more_menu)
        self.file_more_button.pack(side="left")
        self.open_output_button = self.file_actions.add("打开导出文件夹", self._open_output_folder)
        self.open_output_button.pack_forget()
        self.file_compact_button = ttk.Menubutton(header, text="项目与导出")
        compact_menu = tk.Menu(self.file_compact_button, tearoff=0,
                               postcommand=self._refresh_file_menu)
        for label, action in (("载入项目", self.load_project_button.invoke), ("保存项目", self.save_project_button.invoke),
                              ("导出合成结果", self.export_button.invoke), ("打开导出文件夹", self.open_output_button.invoke),
                              ("查看快捷键（F1）", self.show_shortcuts)):
            compact_menu.add_command(label=label, command=action)
        compact_menu.add_cascade(label="最近项目", menu=self.recent_projects_menu)
        self.file_compact_menu = compact_menu
        self.file_compact_button.configure(menu=compact_menu)
        self._refresh_project_context()

        paths = ttk.LabelFrame(root, text="素材与输出", padding=6)
        paths.pack(fill="x")
        self.paths_panel = paths
        mode_row = ttk.Frame(paths)
        mode_row.grid(row=0, column=0, columnspan=7, sticky="w", pady=(0, 3))
        ttk.Label(mode_row, text="输出").pack(side="left", padx=(0, 7))
        ttk.Radiobutton(
            mode_row, text="合到一张底图", variable=self.output_mode,
            value="combined", command=self._output_mode_changed,
        ).pack(side="left")
        ttk.Radiobutton(
            mode_row, text="同名分别输出", variable=self.output_mode,
            value="separate", command=self._output_mode_changed,
        ).pack(side="left", padx=(18, 0))
        ttk.Button(mode_row, text="银拱合成…", command=self.open_panorama_composite_workspace).pack(side="left", padx=(18, 0))
        self._path_row(paths, 1, "流星/对齐照片文件夹", self.source_dir, self._browse_source)
        pending_summary_slot = ttk.Frame(paths, height=38)
        pending_summary_slot.grid(row=3, column=0, columnspan=7, sticky="ew", pady=(3, 0))
        pending_summary_slot.pack_propagate(False)
        self.pending_summary_slot = pending_summary_slot
        pending_summary_slot.grid_remove()
        ttk.Label(pending_summary_slot, textvariable=self.pending_screening_summary,
                  wraplength=790, justify="left").pack(anchor="w")
        ttk.Label(paths, text="干净底图", width=9).grid(row=1, column=3, sticky="w", pady=2, padx=(14, 0))
        ttk.Entry(paths, textvariable=self.base_dir).grid(row=1, column=4, sticky="ew", padx=5)
        base_buttons = ttk.Frame(paths)
        base_buttons.grid(row=1, column=5, sticky="w")
        self.base_files_button = ttk.Button(base_buttons, text="选择一张…", command=self._browse_base_files)
        self.base_files_button.pack(side="left")
        self.base_folder_button = ttk.Button(base_buttons, text="选择文件夹…", command=self._browse_base_folder)
        self.base_folder_button.pack(side="left", padx=(4, 0))
        ttk.Label(paths, textvariable=self.base_selection_summary).grid(row=1, column=6, sticky="w", padx=(4, 0))
        self._path_row(paths, 2, "输出文件夹（可留空）", self.output_dir, self._browse_output)
        ttk.Button(paths, text="扫描素材", command=self.scan_inputs).grid(row=2, column=5, sticky="ew")
        paths.columnconfigure(1, weight=1)
        paths.columnconfigure(4, weight=1)
        self._update_output_mode_ui()

        inspector = ttk.Frame(root, width=350)
        self.edit_inspector = inspector
        inspector.pack(side="right", fill="y", padx=(10, 0))
        inspector.pack_propagate(False)
        from composite_workflow import CompositeWorkflow
        self.composite_workflow = CompositeWorkflow(inspector, self)
        self.composite_workflow.pack(fill="x")
        body = ttk.Panedwindow(root, orient="horizontal")
        self.body_panes = body
        body.pack(fill="both", expand=True, pady=(5, 4))

        left = ttk.Frame(body, width=260)
        self.material_panel = left
        self.material_panel_visible = True
        self.inspector_panel_visible = True
        self._material_panel_user_override = False
        self._user_moved_material_sash = False
        self._last_workspace_width = None
        body.add(left, weight=0)
        body.bind("<ButtonRelease-1>", self._material_sash_released, add=True)
        body.bind("<Configure>", self._material_body_configured, add=True)
        root.bind("<Configure>", self._reflow_workspace_columns, add=True)
        from composite_material_list import MaterialList
        self.material_list = MaterialList(left, self)
        self.tree = self.material_list.tree
        self.tree.bind("<ButtonPress-1>", self._tree_pointer_press, add=True)
        self.tree.bind("<ButtonRelease-1>", self._tree_pointer_release, add=True)
        self.tree.bind("<<TreeviewSelect>>", self._tree_selection_changed)
        self.tree.bind("<Delete>", lambda _event: (self.remove_material_from_project(), "break")[1])

        center = ttk.Frame(body)
        body.add(center, weight=1)
        edit_history = ttk.Frame(inspector)
        edit_history.pack(fill="x", pady=4)
        self.undo_button = ttk.Button(edit_history, text="撤销", command=self.undo_stroke)
        self.undo_button.pack(side="left", padx=(14, 0))
        self.redo_button = ttk.Button(edit_history, text="重做", command=self.redo_stroke)
        self.redo_button.pack(side="left", padx=(4, 0))
        self.history_button = ttk.Button(
            edit_history, text="历史记录", command=self._show_history_panel,
        )
        self.history_button.pack(side="left", padx=(4, 0))
        canvas_host = ttk.Frame(center)
        self.canvas_host = canvas_host
        canvas_host.pack(fill="both", expand=True)
        canvas_host.grid_rowconfigure(0, weight=1)
        canvas_host.grid_columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(canvas_host, background="#181818", cursor="none", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.empty_canvas_button = ttk.Button(self.canvas, text="选择素材和底图…", command=self._choose_initial_materials)
        self.canvas_y_scrollbar = ttk.Scrollbar(
            canvas_host, orient="vertical", command=lambda *args: self._canvas_scroll("y", *args),
        )
        self.canvas_y_scrollbar.grid(row=0, column=1, sticky="ns")
        self.canvas_x_scrollbar = ttk.Scrollbar(
            canvas_host, orient="horizontal", command=lambda *args: self._canvas_scroll("x", *args),
        )
        self.canvas_x_scrollbar.grid(row=1, column=0, sticky="ew")
        ttk.Frame(canvas_host).grid(row=1, column=1, sticky="nsew")
        # Canvas navigation and view controls belong with the canvas, rather
        # than competing with project actions at the top of the workspace.
        # The fixed-height slot keeps a view/tab/status change from altering
        # the canvas allocation or its normalized visible field.
        canvas_toolbar = ttk.Frame(center, height=34)
        self.canvas_toolbar = canvas_toolbar
        canvas_toolbar.pack(side="bottom", fill="x", pady=(4, 0), before=canvas_host)
        canvas_toolbar.pack_propagate(False)
        self.canvas_toolbar_navigation = ttk.Frame(canvas_toolbar)
        self.canvas_nav_previous_button = ttk.Button(
            self.canvas_toolbar_navigation, text="◀", width=3,
            command=lambda: self._select_relative(-1),
        )
        self.canvas_nav_previous_button.pack(side="left")
        self.canvas_nav_count_label = ttk.Label(self.canvas_toolbar_navigation, textvariable=self.canvas_navigation_label, width=7, anchor="center")
        self.canvas_nav_count_label.pack(side="left", padx=2)
        self.canvas_nav_next_button = ttk.Button(
            self.canvas_toolbar_navigation, text="▶", width=3,
            command=lambda: self._select_relative(1),
        )
        self.canvas_nav_next_button.pack(side="left")

        self.canvas_toolbar_views = ttk.Frame(canvas_toolbar)
        self.canvas_view_labels = {
            "source": tk.StringVar(value="素材"),
            "base": tk.StringVar(value="干净底图"),
            "blend": tk.StringVar(value="显示融合"),
            "labeled": tk.StringVar(value="显示来源"),
        }
        self.canvas_view_buttons: dict[str, ttk.Radiobutton] = {}
        for value in ("source", "base", "blend", "labeled"):
            button = ttk.Radiobutton(
                self.canvas_toolbar_views, textvariable=self.canvas_view_labels[value],
                variable=self.view_mode, value=value,
                command=lambda selected=value: self._canvas_toolbar_view_changed(selected),
            )
            button.pack(side="left", padx=(0, 3))
            self.canvas_view_buttons[value] = button
        self.canvas_current_view_name = tk.StringVar(value="显示融合")
        self.canvas_toolbar_current_view = ttk.Label(
            canvas_toolbar, textvariable=self.canvas_current_view_name,
            width=9, anchor="w", style="Section.TLabel",
        )
        self.view_mode.trace_add(
            "write", lambda *_: self.canvas_current_view_name.set(
                self.canvas_view_labels.get(self.view_mode.get(), self.canvas_view_labels["blend"]).get()
            ),
        )

        self.canvas_toolbar_tools = ttk.Frame(canvas_toolbar)
        self.canvas_fit_button = ttk.Button(
            canvas_toolbar, text="适合", width=5, command=self._canvas_fit_with_feedback,
        )
        self.canvas_zoom_out_button = ttk.Button(
            self.canvas_toolbar_tools, text="−", width=3, command=lambda: self._canvas_zoom_with_feedback(1 / 1.25),
        )
        self.canvas_zoom_in_button = ttk.Button(
            self.canvas_toolbar_tools, text="+", width=3, command=lambda: self._canvas_zoom_with_feedback(1.25),
        )
        self.canvas_actual_size_button = ttk.Button(
            self.canvas_toolbar_tools, text="1:1", width=4, command=self._canvas_actual_size_with_feedback,
        )
        self.hand_tool_button = ttk.Checkbutton(
            self.canvas_toolbar_tools, text="手型平移", variable=self.hand_tool, command=self._hand_tool_with_feedback,
        )
        self.region_clear_tool_button = ttk.Button(
            self.canvas_toolbar_tools, text="区域选择", command=self._activate_region_clear_with_feedback, width=3,
        )
        self.force_refresh_button = ttk.Button(
            self.canvas_toolbar_tools, text="刷新完整融合", command=self._force_refresh_with_feedback,
        )
        for button in (
            self.hand_tool_button, self.canvas_zoom_out_button,
            self.canvas_zoom_in_button, self.canvas_actual_size_button,
            self.region_clear_tool_button, self.force_refresh_button,
        ):
            button.pack(side="left", padx=(0, 3))
        ttk.Label(self.canvas_toolbar_tools, textvariable=self.canvas_zoom_label, width=5, anchor="e").pack(side="left", padx=(3, 0))

        # At the minimum window size the complete one-row toolbar still has
        # an accessible overflow menu; it never wraps and never steals a row
        # from the image canvas.  Normal-size windows show every tool inline.
        self.canvas_toolbar_more = ttk.Menubutton(canvas_toolbar, text="更多", width=3)
        self.canvas_toolbar_more._keep_text_action = True
        self.canvas_toolbar_more_menu = tk.Menu(self.canvas_toolbar_more, tearoff=0)
        self.canvas_toolbar_more.configure(menu=self.canvas_toolbar_more_menu)
        self.canvas_current_view_name.trace_add("write", lambda *_: self._refresh_compact_view_label())
        for label, value in (("素材", "source"), ("干净底图", "base"), ("显示融合", "blend"), ("显示来源", "labeled")):
            self.canvas_toolbar_more_menu.add_radiobutton(
                label=label, variable=self.view_mode, value=value,
                command=lambda selected=value: self._canvas_toolbar_view_changed(selected),
            )
        self.canvas_toolbar_more_menu.add_separator()
        self.canvas_toolbar_more_menu.add_command(label="适合窗口", command=self._canvas_fit_with_feedback)
        self.canvas_toolbar_more_menu.add_checkbutton(label="手型平移", variable=self.hand_tool, command=self._hand_tool_with_feedback)
        self.canvas_toolbar_more_menu.add_command(label="缩小", command=lambda: self._canvas_zoom_with_feedback(1 / 1.25))
        self.canvas_toolbar_more_menu.add_command(label="放大", command=lambda: self._canvas_zoom_with_feedback(1.25))
        self.canvas_toolbar_more_menu.add_command(label="1:1", command=self._canvas_actual_size_with_feedback)
        self.canvas_toolbar_more_menu.add_separator()
        self.canvas_toolbar_more_menu.add_command(label="画笔（B）", command=lambda: self._canvas_toolbar_edit_tool("paint"))
        self.canvas_toolbar_more_menu.add_command(label="橡皮擦（E）", command=lambda: self._canvas_toolbar_edit_tool("erase"))
        self.canvas_toolbar_more_menu.add_separator()
        self.canvas_toolbar_more_menu.add_command(label="区域选择", command=self._activate_region_clear_with_feedback)
        self.canvas_toolbar_more_menu.add_command(label="刷新完整融合预览（F5）", command=self._force_refresh_with_feedback)
        self.canvas_toolbar_more_menu.add_separator()
        self.canvas_toolbar_more_menu.add_command(label="显示/隐藏素材栏", command=self._toggle_material_panel)
        self.canvas_toolbar_more_menu.add_command(label="显示/隐藏参数栏", command=self._toggle_inspector_panel)
        self.canvas_toolbar_more_menu.add_command(label="素材与底图", command=self._toggle_paths_panel)
        from action_icons import ActionHint
        region_clear_hint = ActionHint(
            self.region_clear_tool_button,
            "区域选择（R）：拖出选框后，在框内右键移除相交的整颗流星",
        )
        self.region_clear_tool_button.bind("<Enter>", lambda event: region_clear_hint.delay(), add=True)
        self.region_clear_tool_button.bind("<ButtonPress-1>", lambda event: region_clear_hint.show(), add=True)
        ActionHint(self.force_refresh_button, "刷新完整融合预览（F5）：从全部有效流星重建预览，不修改项目")
        ActionHint(self.canvas_toolbar_more, "更多画布工具，含画笔（B）与橡皮擦（E）")
        self._set_canvas_toolbar_shortcut_hints()
        canvas_toolbar.bind("<Configure>", self._reflow_canvas_toolbar, add=True)
        self._reflow_canvas_toolbar()
        # The initial pack geometry is not available during _build_ui on Tk
        # Windows, so settle the density once after the toplevel is mapped.
        self.after_idle(self._reflow_canvas_toolbar)
        self._update_canvas_scrollbars()
        self.canvas.bind("<Configure>", self._canvas_configure)
        self.canvas.bind("<Motion>", self._cursor_motion)
        self.canvas.bind("<Leave>", self._cursor_leave)
        # A Canvas-local key binding runs before the application-wide binding.
        # Windows can otherwise send Alt to the menu focus path and skip the
        # latter for a just-focused canvas.
        for key in ("Alt_L", "Alt_R", "Option_L", "Option_R"):
            try:
                self.canvas.bind(f"<KeyPress-{key}>", self._temporary_alt_press, add=True)
                self.canvas.bind(f"<KeyRelease-{key}>", self._temporary_alt_release, add=True)
            except tk.TclError:
                pass
        # Some Tk/Windows builds report a synthetic Alt_L as a plain KeyPress
        # whose specialised `<KeyPress-Alt_L>` pattern is skipped. Keep a
        # narrow generic canvas fallback; it returns immediately for every
        # non-Alt key, so ordinary shortcuts retain their existing bindings.
        self.canvas.bind("<KeyPress>", self._canvas_alt_key_press, add=True)
        self.canvas.bind("<KeyRelease>", self._canvas_alt_key_release, add=True)
        self.canvas.bind("<FocusOut>", self._temporary_alt_focus_out, add=True)
        self.canvas.bind("<MouseWheel>", self._canvas_wheel)
        self.canvas.bind("<Button-4>", lambda event: self._canvas_wheel_steps(event, 1))
        self.canvas.bind("<Button-5>", lambda event: self._canvas_wheel_steps(event, -1))
        self.canvas.bind("<ButtonPress-2>", self._canvas_pan_start_event)
        self.canvas.bind("<B2-Motion>", self._canvas_pan_move_event)
        self.canvas.bind("<ButtonRelease-2>", self._canvas_pan_end_event)
        # Put left-button editing in its own highest-priority bind tag. On some
        # Windows/Tk combinations NumLock contributes a modifier bit and a more
        # specific widget binding can otherwise swallow ButtonPress while drag
        # and release still arrive, leaving painting impossible.
        pointer_tag = f"MeteorCanvasPointer{id(self.canvas)}"
        self.canvas.bindtags((pointer_tag, *self.canvas.bindtags()))
        self.bind_class(pointer_tag, "<ButtonPress-1>", self._stroke_start)
        self.bind_class(pointer_tag, "<B1-Motion>", self._stroke_move)
        self.bind_class(pointer_tag, "<ButtonRelease-1>", self._stroke_end)
        self.bind_class(pointer_tag, "<ButtonPress-3>", self._size_drag_right_press)
        self.bind_class(pointer_tag, "<B3-Motion>", self._size_drag_right_move)
        self.bind_class(pointer_tag, "<ButtonRelease-3>", self._size_drag_right_release)
        # A release can be delivered to another widget when rendering takes long
        # enough for the pointer to leave the canvas. Catch it application-wide.
        self.bind_all("<ButtonRelease-1>", self._global_pointer_release, add=True)
        self.bind_all("<ButtonRelease-1>", self._global_pan_release, add=True)
        self.bind_all("<ButtonRelease-2>", self._global_pan_release, add=True)
        self.bind_all("<ButtonRelease-1>", self._global_size_drag_release, add=True)
        self.bind_all("<ButtonRelease-3>", self._global_size_drag_release, add=True)
        self.bind_all("<FocusOut>", self._size_drag_focus_out, add=True)
        self.bind_all("<FocusOut>", self._pan_focus_out, add=True)
        self.bind_all("<FocusOut>", self._mask_hold_focus_out, add=True)
        self.bind_all("<FocusOut>", self._region_clear_focus_out, add=True)
        self.bind_all("<FocusOut>", self._canvas_gesture_focus_out, add=True)
        self.bind_all("<KeyPress-space>", self._space_pan_press, add=True)
        self.bind_all("<KeyRelease-space>", self._space_pan_release, add=True)
        self.canvas.bind("<Escape>", lambda _event: self._cancel_active_stroke(), add=True)
        self.canvas.bind("<Button-3>", self._show_mask_menu)
        self.canvas.bind("<Shift-Button-3>", self._delete_mask_at_event)
        self.mask_menu = tk.Menu(self, tearoff=0)
        self.mask_menu.add_command(label="删除整条蒙版", command=self._delete_context_stroke)
        self.mask_menu.add_command(label="锁定这条蒙版", command=self._toggle_context_lock)
        self.mask_menu.add_command(label="进入预览直接移动／旋转／拉伸", command=self._transform_context_stroke)
        self.mask_menu.add_command(label="还原原始位置／形态", command=self._restore_context_stroke_geometry)
        self.object_menu = tk.Menu(self, tearoff=0)
        self.object_menu.add_command(label="删除这颗流星", command=self._delete_selected_object)
        self.object_menu.add_command(label="一键恢复原始位置／形态", command=self._reset_selected_object)
        self.object_menu.add_command(label="精确变换参数…", command=self._transform_selected_object)
        self.control_notebook = ttk.Notebook(inspector)
        self.control_notebook.pack(fill="both", expand=True, pady=(0, 5))

        mask_tools = ttk.Frame(self.control_notebook, padding=8)
        blend_tools = ttk.Frame(self.control_notebook, padding=8)
        selected_tools = ttk.Frame(self.control_notebook, padding=8)
        selected_body = ttk.Frame(selected_tools)
        selected_body.pack(fill="x")
        history_tools = ttk.Frame(self.control_notebook, padding=8)
        self.mask_tools_tab = mask_tools
        self.blend_tools_tab = blend_tools
        self.selected_tools_tab = selected_tools
        self.history_tools_tab = history_tools
        self.control_notebook.add(mask_tools, text="蒙版")
        self.control_notebook.add(blend_tools, text="批量")
        self.control_notebook.add(selected_tools, text="单颗")
        self.control_notebook.add(history_tools, text="历史")
        self.control_notebook.bind("<<NotebookTabChanged>>", self._control_tab_changed)

        history_header = ttk.Frame(history_tools)
        history_header.pack(fill="x", pady=(0, 5))
        self.history_position_label = ttk.Label(history_header, text="0 / 0")
        self.history_position_label.pack(side="right")
        history_body = ttk.Frame(history_tools)
        history_body.pack(fill="both", expand=True)
        self.history_tree = ttk.Treeview(
            history_body, columns=("step", "action"), show="headings", selectmode="browse", height=6,
        )
        self.history_tree.heading("step", text="版本")
        self.history_tree.heading("action", text="操作")
        self.history_tree.column("step", width=75, anchor="center", stretch=False)
        self.history_tree.column("action", width=720, anchor="w")
        history_scroll = ttk.Scrollbar(history_body, orient="vertical", command=self.history_tree.yview)
        self.history_tree.configure(yscrollcommand=history_scroll.set)
        self.history_tree.pack(side="left", fill="both", expand=True)
        history_scroll.pack(side="right", fill="y")
        self.history_tree.bind("<<TreeviewSelect>>", self._history_selection_changed)

        tool_row = ttk.Frame(mask_tools)
        tool_row.pack(fill="x")
        ttk.Radiobutton(tool_row, text="画笔（B）", variable=self.edit_mode, value="paint", command=self._selected_tool_changed).pack(side="left")
        ttk.Radiobutton(tool_row, text="橡皮擦（E）", variable=self.edit_mode, value="erase", command=self._selected_tool_changed).pack(side="left", padx=(8, 0))

        def mask_slider(label, variable, start, end, command):
            row = ttk.Frame(mask_tools)
            row.pack(fill="x", pady=(6, 0))
            heading = ttk.Frame(row)
            heading.pack(fill="x")
            ttk.Label(heading, text=label).pack(side="left")
            ttk.Label(heading, textvariable=variable, width=4, anchor="e").pack(side="right")
            scale = ttk.Scale(row, from_=start, to=end, variable=variable,
                              orient="horizontal", command=command)
            scale.pack(fill="x")
            return scale

        mask_slider("画笔宽度", self.brush_width, 2, 100, lambda _v: self._tool_settings_changed())
        mask_slider("橡皮擦宽度", self.eraser_width, 2, 200, lambda _v: self._tool_settings_changed())
        mask_slider("羽化", self.feather, 0, 80, lambda _v: self._tool_settings_changed())
        mask_slider("AI 分数阈值", self.candidate_threshold,
                    CANDIDATE_SCORE_MIN, CANDIDATE_SCORE_MAX, self._candidate_threshold_changed)
        ttk.Label(mask_tools, textvariable=self.candidate_summary, wraplength=330).pack(fill="x", pady=(5, 0))

        detection_row = ttk.Frame(mask_tools)
        detection_row.pack(fill="x", pady=(7, 0))
        self.detect_current_button = ttk.Button(detection_row, text="检测当前图", command=self.detect_current_candidates, style="Primary.TButton")
        self.detect_current_button.pack(fill="x")
        self.auto_detect_button = ttk.Button(detection_row, text="自动找全部流星", command=self.auto_detect_all)
        self.auto_detect_button.pack(fill="x", pady=(3, 0))
        mask_actions = ttk.Frame(mask_tools)
        mask_actions.pack(fill="x", pady=(5, 0))
        ttk.Button(mask_actions, text="清空本图蒙版", command=self.clear_strokes).pack(fill="x")
        self.remeasure_masks_button = ttk.Button(mask_actions, text="重算自动蒙版宽度", command=self.remeasure_automatic_masks)
        self.remeasure_masks_button.pack(fill="x", pady=(3, 0))

        # The ordinary fusion view is deliberately one batch operation at a
        # time.  Per-meteor choices live in the selected-meteor tab; project
        # defaults and image-wide corrections are tucked behind ``更多`` so a
        # user cannot mistake either for the active filtered batch.
        batch_header = ttk.Frame(blend_tools)
        batch_header.pack(fill="x")
        ttk.Label(batch_header, text="批量调整（当前列表）", style="Heading.TLabel").pack(anchor="w")
        self.batch_scope_summary = tk.StringVar(value="")
        ttk.Label(batch_header, textvariable=self.batch_scope_summary, foreground="#9aafc5").pack(anchor="w")

        brightness_row = ttk.Frame(blend_tools)
        brightness_row.pack(fill="x", pady=(7, 0))
        ttk.Label(brightness_row, text="亮度%").pack(side="left", padx=(8, 3))
        self.batch_brightness_scale = ttk.Scale(brightness_row, from_=50, to=250, variable=self.batch_brightness, orient="horizontal", command=lambda _v: self._batch_adjustment_changed("brightness_override"))
        self.batch_brightness_scale.pack(side="left", fill="x", expand=True)
        ttk.Label(brightness_row, textvariable=self.batch_brightness, width=4).pack(side="left")
        cleanup_row = ttk.Frame(blend_tools)
        cleanup_row.pack(fill="x", pady=(5, 0))
        ttk.Label(cleanup_row, text="背景净化").pack(side="left", padx=(8, 3))
        self.batch_cleanup_scale = ttk.Scale(cleanup_row, from_=0, to=300, variable=self.batch_cleanup, orient="horizontal", command=lambda _v: self._batch_adjustment_changed("background_cleanup_override"))
        self.batch_cleanup_scale.pack(side="left", fill="x", expand=True)
        ttk.Label(cleanup_row, textvariable=self.batch_cleanup, width=4).pack(side="left")
        for slider, field in (
            (self.batch_brightness_scale, "brightness_override"),
            (self.batch_cleanup_scale, "background_cleanup_override"),
        ):
            slider.bind("<ButtonPress-1>", lambda _event, f=field: self._begin_batch_adjustment_gesture(f), add=True)
            slider.bind("<ButtonRelease-1>", lambda _event, f=field: self._end_batch_adjustment_gesture(f), add=True)
            slider.bind("<Escape>", lambda _event, f=field: self._end_batch_adjustment_gesture(f), add=True)
            slider.bind("<FocusOut>", lambda _event, f=field: self._end_batch_adjustment_gesture(f), add=True)

        optimize_row = ttk.Frame(blend_tools)
        optimize_row.pack(fill="x", pady=(7, 0))
        batch_analyze_button = ttk.Button(optimize_row, text="重新分析流星", command=self.auto_optimize_filtered)
        batch_analyze_button.pack(fill="x")
        batch_restore_button = ttk.Button(optimize_row, text="恢复自动融合", command=self.restore_filtered_auto)
        batch_restore_button.pack(fill="x", pady=(3, 0))
        self.batch_scope_hint_label = ttk.Label(
            blend_tools, text="调整开始时确定范围，含已锁定流星。",
            foreground="#9aafc5", wraplength=190,
        )
        self.batch_scope_hint_label.pack(fill="x", pady=(3, 0))

        self.blend_advanced = ttk.Frame(blend_tools)
        self.blend_advanced_visible = False
        self.blend_more_button = ttk.Button(
            blend_tools, text="更多融合设置", command=self._toggle_blend_advanced,
        )
        self.blend_more_button.pack(fill="x", pady=(8, 0))
        from action_icons import ActionHint
        for button, hint_text in (
            (batch_analyze_button, "按原尺寸重新分析当前筛选的流星"),
            (batch_restore_button, "仅清除当前列表流星的亮度、净化手动调整；其他单颗设置保持不变"),
            (self.blend_more_button, "展开全局默认、当前图和底图的少用融合设置"),
        ):
            hint = ActionHint(button, hint_text)
            button.bind("<Enter>", lambda _event, h=hint: h.delay(), add=True)
            button.bind("<Leave>", lambda _event, h=hint: h.hide(), add=True)

        scope_row = ttk.Frame(self.blend_advanced)
        scope_row.pack(fill="x")
        ttk.Label(scope_row, text="全局默认：仅影响未自定项", style="Heading.TLabel").pack(anchor="w")
        defaults_row = ttk.Frame(self.blend_advanced)
        defaults_row.pack(fill="x", pady=(4, 0))
        ttk.Checkbutton(defaults_row, text="局部曝光/颜色匹配", variable=self.default_match_exposure, command=self._match_exposure_default_changed).pack(side="left")
        ttk.Checkbutton(defaults_row, text="保持流星亮部", variable=self.default_preserve_brightness, command=self._brightness_default_changed).pack(side="left", padx=(8, 0))
        exposure_row = ttk.Frame(self.blend_advanced)
        exposure_row.pack(fill="x", pady=(4, 0))
        ttk.Label(exposure_row, text="当前图曝光匹配").pack(side="left", padx=(0, 4))
        exposure_policy = ttk.Combobox(exposure_row, textvariable=self.match_exposure_policy, state="readonly", width=10, values=("跟随全局", "强制启用", "强制关闭"))
        exposure_policy.pack(side="left")
        exposure_policy.bind("<<ComboboxSelected>>", self._match_exposure_policy_changed)
        ttk.Checkbutton(exposure_row, text="导出16位TIFF", variable=self.export_tiff).pack(side="right")
        blend_row = ttk.Frame(self.blend_advanced)
        blend_row.pack(fill="x", pady=(4, 0))
        blend_combo = ttk.Combobox(blend_row, textvariable=self.blend_mode, state="readonly", width=12, values=BLEND_MODES)
        blend_combo.pack(side="right")
        blend_combo.bind("<<ComboboxSelected>>", lambda _event: (
            self._load_selected_object_adjustments(), self._render_preview()))
        ttk.Label(blend_row, text="合成方式").pack(side="left")

        curve_row = ttk.Frame(self.blend_advanced)
        curve_row.pack(fill="x", pady=(7, 0))
        ttk.Checkbutton(curve_row, text="当前图：启用流星曲线", variable=self.curve_enabled, command=self._render_preview).pack(side="left")
        ttk.Label(curve_row, text="暗部压低").pack(side="left", padx=(16, 4))
        ttk.Scale(curve_row, from_=0, to=100, variable=self.curve_shadows, orient="horizontal", command=lambda _v: self._render_preview()).pack(side="left", fill="x", expand=True)
        ttk.Label(curve_row, textvariable=self.curve_shadows, width=4).pack(side="left")
        highlights_row = ttk.Frame(self.blend_advanced)
        highlights_row.pack(fill="x", pady=(5, 0))
        ttk.Label(highlights_row, text="亮部提升").pack(side="left")
        ttk.Scale(highlights_row, from_=0, to=100, variable=self.curve_highlights, orient="horizontal", command=lambda _v: self._render_preview()).pack(side="left", fill="x", expand=True)
        ttk.Label(highlights_row, textvariable=self.curve_highlights, width=4).pack(side="left")

        base_row = ttk.Frame(self.blend_advanced)
        base_row.pack(fill="x", pady=(7, 0))
        ttk.Label(base_row, text="底图曝光（只改变底图）").pack(side="left")
        ttk.Scale(base_row, from_=-20, to=20, variable=self.base_exposure_tenths, orient="horizontal", command=self._base_exposure_changed).pack(side="left", fill="x", expand=True, padx=5)
        ttk.Label(base_row, textvariable=self.base_exposure_label, width=8).pack(side="left")
        ttk.Button(base_row, text="重置底图曝光", command=self._reset_base_exposure).pack(side="left", padx=(8, 0))

        # The inspector is narrow. Keep every per-meteor control in three
        # columns so the feather and restore actions remain inside the tab.
        selected_body.columnconfigure(1, weight=1)
        ttk.Label(selected_body, textvariable=self.selected_object_summary).grid(
            row=0, column=0, columnspan=3, sticky="w",
        )
        self.selected_object_controls = []
        self.reset_selected_button = ttk.Button(
            selected_body, text="恢复流星原位", command=self._reset_selected_object,
            state="disabled",
        )
        self.reset_selected_button.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(4, 3))
        selected_mask_tools = ttk.Frame(selected_body)
        selected_mask_tools.grid(row=18, column=0, columnspan=3, sticky="ew", pady=(8, 2))
        for label, value in (("变换", "move"), ("补画", "paint"), ("擦除", "erase")):
            ttk.Radiobutton(
                selected_mask_tools, text=label, value=value,
                variable=self.selected_canvas_tool,
                command=self._selected_canvas_tool_changed,
            ).pack(side="left", padx=(0, 6))
        ttk.Label(selected_body, text="补画须接触本颗有效蒙版；擦除仅作用本颗。",
                  wraplength=190).grid(row=19, column=0, columnspan=3, sticky="w")
        def selected_scale(row: int, label: str, variable, start: int, end: int):
            group = ttk.Frame(selected_body)
            group.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(2, 0))
            heading = ttk.Frame(group)
            heading.pack(fill="x")
            ttk.Label(heading, textvariable=self.selected_source_labels[label]).pack(side="left")
            value = ttk.Label(heading, textvariable=variable, width=4, anchor="e")
            value.pack(side="right")
            scale = ttk.Scale(
                group, from_=start, to=end, variable=variable, orient="horizontal",
                state="disabled", length=65,
                command=lambda _value, edited=variable: self._selected_adjustment_changed(edited),
            )
            scale.pack(fill="x", pady=(1, 2))
            self.selected_object_controls.extend((scale, value))
            if variable in (self.selected_cleanup, self.selected_star_removal, self.selected_mask_choke):
                from action_icons import ActionHint
                hint_text = (
                    "仅净化所选流星周围的残余背景；过强可能削弱弱尾。"
                    if variable is self.selected_cleanup else
                    "去除轨迹两侧的点状星点；与流星亮核重叠的星点会保留。"
                    if variable is self.selected_star_removal else
                    "按比例收窄蒙版和羽化边缘；过高可能切掉弱尾迹。"
                )
                hint = ActionHint(scale, hint_text)
                scale.bind('<Enter>', lambda event, h=hint: h.delay(), add=True)
                scale.bind('<ButtonPress-1>', lambda event, h=hint: h.show(), add=True)

        selected_scale(3, "亮度%", self.selected_brightness, 50, 250)
        selected_scale(4, "背景净化", self.selected_cleanup, 0, 300)
        selected_scale(5, "饱和度%", self.selected_saturation, 0, 200)
        selected_scale(10, "蒙版内去星%", self.selected_star_removal, 0, 100)
        selected_scale(11, "蒙版收缩%", self.selected_mask_choke, 0, 80)
        black_group = ttk.Frame(selected_body)
        black_group.grid(row=12, column=0, columnspan=3, sticky="ew", pady=(2, 0))
        black_heading = ttk.Frame(black_group)
        black_heading.pack(fill="x")
        ttk.Label(black_heading, textvariable=self.selected_source_labels["黑场"]).pack(side="left")
        black_scale = ttk.Scale(
            black_group, from_=0, to=20, variable=self.selected_black_point,
            orient="horizontal", state="disabled", length=65,
            command=self._selected_black_point_scale_changed,
        )
        black_scale.pack(fill="x", pady=(1, 2))
        black_entry = ttk.Entry(black_heading, textvariable=self.selected_black_point_text,
                                width=6, state="disabled")
        black_entry.pack(side="right")
        black_entry.bind("<Return>", self._commit_selected_black_point)
        black_entry.bind("<FocusOut>", self._commit_selected_black_point)
        self.selected_object_controls.extend((black_scale, black_entry))
        from action_icons import ActionHint
        for black_widget in (black_scale, black_entry):
            black_hint = ActionHint(black_widget, "仅扣除所选流星的黑场；过高可能截断弱尾。")
            black_widget.bind("<Enter>", lambda _event, h=black_hint: h.delay(), add=True)
            black_widget.bind("<Leave>", lambda _event, h=black_hint: h.hide(), add=True)
        preserve = ttk.Checkbutton(
            selected_body, textvariable=self.selected_source_labels["保持亮部"], variable=self.selected_preserve,
            state="disabled", command=lambda: self._selected_adjustment_changed(self.selected_preserve),
        )
        preserve.grid(row=14, column=0, columnspan=3, sticky="w", pady=(4, 0))
        match = ttk.Checkbutton(
            selected_body, textvariable=self.selected_source_labels["局部曝光/颜色匹配"], variable=self.selected_match,
            state="disabled", command=lambda: self._selected_adjustment_changed(self.selected_match),
        )
        match.grid(row=15, column=0, columnspan=3, sticky="w")
        match_hint = ActionHint(match, "仅匹配所选流星与底图的局部亮度和颜色。")
        match.bind("<Enter>", lambda _event: match_hint.delay(), add=True)
        match.bind("<Leave>", lambda _event: match_hint.hide(), add=True)
        blend_group = ttk.Frame(selected_body)
        blend_group.grid(row=6, column=0, columnspan=3, sticky="ew", pady=(3, 0))
        ttk.Label(blend_group, textvariable=self.selected_source_labels["混合方式"]).pack(anchor="w")
        selected_blend = ttk.Combobox(
            blend_group, textvariable=self.selected_blend, state="disabled", width=16,
            values=BLEND_MODES,
        )
        selected_blend.pack(fill="x", pady=(2, 0))
        selected_blend.bind(
            "<<ComboboxSelected>>",
            lambda _event: self._selected_adjustment_changed(self.selected_blend),
        )
        feather_group = ttk.Frame(selected_body)
        feather_group.grid(row=7, column=0, columnspan=3, sticky="ew", pady=(3, 0))
        feather_heading = ttk.Frame(feather_group)
        feather_heading.pack(fill="x")
        ttk.Label(feather_heading, textvariable=self.selected_source_labels["羽化px"]).pack(side="left")
        selected_feather = ttk.Scale(
            feather_group, from_=0, to=120, variable=self.selected_feather,
            orient="horizontal", state="disabled", length=65,
            command=lambda _value: self._selected_adjustment_changed(self.selected_feather),
        )
        selected_feather.pack(fill="x", pady=(1, 2))
        selected_feather_value = ttk.Label(feather_heading, textvariable=self.selected_feather, width=4, anchor="e")
        selected_feather_value.pack(side="right")
        self.selected_object_controls.extend((preserve, match, selected_blend, selected_feather, selected_feather_value))
        ttk.Label(selected_body, textvariable=self.selected_auto_summary, wraplength=190).grid(
            row=16, column=0, columnspan=3, sticky="w", pady=(5, 0)
        )
        from action_icons import ActionHint
        restore_row = ttk.Frame(selected_body)
        restore_row.grid(row=17, column=0, columnspan=3, sticky="w", pady=(4, 0))
        self.selected_restore_buttons = []
        for label, command, hint_text in (
            ("恢复自动融合", self.restore_selected_auto,
             "仅对所选流星清除亮度、背景净化、黑场、羽化的手动覆盖并启用自动优化；保留其他单颗设置与蒙版"),
            ("恢复原始融合", self.restore_selected_original_blend,
             "仅对所选流星关闭自动优化并清除黑场覆盖；其他手动单项设置与蒙版保持不变"),
        ):
            button = ttk.Button(restore_row, text=label, command=command)
            button.pack(fill="x", pady=(2, 0))
            self.selected_restore_buttons.append(button)
            hint = ActionHint(button, hint_text)
            button.bind("<Enter>", lambda _event, h=hint: h.delay(), add=True)
            button.bind("<Leave>", lambda _event, h=hint: h.hide(), add=True)

        source_group = ttk.Frame(selected_body)
        source_group.grid(row=8, column=0, columnspan=3, sticky="ew")
        ttk.Label(source_group, text="来源").pack(anchor="w")
        selected_source_choice = ttk.Combobox(
            source_group, textvariable=self.selected_source_mode, state="disabled",
            values=("对齐图", "原始图"), width=10,
        )
        selected_source_choice.pack(fill="x", pady=(2, 0))
        selected_source_choice.bind("<<ComboboxSelected>>", self._selected_source_mode_changed)
        self.selected_object_controls.append(selected_source_choice)

        self.selected_advanced_visible = False
        self.selected_advanced_widgets = [
            widget for widget in selected_body.grid_slaves()
            if int(widget.grid_info().get("row", -1)) in {14, 15, 16, 17}
        ]
        self.selected_more_button = ttk.Button(
            selected_body, text="更多单颗设置", command=self._toggle_selected_advanced,
        )
        self.selected_more_button.grid(row=13, column=0, columnspan=3, sticky="ew", pady=(4, 2))
        for widget in self.selected_advanced_widgets:
            widget.grid_remove()
        self.selected_cleanup_visible = False
        self.selected_cleanup_widgets = [
            widget for widget in selected_body.grid_slaves()
            if int(widget.grid_info().get("row", -1)) in {10, 11, 12}
        ]
        self.selected_cleanup_button = ttk.Button(
            selected_body, text="精细清理", command=self._toggle_selected_cleanup,
        )
        self.selected_cleanup_button.grid(row=9, column=0, columnspan=3, sticky="ew", pady=(4, 2))
        for widget in self.selected_cleanup_widgets:
            widget.grid_remove()

        bottom = ttk.Frame(root)
        bottom.pack(fill="x")
        ttk.Label(bottom, textvariable=self.status).pack(side="left", fill="x", expand=True)
        ttk.Label(bottom, textvariable=self.autosave_status).pack(side="left", padx=8)
        self.progress = ttk.Progressbar(bottom, mode="determinate", length=220)
        self.progress.pack(side="left", padx=8)
        from workspace_layout import scroll_controls
        for tab in (mask_tools, blend_tools, selected_tools):
            scroll_controls(tab, 330, reflow=tab is not selected_tools)
        self.batch_scope_hint_label.configure(wraplength=190)
        # ``scroll_controls`` reflows every Tk child, including intentionally
        # collapsed sections.  Hide this one again after that one-time layout
        # pass; _toggle_blend_advanced puts it back into the scrolled content.
        self.blend_advanced.pack_forget()
        # History is already a vertically scrolling list.
        self.history_tree.column("action", width=220)
        bottom.pack_forget()
        bottom.pack(side="bottom", fill="x", before=inspector)
        self._refresh_history_ui()
        # Keep the image usable in the initial 1280x800 workspace. The full
        # material paths remain one click away and open while selecting input.
        self._set_paths_panel_visible(False)

    def _reflow_file_actions(self, width: int) -> None:
        if width < 1400:
            self.tool_menu_button.pack_forget()
        elif not self.tool_menu_button.winfo_manager():
            self.tool_menu_button.pack(side="left", padx=(6, 0), after=self.header_panel.winfo_children()[0])
        if width < 1400:
            self.project_context_label.pack_forget()
        elif not self.project_context_label.winfo_manager():
            self.project_context_label.pack(side="left", padx=(2, 0), after=self.workspace_title_label)
        if width < 800:
            self.workspace_title_label.pack_forget()
        elif not self.workspace_title_label.winfo_manager():
            self.workspace_title_label.pack(side="left", padx=12, after=self.settings_button)
        if width < 1050:
            if self.file_actions.winfo_manager():
                self.file_actions.pack_forget()
            if not self.file_compact_button.winfo_manager():
                self.file_compact_button.pack(side="right", padx=(4, 6), before=self.header_panel.winfo_children()[0])
        else:
            if self.file_compact_button.winfo_manager():
                self.file_compact_button.pack_forget()
            if not self.file_actions.winfo_manager():
                self.file_actions.pack(side="right", padx=(4, 6), before=self.header_panel.winfo_children()[0])

    def _refresh_file_menu(self) -> None:
        self.file_more_menu.entryconfigure(0, state=self.recent_projects_button.cget("state"))
        self.file_more_menu.entryconfigure(1, state=self.open_output_button.cget("state"))
        for index, button in ((0, self.load_project_button), (1, self.save_project_button),
                              (2, self.export_button), (3, self.open_output_button),
                              (5, self.recent_projects_button)):
            self.file_compact_menu.entryconfigure(index, state=button.cget("state"))

    def _material_sash_released(self, event) -> None:
        try:
            identified = self.body_panes.identify(event.x, event.y)
            # Windows ttk returns the sash index (0), while some Tk builds
            # return a string such as "sash 0".
            if isinstance(identified, int) or "sash" in str(identified):
                self._user_moved_material_sash = True
        except tk.TclError:
            pass

    def _material_body_configured(self, event=None) -> None:
        """Set the initial sash after Panedwindow has its real dimensions."""
        if event is not None and event.widget is not self.body_panes:
            return
        if not self.material_panel_visible or self._user_moved_material_sash:
            return
        self.body_panes.after_idle(self._align_material_sash)

    def _align_material_sash(self) -> None:
        if not self.body_panes.winfo_exists() or not self.material_panel_visible or self._user_moved_material_sash:
            return
        desired = int(self.material_panel.cget("width"))
        if self.body_panes.winfo_width() < desired + 180:
            return
        try:
            if abs(self.body_panes.sashpos(0) - desired) > 3 or not self.material_panel.winfo_ismapped():
                self.body_panes.sashpos(0, desired)
        except tk.TclError:
            pass

    def _reflow_workspace_columns(self, event=None) -> None:
        """Reserve image width on a real window resize, never on a tab change."""
        root = self.composite_panel
        if event is not None and event.widget is not root:
            return
        if not root.winfo_manager():
            return
        width = int(event.width if event is not None else root.winfo_width())
        if width <= 1 or width == self._last_workspace_width:
            return
        self._last_workspace_width = width
        if not self._material_panel_user_override:
            if width < 1120 and self.material_panel_visible:
                self.body_panes.forget(self.material_panel)
                self.material_panel_visible = False
                self.material_toggle_button.configure(text="显示素材栏")
            elif width >= 1120 and not self.material_panel_visible:
                self.body_panes.insert(0, self.material_panel, weight=0)
                self.material_panel_visible = True
                self.material_toggle_button.configure(text="隐藏素材栏")
        inspector_width = 350 if width < 1450 else 370
        self.edit_inspector.configure(width=inspector_width)
        left_width = max(260, min(315, round(width * .235)))
        self.material_panel.configure(width=left_width)
        if self.material_panel_visible and not self._user_moved_material_sash:
            self.body_panes.after_idle(self._align_material_sash)

    def _toggle_material_panel(self) -> None:
        self._material_panel_user_override = True
        if self.material_panel_visible:
            self.body_panes.forget(self.material_panel)
            self.material_panel_visible = False
        else:
            self.body_panes.insert(0, self.material_panel, weight=0)
            self.material_panel_visible = True
            self._user_moved_material_sash = False
        self.material_toggle_button.configure(text="隐藏素材栏" if self.material_panel_visible else "显示素材栏")
        self._last_workspace_width = None
        self._reflow_workspace_columns()

    def _toggle_inspector_panel(self) -> None:
        if self.inspector_panel_visible:
            self.edit_inspector.pack_forget()
            self.inspector_panel_visible = False
        else:
            self.edit_inspector.pack(side="right", fill="y", padx=(10, 0), before=self.body_panes)
            self.inspector_panel_visible = True
        self.inspector_toggle_button.configure(text="隐藏参数栏" if self.inspector_panel_visible else "显示参数栏")
        self._last_workspace_width = None
        self._reflow_workspace_columns()

    def _toggle_paths_panel(self) -> None:
        self._set_paths_panel_visible(not bool(self.paths_panel.winfo_manager()))

    def _set_paths_panel_visible(self, visible: bool) -> None:
        if not visible and self.paths_panel.winfo_manager():
            self.paths_panel.pack_forget()
            self.paths_toggle_button.configure(text="素材与底图")
        elif visible and not self.paths_panel.winfo_manager():
            self.paths_panel.pack(fill="x", after=self.paths_toggle_button.master)
            self.paths_toggle_button.configure(text="收起素材设置")
        # Showing or hiding controls is a layout-only operation. The canvas
        # Configure handler redraws the existing viewport; scheduling a fresh
        # image render here allowed an unrelated later click to flush a delayed
        # frame submission and made the photograph appear to zoom by itself.

    def _choose_initial_materials(self) -> None:
        self._set_paths_panel_visible(True)
        self._browse_source()

    def show_toolbox(self, menu_path=()) -> None:
        self._toolbox_path = ()
        self.composite_panel.pack_forget()
        if self.toolbox_home is not None:
            self.toolbox_home.destroy()
        self.toolbox_home = build_home(self, self._toolbox_path)
        self.toolbox_home.pack(fill="both", expand=True)

    def show_composite_workspace(self) -> None:
        self._toolbox_path = ()
        if self.toolbox_home is not None:
            self.toolbox_home.pack_forget()
        self.composite_panel.pack(fill="both", expand=True)

    def open_panorama_composite_workspace(self) -> None:
        from panorama_composite_workspace import PanoramaCompositeWindow
        previous = getattr(self, "panorama_composite_window", None)
        if previous is not None and previous.winfo_exists():
            previous.lift()
            return
        self.panorama_composite_window = PanoramaCompositeWindow(self)
        self._activate_child_workspace(self.panorama_composite_window, "panorama_composite_window")

    def navigate_tool(self, spec, menu_path) -> None:
        # A submenu can be used from any workspace. Honour its close/save and
        # cancellation flow before creating the next one.
        for attribute in ("alignment_window", "control_points_window", "screening_window", "panorama_composite_window", "video_window", "video_interval_window", "laboratory_window", "white_balance_window", "light_pollution_window"):
            window = getattr(self, attribute, None)
            if window is not None and window.winfo_exists():
                close = getattr(window, "_request_close", None) or getattr(window, "_close_window", None) or window.destroy
                close()
                if window.winfo_exists():
                    return
        self.show_toolbox(menu_path)
        getattr(self, spec.action)()

    def open_control_points_workspace(self) -> None:
        from control_points_workspace import ControlPointsWindow
        previous = getattr(self, 'control_points_window', None)
        if previous is not None and previous.winfo_exists():
            previous.lift()
            return
        self.control_points_window = ControlPointsWindow(self)
        self._activate_child_workspace(self.control_points_window, 'control_points_window')

    def open_lab_trails(self):
        self._open_laboratory("trails")

    def open_star_reduction_workspace(self):
        from star_reduction_launcher import open_star_reduction
        open_star_reduction(self)

    def open_white_balance_workspace(self):
        from white_balance_workspace import WhiteBalanceWindow
        previous = getattr(self, "white_balance_window", None)
        if previous is not None and previous.winfo_exists():
            previous.lift()
            return
        self.white_balance_window = WhiteBalanceWindow(self)
        self._activate_child_workspace(self.white_balance_window, "white_balance_window")

    def open_light_pollution_workspace(self):
        from light_pollution_workspace import LightPollutionWindow
        previous = getattr(self, 'light_pollution_window', None)
        if previous is not None and previous.winfo_exists():
            previous.lift()
            return
        self.light_pollution_window = LightPollutionWindow(self)
        self._activate_child_workspace(self.light_pollution_window, 'light_pollution_window')

    def open_lab_mean(self):
        self._open_laboratory("mean")

    def open_lab_quality(self):
        self._open_laboratory("quality")

    def _open_laboratory(self, mode):
        from laboratory_workspace import LaboratoryWindow
        previous = getattr(self, "laboratory_window", None)
        if previous is not None and previous.winfo_exists():
            if previous.mode == mode:
                previous.lift()
                previous.focus_force()
                return
            previous._request_close()
        self.laboratory_window = LaboratoryWindow(self, mode)
        self._activate_child_workspace(self.laboratory_window, "laboratory_window")

    def open_video_workspace(self) -> None:
        if self.video_window is not None:
            try:
                if self.video_window.winfo_exists():
                    self.video_window.deiconify()
                    self.video_window.lift()
                    self.video_window.focus_force()
                    return
            except tk.TclError:
                pass
        self.video_window = open_video_workspace(self)
        self._activate_child_workspace(self.video_window, "video_window")

    def open_video_interval_workspace(self) -> None:
        from video_interval_workspace import VideoIntervalWindow
        previous = self.video_interval_window
        if previous is not None and previous.winfo_exists():
            previous.deiconify()
            previous.lift()
            previous.focus_force()
            return
        self.video_interval_window = VideoIntervalWindow(self)
        self._activate_child_workspace(self.video_interval_window, "video_interval_window")

    def open_alignment_workspace(
        self, control_points_only: bool = False, *,
        source_paths: list[str] | None = None, screening_handoff: dict | None = None,
    ) -> None:
        if self.alignment_window is not None:
            try:
                if self.alignment_window.winfo_exists():
                    self.alignment_window.deiconify()
                    self.alignment_window.lift()
                    return
            except tk.TclError:
                pass
        self.alignment_window = open_alignment_workspace(
            self, self._load_alignment_result, control_points_only=control_points_only,
            source_paths=source_paths, screening_handoff=screening_handoff,
        )
        self._activate_child_workspace(self.alignment_window, "alignment_window")

    def open_screening_workspace(self) -> None:
        if self.screening_window is not None:
            try:
                if self.screening_window.winfo_exists():
                    self.screening_window.deiconify()
                    self.screening_window.lift()
                    return
            except tk.TclError:
                pass
        self.screening_window = open_screening_workspace(self, self._load_screening_export)
        self._activate_child_workspace(self.screening_window, "screening_window")

    def _load_screening_export(self, exported_folder: Path) -> None:
        """Carry the concrete timestamped screening result into compositing."""
        folder = Path(exported_folder)
        if not folder.is_dir():
            return
        self.source_dir.set(str(folder))
        source_files = [path for path in folder.iterdir() if path.is_file()]
        tiff_count = sum(path.suffix.lower() in TIFF_SUFFIXES for path in source_files)
        raw_count = sum(path.suffix.lower() in {".arw", ".nef", ".nrw", ".cr2", ".cr3", ".crw"} for path in source_files)
        self._set_paths_panel_visible(True)
        if tiff_count:
            self.status.set(
                f"已自动填入筛选导出目录：{folder}（{tiff_count} 张 TIFF）；"
                "选择干净底图后即可扫描；输出位置可留空并自动创建"
            )
        elif raw_count:
            self.status.set(
                f"已自动填入筛选导出目录：{folder}（{raw_count} 张 RAW）；"
                "选择干净底图后即可直接扫描及合成"
            )
        else:
            self.status.set(f"已自动填入筛选导出目录：{folder}")
        self._schedule_autosave()

    def accept_screening_handoff(self, handoff: dict, target: str) -> bool:
        """Open the exact retained originals while protecting the current project."""
        if handoff.get("format") != "meteor-screening-handoff-v1":
            return False
        paths = [os.path.abspath(path) for path in handoff.get("source_paths", [])]
        if not paths or len(paths) != len(set(paths)):
            self.status.set("筛选交接的原始照片列表为空或重复")
            return False
        if len({str(Path(p).parent) for p in paths}) != 1:
            self.status.set("筛选交接包含多个原始目录")
            return False
        try:
            # A separate snapshot protects an unnamed recovery as well as a
            # named project from the next workspace's automatic saves.
            if self.files or self.strokes or self.active_project_path:
                snapshot_dir = self.autosave_path.parent / "handoff_snapshots"
                snapshot = snapshot_dir / ("composite_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json")
                self._write_project_atomic(snapshot, self._project_data())
                if self.autosave_path.is_file():
                    shutil.copy2(self.autosave_path, snapshot.with_name(snapshot.stem + "_recovery.json"))
            if self.autosave_after_id is not None:
                self.after_cancel(self.autosave_after_id)
                self.autosave_after_id = None
        except Exception as exc:
            self.status.set(f"保存当前合成快照失败：{exc}")
            return False
        same_set = paths == self.screening_source_paths
        self.active_project_path = None
        self.screening_source_paths = paths
        self.screening_reviews = dict(handoff.get("reviews", {}))
        names = "、".join(Path(path).name for path in paths[:6])
        if len(paths) > 6:
            names += "…"
        self.pending_screening_summary.set(
            f"已带入 {len(paths)} 张（含自动保留）：{names}。选择干净底图后扫描。"
        )
        self.pending_summary_slot.grid()
        if not same_set:
            self.output_dir.set("")
            self.removed_materials.clear()
            self.files = []
            self.pairs = {}
            self.current_path = None
            self.preview_source = None
            self.preview_base = None
            self._restrict_project_to_active_keys(())
            if hasattr(self, "material_list"):
                self.material_list.reset()
        self.source_dir.set(str(Path(paths[0]).parent))
        if hasattr(self, "material_list"):
            self.material_list.refresh()
        if target == "alignment":
            self.open_alignment_workspace(source_paths=paths, screening_handoff=handoff)
        else:
            self.show_composite_workspace()
            self._set_paths_panel_visible(True)
            base = Path(self.base_dir.get().strip()).expanduser()
            if base.is_file() or (self.output_mode.get() != "combined" and base.is_dir()):
                self.scan_inputs()
            else:
                self.status.set(f"已接收 {len(paths)} 张保留照片；选择干净底图即可扫描")
        self._schedule_autosave()
        return True

    def _activate_child_workspace(self, window: tk.Toplevel, attribute: str) -> None:
        """Present a tool workspace as a replacement for the main workspace."""
        navigation = ttk.Frame(window, padding=(12, 5))
        navigation.pack(side="top", fill="x", before=window.winfo_children()[0])
        close = getattr(window, "_request_close", None) or getattr(window, "_close_window", None) or window.destroy
        def return_home():
            close()
            if not window.winfo_exists():
                self.show_toolbox()
        ttk.Button(navigation, text="← 工具箱", command=return_home).pack(side="left")
        tool_menu_button(navigation, self).pack(side="left", padx=8)
        settings_menu_button(navigation).pack(side="left")
        def restore_main(event=None) -> None:
            if event is not None and event.widget is not window:
                return
            if getattr(self, attribute, None) is window:
                setattr(self, attribute, None)
            try:
                if self.winfo_exists():
                    self.deiconify()
                    self.lift()
                    self.focus_force()
            except tk.TclError:
                pass

        from action_icons import iconize_actions
        iconize_actions(navigation)
        window.bind("<Destroy>", restore_main, add=True)
        try:
            if self.state() == "zoomed":
                window.state("zoomed")
        except tk.TclError:
            pass
        self.withdraw()
        window.deiconify()
        window.lift()
        window.focus_force()

    def _load_alignment_result(self, result) -> None:
        loaded_items = [(Path(item.output_layer), item.status) for item in result.items if item.output_layer]
        exported = [path for path, _status in loaded_items]
        if not exported or not result.base_layer:
            messagebox.showwarning(APP_NAME, "对齐任务没有可回载的图层")
            return
        base = Path(result.base_layer)
        self.show_composite_workspace()
        self.source_dir.set(str(exported[0].parent))
        self.base_dir.set(str(base))
        self.selected_base_files = [base]
        self.output_mode.set("combined")
        self._update_output_mode_ui()
        final_output = Path(result.project_dir) / "final_composite"
        final_output.mkdir(parents=True, exist_ok=True)
        self.output_dir.set(str(final_output))
        self.files = exported
        self.pairs = {str(path): base for path in exported}
        self.pairing_signature = self._base_selection_signature()
        self.original_sources = {
            str(Path(item.output_layer)): Path(item.source)
            for item in result.items
            if item.output_layer and Path(item.output_layer) != Path(item.source)
        }
        self.use_original_sources.clear()
        self.alignment_statuses = {
            str(Path(item.output_layer)): item.status for item in result.items if item.output_layer
        }
        self._normalize_unaligned_source_modes()
        MeteorComposer._restrict_project_to_active_keys(self, self.pairs)
        prior_reviews = self.screening_reviews
        self.screening_source_paths = [str(path) for path in exported]
        self.pending_screening_summary.set(f"已载入 {len(exported)} 张对齐素材及筛选判断。")
        self.pending_summary_slot.grid()
        self.screening_reviews = {**prior_reviews, **{
            str(Path(item.output_layer)): (
                getattr(item, "aligned_review", None)
                or prior_reviews.get(str(Path(item.source).resolve()), {})
            )
            for item in result.items if item.output_layer
        }}
        inherited_tracks = 0
        for item in result.items:
            if not item.output_layer:
                continue
            output_path = Path(item.output_layer)
            source_mode = (
                "original" if alignment_status_requires_original(item.status)
                or output_path == Path(item.source) else "aligned"
            )
            inherited = (
                list(getattr(item, "confirmed_tracks", []))
                if source_mode == "original"
                else list(getattr(item, "aligned_tracks", []) or getattr(item, "confirmed_tracks", []))
            )
            inherited_tracks += self._import_alignment_tracks(
                str(output_path), output_path, inherited, source_mode,
            )
        if hasattr(self, "material_list"):
            self.material_list.reset()
        self.tree.delete(*self.tree.get_children())
        status_by_path = {str(path): status for path, status in loaded_items}
        for index, path in enumerate(exported):
            count = len(self.strokes.get(str(path), []))
            status = status_by_path.get(str(path), "")
            prefix = "[原始状态] " if "原始状态" in status else ("[创意] " if status == "创意放置" else "")
            self.tree.insert("", "end", iid=str(index), text=prefix + path.name, values=(count or "—",))
        if hasattr(self, "material_list"):
            self.material_list.refresh()
        unresolved = sum(item.status == "需处理" for item in result.items)
        review = sum("需复查" in item.status for item in result.items)
        creative = sum(item.status == "创意放置" for item in result.items)
        self.status.set(
            f"已载入 {len(exported)} 张（需复查 {review} 张，创意放置 {creative} 张）；"
            f"仍未处理 {unresolved} 张；继承筛选确认流星 {inherited_tracks} 条。"
        )
        if exported:
            MeteorComposer._select_tree_item(self, "0", load=True)
        self._schedule_autosave()

    def _bind_shortcuts(self) -> None:
        plain = {
            "<KeyPress-b>": lambda: self._set_edit_mode("paint"),
            "<KeyPress-e>": lambda: self._set_edit_mode("erase"),
            "<KeyPress-bracketleft>": lambda: self._change_tool_width(-2),
            "<KeyPress-bracketright>": lambda: self._change_tool_width(2),
            "<Shift-KeyPress-bracketleft>": lambda: self._change_feather(-2),
            "<Shift-KeyPress-bracketright>": lambda: self._change_feather(2),
            "<KeyPress-Prior>": lambda: self._select_relative(-1),
            "<KeyPress-Next>": lambda: self._select_relative(1),
            "<KeyPress-f>": self._canvas_fit_with_feedback,
            "<KeyPress-p>": self._toggle_hand_tool_with_feedback,
            "<KeyPress-r>": self._activate_region_clear_with_feedback,
            "<KeyPress-1>": self._canvas_actual_size_with_feedback,
            "<KeyPress-Left>": lambda: self._arrow_action(-1, 0, 1),
            "<KeyPress-Right>": lambda: self._arrow_action(1, 0, 1),
            "<KeyPress-Up>": lambda: self._arrow_action(0, -1, 1),
            "<KeyPress-Down>": lambda: self._arrow_action(0, 1, 1),
            "<Shift-KeyPress-Left>": lambda: self._arrow_action(-1, 0, 10),
            "<Shift-KeyPress-Right>": lambda: self._arrow_action(1, 0, 10),
            "<Shift-KeyPress-Up>": lambda: self._arrow_action(0, -1, 10),
            "<Shift-KeyPress-Down>": lambda: self._arrow_action(0, 1, 10),
            "<KeyPress-plus>": lambda: self._canvas_zoom_with_feedback(1.25),
            "<KeyPress-equal>": lambda: self._canvas_zoom_with_feedback(1.25),
            "<KeyPress-minus>": lambda: self._canvas_zoom_with_feedback(1 / 1.25),
        }
        for sequence, callback in plain.items():
            self.bind_all(sequence, lambda event, fn=callback: self._run_plain_shortcut(event, fn))
        # Tk exposes function keys as the short ``<F5>`` sequence on some
        # Windows builds even though its symbolic event is KeyPress-F5.
        self.bind_all("<F5>", lambda event: self._run_plain_shortcut(event, self._force_refresh_with_feedback))
        self.bind_all("<Escape>", lambda _e: self._cancel_active_stroke())
        self.bind_all("<Delete>", self._delete_selected_shortcut)
        self.bind_all("<BackSpace>", self._delete_selected_shortcut)
        self.bind_all("<F1>", lambda _e: self.show_shortcuts())
        self.bind_all("<KeyPress-h>", self._mask_hold_press)
        self.bind_all("<KeyRelease-h>", self._mask_hold_release)
        for key in ("Alt_L", "Alt_R", "Option_L", "Option_R"):
            try:
                self.bind_all(f"<KeyPress-{key}>", self._temporary_alt_press)
                self.bind_all(f"<KeyRelease-{key}>", self._temporary_alt_release)
            except tk.TclError:
                pass
        for modifier in ("Control", "Command"):
            bindings = {
                f"<{modifier}-z>": self.undo_stroke,
                f"<{modifier}-Shift-z>": self.redo_stroke,
                f"<{modifier}-y>": self.redo_stroke,
                f"<{modifier}-s>": self.save_project,
                f"<{modifier}-o>": self.load_project,
                f"<{modifier}-Return>": self.export,
                # Numeric details are ambiguous in Tk: <Control-1> can mean
                # Control + mouse Button-1. State the keyboard event type so a
                # click anywhere in the UI can never invoke a preview zoom.
                f"<{modifier}-KeyPress-1>": lambda: self._set_canvas_view_mode_with_feedback("source"),
                f"<{modifier}-KeyPress-2>": lambda: self._set_canvas_view_mode_with_feedback("base"),
                f"<{modifier}-KeyPress-3>": lambda: self._set_canvas_view_mode_with_feedback("blend"),
                f"<{modifier}-KeyPress-4>": lambda: self._set_canvas_view_mode_with_feedback("labeled"),
            }
            for sequence, callback in bindings.items():
                try:
                    self.bind_all(sequence, lambda event, fn=callback: self._run_plain_shortcut(event, fn))
                except tk.TclError:
                    pass

    def _run_plain_shortcut(self, event, callback):
        widget_class = event.widget.winfo_class() if event.widget else ""
        if widget_class in {"Entry", "TEntry", "Text", "TCombobox", "Spinbox", "TSpinbox", "Scale", "TScale"}:
            return None
        callback()
        return "break"

    def _set_edit_mode(self, mode: str) -> None:
        self._cancel_region_clear(clear_selection=True)
        self._canvas_pan_end_event()
        self.space_pan_held = False
        self.hand_tool.set(False)
        self._finish_size_drag()
        self.alt_previous_mode = None
        self.alt_pressed_keys.clear()
        self.edit_mode.set(mode)
        if self.view_mode.get() in {"blend", "labeled"} and self.selected_object is not None:
            self.selected_canvas_tool.set(mode)
        self._tool_settings_changed()
        self.status.set("已切换到画笔（B）" if mode == "paint" else "已切换到橡皮擦（E）")

    def _canvas_toolbar_edit_tool(self, mode: str) -> None:
        if self.view_mode.get() in {"blend", "labeled"} and self.selected_object is None:
            self._set_view_mode("source")
        self._set_edit_mode(mode)

    def _selected_tool_changed(self) -> None:
        self._canvas_pan_end_event()
        self.space_pan_held = False
        self.hand_tool.set(False)
        self._finish_size_drag()
        self.alt_previous_mode = None
        self.alt_pressed_keys.clear()
        if self.view_mode.get() in {"blend", "labeled"} and self.selected_object is not None:
            self.selected_canvas_tool.set(self.edit_mode.get())
        self._tool_settings_changed()

    def _activate_region_clear_tool(self) -> None:
        self._cancel_deferred_full_preview_work()
        self.selected_canvas_tool.set("region_clear")
        self._selected_canvas_tool_changed()

    def _activate_region_clear_with_feedback(self) -> None:
        self._activate_region_clear_tool()
        self.status.set("区域选择（R）：在融合画布拖出矩形")

    def _selected_canvas_tool_changed(self) -> None:
        mode = self.selected_canvas_tool.get()
        if mode != "region_clear":
            self._cancel_region_clear(clear_selection=True)
        if mode in {"paint", "erase"}:
            self.edit_mode.set(mode)
        self._update_brush_cursor()
        self.status.set(
            "区域清理：在显示融合或显示来源画布拖出矩形" if mode == "region_clear" else
            "已选择移动/变换" if mode == "move" else
            ("已选择当前流星画笔" if mode == "paint" else "已选择当前流星橡皮擦")
        )

    def _hand_tool_changed(self) -> None:
        self._cancel_region_clear(clear_selection=True)
        if self.size_drag is not None:
            self.hand_tool.set(False)
            return
        if not self.hand_tool.get():
            self._canvas_pan_end_event()
        self._clear_candidate_hover()
        self._update_brush_cursor()

    def _hand_tool_with_feedback(self) -> None:
        self._hand_tool_changed()
        self.status.set("手型平移（P）" if self.hand_tool.get() else "已关闭手型平移（P）")

    def _toggle_hand_tool_with_feedback(self) -> None:
        self.hand_tool.set(not self.hand_tool.get())
        self._hand_tool_with_feedback()

    def _set_canvas_view_mode_with_feedback(self, mode: str) -> None:
        self.view_mode.set(mode)
        self._canvas_toolbar_view_changed(mode)

    def _temporary_alt_press(self, event):
        widget_class = event.widget.winfo_class() if event.widget else ""
        if widget_class in {"Entry", "TEntry", "Text", "TCombobox", "Spinbox", "TSpinbox", "Scale", "TScale"}:
            return None
        # ``focus_set`` and the next native key event may arrive before a
        # stale Canvas FocusOut idle callback has been dispatched.  That
        # callback belongs to the previous focus transition; cancelling it
        # here prevents it from undoing the just-pressed temporary tool.
        self._cancel_pending_alt_focus_restore()
        key = str(getattr(event, "keysym", "Alt"))
        self.last_alt_press_time = time.monotonic()
        self.alt_pressed_keys.add(key)
        if self.size_drag is not None:
            return "break"
        if self.canvas_pan_start is not None or self.space_pan_held:
            return "break"
        self._activate_temporary_alt_tool()
        return "break"

    @staticmethod
    def _is_alt_key_event(event) -> bool:
        return str(getattr(event, "keysym", "")) in {"Alt_L", "Alt_R", "Option_L", "Option_R"}

    def _canvas_alt_key_press(self, event):
        return self._temporary_alt_press(event) if self._is_alt_key_event(event) else None

    def _canvas_alt_key_release(self, event):
        return self._temporary_alt_release(event) if self._is_alt_key_event(event) else None

    def _activate_temporary_alt_tool(self) -> None:
        if self.alt_previous_mode is None and not self.active_points:
            self.alt_previous_mode = self.edit_mode.get()
            self.edit_mode.set("erase" if self.alt_previous_mode == "paint" else "paint")
            self._tool_settings_changed()

    def _temporary_alt_release(self, event=None):
        key = str(getattr(event, "keysym", "Alt")) if event is not None else "Alt"
        self.alt_pressed_keys.discard(key)
        self._finish_size_drag()
        if not self.alt_pressed_keys:
            self._restore_alt_tool()
        return "break"

    def _restore_alt_tool(self) -> None:
        if self.alt_previous_mode is not None:
            self.edit_mode.set(self.alt_previous_mode)
            self.alt_previous_mode = None
            self._tool_settings_changed()

    def _cancel_pending_alt_focus_restore(self) -> None:
        if self.alt_focus_after_id is not None:
            try:
                self.after_cancel(self.alt_focus_after_id)
            except tk.TclError:
                pass
            self.alt_focus_after_id = None

    def _temporary_alt_focus_out(self, _event=None) -> None:
        """Restore on a real focus loss, after Tk settles its focus queue."""
        self._cancel_pending_alt_focus_restore()
        self.alt_focus_after_id = self.after_idle(self._restore_alt_after_focus_loss)

    def _restore_alt_after_focus_loss(self) -> None:
        self.alt_focus_after_id = None
        focus = self.focus_get()
        if focus is self.canvas:
            return
        # Some Windows/Tk runs emit Canvas FocusOut while a just-created,
        # off-screen window still reports no focus owner.  It is a transient
        # activation event, not a real switch to another control.  Give a
        # newly delivered physical Alt press one short turn to settle; an
        # actual focus switch has a concrete target and restores immediately.
        if (focus is None and self.alt_pressed_keys
                and time.monotonic() - self.last_alt_press_time < 0.20):
            self.alt_focus_after_id = self.after(120, self._restore_alt_after_focus_loss)
            return
        self.alt_pressed_keys.clear()
        self._finish_size_drag()
        self._restore_alt_tool()

    def _sync_temporary_alt_from_pointer(self, event) -> None:
        """Recover when Windows delivered Alt to its menu instead of Tk."""
        if self._alt_held(event):
            self._activate_temporary_alt_tool()
        elif self.alt_previous_mode is not None:
            self.alt_pressed_keys.clear()
            self._restore_alt_tool()

    def _mode_width_variable(self, mode: str) -> tk.IntVar:
        return self.eraser_width if mode == "erase" else self.brush_width

    def _alt_held(self, event) -> bool:
        return bool(int(getattr(event, "state", 0)) & self.alt_state_mask)

    def _size_drag_right_press(self, event):
        if self._alt_held(event):
            # Alt/Option+right-drag is reserved for brush sizing.  It is the
            # only right-click gesture allowed to consume this press before
            # the ordinary canvas context action sees it.
            return self._start_size_drag(event, button=3)
        if int(getattr(event, "state", 0)) & 0x0001:
            # Preserve the widget's more specific Shift+right-click binding
            # for immediate whole-meteor deletion.
            return None
        # This bindtag sits before the Canvas widget bindtag.  On Windows/Tk
        # a normal ButtonPress-3 can otherwise stop here when a modifier is
        # present, even though returning None appears to allow the widget's
        # <Button-3> binding to run.  Dispatch ordinary right-clicks here so
        # the action is reached through the same real event path every time.
        return self._show_mask_menu(event)

    def _size_drag_right_move(self, event):
        if self.size_drag is None:
            return None
        return self._move_size_drag(event)

    def _size_drag_right_release(self, event):
        if self.size_drag is None:
            return None
        return self._release_size_drag(event, button=3)

    def _start_size_drag(self, event, *, button: int) -> str:
        if (self.active_points or self.object_drag_mode is not None
                or self.canvas_pan_start is not None or self.space_pan_held
                or self.hand_tool.get()
                or self.view_mode.get() not in {"source", "blend"}
                or (self.view_mode.get() == "blend" and self.selected_object is None)
                or (self.view_mode.get() == "source" and self.preview_source is None)):
            return "break"
        if self.size_drag is not None:
            return "break"
        mode = self.alt_previous_mode or self.edit_mode.get()
        variable = self._mode_width_variable(mode)
        self.size_drag = (mode, int(variable.get()), int(event.x_root), button)
        self.size_drag_origin = (float(event.x), float(event.y))
        if self.alt_previous_mode is not None and self.edit_mode.get() != mode:
            # Alt normally shows the temporary opposite tool. While sizing,
            # highlight the tool whose width is actually changing.
            self.edit_mode.set(mode)
        self.cursor_position = self.size_drag_origin
        self._clear_candidate_hover()
        try:
            self.canvas.grab_set()
        except tk.TclError:
            pass
        self._update_brush_cursor()
        return "break"

    def _move_size_drag(self, event) -> str:
        drag = self.size_drag
        if drag is None:
            return "break"
        if not self._alt_held(event):
            # Recover if the system swallowed Alt/Option key-up.
            self._finish_size_drag()
            self._restore_alt_tool()
            return "break"
        mode, initial_width, start_x, _button = drag
        variable = self._mode_width_variable(mode)
        maximum = 200 if mode == "erase" else 100
        width = int(np.clip(initial_width + round((event.x_root - start_x) / 2), 2, maximum))
        if width != variable.get():
            variable.set(width)
            self._tool_settings_changed()
        else:
            self._update_brush_cursor()
        return "break"

    def _release_size_drag(self, event, *, button: int) -> str | None:
        if self.size_drag is None or self.size_drag[3] != button:
            return None
        if self._alt_held(event):
            self._move_size_drag(event)
        self._finish_size_drag()
        return "break"

    def _global_size_drag_release(self, event) -> str | None:
        return self._release_size_drag(event, button=int(event.num))

    def _size_drag_focus_out(self, event) -> None:
        if self.size_drag is not None and event.widget in {self, self.canvas}:
            self._finish_size_drag()
            self._restore_alt_tool()

    def _finish_size_drag(self, *, cancel: bool = False) -> None:
        drag = self.size_drag
        if drag is None:
            return
        self.size_drag = None
        self.size_drag_origin = None
        self.cursor_position = (
            float(self.winfo_pointerx() - self.canvas.winfo_rootx()),
            float(self.winfo_pointery() - self.canvas.winfo_rooty()),
        )
        mode, initial_width, _start_x, _button = drag
        if self.alt_previous_mode is not None and self.edit_mode.get() == mode:
            self.edit_mode.set("erase" if mode == "paint" else "paint")
        variable = self._mode_width_variable(mode)
        if cancel and variable.get() != initial_width:
            variable.set(initial_width)
            self._tool_settings_changed()
        try:
            if self.canvas.grab_current() is self.canvas:
                self.canvas.grab_release()
        except tk.TclError:
            pass
        self._update_brush_cursor()

    def _change_tool_width(self, delta: int) -> None:
        variable = self.eraser_width if self.edit_mode.get() == "erase" else self.brush_width
        maximum = 200 if self.edit_mode.get() == "erase" else 100
        variable.set(int(np.clip(variable.get() + delta, 2, maximum)))
        self._tool_settings_changed()

    def _change_feather(self, delta: int) -> None:
        self.feather.set(int(np.clip(self.feather.get() + delta, 0, 80)))
        self._tool_settings_changed()

    def _set_view_mode(self, mode: str) -> None:
        self._canvas_pan_end_event()
        self.space_pan_held = False
        self._finish_size_drag()
        if mode not in {"blend", "labeled"}:
            self._clear_object_selection()
        self.view_mode.set(mode)
        self._view_mode_changed()

    def _view_mode_changed(self) -> None:
        if self.view_mode.get() not in {"blend", "labeled"}:
            self._cancel_region_clear(clear_selection=True)
            if self.selected_canvas_tool.get() == "region_clear":
                self.selected_canvas_tool.set("move")
        self._canvas_pan_end_event()
        self.space_pan_held = False
        mode = self.view_mode.get()
        if mode not in {"source", "blend"}:
            self._finish_size_drag()
        if mode not in {"blend", "labeled"}:
            self._clear_object_selection()
        if hasattr(self, "control_notebook"):
            target = self.mask_tools_tab if mode == "source" else self.blend_tools_tab
            if mode in {"blend", "labeled"} and self.selected_object is not None:
                target = self.selected_tools_tab
            self.control_notebook.select(target)
        self._refresh_history_ui()
        if mode in {"blend", "labeled"} and self._uses_shared_base() and self.preview_base is None:
            self._request_shared_base_preview()
            return
        self._render_preview()

    def _arrow_action(self, dx: int, dy: int, amount: int) -> None:
        if self.view_mode.get() in {"blend", "labeled"} and self.selected_object:
            stroke = self._selected_stroke()
            if stroke is None:
                return
            members = self._group_member_indices(self.selected_object)
            if len(members) > 1:
                key, _index = self.selected_object
                before_group = self._clone_strokes(self.strokes[key])
                for member_index in members:
                    member = self.strokes[key][member_index]
                    member.offset_x += dx * amount
                    member.offset_y += dy * amount
                self._commit_group_state_change(self.selected_object, before_group, "group_transform")
                self._draw_selected_object_overlay()
                self.status.set(f"已移动整颗流星 {dx * amount:+d}, {dy * amount:+d} px")
                return
            before = replace(stroke, points=stroke.points.copy())
            stroke.offset_x += dx * amount
            stroke.offset_y += dy * amount
            incremental = self._incremental_selected_object_image(before)
            self._record_object_transform(before)
            if incremental is not None:
                self._commit_incremental_global_preview(
                    incremental, validate=False, realtime=self.view_mode.get() == "blend",
                    dirty_box=self.last_incremental_box
                )
            else:
                self._invalidate_global_preview()
                self._render_preview()
            self.status.set(f"已移动流星 {dx * amount:+d}, {dy * amount:+d} px")
            return
        if dx:
            self._select_relative(dx)

    def _mask_hold_press(self, event):
        widget_class = event.widget.winfo_class() if event.widget else ""
        if widget_class in {"Entry", "TEntry", "Text", "TCombobox", "Spinbox", "TSpinbox"}:
            return None
        if not self.h_mask_held:
            self.h_mask_held = True
            self.show_mask.set(False)
            self._redraw_canvas_only()
        return "break"

    def _mask_hold_release(self, _event=None):
        if self.h_mask_held:
            self.h_mask_held = False
            self.show_mask.set(True)
            self._redraw_canvas_only()
        return "break"

    def _mask_hold_focus_out(self, event) -> None:
        if self.h_mask_held and event.widget in {self, self.canvas}:
            self._mask_hold_release()

    def _select_relative(self, delta: int) -> None:
        if not self.files:
            self._refresh_canvas_navigation()
            return
        if hasattr(self, "material_list"):
            keys = self.filtered_keys()
            if not keys:
                self._refresh_canvas_navigation()
                return
            selected = self.tree.selection()
            current_key = None
            if selected:
                try:
                    candidate = str(self.files[int(selected[0])])
                    if candidate in keys:
                        current_key = candidate
                except (IndexError, ValueError):
                    pass
            if current_key is None and self.current_path is not None and str(self.current_path) in keys:
                current_key = str(self.current_path)
            index = keys.index(current_key) if current_key in keys else (-1 if delta > 0 else len(keys))
            target = keys[max(0, min(len(keys) - 1, index + delta))]
            MeteorComposer._select_tree_item(self, str(self.files.index(Path(target))), load=True, focus=True)
            return
        if self.current_path in self.files:
            index = self.files.index(self.current_path)
        else:
            selection = self.tree.selection()
            index = int(selection[0]) if selection else 0
        index = int(np.clip(index + delta, 0, len(self.files) - 1))
        MeteorComposer._select_tree_item(self, str(index), load=True, focus=True)

    def _set_canvas_toolbar_shortcut_hints(self) -> None:
        """Keep compact icons discoverable without duplicating text labels."""
        hints = {
            self.canvas_nav_previous_button: "上一张（PageUp）",
            self.canvas_nav_next_button: "下一张（PageDown）",
            self.canvas_fit_button: "适合窗口（F）",
            self.hand_tool_button: "手型平移（P）",
            self.canvas_zoom_out_button: "缩小（-）",
            self.canvas_zoom_in_button: "放大（+）",
            self.canvas_actual_size_button: "1:1 原始大小（1）",
            self.region_clear_tool_button: "区域选择（R）",
            self.force_refresh_button: "刷新完整融合预览（F5）",
            self.canvas_toolbar_more: "更多画布工具",
        }
        for widget, text in hints.items():
            widget._action_hint_text = text
        from action_icons import ActionHint
        for value, text in {
            "source": "素材（Ctrl/Command+1）",
            "base": "干净底图（Ctrl/Command+2）",
            "blend": "显示融合（Ctrl/Command+3）",
            "labeled": "显示来源（Ctrl/Command+4）",
        }.items():
            self.canvas_view_buttons[value]._canvas_toolbar_hint = ActionHint(
                self.canvas_view_buttons[value], text,
            )

    def _set_canvas_toolbar_labels(self, compact: bool) -> None:
        labels = {"source": "素材", "base": "干净底图", "blend": "显示融合", "labeled": "显示来源"}
        for value, text in labels.items():
            self.canvas_view_labels[value].set(text)
        self.canvas_current_view_name.set(labels.get(self.view_mode.get(), "显示融合"))

    def _reflow_canvas_toolbar(self, event=None) -> None:
        """Use one stable row; compact/overflow before the canvas loses height."""
        toolbar = getattr(self, "canvas_toolbar", None)
        if toolbar is None:
            return
        width = max(1, int(getattr(event, "width", toolbar.winfo_width())))
        compact = width < 650
        minimal = width < 390
        inline_tools = width >= 780
        self.canvas_toolbar_compact = compact
        if minimal:
            self.canvas_nav_count_label.pack_forget()
        elif not self.canvas_nav_count_label.winfo_manager():
            self.canvas_nav_count_label.pack(side="left", padx=2, before=self.canvas_nav_next_button)
        self.canvas_toolbar_more.configure(
            text=self.canvas_current_view_name.get() if minimal else "更多", width=0,
        )
        self._set_canvas_toolbar_labels(compact)
        for widget in (
            self.canvas_toolbar_navigation, self.canvas_toolbar_views,
            self.canvas_fit_button, self.canvas_toolbar_tools, self.canvas_toolbar_more,
            self.canvas_toolbar_current_view,
        ):
            widget.pack_forget()
        self.canvas_toolbar_navigation.pack(side="left", padx=(0, 6), pady=3)
        if compact and not minimal:
            self.canvas_toolbar_current_view.pack(side="left", padx=(0, 6), pady=3)
        elif not minimal:
            self.canvas_toolbar_views.pack(side="left", padx=(0, 6), pady=3)
        if not minimal:
            self.canvas_fit_button.pack(side="left", padx=(0, 3), pady=3)
        if inline_tools:
            self.canvas_toolbar_tools.pack(side="left", pady=3)
        else:
            self.canvas_toolbar_more.pack(side="left", pady=3)

    def _refresh_compact_view_label(self) -> None:
        if getattr(self, "canvas_toolbar_more", None) is not None and self.canvas_toolbar.winfo_width() < 390:
            self.canvas_toolbar_more.configure(text=self.canvas_current_view_name.get(), width=0)

    def _canvas_toolbar_view_changed(self, mode: str) -> None:
        self._set_view_mode(mode)
        labels = {
            "source": "素材（Ctrl/Command+1）",
            "base": "干净底图（Ctrl/Command+2）",
            "blend": "显示融合（Ctrl/Command+3）",
            "labeled": "显示来源（Ctrl/Command+4）",
        }
        self.status.set(f"已切换到{labels[mode]}")

    def _refresh_canvas_navigation(
        self, ensure_visible: bool = False, visible_keys: list[str] | None = None,
    ) -> None:
        """Reflect the material filter only in navigation, never export scope."""
        if not hasattr(self, "canvas_navigation_label"):
            return
        keys = (visible_keys if visible_keys is not None else
                self.filtered_keys() if hasattr(self, "material_list") else
                [str(path) for path in self.files])
        if not keys:
            self.canvas_navigation_label.set("0 / 0")
            for button in (getattr(self, "canvas_nav_previous_button", None), getattr(self, "canvas_nav_next_button", None)):
                if button is not None:
                    button.state(["disabled"])
            return
        selected_key = None
        selection = self.tree.selection() if hasattr(self, "tree") else ()
        if selection:
            try:
                candidate = str(self.files[int(selection[0])])
                if candidate in keys:
                    selected_key = candidate
            except (IndexError, ValueError):
                pass
        if selected_key is None and self.current_path is not None and str(self.current_path) in keys:
            selected_key = str(self.current_path)
            if ensure_visible and len(keys) < len(self.files):
                # A filter can detach a just-selected row while its preview
                # request is still in flight. Keep already displayed current
                # pixels and retire only a request for a different row. A
                # label alone leaves the Treeview empty and lets the hidden
                # preview arrive later.
                iid = str(self.files.index(self.current_path))
                loaded = self.preview_source is not None and self.preview_base is not None
                if loaded:
                    pending = self.pending_batch_source
                    if pending is None or pending[1] != selected_key:
                        self.preview_request_id += 1
                        self.pending_batch_source = None
                        current = self.current_path
                        pinned = {selected_key, str(self._effective_source_path(current)),
                                  str(self.original_sources.get(selected_key, current))}
                        base = self.pairs.get(selected_key)
                        if base is not None:
                            pinned.add(str(base))
                        self.full_cache_pinned_paths = pinned
                        if self.status.get().startswith("正在加载 "):
                            self.status.set(f"已显示 {current.name}")
                MeteorComposer._select_tree_item(
                    self, iid, load=not loaded, focus=True, visible_keys=keys,
                )
        if selected_key is None and ensure_visible and self.files:
            positions = {str(path): index for index, path in enumerate(self.files)}
            anchor = positions.get(str(self.current_path), 0)
            selected_key = min(
                keys, key=lambda key: (abs(positions[key] - anchor), positions[key])
            )
            MeteorComposer._select_tree_item(
                self, str(positions[selected_key]), load=True, focus=True,
                visible_keys=keys,
            )
        if selected_key is None:
            self.canvas_navigation_label.set(f"0 / {len(keys)}")
            for button in (getattr(self, "canvas_nav_previous_button", None), getattr(self, "canvas_nav_next_button", None)):
                if button is not None:
                    button.state(["disabled"])
            return
        # A row detached by a filter can retain Treeview's keyboard focus
        # even after another visible row is selected. Arrow keys then start
        # from that hidden row and do not advance through visible materials.
        if ensure_visible and self.tree.focus() not in self.tree.get_children():
            self.tree.focus(str(self.files.index(Path(selected_key))))
        index = keys.index(selected_key)
        self.canvas_navigation_label.set(f"{index + 1} / {len(keys)}")
        previous = getattr(self, "canvas_nav_previous_button", None)
        following = getattr(self, "canvas_nav_next_button", None)
        if previous is not None:
            previous.state(["disabled"] if index == 0 else ["!disabled"])
        if following is not None:
            following.state(["disabled"] if index == len(keys) - 1 else ["!disabled"])

    def show_shortcuts(self) -> None:
        messagebox.showinfo(APP_NAME + " — 快捷键", """工具
B：画笔    E：橡皮擦
按住 Alt/Option：临时在画笔与橡皮擦之间切换，松开恢复
 Windows Alt+右键横向拖动／macOS Control+Option+左键横向拖动：调整原已选工具大小
[ / ]：减小 / 增大当前工具宽度
Shift+[ / Shift+]：减小 / 增大羽化
单击后 Shift+单击：画直线或直线擦除
 手型按钮：左键拖动画布；B / E 返回画笔 / 橡皮擦
 按住空格+左键拖动或中键拖动：临时平移画布

编辑
Ctrl/Command+Z：撤销
Ctrl/Command+Shift+Z 或 Ctrl/Command+Y：重做
右键单击蒙版：打开“删除整条蒙版”菜单
右键菜单“锁定这条蒙版”：锁定项不受候选阈值、重新检测或清除影响
Ctrl/Command+单击蒙版：直接删除整条蒙版
Shift+右键单击蒙版：直接删除整条蒙版
Esc：取消当前尚未完成的一笔

最终融合／来源标注
单击流星：选中对象；选移动/变换工具后拖动对象内部可移动
拖动端点／侧边／四角手柄：拉伸或缩放；拖动圆形手柄：旋转
选中后用画笔补画本颗相连蒙版，或用橡皮擦修正本颗蒙版
“所选流星参数”每次只自定当前调整项，其余继续沿用全局或自动值
Delete/Backspace：删除所选流星；方向键微移，Shift+方向键移动 10 px
右键所选流星：删除、重置或输入精确变换参数

单张候选
点击“检测当前图”，再调整候选数量；候选更多时会显示较弱的轨迹
鼠标靠近候选轨迹：点击“＋”加入并锁定
红色蒙版及候选分数默认显示；按住 H 可临时隐藏

查看与文件
PageUp / PageDown：上一张 / 下一张（按左侧当前筛选顺序）
Ctrl/Command+1/2/3/4：素材图／干净底图／显示融合／显示来源
F：适合窗口    P：手型平移    R：区域选择
1：1:1 原始大小    - / +：缩小／放大
鼠标滚轮：以光标为中心缩放；中键拖动或按住空格+左键拖动：平移
拼合到同一张底图：第 3/4 模式汇总全部流星；分别输出：只预览当前图片对
红色蒙版默认显示；按住 H：临时隐藏，松开恢复
Ctrl/Command+S：保存项目
Ctrl/Command+O：载入项目
Ctrl/Command+Enter：导出合成结果
项目更改约 0.8 秒后自动保存；下次启动自动恢复
F1：显示本快捷键表""")

    def _path_row(self, parent, row, label, variable, command) -> None:
        ttk.Label(parent, text=label, width=18).grid(row=row, column=0, sticky="w", pady=2)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", padx=5)
        ttk.Button(parent, text="选择…", command=command).grid(row=row, column=2)

    def _browse_source(self) -> None:
        value = filedialog.askdirectory(title="选择流星/对齐 TIFF 文件夹")
        if value:
            self.source_dir.set(value)

    @staticmethod
    def _base_filetypes():
        return [("图片", "*.jpg *.jpeg *.png *.tif *.tiff"), ("所有文件", "*.*")]

    def _browse_base_files(self) -> None:
        if self.output_mode.get() == "combined":
            value = filedialog.askopenfilename(title="选择唯一的干净底图", filetypes=self._base_filetypes())
            values = [value] if value else []
        else:
            values = list(filedialog.askopenfilenames(
                title="选择一张或多张同名底图", filetypes=self._base_filetypes()
            ))
        if not values:
            return
        self.selected_base_files = [Path(value) for value in values]
        if len(values) == 1:
            self.base_dir.set(values[0])
            self.base_selection_summary.set("已选 1 张")
        else:
            parents = {str(Path(value).parent) for value in values}
            self.base_dir.set(next(iter(parents)) if len(parents) == 1 else f"已选择 {len(values)} 张底图")
            self.base_selection_summary.set(f"已选 {len(values)} 张")
        self._update_blend_preview_label()
        self._base_selection_changed()

    def _browse_base_folder(self) -> None:
        if self.output_mode.get() == "combined":
            messagebox.showinfo(APP_NAME, "“拼合到同一张底图”只能选择一张底图照片")
            return
        value = filedialog.askdirectory(title="选择包含同名底图的文件夹")
        if value:
            self.selected_base_files = []
            self.base_dir.set(value)
            self.base_selection_summary.set("按文件夹同名匹配")
            self._base_selection_changed()

    def _update_output_mode_ui(self) -> None:
        combined = self.output_mode.get() == "combined"
        if hasattr(self, "base_files_button"):
            self.base_files_button.configure(text="选择一张…" if combined else "选择图片…")
            self.base_folder_button.configure(state="disabled" if combined else "normal")
        self._update_blend_preview_label()

    def _output_mode_changed(self) -> None:
        combined = self.output_mode.get() == "combined"
        current = Path(self.base_dir.get()).expanduser() if self.base_dir.get().strip() else None
        if combined:
            if len(self.selected_base_files) == 1:
                self.base_dir.set(str(self.selected_base_files[0]))
            elif current is None or not current.is_file():
                self.selected_base_files = []
                self.base_dir.set("")
                self.base_selection_summary.set("请选择唯一底图")
        self._invalidate_base_dependent_state()
        self._update_output_mode_ui()
        self._schedule_autosave()
        self.status.set(
            "输出方式：全部流星拼合为一张总图；请选择一张底图"
            if combined else "输出方式：逐张输出；请选择一张/多张同名底图，或底图文件夹"
        )

    def _browse_output(self) -> None:
        value = filedialog.askdirectory(title="选择输出文件夹（也可留空自动创建）")
        if value:
            self.output_dir.set(value)

    def _open_output_folder(self, path: str | Path | None = None) -> None:
        target = path or self.last_export_path or self.output_dir.get().strip()
        try:
            open_folder(target)
        except Exception as exc:
            show_copyable_error(APP_NAME, str(exc), parent=self)

    def _uses_shared_base(self) -> bool:
        return self.output_mode.get() == "combined"

    def _update_blend_preview_label(self) -> None:
        self.blend_preview_label.set("显示融合")
        self.source_preview_label.set("显示来源")
        if hasattr(self, "canvas_view_labels"):
            self._set_canvas_toolbar_labels(getattr(self, "canvas_toolbar_compact", False))

    def _base_selection_signature(self) -> str:
        """Identify the clean-base selection represented by the active pair table."""
        return json.dumps({
            "output_mode": self.output_mode.get(),
            "base_dir": self.base_dir.get().strip(),
            "base_files": [str(path) for path in self.selected_base_files],
        }, ensure_ascii=False, sort_keys=True)

    def _invalidate_base_dependent_state(self) -> None:
        """Prevent previews and exports from retaining a previously selected base."""
        self.pairs = {}
        self.pairing_signature = None
        self.preview_base = None
        self.shared_base_loading_signature = None
        self.global_preview_rgb = None
        self.global_labeled_preview_rgb = None
        self.global_preview_signature = None
        self.global_preview_pending_signature = None
        self.global_preview_generation = getattr(self, "global_preview_generation", 0) + 1
        self.exact_preview_rgb = None
        self.exact_labeled_preview_rgb = None
        self.exact_preview_full_rgb = None
        self.exact_labeled_preview_full_rgb = None
        self.exact_preview_signature = None
        self.exact_preview_generation = getattr(self, "exact_preview_generation", 0) + 1
        self.exact_preview_pending_signature = None
        if getattr(self, "exact_preview_request_after_id", None) is not None:
            try:
                self.after_cancel(self.exact_preview_request_after_id)
            except tk.TclError:
                pass
            self.exact_preview_request_after_id = None
        self.exact_preview_status.set("精准预览：底图已变化，将自动更新")
        cache = getattr(self, "preview_cache", None)
        if cache is not None:
            with self.preview_cache_lock:
                cache.clear()
                self.base_preview_cache.clear()
                self.layer_preview_cache.clear()
                self.preview_cache_bytes = 0
                self.layer_preview_cache_bytes = 0
                self.full_cache_pinned_paths.clear()
                self.prefetch_generation += 1
                scheduler = getattr(self, "background_tasks", None)
                if scheduler is not None:
                    scheduler.cancel("neighbor_prefetch")
                    scheduler.cancel("global_preview_task")
                    scheduler.cancel("exact_preview_task")
                self.global_preview_loading_signature = None
                self.exact_preview_loading_signature = None
        if hasattr(self, "viewport_cache"):
            self.viewport_cache.clear()
            self.viewport_cache_bytes = 0
        if self.global_preview_request_after_id is not None:
            try:
                self.after_cancel(self.global_preview_request_after_id)
            except tk.TclError:
                pass
            self.global_preview_request_after_id = None
        if self.exact_preview_window is not None:
            try:
                self.exact_preview_window.destroy()
            except tk.TclError:
                pass
            self.exact_preview_window = None

    def _base_selection_changed(self) -> None:
        self._invalidate_base_dependent_state()
        self._schedule_autosave()
        source = Path(self.source_dir.get()).expanduser()
        if source.is_dir():
            self.scan_inputs(reload_current=True)
        else:
            self.status.set("已选择底图")

    def scan_inputs(self, reload_current: bool = True) -> bool:
        previous_current = self.current_path
        try:
            MeteorComposer._cancel_detection_tasks(self)
            self._clear_object_selection()
            source = Path(self.source_dir.get()).expanduser()
            base_text = self.base_dir.get().strip()
            base_input = Path(base_text).expanduser() if base_text else None
            combined = self.output_mode.get() == "combined"
            if not source.is_dir():
                raise ValueError("请选择有效的照片文件夹")
            output_text = self.output_dir.get().strip()
            if not output_text:
                output = source.parent / "MeteorStudio_Output"
                self.output_dir.set(str(output))
            else:
                output = Path(output_text).expanduser()
            selected = [path for path in self.selected_base_files if path.is_file()]
            selected_parents = {path.parent.resolve() for path in selected}
            use_selected = bool(selected) and (
                (len(selected) == 1 and base_input == selected[0])
                or (len(selected_parents) == 1 and base_input is not None
                    and base_input.resolve() == next(iter(selected_parents)))
                or base_text.startswith("已选择 ")
            )
            if combined:
                if base_input is None or not base_input.is_file():
                    raise ValueError("“拼合到同一张底图”模式必须选择一张干净底图照片")
                base_files = [base_input]
                self.selected_base_files = [base_input]
            elif use_selected:
                base_files = selected
            elif base_input is not None and base_input.is_dir():
                base_files = sorted(
                    path for path in base_input.iterdir()
                    if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".tif", ".tiff", ".png"}
                )
                self.selected_base_files = []
            elif base_input is not None and base_input.is_file():
                base_files = [base_input]
                self.selected_base_files = [base_input]
            else:
                raise ValueError("“分别输出”模式请选择一张/多张底图，或包含同名底图的文件夹")
            if not base_files:
                raise ValueError("没有找到可用的干净底图")
            if combined:
                bw, bh, depth, channels = image_info(base_files[0])
                if (base_files[0].suffix.lower() in TIFF_SUFFIXES
                        and depth == "uint16" and bw * bh * channels * 2 > 1_200_000_000):
                    raise ValueError(
                        f"底图为 {bw}×{bh}、16 位 {channels} 通道，请使用上方‘银拱合成…’的分块 16 位流程。"
                    )
            explicit_sources = (
                bool(getattr(self, 'explicit_source_paths', False))
                and getattr(self, 'explicit_source_root', '') == str(source)
            )
            if self.screening_source_paths and (
                all(Path(p).parent == source for p in self.screening_source_paths)
                or explicit_sources
            ):
                source_files = [Path(p) for p in self.screening_source_paths
                                if Path(p).is_file() and p not in self.removed_materials]
            else:
                if self.screening_source_paths:
                    self.screening_reviews = {}
                self.screening_source_paths = []
                discovered = sorted(
                    p for p in source.iterdir()
                    if p.is_file() and p.suffix.lower() in SOURCE_SUFFIXES
                    and str(p) not in self.removed_materials
                )
                by_stem = {}
                for path in discovered:
                    stem = path.stem.casefold()
                    previous = by_stem.get(stem)
                    if previous is None or (path.suffix.lower() in TIFF_SUFFIXES
                                            and previous.suffix.lower() not in TIFF_SUFFIXES):
                        by_stem[stem] = path
                source_files = sorted(by_stem.values())
            if not source_files:
                raise ValueError("原图文件夹中没有可用的 TIFF/RAW 文件")
            if not self.screening_source_paths and not self.screening_reviews:
                report_path = source / "screening_report.json"
                if report_path.is_file():
                    try:
                        report = json.loads(report_path.read_text(encoding="utf-8"))
                        for item in report.get("items", []):
                            copied = item.get("copied_to")
                            if copied and Path(copied).parent == source:
                                self.screening_reviews[str(Path(copied))] = {
                                    "decision": "accept",
                                    "decision_source": item.get("decision_source", "automatic"),
                                    "candidates": item.get("candidates", []),
                                    "analysis_width": item.get("analysis_width", 0),
                                    "analysis_height": item.get("analysis_height", 0),
                                }
                    except (OSError, ValueError, TypeError):
                        pass
            base_by_stem: dict[str, Path] = {}
            duplicates = set()
            for path in base_files:
                key = path.stem.casefold()
                if key in base_by_stem:
                    duplicates.add(path.stem)
                else:
                    base_by_stem[key] = path
            if duplicates:
                raise ValueError("干净底图文件夹存在同主文件名的重复 JPG/JPEG：" + "、".join(sorted(duplicates)[:8]))
            valid, adapted, missing = [], [], []
            pairs: dict[str, Path] = {}
            candidates = [
                (path, base_files[0] if combined else base_by_stem.get(path.stem.casefold()))
                for path in source_files
            ]
            missing.extend(path.name for path, base in candidates if base is None)
            candidates = [(path, base) for path, base in candidates if base is not None]
            # Metadata inspection is independent for every pair.  Use several
            # workers and avoid reopening a shared 500 MB base TIFF once per row.
            unique_paths = list(dict.fromkeys(
                [path for pair in candidates for path in pair if path is not None]
            ))
            infos = {}
            if unique_paths:
                info_workers = min(8, max(1, (os.cpu_count() or 4)), len(unique_paths))
                with ThreadPoolExecutor(max_workers=info_workers, thread_name_prefix="meteor-scan") as pool:
                    infos = dict(zip(unique_paths, pool.map(image_info, unique_paths)))
            for path, base in candidates:
                if base is None:
                    continue
                sw, sh, _sdepth, _schannels = infos[path]
                bw, bh, _bdepth, _bchannels = infos[base]
                valid.append(path)
                pairs[str(path)] = base
                if (sw, sh) != (bw, bh):
                    adapted.append(f"{path.name}: {sw}×{sh} → 底图画布 {bw}×{bh}")
            self.files = valid
            self.pairs = pairs
            if self.screening_source_paths:
                self.pending_screening_summary.set(
                    f"已带入 {len(self.screening_source_paths)} 张（含自动保留），扫描配对 {len(valid)} 张。"
                )
            else:
                self.pending_screening_summary.set("")
                self.pending_summary_slot.grid_remove()
            if not self.screening_source_paths:
                MeteorComposer._discover_alignment_sources(self, source, valid)
            MeteorComposer._restrict_project_to_active_keys(self, pairs)
            for path in valid:
                if path.suffix.lower() in RAW_SUFFIXES:
                    key = str(path)
                    self.original_sources[key] = path
                    self.alignment_statuses[key] = "原始状态/未对齐"
                    self.use_original_sources.add(key)
            if self.screening_reviews:
                from meteor_screening import confirmed_track_item
                for path in valid:
                    review = self.screening_reviews.get(str(path), {})
                    if not review:
                        continue
                    track_item = confirmed_track_item(
                        path, path.name, {**review, "path": str(path)},
                    )
                    if track_item:
                        self._import_alignment_tracks(
                            str(path), path, track_item["tracks"], "original"
                            if path.suffix.lower() in RAW_SUFFIXES else "aligned",
                        )
            self.pairing_signature = self._base_selection_signature()
            self._update_blend_preview_label()
            if hasattr(self, "material_list"):
                self.material_list.reset()
            self.tree.delete(*self.tree.get_children())
            for index, path in enumerate(valid):
                count = len(self.strokes.get(str(path), []))
                prefix = "[原始状态] " if str(path) in self.use_original_sources else ""
                self.tree.insert("", "end", iid=str(index), text=prefix + path.name, values=(count or "—",))
            if hasattr(self, "material_list"):
                self.material_list.refresh()
            base_label = "单张共享底图" if combined else f"同名底图 {len(base_files)} 张"
            message = f"素材 {len(source_files)} 张，{base_label}；成功配对 {len(valid)} 对"
            if missing:
                message += f"；缺少同名 JPG {len(missing)} 张"
            if adapted:
                message += f"；尺寸不同 {len(adapted)} 张，已按比例居中适配"
            self.status.set(message)
            if valid:
                self._set_paths_panel_visible(False)
                if (
                    combined and getattr(self, "view_mode", None) is not None
                    and self.view_mode.get() in {"blend", "labeled"}
                ):
                    self.after_idle(self._request_shared_base_preview)
            if previous_current in valid:
                selected_index = valid.index(previous_current)
                MeteorComposer._select_tree_item(self, str(selected_index), load=reload_current)
            elif previous_current is not None:
                self.current_path = None
                self.preview_source = None
                self.preview_base = None
            elif valid:
                # Always establish a concrete current image.  Combined preview
                # can start from the shared base immediately, while selecting
                # the first row also enables the full-resolution exact worker
                # and prevents the initial black canvas.
                MeteorComposer._select_tree_item(self, "0", load=reload_current)
            if hasattr(self, "_schedule_autosave"):
                self._schedule_autosave()
            return True
        except Exception as exc:
            self.pairs = {}
            self.pairing_signature = None
            show_copyable_error(APP_NAME, str(exc), parent=self)
            return False

    def _restrict_project_to_active_keys(self, keys: Iterable[str]) -> None:
        """Make one project contain state for one concrete source batch only."""
        active = {str(key) for key in keys}
        for name in (
            "strokes", "candidates", "candidate_thresholds", "image_adjustments",
            "original_sources", "alignment_statuses", "material_color_tags", "edit_history", "edit_redo",
            "shift_anchors",
        ):
            values = getattr(self, name, {})
            setattr(self, name, {key: value for key, value in values.items() if key in active})
        self.use_original_sources.intersection_update(active)
        selected = getattr(self, "selected_object", None)
        if selected is not None and selected[0] not in active:
            self._clear_object_selection()

    def filtered_keys(self) -> list[str]:
        """Stable list/navigation and batch-target API; export never calls this."""
        if hasattr(self, "material_list"):
            return self.material_list.filtered_keys()
        return [str(path) for path in self.files]

    def filtered_meteor_references(self, keys: Iterable[str] | None = None) -> list[tuple[str, int]]:
        """Snapshot logical meteors in the visible materials, once per group."""
        wanted = set(self.filtered_keys() if keys is None else keys)
        result: list[tuple[str, int]] = []
        seen: set[tuple[str, str | int]] = set()
        for key in (str(path) for path in self.files):
            if key not in wanted:
                continue
            for index, stroke in enumerate(self.strokes.get(key, [])):
                if stroke.erase or not stroke.points:
                    continue
                identity = (key, stroke.group_id or index)
                if identity not in seen:
                    seen.add(identity); result.append((key, index))
        return result

    def set_material_color_tag(self, key: str, color: str) -> None:
        allowed = {"none", "red", "orange", "yellow", "green", "blue", "purple"}
        if key not in {str(path) for path in self.files} or color not in allowed:
            return
        if color == "none":
            self.material_color_tags.pop(key, None)
        else:
            self.material_color_tags[key] = color
        if hasattr(self, "material_list"):
            self.material_list.refresh(key)
        self._schedule_autosave()
        self.status.set("已更新照片颜色标签")

    def _rebuild_material_tree(self, select_key: str | None = None) -> None:
        self.tree.delete(*self.tree.get_children())
        for index, path in enumerate(self.files):
            self.tree.insert("", "end", iid=str(index), text=path.name)
        if hasattr(self, "material_list"):
            self.material_list.refresh()
        if select_key is not None and select_key in {str(path) for path in self.files}:
            self._select_tree_item(str(self.files.index(Path(select_key))), load=True)
        else:
            self._refresh_canvas_navigation(ensure_visible=bool(self.files))

    def _material_removal_snapshot(self, key: str) -> dict:
        path = Path(key)
        fields = (
            "strokes", "candidates", "candidate_thresholds", "image_adjustments",
            "original_sources", "alignment_statuses", "material_color_tags", "edit_history", "edit_redo",
        )
        snapshot = {"key": key, "path": path, "index": self.files.index(path), "pair": self.pairs.get(key),
                    "used_original": key in self.use_original_sources, "fields": {}}
        for field in fields:
            values = getattr(self, field)
            if key in values:
                value = values[key]
                snapshot["fields"][field] = (
                    self._clone_strokes(value) if field in {"strokes", "candidates"} else value
                )
        return snapshot

    def _apply_material_removal(self, snapshot: dict, removed: bool) -> None:
        key, path = snapshot["key"], Path(snapshot["path"])
        if removed:
            self.files = [item for item in self.files if str(item) != key]
            self.pairs.pop(key, None)
            self.use_original_sources.discard(key)
            for field in snapshot["fields"]:
                getattr(self, field).pop(key, None)
            self.removed_materials.add(key)
            if self.current_path is not None and str(self.current_path) == key:
                self.current_path = None
                self.preview_source = self.preview_base = self.preview_rgb = None
        else:
            if path not in self.files:
                self.files.insert(min(int(snapshot["index"]), len(self.files)), path)
            if snapshot.get("pair") is not None:
                self.pairs[key] = snapshot["pair"]
            for field, value in snapshot["fields"].items():
                getattr(self, field)[key] = self._clone_strokes(value) if field in {"strokes", "candidates"} else value
            if snapshot.get("used_original"):
                self.use_original_sources.add(key)
            self.removed_materials.discard(key)
        self.pairing_signature = self._base_selection_signature() if self.files else None

    def remove_material_from_project(self, key: str | None = None) -> bool:
        if key is None:
            selection = self.tree.selection()
            if not selection:
                return False
            try:
                key = str(self.files[int(selection[0])])
            except (IndexError, ValueError):
                return False
        if key not in {str(path) for path in self.files}:
            return False
        snapshot = self._material_removal_snapshot(key)
        remaining = [str(path) for path in self.files if str(path) != key]
        select_key = min(remaining, key=lambda item: abs(self.files.index(Path(item)) - snapshot["index"])) if remaining else None
        self._clear_object_selection()
        self._apply_material_removal(snapshot, removed=True)
        self.project_remove_undo.append(snapshot)
        self.project_remove_redo.clear()
        self._rebuild_material_tree(select_key)
        self.status.set("已从当前项目移除素材（Delete）；原始文件未修改，可撤销")
        self._schedule_autosave()
        return True

    def _undo_project_material_removal(self) -> bool:
        if not self.project_remove_undo:
            return False
        snapshot = self.project_remove_undo.pop()
        self._apply_material_removal(snapshot, removed=False)
        self.project_remove_redo.append(snapshot)
        self._rebuild_material_tree(snapshot["key"])
        self.status.set("已恢复项目素材（Ctrl/Command+Z）；原始文件未修改")
        self._schedule_autosave()
        return True

    def _redo_project_material_removal(self) -> bool:
        if not self.project_remove_redo:
            return False
        snapshot = self.project_remove_redo.pop()
        self._apply_material_removal(snapshot, removed=True)
        self.project_remove_undo.append(snapshot)
        self._rebuild_material_tree()
        self.status.set("已再次从当前项目移除素材（Ctrl/Command+Y）")
        self._schedule_autosave()
        return True

    def _discover_alignment_sources(self, source_dir: Path, valid: list[Path]) -> None:
        """Recover original-image links when an aligned folder is opened directly."""
        manifest_path = source_dir.parent / "alignment_manifest.json"
        if not manifest_path.is_file():
            return
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            by_output = {
                str(Path(item["output_layer"]).resolve()): item
                for item in data.get("items", []) if item.get("output_layer") and item.get("source")
            }
            active_keys = {str(path) for path in valid}
            # Keep mappings belonging to other saved projects, but refresh every
            # entry in the currently scanned folder from its own manifest.
            for path in valid:
                item = by_output.get(str(path.resolve()))
                if item is None:
                    continue
                original = Path(item["source"])
                if original.is_file() and original.resolve() != path.resolve():
                    self.original_sources[str(path)] = original
                    self.alignment_statuses[str(path)] = str(item.get("status", ""))
                source_mode = (
                    "original" if alignment_status_requires_original(item.get("status", ""))
                    or path.resolve() == original.resolve() else "aligned"
                )
                tracks = (
                    item.get("confirmed_tracks", [])
                    if source_mode == "original"
                    else item.get("aligned_tracks") or item.get("confirmed_tracks") or []
                )
                self._import_alignment_tracks(str(path), path, tracks, source_mode)
            self.use_original_sources.intersection_update(
                set(self.original_sources) | (set(self.use_original_sources) - active_keys)
            )
            self._normalize_unaligned_source_modes()
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            # A hand-edited/older manifest must never prevent ordinary scanning.
            return

    def _import_alignment_tracks(
        self, key: str, image_path: Path, tracks: list[dict], source_mode: str,
    ) -> int:
        if not tracks:
            return 0
        try:
            width, height, _depth, _channels = image_info(image_path)
        except (OSError, ValueError, RuntimeError):
            return 0
        incoming = alignment_tracks_to_strokes(tracks, width, height, source_mode)
        existing = self.strokes.setdefault(key, [])
        added = 0
        for stroke in incoming:
            if any(
                item.points == stroke.points
                and normalized_source_mode(item) == normalized_source_mode(stroke)
                for item in existing if not item.erase
            ):
                continue
            existing.append(stroke)
            added += 1
        return added

    def _tree_selection_changed(self, _event=None) -> None:
        """Load a row after a short debounce so held arrow keys stay responsive."""
        selection = self.tree.selection()
        if (
            time.monotonic() < self.tree_selection_suppress_until
            and selection == (self.tree_selection_suppress_iid,)
        ):
            # Ignore only the virtual event from our own selection_set. A
            # different row chosen by the user during this window is real.
            return
        if self.preview_selection_after_id is not None:
            try:
                self.after_cancel(self.preview_selection_after_id)
            except tk.TclError:
                pass
            self.preview_selection_after_id = None
        # Clicking below the last TIFF row can emit TreeviewSelect with an
        # empty selection on some Tk/Windows builds. It is not a navigation
        # request and must not enqueue any preview or viewport work.
        if not selection:
            self._refresh_canvas_navigation()
            return
        if self.view_mode.get() == "blend" and self.preview_rgb is not None:
            self._refresh_blend_mask_overlay()
            self._redraw_canvas_only()
        keep_tree_row_in_navigation_runway(self.tree, selection[0])
        self._refresh_canvas_navigation()
        self.preview_selection_after_id = self.after(55, self.load_selected)

    def _select_tree_item(
        self, iid: str, load: bool, focus: bool = False,
        visible_keys: list[str] | None = None,
    ) -> None:
        """Select from program code without also handling its virtual event."""
        if self.preview_selection_after_id is not None:
            try:
                self.after_cancel(self.preview_selection_after_id)
            except tk.TclError:
                pass
            self.preview_selection_after_id = None
        self.tree_selection_suppress_until = time.monotonic() + 0.2
        self.tree_selection_suppress_iid = iid
        self.tree.selection_set(iid)
        if focus:
            self.tree.focus(iid)
        keep_tree_row_in_navigation_runway(self.tree, iid)
        self._refresh_canvas_navigation(visible_keys=visible_keys)
        if load:
            if visible_keys is None:
                self.load_selected()
            else:
                self.load_selected(visible_keys=visible_keys)

    def _tree_pointer_press(self, event) -> str | None:
        row = self.tree.identify_row(int(event.y))
        region = self.tree.identify_region(int(event.x), int(event.y))
        self.tree_blank_pointer_active = not row and region not in {"heading", "separator"}
        if self.tree_blank_pointer_active:
            # Stop the platform Treeview class binding before it clears the
            # current row/focus and emits delayed selection/configure events.
            return "break"
        return None

    def _tree_pointer_release(self, _event=None) -> str | None:
        if not self.tree_blank_pointer_active:
            return None
        self.tree_blank_pointer_active = False
        return "break"

    def load_selected(
        self, *, error_kind: str = "error", visible_keys: list[str] | None = None,
    ) -> None:
        self.preview_selection_after_id = None
        self.pending_batch_source = None
        selection = self.tree.selection()
        if not selection:
            return
        index = int(selection[0])
        if not (0 <= index < len(self.files)):
            return
        path = self.files[index]
        self._refresh_canvas_navigation(visible_keys=visible_keys)
        if path != self.current_path:
            # A different photo now owns the next preview. Do not let its
            # predecessor queue more speculative neighbor TIFF reads while
            # the selected source/base are being loaded. Already-running
            # decodes remain shareable through the per-file cache flight.
            self.prefetch_generation += 1
            scheduler = getattr(self, "background_tasks", None)
            if scheduler is not None:
                scheduler.cancel("neighbor_prefetch")
            self._canvas_pan_end_event()
            self.space_pan_held = False
            self._finish_size_drag()
            self.shift_anchors.clear()
        image_path = self._effective_source_path(path)
        self.full_cache_pinned_paths = {
            str(path), str(image_path), str(self.original_sources.get(str(path), path)),
            str(self.pairs[str(path)]),
        }
        mode = "查看原始图" if self._current_source_mode(path) == "original" else "查看自动对齐图"
        self.preview_request_id += 1
        request_id = self.preview_request_id
        self.status.set(f"正在加载 {path.name}（{mode}）…")
        self._run_worker(
            self._load_preview_worker, path, image_path, path,
            self.original_sources.get(str(path), path), self.pairs[str(path)],
            self.pairing_signature, request_id,
            error_kind=(f"source_switch_error:{request_id}" if error_kind == "source_switch_error" else error_kind),
        )

    def _effective_source_path(self, path: Path) -> Path:
        key = str(path)
        if self._alignment_requires_original(key) or key in self.use_original_sources:
            return self.original_sources.get(key, path)
        return path

    def _current_source_mode(self, path: Path | None = None) -> str:
        target = path or self.current_path
        return "original" if target is not None and (
            self._alignment_requires_original(str(target))
            or str(target) in self.use_original_sources
        ) else "aligned"

    def _alignment_requires_original(self, key: str) -> bool:
        return alignment_status_requires_original(self.alignment_statuses.get(key, ""))

    def _normalize_unaligned_source_modes(self) -> None:
        """Migrate copied-raw alignment results in memory; originals stay untouched."""
        migrated_automatic = 0
        for key in set(self.strokes) | set(self.candidates) | set(self.alignment_statuses):
            if not self._alignment_requires_original(key):
                continue
            if key in self.original_sources:
                self.use_original_sources.add(key)
            for collection in (self.strokes, self.candidates):
                for stroke in collection.get(key, []):
                    # Eraser records are ordered mask operations, not a source
                    # layer.  An already-raw object must not be reset on every
                    # restore either.
                    if stroke.erase or normalized_source_mode(stroke) == "original":
                        continue
                    stroke.source_mode = "original"
                    if stroke.auto_score is None:
                        continue
                    # The old automatic analysis was measured against a layer
                    # incorrectly treated as aligned.  Keep user overrides and
                    # geometry, while replacing only derived source settings.
                    stroke.auto_strength = "标准"
                    stroke.auto_black_point = 0.75
                    stroke.auto_cleanup = 45.0
                    stroke.auto_brightness = 100.0
                    stroke.star_removal = 0.0
                    if not stroke.feather_manual:
                        stroke.auto_feather = automatic_feather_target(stroke)
                    migrated_automatic += 1
        if migrated_automatic:
            self.unaligned_migrated_auto_count = (
                int(getattr(self, "unaligned_migrated_auto_count", 0)) + migrated_automatic
            )

    def switch_photo_source(self, iid: str) -> None:
        """Switch one photo and every committed mask through its list action cell."""
        try:
            path = self.files[int(iid)]
        except (IndexError, ValueError):
            return
        key = str(path)
        if self._alignment_requires_original(key):
            self.status.set("这张图尚未对齐；流星会使用原始状态素材")
            return
        original = self.original_sources.get(key)
        if original is None or not original.is_file():
            self.status.set("这张照片没有可切换的独立原始图")
            return
        if self.pending_batch_source is not None:
            if self.pending_batch_source[1] == key:
                self.status.set(f"正在加载 {path.name} 的两种图像来源…")
                return
        target = "aligned" if key in self.use_original_sources else "original"
        if self.preview_selection_after_id is not None:
            self.after_cancel(self.preview_selection_after_id)
            self.preview_selection_after_id = None
        self._select_tree_item(iid, load=False)
        # The existing preview worker decodes both versions and the base. Do not
        # alter composition state until those pixels arrive for this exact row.
        self.load_selected(error_kind="source_switch_error")
        self.pending_batch_source = (self.preview_request_id, key, target)
        self.material_list.refresh(key)
        self.status.set(f"正在加载 {path.name} 的两种图像来源…")

    def _apply_photo_source_change(self, key: str, mode: str) -> bool:
        """Commit view and all ordered strokes as one undoable local edit."""
        old_view = key in self.use_original_sources
        new_view = mode == "original"
        values = self.strokes.get(key, [])
        before = self._clone_strokes(values)
        after = [replace(item, points=item.points.copy(), source_mode=mode) for item in values]
        if old_view == new_view and before == after:
            return False
        self.shift_anchors.pop(key, None)
        self._restore_photo_source_view(key, new_view)
        # History snapshots must not share the mutable live list: undo edits it
        # in place and otherwise corrupts the redo payload for mixed sources.
        self.strokes[key] = self._clone_strokes(after)
        action = ("batch_source", 0, (before, after, old_view, new_view))
        self._record_edit(key, action)
        self._commit_history_action_locally(key, action, undo=False)
        self._update_tree_status_for_key(key)
        if self.selected_object is not None and self.selected_object[0] == key:
            self._load_selected_object_adjustments()
        return True

    def _restore_photo_source_view(self, key: str, original: bool) -> None:
        if original:
            self.use_original_sources.add(key)
        else:
            self.use_original_sources.discard(key)
        if self.current_path is not None and str(self.current_path) == key:
            preview = self.preview_original_source if original else self.preview_aligned_source
            if preview is not None:
                self.preview_source = preview
            self._update_source_state_ui(self.current_path)

    def toggle_original_state(self) -> None:
        selection = self.tree.selection()
        if not selection:
            messagebox.showwarning(APP_NAME, "请先选择一张图片")
            return
        index = int(selection[0])
        path = self.files[index]
        key = str(path)
        if self._alignment_requires_original(key):
            self.status.set("这张图尚未对齐；流星会保持使用原始状态素材")
            return
        if key not in self.original_sources:
            self.status.set("这张图目前就是原始状态，没有可切换的对齐版")
            return
        self.shift_anchors.pop(key, None)
        if key in self.use_original_sources:
            self.use_original_sources.remove(key)
            mode = "自动对齐图"
        else:
            self.use_original_sources.add(key)
            mode = "原始图"
        status = self.alignment_statuses.get(key, "")
        review = "[需复查] " if "需复查" in status else ""
        self.tree.item(str(index), text=f"[查看{mode}] {review}{path.name}")
        self._schedule_autosave()
        self.load_selected()

    def _set_current_source_state(self, mode: str) -> None:
        selection = self.tree.selection()
        if not selection:
            return
        path = self.files[int(selection[0])]
        key = str(path)
        if mode == "aligned" and self._alignment_requires_original(key):
            self.status.set("这张图尚未对齐，不能把原始状态当作对齐图")
            return
        if (key in self.use_original_sources) == (mode == "original"):
            return
        self.shift_anchors.pop(key, None)
        if mode == "original":
            original = self.original_sources.get(key)
            if original is None or not original.is_file():
                self.status.set("未找到这张对齐图对应的原始状态图")
                return
            self.use_original_sources.add(key)
        else:
            self.use_original_sources.discard(key)
        self._schedule_autosave()
        self.load_selected()
        self._update_source_state_ui(path)

    def _update_source_state_ui(self, path: Path | None) -> None:
        if path is None:
            return
        key = str(path)
        original_available = key in self.original_sources and self.original_sources[key].is_file()
        forced_original = self._alignment_requires_original(key)
        original_active = forced_original or (key in self.use_original_sources and original_available)
        self.source_state_label.set(
            "当前素材：原始状态图（未对齐）" if original_active else "当前素材：自动对齐图"
        )
        if hasattr(self, "material_list"):
            self.material_list.refresh(key)
        if hasattr(self, "original_source_button"):
            self.original_source_button.configure(state="normal" if original_available else "disabled")
            self.aligned_source_button.configure(state="disabled" if forced_original else "normal")

    def _current_adjustment_values(self) -> dict:
        return {
            "match_exposure": bool(self.match_exposure.get()),
            "curve_enabled": bool(self.curve_enabled.get()),
            "curve_shadows": int(self.curve_shadows.get()),
            "curve_highlights": int(self.curve_highlights.get()),
            "preserve_brightness": bool(self.default_preserve_brightness.get()),
            "meteor_brightness": int(self.meteor_brightness.get()),
            "background_cleanup": int(self.default_background_cleanup.get()),
        }

    def _brightness_default_changed(self, *_args) -> None:
        if self.loading_adjustments:
            return
        preserve = bool(self.default_preserve_brightness.get())
        brightness = int(round(self.default_meteor_brightness.get()))
        if (
            self.adjustment_defaults.get("preserve_brightness") == preserve
            and self.adjustment_defaults.get("meteor_brightness") == brightness
        ):
            return
        self.adjustment_defaults["preserve_brightness"] = preserve
        self.adjustment_defaults["meteor_brightness"] = brightness
        if self.current_path:
            self._load_image_adjustments(str(self.current_path))
        self._load_selected_object_adjustments()
        self._invalidate_global_preview()
        self._schedule_autosave()
        self._render_preview()
        self.status.set(
            f"全局流星亮部保持已{'开启' if self.default_preserve_brightness.get() else '关闭'}；"
            f"默认亮度 {self.default_meteor_brightness.get()}%"
        )

    def _background_cleanup_default_changed(self, *_args) -> None:
        if self.loading_adjustments:
            return
        cleanup = int(round(self.default_background_cleanup.get()))
        if self.adjustment_defaults.get("background_cleanup") == cleanup:
            return
        self.adjustment_defaults["background_cleanup"] = cleanup
        self._load_selected_object_adjustments()
        self._invalidate_global_preview()
        self._schedule_autosave()
        self._render_preview()
        self.status.set(f"全局背景净化强度：{self.default_background_cleanup.get()}")

    def _auto_optimize_changed(self, *_args) -> None:
        if self.loading_adjustments:
            return
        enabled = bool(self.auto_optimize.get())
        self.adjustment_defaults["auto_optimize"] = enabled
        self._load_selected_object_adjustments()
        self._invalidate_global_preview()
        self._schedule_autosave()
        self._render_preview()
        self.status.set(f"逐流星自动融合优化已{'启用' if enabled else '关闭'}")

    def _auto_optimize_references(self, references: list[tuple[str, int]]) -> None:
        tasks = []
        seen: set[tuple[str, str | int]] = set()
        for key, index in references:
            values = self.strokes.get(key, [])
            if 0 <= index < len(values) and not values[index].erase and values[index].points:
                group_key = (key, values[index].group_id or index)
                if group_key in seen:
                    continue
                seen.add(group_key)
                members = self._group_member_indices((key, index))
                tasks.append((key, index, [(i, replace(values[i], points=values[i].points.copy()))
                                           for i in members]))
        if not tasks:
            messagebox.showwarning(APP_NAME, "没有可自动优化的流星")
            return
        self.auto_optimize.set(True)
        self.adjustment_defaults["auto_optimize"] = True
        strength = self.auto_optimize_strength.get()
        self.progress["value"] = 0
        self.status.set(f"正在按原始分辨率逐颗分析融合参数（{strength}）…")
        self._run_worker(self._auto_optimize_worker, tasks, strength)

    def auto_optimize_selected(self) -> None:
        if self.selected_object is None or self._selected_stroke() is None:
            messagebox.showwarning(APP_NAME, "请先在最终融合或来源标注视图中选中一颗流星")
            return
        self._auto_optimize_references([self.selected_object])

    def auto_optimize_all(self) -> None:
        references = [
            (key, index)
            for key, values in self.strokes.items()
            for index, stroke in enumerate(values)
            if key in self.pairs and not stroke.erase and stroke.points
        ]
        self._auto_optimize_references(references)

    def auto_optimize_filtered(self) -> None:
        references = self.filtered_meteor_references()
        if not references:
            self.status.set("当前筛选没有可重新分析的流星")
            return
        self._auto_optimize_references(references)

    def _begin_batch_adjustment_gesture(self, field: str) -> None:
        """Freeze the logical meteor list before a batch slider begins moving."""
        if self.loading_adjustments:
            return
        # A multitouch/touchpad transition can begin the other slider without
        # sending a release first.  Its old snapshot must not leak across
        # fields.
        self.batch_adjustment_gesture_field = field
        self.batch_adjustment_gesture_refs = list(self.filtered_meteor_references())

    def _end_batch_adjustment_gesture(self, field: str) -> None:
        """End a slider transaction; the next gesture captures filters anew."""
        if self.batch_adjustment_gesture_field == field:
            self.batch_adjustment_gesture_field = None
            self.batch_adjustment_gesture_refs = []

    def _batch_adjustment_references(self, field: str) -> list[tuple[str, int]]:
        """Return this gesture's stable targets, or a one-shot filter snapshot."""
        if self.batch_adjustment_gesture_field == field:
            return list(self.batch_adjustment_gesture_refs)
        # Keyboard/programmatic adjustment has no drag lifetime.  It is still
        # a single atomic operation, so take exactly one snapshot and do not
        # retain it for the next operation.
        return list(self.filtered_meteor_references())

    def _record_batch_adjustment(self, states: dict[str, dict[str, list[Stroke]]], field: str) -> None:
        if not states:
            return
        anchor = self.last_edit_key or (str(self.current_path) if self.current_path else next(iter(states)))
        payload = {"states": states, "field": field}
        history = self.edit_history.get(anchor, [])
        if (self.batch_adjustment_gesture_field == field and history
                and not self.edit_redo.get(anchor) and history[-1][0] == "batch_adjust"
                and history[-1][2].get("field") == field):
            prior = history[-1][2]["states"]
            merged = {key: dict(value) for key, value in prior.items()}
            for key, state in states.items():
                if key in merged:
                    merged[key]["after_strokes"] = state["after_strokes"]
                else:
                    merged[key] = state
            history[-1] = ("batch_adjust", 0, {"states": merged, "field": field})
            self.last_edit_key = anchor
            self._refresh_history_ui(anchor)
            self._schedule_autosave()
        else:
            self._record_edit(anchor, ("batch_adjust", 0, payload))
        for key in states:
            if key != anchor:
                self.edit_redo.pop(key, None)
            self._update_tree_status_for_key(key)
        self._cancel_deferred_full_preview_work()
        self._commit_batch_adjustment_rois(states)
        self._schedule_autosave()

    def _commit_batch_adjustment_rois(self, states: dict[str, dict[str, list[Stroke]]]) -> None:
        """Replay only changed logical meteors on the currently visible canvas.

        Other photo layers are intentionally left as dirty cached state: the
        export set is unchanged and no global/exact worker is allowed here.
        """
        if self.current_path is None:
            return
        key = str(self.current_path)
        state = states.get(key)
        if state is None:
            return
        before, after = state["before_strokes"], state["after_strokes"]
        handled: set[str | int] = set()
        for index, old in enumerate(before):
            if old.erase or not old.points or index >= len(after) or old == after[index]:
                continue
            identity = old.group_id or index
            if identity in handled:
                continue
            handled.add(identity)
            members = [i for i, item in enumerate(before) if (item.group_id or i) == identity]
            old_items = [before[i] for i in members if not before[i].erase]
            new_items = [after[i] for i in members if not after[i].erase]
            image = self._incremental_recomposed_object_image(
                (key, index), old, include_selected=True,
                before_strokes=old_items, after_strokes=new_items,
                changed_pixels_only=True,
            )
            if image is not None:
                self._commit_incremental_global_preview(
                    image, validate=False, realtime=True, dirty_box=self.last_incremental_box,
                )

    def _batch_adjustment_changed(self, field: str) -> None:
        """Apply one explicit field to a frozen current-filter meteor set."""
        if self.loading_adjustments:
            return
        value = float(self.batch_brightness.get() if field == "brightness_override" else self.batch_cleanup.get())
        states: dict[str, dict[str, list[Stroke]]] = {}
        references = self._batch_adjustment_references(field)
        for key, index in references:
            values = self.strokes.get(key, [])
            if not (0 <= index < len(values)):
                continue
            members = self._group_member_indices((key, index))
            if key not in states:
                states[key] = {"before_strokes": self._clone_strokes(values)}
            for member_index in members:
                member = values[member_index]
                if not member.erase:
                    setattr(member, field, value)
        for key, state in tuple(states.items()):
            state["after_strokes"] = self._clone_strokes(self.strokes[key])
            if state["before_strokes"] == state["after_strokes"]:
                states.pop(key)
        self._record_batch_adjustment(states, field)
        if states:
            count = len({(key, self.strokes[key][index].group_id or index)
                         for key, index in references
                         if key in states and 0 <= index < len(self.strokes.get(key, []))})
            self.status.set(f"批量调整已写入 {count} 颗流星；不改变全局默认")

    def restore_filtered_auto(self) -> None:
        states: dict[str, dict[str, list[Stroke]]] = {}
        fields = ("brightness_override", "background_cleanup_override")
        # Restore is one button operation: snapshot once before it starts so
        # callbacks/redraws cannot observe a changing filter result.
        references = list(self.filtered_meteor_references())
        for key, index in references:
            values = self.strokes.get(key, [])
            if key not in states:
                states[key] = {"before_strokes": self._clone_strokes(values)}
            for member_index in self._group_member_indices((key, index)):
                member = values[member_index]
                if not member.erase:
                    for field in fields:
                        setattr(member, field, None)
        for key, state in tuple(states.items()):
            state["after_strokes"] = self._clone_strokes(self.strokes[key])
            if state["before_strokes"] == state["after_strokes"]:
                states.pop(key)
        self._record_batch_adjustment(states, "restore_auto")
        if states:
            self.status.set("当前筛选流星已恢复亮度和净化自动值")

    @staticmethod
    def _is_remeasurable_automatic_mask(stroke: Stroke) -> bool:
        """Only automatic, untouched candidate masks may be geometrically reset."""
        return bool(
            stroke.auto_score is not None
            and not stroke.erase
            and not stroke.locked
            and not stroke.feather_manual
            and stroke.group_id is None
            and not stroke_is_transformed(stroke)
            and len(stroke.points) >= 2
        )

    def remeasure_automatic_masks(self) -> None:
        """Re-read existing automatic candidates without detecting or re-adding any."""
        tasks: list[tuple[str, int, Stroke]] = []
        for key, values in self.strokes.items():
            if key not in self.pairs:
                continue
            for index, stroke in enumerate(values):
                if self._is_remeasurable_automatic_mask(stroke):
                    tasks.append((key, index, replace(stroke, points=stroke.points.copy())))
        if not tasks:
            self.status.set("没有可重新测量的未锁定自动蒙版")
            return
        self.remeasure_masks_button.configure(state="disabled")
        self.progress["value"] = 0
        self.status.set(f"正在按现有流星位置重新测量 {len(tasks)} 个自动蒙版…")
        self._run_worker(
            self._remeasure_automatic_masks_worker, tasks,
            error_kind="mask_remeasure_failed",
        )

    def _remeasure_automatic_masks_worker(
        self, tasks: list[tuple[str, int, Stroke]],
    ):
        """Measure only supplied snapshots; never read candidates or create strokes."""
        by_key: dict[str, list[tuple[int, Stroke]]] = {}
        for key, index, snapshot in tasks:
            by_key.setdefault(key, []).append((index, snapshot))
        results: list[tuple[str, int, Stroke, list[tuple[float, float, float, float, bool]], int, int]] = []
        completed = 0
        total = len(tasks)
        for key, entries in by_key.items():
            source_path = Path(key)
            base_path = self.pairs.get(key)
            if base_path is None:
                continue
            # Re-measurement is an explicit user action.  Work from the
            # already-cached original pixels so centreline corrections are not
            # quantised to the 1600px display preview; refine_auto_trail_support
            # itself samples only a narrow ROI.
            base_preview = self._cached_full_image(base_path, False)
            base_scale = 1.0
            source_cache: dict[str, np.ndarray] = {}
            for index, snapshot in entries:
                mode = normalized_source_mode(snapshot)
                if mode not in source_cache:
                    actual_source = self.original_sources.get(key, source_path) if mode == "original" else source_path
                    source_preview = self._cached_full_image(actual_source, False)
                    if source_preview.shape != base_preview.shape:
                        source_preview = place_source_on_canvas(
                            source_preview, base_preview.shape[0], base_preview.shape[1]
                        )
                    source_cache[mode] = source_preview
                source_preview = source_cache[mode]
                height, width = source_preview.shape[:2]
                points = transformed_stroke_points(snapshot, width, height)
                if len(points) < 2:
                    continue
                # transformed_stroke_points deliberately returns normalized
                # coordinates.  The old remeasure path accidentally treated
                # them as preview pixels, measuring around (0, 0) regardless
                # of the selected meteor.
                start = (
                    int(round(points[0][0] * max(1, width - 1))),
                    int(round(points[0][1] * max(1, height - 1))),
                )
                end = (
                    int(round(points[-1][0] * max(1, width - 1))),
                    int(round(points[-1][1] * max(1, height - 1))),
                )
                profile, measured_width, measured_feather = refine_auto_trail_support(
                    source_preview, base_preview, start, end, base_scale,
                )
                results.append((key, index, snapshot, profile, measured_width, measured_feather))
                completed += 1
                self.work_queue.put((
                    "progress", completed / max(1, total) * 95,
                    f"重算自动蒙版宽度 {completed}/{total}：{source_path.name}",
                ))
        return "masks_remeasured", results, total

    def _auto_optimize_worker(
        self, tasks: list[tuple[str, int, list[tuple[int, Stroke]]]], strength: str,
    ):
        results = []
        grouped: dict[str, list[tuple[int, list[tuple[int, Stroke]]]]] = {}
        for key, index, snapshot in tasks:
            grouped.setdefault(key, []).append((index, snapshot))
        completed = 0
        for key, entries in grouped.items():
            source_path = Path(key)
            base_path = self.pairs.get(key)
            if base_path is None:
                continue
            base = self._cached_full_image(base_path, True)
            source_cache: dict[str, np.ndarray] = {}
            for index, expected_members in entries:
                values = self.strokes.get(key, [])
                if not (0 <= index < len(values)):
                    continue
                snapshot = next(item for member_index, item in expected_members
                                if member_index == index)
                mode = normalized_source_mode(snapshot)
                if mode not in source_cache:
                    selected_path = (
                        self.original_sources.get(key, source_path)
                        if mode == "original" else source_path
                    )
                    source_cache[mode] = self._cached_full_image(selected_path, True)
                source = source_cache[mode]
                if source.shape[:2] != base.shape[:2]:
                    source = place_source_on_canvas(source, base.shape[0], base.shape[1])
                parameters = analyze_meteor_blend_parameters(
                    source, base, snapshot, strength,
                    [item for _, item in expected_members],
                )
                results.append((key, index, expected_members, parameters))
                completed += 1
                self.work_queue.put((
                    "progress", completed / max(1, len(tasks)) * 95,
                    f"逐流星融合分析 {completed}/{len(tasks)}：{source_path.name}",
                ))
        return "blend_optimized", results, strength, len(tasks)

    def restore_selected_auto(self) -> None:
        stroke = self._selected_stroke()
        if stroke is None:
            return
        needs_analysis = stroke.auto_black_point is None
        if self.selected_object is not None and len(self._group_member_indices(self.selected_object)) > 1:
            key, index = self.selected_object
            values = self.strokes[key]
            before_group = self._clone_strokes(values)
            for member_index in self._group_member_indices(self.selected_object):
                member = values[member_index]
                member.auto_blend_enabled = True
                member.brightness_override = None
                member.background_cleanup_override = None
                member.black_point_override = None
                member.feather_manual = False
            if before_group != values:
                self._record_edit(key, ("group_adjust", index,
                                        (before_group, self._clone_strokes(values))))
                self._schedule_group_adjustment_roi((key, index), before_group, show_mask=False)
            self._load_selected_object_adjustments()
            self._schedule_autosave()
            if needs_analysis:
                self.auto_optimize_selected()
            return
        before = replace(stroke, points=stroke.points.copy())
        stroke.auto_blend_enabled = True
        stroke.brightness_override = None
        stroke.background_cleanup_override = None
        stroke.black_point_override = None
        stroke.feather_manual = False
        if self.selected_object:
            self._sync_matching_candidate(self.selected_object[0], stroke)
            key, index = self.selected_object
            after = replace(stroke, points=stroke.points.copy())
            if before != after:
                self._record_edit(key, ("adjust", index, (before, after)))
        incremental = self._incremental_parameter_change_image(before)
        if incremental is not None:
            self._commit_incremental_global_preview(
                incremental, validate=False, dirty_box=self.last_incremental_box
            )
        else:
            self._invalidate_global_preview()
            self._render_preview()
        self._load_selected_object_adjustments()
        self._schedule_autosave()
        self.status.set("已恢复这颗流星的自动融合参数")
        if needs_analysis:
            self.auto_optimize_selected()

    def restore_selected_original_blend(self) -> None:
        stroke = self._selected_stroke()
        if stroke is None:
            return
        if self.selected_object is not None and len(self._group_member_indices(self.selected_object)) > 1:
            key, index = self.selected_object
            values = self.strokes[key]
            before_group = self._clone_strokes(values)
            for member_index in self._group_member_indices(self.selected_object):
                member = values[member_index]
                member.auto_blend_enabled = False
                member.black_point_override = None
            if before_group != values:
                self._record_edit(key, ("group_adjust", index,
                                        (before_group, self._clone_strokes(values))))
                self._schedule_group_adjustment_roi((key, index), before_group, show_mask=False)
            self._load_selected_object_adjustments()
            self._schedule_autosave()
            return
        before = replace(stroke, points=stroke.points.copy())
        stroke.auto_blend_enabled = False
        stroke.black_point_override = None
        if self.selected_object:
            self._sync_matching_candidate(self.selected_object[0], stroke)
            key, index = self.selected_object
            after = replace(stroke, points=stroke.points.copy())
            if before != after:
                self._record_edit(key, ("adjust", index, (before, after)))
        incremental = self._incremental_parameter_change_image(before)
        if incremental is not None:
            self._commit_incremental_global_preview(
                incremental, validate=False, dirty_box=self.last_incremental_box
            )
        else:
            self._invalidate_global_preview()
            self._render_preview()
        self._load_selected_object_adjustments()
        self._schedule_autosave()
        self.status.set("已关闭这颗流星的自动优化，恢复原始蒙版融合")

    def _base_exposure_changed(self, *_args) -> None:
        value = int(round(self.base_exposure_tenths.get()))
        if self.base_exposure_tenths.get() != value:
            self.base_exposure_tenths.set(value)
        ev = value / 10.0
        self.base_exposure_label.set(f"{ev:+.1f} EV")
        if self.loading_adjustments:
            return
        if abs(ev) > 1e-6 and self.global_preview_rgb is not None and self.exact_preview_full_rgb is not None and np.shares_memory(self.global_preview_rgb, self.exact_preview_full_rgb):
            # At EV zero the two display caches may intentionally share storage.
            # Detach once for the explicit global exposure change, before a
            # pending ROI can write exposed pixels into the unexposed cache.
            self.exact_preview_full_rgb = self.exact_preview_full_rgb.copy()
            self.exact_preview_rgb = self.exact_preview_full_rgb
        if getattr(self, "object_roi_pending_boxes", None):
            # Exposure is part of the local delivery signature. Replace that
            # pending task now, rather than rejecting its only completion and
            # leaving the fast drag pixels permanently unrefined.
            self._queue_object_roi_refinement()
        self._schedule_autosave()
        mode = self.view_mode.get()
        if mode in {"base", "blend", "labeled"} and self.preview_base is not None:
            from live_preview import submit
            base = self.preview_base
            raw = base if mode == "base" else self.global_preview_rgb
            if (raw is None or (mode != "base" and (
                    self.global_preview_signature != self._global_preview_state_signature()
                    or (not self._uses_shared_base() and not self._has_separate_raw_preview(raw))
            ))):
                self._render_preview()
                return
            # Exposure changes only the base layer. Reuse the committed meteor
            # frame and calculate the full-resolution display away from Tk.
            self._cancel_deferred_full_preview_work()
            composition_revision = getattr(self, "local_preview_revision", 0)
            composition_signature = self._global_preview_state_signature()
            source_path = None if self._uses_shared_base() else str(self.current_path)
            self.base_exposure_generation = getattr(self, "base_exposure_generation", 0) + 1
            key = (
                self.base_exposure_generation, id(base), id(raw), mode, ev,
                composition_revision, composition_signature,
            )
            self.base_exposure_pending_revision = composition_revision
            self.base_exposure_pending_key = key
            annotations = self._global_annotations_from_state() if mode == "labeled" else None
            def work():
                plain = adjust_composite_base_exposure(raw, base, ev)
                frame = plain
                if annotations is not None:
                    frame, _records = annotate_meteor_sources(frame, annotations)
                return plain, frame
            def finish_exposure_job():
                if getattr(self, "base_exposure_pending_key", None) != key:
                    return
                renderer = getattr(self, "_live_renderer", None)
                pending = getattr(renderer, "pending", None)
                if pending is not None and pending[0] == key:
                    return
                self.base_exposure_pending_revision = None
                self.base_exposure_pending_key = None
                if self.exact_preview_signature != self._exact_preview_state_signature():
                    self.after_idle(self._render_preview)

            def done(result):
                try:
                    if getattr(self, "base_exposure_pending_key", None) != key:
                        return
                    plain, frame = result
                    if self.preview_base is not base or self.view_mode.get() != mode:
                        return
                    if source_path is not None and str(self.current_path) != source_path:
                        return
                    current = self.base_exposure_tenths.get() / 10.0 == ev
                    if not current:
                        return
                    if mode in {"blend", "labeled"} and (
                        composition_revision != getattr(self, "local_preview_revision", 0)
                        or composition_signature != self._global_preview_state_signature()
                    ):
                        changes = [entry for entry in getattr(self, "local_preview_commit_log", ()) if entry[0] > composition_revision]
                        # The global exposure frame is correct outside newer local
                        # commits. Repair only those ROIs instead of either showing
                        # stale fast pixels or restarting a full exposure worker.
                        if (not changes or changes[0][0] != composition_revision + 1
                                or any(box is None for _generation, box in changes)):
                            return
                        exposed_local = (
                            source_path is not None and self.global_preview_rgb is None
                            and self.exact_preview_full_rgb is not None
                            and self.exact_preview_full_rgb.shape == plain.shape
                        )
                        if raw is not self.global_preview_rgb and not exposed_local:
                            return
                        for _generation, box in changes:
                            x0, y0, x1, y1 = box
                            plain[y0:y1, x0:x1] = (
                                self.exact_preview_full_rgb[y0:y1, x0:x1]
                                if exposed_local else adjust_composite_base_exposure(
                                    raw[y0:y1, x0:x1], base[y0:y1, x0:x1], ev
                                )
                            )
                        frame = plain
                        if mode == "labeled":
                            frame, _records = annotate_meteor_sources(plain, self._global_annotations_from_state())
                    if current and mode in {"blend", "labeled"}:
                        self.exact_preview_full_rgb = plain
                        self.exact_preview_rgb = plain
                        if mode == "blend":
                            self.exact_labeled_preview_full_rgb = None
                            self.exact_labeled_preview_rgb = None
                        else:
                            self.exact_labeled_preview_full_rgb = frame
                            self.exact_labeled_preview_rgb = frame
                        self.exact_preview_signature = self._exact_preview_state_signature()
                    self._present_preview_image(frame, mode in {"blend", "labeled"}, False)
                finally:
                    finish_exposure_job()
            def failed(exc):
                try:
                    from runtime_log import append_runtime_log
                    append_runtime_log("底图曝光预览失败", str(exc))
                    self.status.set("底图曝光预览失败，请查看运行日志")
                finally:
                    finish_exposure_job()
            submit(self, key, work, done, failed)
        else:
            self._render_preview()
        self.status.set(f"底图曝光 {ev:+.1f} EV；流星层亮度保持不变")

    def _reset_base_exposure(self) -> None:
        self.base_exposure_tenths.set(0)
        self._base_exposure_changed()

    def _brightness_override_changed(self, *_args) -> None:
        if self.loading_adjustments or not self.current_path:
            return
        key = str(self.current_path)
        adjustment = self.image_adjustments.setdefault(key, {})
        if self.brightness_override.get():
            adjustment["meteor_brightness"] = int(round(self.meteor_brightness.get()))
        else:
            adjustment.pop("meteor_brightness", None)
        if not adjustment:
            self.image_adjustments.pop(key, None)
        self._load_image_adjustments(key)
        self._load_selected_object_adjustments()
        self._invalidate_global_preview()
        self._schedule_autosave()
        self._render_preview()
        self.status.set(
            f"当前图流星亮度：{'单独设置' if self.brightness_override.get() else '跟随全局'}"
        )

    def _current_brightness_changed(self, *_args) -> None:
        if self.loading_adjustments or not self.current_path or not self.brightness_override.get():
            return
        key = str(self.current_path)
        brightness = int(round(self.meteor_brightness.get()))
        if self.image_adjustments.get(key, {}).get("meteor_brightness") == brightness:
            return
        self.image_adjustments.setdefault(key, {})["meteor_brightness"] = brightness
        self._load_selected_object_adjustments()
        self._invalidate_global_preview()
        self._schedule_autosave()
        self._render_preview()

    def _match_exposure_default_changed(self, *_args) -> None:
        if self.loading_adjustments:
            return
        enabled = bool(self.default_match_exposure.get())
        self.adjustment_defaults["match_exposure"] = enabled
        if self.current_path:
            self._load_image_adjustments(str(self.current_path))
        self._load_selected_object_adjustments()
        self._invalidate_global_preview()
        self._schedule_autosave()
        self._render_preview()
        self.status.set(
            f"全局默认局部曝光匹配已{'启用' if enabled else '关闭'}；单张强制设置保持不变"
        )

    def _match_exposure_policy_changed(self, *_args) -> None:
        if self.loading_adjustments or not self.current_path:
            return
        key = str(self.current_path)
        adjustment = self.image_adjustments.setdefault(key, {})
        policy = self.match_exposure_policy.get()
        if policy == "跟随全局":
            adjustment.pop("match_exposure", None)
        else:
            adjustment["match_exposure"] = policy == "强制启用"
        if not adjustment:
            self.image_adjustments.pop(key, None)
        self._load_image_adjustments(key)
        self._load_selected_object_adjustments()
        self._invalidate_global_preview()
        self._schedule_autosave()
        self._render_preview()
        self.status.set(f"当前图局部曝光匹配：{policy}")

    def _current_adjustment_changed(self, *_args) -> None:
        if self.loading_adjustments or not self.current_path:
            return
        key = str(self.current_path)
        adjustment = self.image_adjustments.setdefault(key, {})
        values = self._current_adjustment_values()
        for name in ("curve_enabled", "curve_shadows", "curve_highlights"):
            adjustment[name] = values[name]
        self._invalidate_global_preview()

    def _load_image_adjustments(self, key: str) -> None:
        values = {**self.adjustment_defaults, **self.image_adjustments.get(key, {})}
        explicit_match = self.image_adjustments.get(key, {}).get("match_exposure", None)
        explicit_brightness = self.image_adjustments.get(key, {}).get("meteor_brightness", None)
        self.loading_adjustments = True
        try:
            self.match_exposure.set(bool(values["match_exposure"]))
            self.match_exposure_policy.set(
                "跟随全局" if explicit_match is None
                else ("强制启用" if bool(explicit_match) else "强制关闭")
            )
            self.curve_enabled.set(bool(values["curve_enabled"]))
            self.curve_shadows.set(int(values["curve_shadows"]))
            self.curve_highlights.set(int(values["curve_highlights"]))
            self.default_preserve_brightness.set(bool(self.adjustment_defaults["preserve_brightness"]))
            self.default_meteor_brightness.set(int(self.adjustment_defaults["meteor_brightness"]))
            self.default_background_cleanup.set(int(self.adjustment_defaults["background_cleanup"]))
            self.brightness_override.set(explicit_brightness is not None)
            self.meteor_brightness.set(int(values["meteor_brightness"]))
            if hasattr(self, "current_brightness_scale"):
                self.current_brightness_scale.configure(
                    state="normal" if explicit_brightness is not None else "disabled"
                )
        finally:
            self.loading_adjustments = False

    def auto_detect_all(self) -> None:
        if not self.files:
            messagebox.showwarning(APP_NAME, "请先扫描素材")
            return
        if any(self.strokes.get(str(path), []) for path in self.files):
            if not messagebox.askyesno(APP_NAME, "AI 自动检测会替换未锁定蒙版；锁定蒙版继续保留。继续吗？"):
                return
        self.progress["value"] = 0
        self.status.set("正在用内置 AI 自动检测并排序流星候选…")
        self.auto_detect_button.configure(state="disabled", text="检测全部中…")
        self.detect_current_button.configure(state="disabled")
        read_paths = {str(path): self._effective_source_path(path) for path in self.files}
        source_modes = {str(path): self._current_source_mode(path) for path in self.files}
        self.candidate_batch_active = True
        self._invalidate_global_preview()
        self.prefetch_generation += 1
        self.background_tasks.cancel("neighbor_prefetch")
        if self.global_preview_request_after_id is not None:
            self.after_cancel(self.global_preview_request_after_id)
            self.global_preview_request_after_id = None
        if self.exact_preview_request_after_id is not None:
            self.after_cancel(self.exact_preview_request_after_id)
            self.exact_preview_request_after_id = None
        self.global_preview_pending_signature = None
        self.exact_preview_pending_signature = None
        self._start_detection_when_preview_workers_stop(
            (self.files.copy(), self.pairs.copy(), read_paths, source_modes)
        )

    def _start_detection_when_preview_workers_stop(self, args: tuple, attempt: int = 0) -> None:
        self.candidate_batch_start_after_id = None
        if not self.candidate_batch_active:
            return
        if (self.background_tasks.active_count("global_preview_task")
                or self.background_tasks.active_count("exact_preview_task")
                or self.background_tasks.active_count("neighbor_prefetch")
                or self.prefetch_active_count):
            if attempt < 300:
                self.status.set("正在等待后台预览停止，然后开始检测全部…")
                self.candidate_batch_start_after_id = self.after(
                    100, self._start_detection_when_preview_workers_stop, args, attempt + 1
                )
                return
            self.candidate_batch_active = False
            self.auto_detect_button.configure(state="normal", text="自动找全部流星")
            self.detect_current_button.configure(state="normal")
            self.status.set("预览未能及时停止；检测全部尚未开始")
            self._render_preview()
            return
        # The cancelled workers have released their local arrays. The canvas
        # remains available through preview_base while detection owns memory.
        with self.preview_cache_lock:
            self.full_precision_cache.clear()
            self.full_precision_cache_bytes = 0
            self.full_display_cache.clear()
            self.full_display_cache_bytes = 0
        self.exact_preview_full_rgb = None
        self.exact_labeled_preview_full_rgb = None
        self.exact_preview_rgb = None
        self.exact_labeled_preview_rgb = None
        self.global_preview_rgb = None
        self.global_labeled_preview_rgb = None
        gc.collect()
        self.status.set("正在用内置 AI 自动检测并排序流星候选…")
        self._run_scheduled_worker("candidate_batch", self._auto_detect_worker, *args)

    def detect_current_candidates(self) -> None:
        if not self.current_path or str(self.current_path) not in self.pairs:
            messagebox.showwarning(APP_NAME, "请先扫描并加载一张图片")
            return
        self.status.set(f"正在用内置 AI 分析当前单张候选：{self.current_path.name}…")
        self.progress["value"] = 10
        self.detect_current_button.configure(state="disabled", text="分析当前图中…")
        self._run_scheduled_worker(
            "candidate_current",
            self._candidate_worker, self.current_path, self._effective_source_path(self.current_path),
            self.pairs[str(self.current_path)], self._current_source_mode(self.current_path),
        )

    def _candidate_worker(
        self, token: CancellationToken, path: Path, image_path: Path,
        base_path: Path, source_mode: str,
    ):
        if token.cancelled:
            return None
        base_preview, base_scale = detection_preview(self._cached_full_image(base_path, False))
        source_preview, _source_scale = detection_preview(self._cached_full_image(image_path, False))
        if token.cancelled:
            return None
        if source_preview.shape != base_preview.shape:
            source_preview = place_source_on_canvas(
                source_preview, base_preview.shape[0], base_preview.shape[1]
            )
        candidates, planes = analyze_composite_candidates(
            source_preview, base_preview, base_scale, self.ranker_model, source_mode,
            detector=detect_trails,
        )
        return "candidates", path, candidates, planes, source_mode

    def _candidate_threshold_changed(self, _value=None) -> None:
        if self.setting_candidate_threshold or not self.current_path:
            return
        key = str(self.current_path)
        new_threshold = int(round(self.candidate_threshold.get()))
        old_threshold = self.candidate_thresholds.get(key, 55)
        if new_threshold == old_threshold:
            return
        before = self._clone_strokes(self.strokes.get(key, []))
        self.candidate_thresholds[key] = new_threshold
        self._apply_candidate_threshold(key)
        after = self._clone_strokes(self.strokes.get(key, []))
        history = self.edit_history.get(key, [])
        if history and not self.edit_redo.get(key) and history[-1][0] == "threshold":
            original_before, _old_after, original_value, _old_value = history[-1][2]
            history[-1] = (
                "threshold", 0,
                (original_before, after, original_value, new_threshold),
            )
            self._refresh_history_ui(key)
        else:
            self._record_edit(key, ("threshold", 0, (before, after, old_threshold, new_threshold)))
        self._update_tree_status()
        self._render_preview()
        self._schedule_autosave()

    def _apply_candidate_threshold(self, key: str) -> None:
        threshold = self.candidate_thresholds.get(key, int(self.candidate_threshold.get()))
        self.strokes[key] = select_candidate_strokes(
            self.strokes.get(key, []), self.candidates.get(key, []), threshold,
            getattr(self, 'screening_reviews', {}).get(key, {}),
        )
        self._update_candidate_summary(key)

    @staticmethod
    def _initialize_detected_auto_parameters(strokes: Iterable[Stroke]) -> None:
        """Use a safe display profile until the full-resolution worker returns."""
        for stroke in strokes:
            if stroke.erase or stroke.locked or not stroke.points:
                continue
            stroke.auto_blend_enabled = True
            stroke.auto_strength = "标准"
            stroke.auto_black_point = 0.75
            stroke.auto_cleanup = 45.0
            stroke.auto_brightness = 100.0
            # New proposals may come from an unaligned/raw source.  Do not
            # inpaint stars until a per-meteor analysis explicitly recommends
            # it; the constructor default is intentionally non-zero for older
            # inherited alignment tracks only.
            stroke.star_removal = 0.0
            if not stroke.feather_manual:
                stroke.auto_feather = automatic_feather_target(stroke)

    def _queue_detected_auto_optimization(self, references: list[tuple[str, int]]) -> None:
        """Analyze only fresh automatic meteors after returning control to Tk."""
        eligible = []
        for key, index in references:
            values = self.strokes.get(key, [])
            if not (0 <= index < len(values)):
                continue
            stroke = values[index]
            if stroke.erase or stroke.locked or stroke.auto_score is None or not stroke.points:
                continue
            eligible.append((key, index))
        if eligible:
            self.after_idle(lambda: self._auto_optimize_references(eligible))

    def _update_candidate_summary(self, key: str | None = None) -> None:
        if key is None:
            key = str(self.current_path) if self.current_path else ""
        if self.current_path and key != str(self.current_path):
            return
        pool = self.candidates.get(key, [])
        if not pool:
            self.candidate_summary.set("当前图尚未分析候选")
            return
        threshold = self.candidate_thresholds.get(key, int(self.candidate_threshold.get()))
        visible = sum((item.auto_score or 0) >= threshold or item.locked for item in pool)
        locked = sum(item.locked for item in self.strokes.get(key, []))
        self.candidate_summary.set(f"候选 {len(pool)} 条，当前加入 {visible} 条，锁定 {locked} 条")

    def _auto_detect_worker(
        self, token: CancellationToken, files: list[Path], pairs: dict[str, Path], read_paths: dict[str, Path],
        source_modes: dict[str, str],
    ):
        def analyze(path: Path) -> tuple[str, list[Stroke], int]:
            if token.cancelled:
                return str(path), [], 0
            base_path = pairs[str(path)]
            base_preview, base_scale = detection_preview(self._cached_full_image(base_path, False))
            source_preview, _source_scale = detection_preview(
                self._cached_full_image(read_paths.get(str(path), path), False)
            )
            if source_preview.shape != base_preview.shape:
                source_preview = place_source_on_canvas(
                    source_preview, base_preview.shape[0], base_preview.shape[1]
                )
            trails, planes = detect_trails(source_preview, base_preview, ranked=True)
            if token.cancelled:
                return str(path), [], 0
            height, width = source_preview.shape[:2]
            from pretrained_detection import PretrainedTrails
            pretrained = isinstance(trails, PretrainedTrails)
            maps = prepare_ml_maps(source_preview, base_preview) if self.ranker_model and not pretrained else None
            ranked_trails = []
            for start, end, legacy_score in trails:
                score = int(round(100 * predict_gradient_boosting(
                    candidate_feature_vector(maps, start, end, legacy_score), self.ranker_model
                ))) if self.ranker_model and not pretrained else legacy_score
                ranked_trails.append((int(score), start, end, float(legacy_score)))
            if not pretrained:
                ranked_trails = calibrate_secondary_candidate_scores(ranked_trails)
            ranked_trails.sort(reverse=True, key=lambda item: item[0])
            selected = [item for item in ranked_trails if item[0] >= 55]
            if not pretrained:
                selected = selected[:4]
            strokes = []
            for score, start, end, _legacy_score in selected:
                start, end, core_length = expand_trail_segment(start, end, width, height)
                profile, full_width, full_feather = refine_auto_trail_support(
                    source_preview, base_preview, start, end, base_scale
                )
                points = [(start[0] / max(1, width - 1), start[1] / max(1, height - 1)),
                          (end[0] / max(1, width - 1), end[1] / max(1, height - 1))]
                strokes.append(Stroke(
                    points, width=full_width, feather=full_feather, auto_score=int(score),
                    source_mode=source_modes.get(str(path), "aligned"),
                    star_removal=NEW_METEOR_STAR_REMOVAL,
                    auto_profile=profile or None,
                ))
            return str(path), strokes, planes

        found: dict[str, list[Stroke]] = {}
        plane_count = 0
        workers = (1 if available_preview_memory() < (3 << 30) else
                   min(max(1, (os.cpu_count() or 4) // 3), 4, max(1, len(files))))
        for index, (path, result) in enumerate(
            ordered_prefetch(files, analyze, workers), start=1
        ):
            if token.cancelled:
                return None
            key, strokes, planes = result
            plane_count += planes
            if strokes:
                found[key] = strokes
            self.work_queue.put((
                "scheduled_progress", token, index / len(files) * 100,
                f"并行自动检测 {index}/{len(files)}：{path.name}",
            ))
        fixed_count = drop_fixed_position_candidate_strokes(found, files)
        return "autodetected", found, plane_count, source_modes, fixed_count

    def _cancel_detection_tasks(self) -> None:
        self.candidate_batch_active = False
        if self.candidate_batch_start_after_id is not None:
            self.after_cancel(self.candidate_batch_start_after_id)
            self.candidate_batch_start_after_id = None
        scheduler = getattr(self, "background_tasks", None)
        if scheduler is not None:
            scheduler.cancel("candidate_batch")
            scheduler.cancel("candidate_current")
        if hasattr(self, "auto_detect_button"):
            self.auto_detect_button.configure(state="normal", text="自动找全部流星")
        if hasattr(self, "detect_current_button"):
            self.detect_current_button.configure(state="normal", text="检测当前图")

    @staticmethod
    def _file_identity(path: Path) -> tuple[str, int, int]:
        stat = path.stat()
        return str(path), stat.st_mtime_ns, stat.st_size

    @staticmethod
    def _payload_array_bytes(payload: Iterable) -> int:
        """Count unique NumPy buffers retained by one cache payload."""
        seen: set[int] = set()
        total = 0
        for value in payload:
            if isinstance(value, np.ndarray) and id(value) not in seen:
                seen.add(id(value))
                total += int(value.nbytes)
        return total

    def _store_layer_preview_locked(self, key: tuple, image: np.ndarray) -> None:
        previous = self.layer_preview_cache.pop(key, None)
        if previous is not None:
            self.layer_preview_cache_bytes -= int(previous.nbytes)
        self.layer_preview_cache[key] = image
        self.layer_preview_cache_bytes += int(image.nbytes)
        while (
            self.layer_preview_cache_bytes > self.layer_preview_cache_budget
            and len(self.layer_preview_cache) > 1
        ):
            _old_key, removed = self.layer_preview_cache.popitem(last=False)
            self.layer_preview_cache_bytes -= int(removed.nbytes)

    def _store_preview_payload_locked(self, key: tuple, payload: tuple) -> None:
        previous = self.preview_cache.pop(key, None)
        if previous is not None:
            self.preview_cache_bytes -= self._payload_array_bytes(previous)
        self.preview_cache[key] = payload
        self.preview_cache_bytes += self._payload_array_bytes(payload)
        while self.preview_cache_bytes > self.preview_cache_budget and len(self.preview_cache) > 1:
            _old_key, removed = self.preview_cache.popitem(last=False)
            self.preview_cache_bytes -= self._payload_array_bytes(removed)

    def _cached_full_image(self, path: Path, precision: bool = False) -> np.ndarray:
        """Decode once, share between workers, and evict by bytes rather than file count."""
        if not hasattr(self, "full_display_cache") or not hasattr(self, "preview_cache_lock"):
            decoded16 = to_uint16(read_image_for_preview(path))
            return decoded16 if precision else display_from_uint16(decoded16)
        identity = MeteorComposer._file_identity(path)
        cache = self.full_precision_cache if precision else self.full_display_cache
        inflight_key = (("16" if precision else "8"), *identity)
        with self.preview_cache_lock:
            cached = cache.get(identity)
            if cached is not None:
                cache.move_to_end(identity)
                return cached
            variant_flight = self.full_cache_inflight.get(inflight_key)
            owner = variant_flight is None
            decode_flight = None
            decode_owner = False
            ready_precision = None
            if owner:
                variant_flight = _FullImageFlight()
                self.full_cache_inflight[inflight_key] = variant_flight
                if not precision:
                    ready_precision = self.full_precision_cache.get(identity)
                    if ready_precision is not None:
                        self.full_precision_cache.move_to_end(identity)
                if ready_precision is None:
                    if not hasattr(self, "full_decode_inflight"):
                        self.full_decode_inflight = {}
                    decode_flight = self.full_decode_inflight.get(identity)
                    decode_owner = decode_flight is None
                    if decode_owner:
                        decode_flight = _FullImageFlight()
                        self.full_decode_inflight[identity] = decode_flight
                    decode_flight.owners += 1
        if not owner:
            variant_flight.event.wait()
            if variant_flight.error is not None:
                raise variant_flight.error
            if variant_flight.value is None:
                raise RuntimeError("完整图像缓存任务未返回像素")
            with self.preview_cache_lock:
                cached = cache.get(identity)
                if cached is variant_flight.value:
                    cache.move_to_end(identity)
            return variant_flight.value
        try:
            if ready_precision is not None:
                decoded16 = ready_precision
            elif decode_owner:
                try:
                    decode_flight.value = to_uint16(read_image_for_preview(path))
                except BaseException as exc:
                    decode_flight.error = exc
                finally:
                    decode_flight.event.set()
                if decode_flight.error is not None:
                    raise decode_flight.error
                decoded16 = decode_flight.value
            else:
                decode_flight.event.wait()
                if decode_flight.error is not None:
                    raise decode_flight.error
                decoded16 = decode_flight.value
            if decoded16 is None:
                raise RuntimeError("完整图像解码任务未返回像素")
            decoded = decoded16 if precision else display_from_uint16(decoded16)
            with self.preview_cache_lock:
                existing = cache.get(identity)
                if existing is not None:
                    cache.move_to_end(identity)
                    decoded = existing
                else:
                    cache[identity] = decoded
                    cache.move_to_end(identity)
                    byte_name = "full_precision_cache_bytes" if precision else "full_display_cache_bytes"
                    budget = self.full_precision_cache_budget if precision else self.full_display_cache_budget
                    setattr(self, byte_name, getattr(self, byte_name) + int(decoded.nbytes))
                    # Never evict the currently displayed source/base. Prefetch is
                    # opportunistic and gives way to the active working set.
                    protected_paths = self.full_cache_pinned_paths
                    while getattr(self, byte_name) > budget and len(cache) > 1:
                        victim = next(
                            (key for key in cache if key[0] not in protected_paths), None
                        )
                        if victim is None:
                            break
                        removed = cache.pop(victim)
                        setattr(self, byte_name, getattr(self, byte_name) - int(removed.nbytes))
            variant_flight.value = decoded
            return decoded
        except BaseException as exc:
            variant_flight.error = exc
            raise
        finally:
            with self.preview_cache_lock:
                if decode_flight is not None:
                    decode_flight.owners -= 1
                    if decode_flight.owners == 0 and self.full_decode_inflight.get(identity) is decode_flight:
                        del self.full_decode_inflight[identity]
                if self.full_cache_inflight.get(inflight_key) is variant_flight:
                    del self.full_cache_inflight[inflight_key]
            variant_flight.event.set()

    def _cached_display_with_precision(self, path: Path) -> np.ndarray:
        """Decode the active image once and retain both 16-bit and display forms."""
        identity = MeteorComposer._file_identity(path)
        with self.preview_cache_lock:
            cached = self.full_display_cache.get(identity)
            if cached is not None:
                self.full_display_cache.move_to_end(identity)
                # The display form may have been prefetched without precision.
                precision_cached = identity in self.full_precision_cache
            else:
                precision_cached = False
        if cached is not None and precision_cached:
            return cached
        precise = MeteorComposer._cached_full_image(self, path, True)
        if cached is not None:
            return cached
        display = display_from_uint16(precise)
        with self.preview_cache_lock:
            existing = self.full_display_cache.get(identity)
            if existing is not None:
                self.full_display_cache.move_to_end(identity)
                return existing
            self.full_display_cache[identity] = display
            self.full_display_cache.move_to_end(identity)
            self.full_display_cache_bytes += int(display.nbytes)
            while (
                self.full_display_cache_bytes > self.full_display_cache_budget
                and len(self.full_display_cache) > 1
            ):
                victim = next(
                    (key for key in self.full_display_cache
                     if key[0] not in self.full_cache_pinned_paths), None
                )
                if victim is None:
                    break
                removed = self.full_display_cache.pop(victim)
                self.full_display_cache_bytes -= int(removed.nbytes)
        return display

    def _schedule_neighbor_prefetch(self, current: Path) -> None:
        if getattr(self, "candidate_batch_active", False):
            return
        if current not in self.files:
            return
        if (self._uses_shared_base() and self.view_mode.get() in {"blend", "labeled"}
                and self.exact_preview_signature != self._exact_preview_state_signature()):
            # The first visible composite and its exact pass have priority over
            # speculative full-TIFF reads. Resume prefetch after exact publishes.
            return
        self.prefetch_generation += 1
        generation = self.prefetch_generation
        memory_limited = psutil.virtual_memory().available < (8 << 30)
        index = self.files.index(current)
        nearby = []
        for distance in ((1,) if memory_limited else (1, 2)):
            for neighbor_index in (index + distance, index - distance):
                if 0 <= neighbor_index < len(self.files):
                    nearby.append(self.files[neighbor_index])

        def prefetch(token: CancellationToken) -> None:
            with self.preview_cache_lock:
                self.prefetch_active_count += 1
            try:
                if token.cancelled:
                    return
                jobs: dict[Path, bool] = {}
                for position, source_path in enumerate(nearby):
                    key = str(source_path)
                    warm_precision = not memory_limited and position < 2
                    for path in (
                        source_path,
                        self.original_sources.get(key, source_path),
                        self.pairs.get(key, source_path),
                    ):
                        if path.is_file():
                            jobs[path] = jobs.get(path, False) or warm_precision
                work = list(jobs.items())
                workers = min(1 if memory_limited else 3, len(work))
                if not workers:
                    return
                def load(job):
                    if token.cancelled:
                        return None
                    path, warm_precision = job
                    return (
                        self._cached_display_with_precision(path)
                        if warm_precision else self._cached_full_image(path, False)
                    )
                for _job, _image in ordered_prefetch(work, load, workers):
                    if token.cancelled or generation != self.prefetch_generation:
                        break
            finally:
                with self.preview_cache_lock:
                    self.prefetch_active_count = max(0, self.prefetch_active_count - 1)

        scheduler = getattr(self, "background_tasks", None)
        if scheduler is not None:
            scheduler.submit("neighbor_prefetch", prefetch, replace=True)

    def _load_preview_worker(
        self, path: Path, image_path: Path, aligned_path: Path,
        original_path: Path, base_path: Path,
        pairing_signature: str | None = None,
        request_id: int = 0,
    ):
        cache_key = tuple(str(value) for target in (
            image_path, aligned_path, original_path, base_path,
        ) for value in self._file_identity(target))
        with self.preview_cache_lock:
            cached = self.preview_cache.get(cache_key)
            if cached is not None:
                self.preview_cache.move_to_end(cache_key)
                return ("preview", request_id, path, *cached, base_path, pairing_signature)

        unique = list(dict.fromkeys((image_path, aligned_path, original_path, base_path)))
        memory_limited = psutil.virtual_memory().available < (8 << 30)
        workers = min(2 if memory_limited else 4, len(unique))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="meteor-preview") as pool:
            decoded = dict(zip(unique, pool.map(
                lambda target: (
                    self._cached_full_image(target, False)
                    if memory_limited and target != base_path
                    else self._cached_display_with_precision(target)
                ), unique,
            )))
        source_preview = decoded[image_path]
        aligned_preview = decoded[aligned_path]
        original_preview = decoded[original_path]
        base_preview = decoded[base_path]
        height, width = base_preview.shape[:2]
        if aligned_preview.shape[:2] != (height, width):
            aligned_preview = place_source_on_canvas(aligned_preview, height, width)
        original_preview = place_source_on_canvas(original_preview, height, width)
        if image_path == aligned_path:
            source_preview = aligned_preview
        elif image_path == original_path:
            source_preview = original_preview
        elif source_preview.shape[:2] != (height, width):
            source_preview = place_source_on_canvas(source_preview, height, width)
        preview_size = (width, height)
        with self.preview_cache_lock:
            for layer_path, layer_preview in (
                (aligned_path, aligned_preview), (original_path, original_preview),
            ):
                layer_stat = layer_path.stat()
                layer_key = (
                    str(layer_path), layer_stat.st_mtime_ns, layer_stat.st_size,
                    preview_size[0], preview_size[1],
                )
                self._store_layer_preview_locked(layer_key, layer_preview)
        payload = (
            source_preview, aligned_preview, original_preview, base_preview, (width, height),
        )
        with self.preview_cache_lock:
            self._store_preview_payload_locked(cache_key, payload)
        return ("preview", request_id, path, *payload, base_path, pairing_signature)

    def _cached_layer_preview(
        self, path: Path, width: int, height: int,
    ) -> np.ndarray | None:
        cache = getattr(self, "layer_preview_cache", None)
        lock = getattr(self, "preview_cache_lock", None)
        if cache is None or lock is None:
            return None
        try:
            stat = path.stat()
        except OSError:
            return None
        key = (str(path), stat.st_mtime_ns, stat.st_size, width, height)
        with lock:
            image = cache.get(key)
            if image is not None:
                cache.move_to_end(key)
                return image
            full_key = (str(path), stat.st_mtime_ns, stat.st_size)
            full_cache = getattr(self, "full_display_cache", {})
            image = full_cache.get(full_key)
            if image is not None and image.shape[:2] == (height, width):
                full_cache.move_to_end(full_key)
                return image
            return None

    def _request_shared_base_preview(self) -> None:
        """Prepare a shared-base composite without requiring a selected source image."""
        if not self._uses_shared_base() or self.preview_base is not None or not self.pairs:
            return
        signature = self.pairing_signature
        if self.shared_base_loading_signature == signature:
            return
        base_path = next(iter(self.pairs.values()))
        self.shared_base_loading_signature = signature
        self.status.set("正在准备融合预览…")
        self._run_worker(self._load_shared_base_preview_worker, base_path, signature)

    def _load_shared_base_preview_worker(
        self, base_path: Path, pairing_signature: str | None,
    ):
        base_preview = self._cached_full_image(base_path, False)
        height, width = base_preview.shape[:2]
        return "shared_base_preview", base_preview, (width, height), base_path, pairing_signature

    def _preview_mask(self) -> np.ndarray:
        if self.preview_source is None or not self.current_path:
            return np.zeros((1, 1), dtype=np.float32)
        height, width = self.preview_source.shape[:2]
        scale = width / max(1, self.current_dims[0])
        scaled = []
        for item in self.strokes.get(str(self.current_path), []):
            scaled.append(scaled_stroke_copy(item, scale))
        live_stroke = self.live_erase_stroke
        if live_stroke is not None:
            scaled.append(self._preview_clone(live_stroke, self.current_dims[0]))
        current_mode = self._current_source_mode()
        visible = [item for item in scaled if normalized_source_mode(item) == current_mode]
        _composed, mask = compose_meteor_objects(
            self.preview_source, self.preview_base, visible,
            bool(self.match_exposure.get()), bool(self.curve_enabled.get()),
            float(self.curve_shadows.get()), float(self.curve_highlights.get()),
            self.blend_mode.get(), bool(self.default_preserve_brightness.get()),
            float(self.meteor_brightness.get()), float(self.default_background_cleanup.get()),
            bool(self.adjustment_defaults.get("auto_optimize", True)),
        )
        return mask

    def _global_preview_state_signature(self) -> str:
        selected = {
            key: [asdict(stroke) for stroke in values]
            for key, values in self.strokes.items() if key in self.pairs and values
        }
        payload = {
            "base": self.base_dir.get(),
            "pairs": {key: str(value) for key, value in sorted(self.pairs.items())},
            "blend_mode": self.blend_mode.get(),
            "strokes": selected,
            "adjustments": {
                key: value for key, value in self.image_adjustments.items() if key in self.pairs
            },
            "defaults": self.adjustment_defaults,
            "shape": tuple(self.preview_base.shape) if self.preview_base is not None else (),
        }
        return json.dumps(payload, sort_keys=True, ensure_ascii=False)

    def _exact_preview_state_signature(self) -> str:
        return json.dumps({
            "composite": self._global_preview_state_signature(),
            "output_mode": self.output_mode.get(),
            "current": (None if self._uses_shared_base() else
                        str(self.current_path) if self.current_path else None),
            "base_exposure_ev": self.base_exposure_tenths.get() / 10.0,
        }, sort_keys=True, ensure_ascii=False)

    def _schedule_automatic_exact_preview(self) -> None:
        if getattr(self, "base_exposure_pending_key", None) is not None:
            return
        if getattr(self, "candidate_batch_active", False):
            return
        if getattr(self, "object_roi_pending_boxes", None):
            return
        if getattr(self, "_parameter_busy", False) or getattr(self, "_parameter_pending", {}):
            return
        if self.preview_base is None or self.current_path is None:
            return
        # Let the fast full-size composite publish visible meteors first. Running
        # both complete pipelines at once doubled disk/memory pressure and could
        # leave the user staring at the base while two workers competed. The
        # global-preview completion event calls render again and starts the exact
        # 16-bit pass immediately afterwards.
        global_signature = self._global_preview_state_signature()
        if self.global_preview_signature != global_signature:
            return
        signature = self._exact_preview_state_signature()
        if signature == self.exact_preview_signature:
            return
        if signature == self.exact_preview_failed_signature:
            return
        self.exact_preview_pending_signature = signature
        if self.exact_preview_request_after_id is not None:
            try:
                self.after_cancel(self.exact_preview_request_after_id)
            except tk.TclError:
                pass
        self.exact_preview_request_after_id = self.after(320, self._start_automatic_exact_preview)

    def _start_automatic_exact_preview(self) -> None:
        self.exact_preview_request_after_id = None
        if getattr(self, "candidate_batch_active", False):
            return
        if getattr(self, "object_roi_pending_boxes", None):
            return
        signature = self.exact_preview_pending_signature
        if signature is None or signature != self._exact_preview_state_signature():
            return
        if signature == self.exact_preview_signature:
            self.exact_preview_pending_signature = None
            return
        if signature == self.exact_preview_failed_signature:
            self.exact_preview_pending_signature = None
            return
        if self.exact_preview_loading_signature is not None:
            return
        self.exact_preview_pending_signature = None
        self._begin_exact_preview(signature, False)

    def request_exact_preview(self) -> None:
        """Compatibility entry point; normal operation starts this automatically."""
        if self.preview_base is None or self.current_path is None:
            messagebox.showwarning(APP_NAME, "请先加载一张图片")
            return
        if self.exact_preview_loading_signature is not None:
            self.status.set("原始像素精准预览正在后台更新，请稍候")
            return
        signature = self._exact_preview_state_signature()
        self._begin_exact_preview(signature, False)

    def _begin_exact_preview(self, signature: str, open_when_ready: bool = False) -> None:
        if getattr(self, "candidate_batch_active", False):
            return
        self.exact_preview_failed_signature = None
        self.background_tasks.cancel("neighbor_prefetch")
        marked = {
            Path(key): [replace(item, points=item.points.copy()) for item in values]
            for key, values in self.strokes.items()
            if key in self.pairs and values
        }
        self.exact_preview_loading_signature = signature
        self.exact_preview_generation = getattr(self, "exact_preview_generation", 0) + 1
        generation = self.exact_preview_generation
        self.exact_preview_open_when_ready = open_when_ready
        self.exact_preview_status.set("精准预览：后台更新中…")
        self.progress["value"] = 0
        self.status.set("正在更新原始分辨率预览…")
        full_height, full_width = self.preview_base.shape[:2]
        quick_scale = min(1.0, 2400.0 / max(1, full_width, full_height))
        quick_shape = (
            max(1, int(round(full_height * quick_scale))),
            max(1, int(round(full_width * quick_scale))),
        )
        self._run_scheduled_worker(
            "exact_preview_task", self._exact_preview_worker,
            signature, marked, self.pairs.copy(),
            {key: value.copy() for key, value in self.image_adjustments.items()},
            self.adjustment_defaults.copy(), self.blend_mode.get(),
            {str(path): self.original_sources.get(str(path), path) for path in marked},
            self.output_mode.get(), Path(self.current_path),
            self.base_exposure_tenths.get() / 10.0, quick_shape, generation,
        )

    def open_exact_preview(self) -> None:
        if self.exact_preview_full_rgb is None or self.exact_labeled_preview_full_rgb is None:
            messagebox.showinfo(APP_NAME, "导出级精准预览正在自动生成，请稍候后再打开。")
            return
        if self.exact_preview_signature != self._exact_preview_state_signature():
            messagebox.showwarning(APP_NAME, "蒙版或融合参数已经变化，请重新生成导出级精确预览。")
            return
        if self.exact_preview_window is not None:
            try:
                if self.exact_preview_window.winfo_exists():
                    self.exact_preview_window.deiconify()
                    self.exact_preview_window.lift()
                    self.exact_preview_window.focus_force()
                    return
            except tk.TclError:
                pass
        viewer = ExactPreviewViewer(
            self, self.exact_preview_full_rgb, self.exact_labeled_preview_full_rgb,
            self.view_mode.get(),
        )
        self.exact_preview_window = viewer

        def clear_window(event=None) -> None:
            if event is None or event.widget is viewer:
                self.exact_preview_window = None

        viewer.bind("<Destroy>", clear_window, add=True)
        viewer.lift()
        viewer.focus_force()

    def _exact_preview_worker(
        self, token: CancellationToken, signature: str,
        marked: dict[Path, list[Stroke]], pairs: dict[str, Path],
        adjustments: dict[str, dict], adjustment_defaults: dict, blend_mode: str,
        original_paths: dict[str, Path], output_mode: str, current_path: Path,
        base_exposure_ev: float, preview_shape: tuple[int, int], generation: int,
    ):
        # A mapped work frame is needed only under memory pressure. Keep its
        # lifetime inside this call so cancellation and failures remove it too.
        with tempfile.TemporaryDirectory(prefix="meteor-exact-") as scratch:
            mapped_frames: list[np.memmap] = []
            try:
                return MeteorComposer._exact_preview_worker_impl(
                    self, token, signature, marked, pairs, adjustments, adjustment_defaults,
                    blend_mode, original_paths, output_mode, current_path,
                    base_exposure_ev, preview_shape, generation, Path(scratch),
                    mapped_frames,
                )
            finally:
                # On Windows an exception traceback can still hold local views
                # from the worker; close their shared mapping before rmtree.
                for mapped in mapped_frames:
                    mapped._mmap.close()

    def _exact_preview_worker_impl(
        self, token: CancellationToken, signature: str,
        marked: dict[Path, list[Stroke]], pairs: dict[str, Path],
        adjustments: dict[str, dict], adjustment_defaults: dict, blend_mode: str,
        original_paths: dict[str, Path], output_mode: str, current_path: Path,
        base_exposure_ev: float, preview_shape: tuple[int, int], generation: int,
        scratch: Path, mapped_frames: list[np.memmap],
    ):
        selected = list(marked.items()) if output_mode == "combined" else [
            (current_path, marked.get(current_path, []))
        ]
        if output_mode == "combined" and not selected:
            selected = [(current_path, [])]
        if not selected or str(selected[0][0]) not in pairs:
            raise ValueError("找不到当前图片对应的干净底图")
        if token.cancelled:
            return "exact_preview_cancelled", signature
        first_base_path = pairs[str(selected[0][0])]
        if not any(
            stroke.points and not stroke.erase
            for _path, strokes in selected for stroke in strokes
        ):
            # In a fresh project there is nothing to composite. This also
            # avoids treating load_selected(None) as a cancelled task forever.
            if abs(base_exposure_ev) < 1e-6:
                full_rgb = self._cached_full_image(first_base_path, False)
            else:
                base16 = self._cached_full_image(first_base_path, True)
                full_rgb = np.empty(base16.shape, dtype=np.uint8)
                for y0 in range(0, base16.shape[0], 64):
                    if token.cancelled:
                        return "exact_preview_cancelled", signature
                    y1 = min(base16.shape[0], y0 + 64)
                    exposed = adjust_composite_base_exposure(
                        base16[y0:y1], base16[y0:y1], base_exposure_ev
                    )
                    full_rgb[y0:y1] = np.right_shift(exposed, 8).astype(np.uint8)
            if token.cancelled or generation != self.exact_preview_generation:
                return "exact_preview_cancelled", signature
            height, width = full_rgb.shape[:2]
            preview = cv2.resize(
                full_rgb, (preview_shape[1], preview_shape[0]),
                interpolation=cv2.INTER_AREA,
            )
            return (
                "exact_preview", signature, preview, preview,
                full_rgb, full_rgb, 0, (width, height),
            )
        clean_base = self._cached_full_image(first_base_path, True)
        if token.cancelled:
            return "exact_preview_cancelled", signature
        result = copy_exact_work_frame(clean_base, scratch, mapped_frames)
        height, width = result.shape[:2]
        annotations: list[dict] = []
        included = 0
        last_partial = 0.0
        preview_h, preview_w = preview_shape
        clean_preview16 = cv2.resize(clean_base, (preview_w, preview_h), interpolation=cv2.INTER_AREA)

        def load_selected(entry):
            if token.cancelled:
                return None
            source_path, strokes = entry
            if not strokes:
                return None
            original_path = original_paths.get(str(source_path), source_path)
            unique_sources = list(dict.fromkeys((source_path, original_path)))
            memory_limited = available_preview_memory() < (4 << 30)
            with ThreadPoolExecutor(
                max_workers=min(1 if memory_limited else 2, len(unique_sources)),
                thread_name_prefix="meteor-exact-pair"
            ) as pool:
                decoded = dict(zip(
                    unique_sources,
                    pool.map(lambda path: self._cached_full_image(path, True), unique_sources),
                ))
            if token.cancelled:
                return None
            return decoded[source_path], decoded[original_path]

        pipeline_workers = 2 if len(selected) > 1 and available_preview_memory() >= (4 << 30) else 1
        decoded_pair = aligned_source = original_source = None
        for index, ((source_path, strokes), decoded_pair) in enumerate(
            ordered_prefetch(selected, load_selected, pipeline_workers), start=1
        ):
            if token.cancelled or generation != self.exact_preview_generation:
                return "exact_preview_cancelled", signature
            if decoded_pair is None:
                return "exact_preview_cancelled", signature
            if output_mode != "combined":
                base_path = pairs.get(str(source_path))
                if base_path is None:
                    raise ValueError(f"找不到同名底图配对：{source_path.name}")
                if index > 1 or base_path != first_base_path:
                    clean_base = self._cached_full_image(base_path, True)
                    result = copy_exact_work_frame(clean_base, scratch, mapped_frames)
                    height, width = result.shape[:2]
                    clean_preview16 = cv2.resize(
                        clean_base, (preview_w, preview_h), interpolation=cv2.INTER_AREA
                    )
            if not strokes:
                continue
            original_path = original_paths.get(str(source_path), source_path)
            aligned_source, original_source = decoded_pair
            if aligned_source.shape[:2] != (height, width):
                aligned_source = place_source_on_canvas(aligned_source, height, width)
            original_source = place_source_on_canvas(original_source, height, width)
            adjustment = {**adjustment_defaults, **adjustments.get(str(source_path), {})}
            crop_spec = strokes_for_composite_crop(
                strokes, width, height, bool(adjustment.get("auto_optimize", True))
            )
            if crop_spec is None:
                continue
            cropped_strokes, (x0, y0, x1, y1) = crop_spec
            composed_crop, mask = compose_source_roi(
                aligned_source[y0:y1, x0:x1], original_source[y0:y1, x0:x1],
                result[y0:y1, x0:x1], cropped_strokes,
                (bool(adjustment["match_exposure"]), bool(adjustment["curve_enabled"]),
                 float(adjustment["curve_shadows"]), float(adjustment["curve_highlights"]),
                 blend_mode, bool(adjustment.get("preserve_brightness", True)),
                 float(adjustment.get("meteor_brightness", 100)),
                 float(adjustment.get("background_cleanup", 70)),
                 bool(adjustment.get("auto_optimize", True))),
                clean_base[y0:y1, x0:x1], compositor=compose_meteor_sources,
            )
            if token.cancelled or generation != self.exact_preview_generation:
                return "exact_preview_cancelled", signature
            if np.any(mask > 0.001):
                result[y0:y1, x0:x1] = composed_crop
                included += 1
                annotations.extend(meteor_source_annotations(
                    source_path.stem, strokes, width, height,
                    False, None,
                ))
            now = time.monotonic()
            if index == 1 or index == len(selected) or now - last_partial >= 0.65:
                partial16 = cv2.resize(
                    result, (preview_w, preview_h), interpolation=cv2.INTER_AREA
                )
                partial16 = adjust_composite_base_exposure(
                    partial16, clean_preview16, base_exposure_ev
                )
                partial_rgb = np.right_shift(partial16, 8).astype(np.uint8)
                scaled_annotations = scale_source_annotations(
                    annotations, preview_w / max(1, width), preview_h / max(1, height)
                )
                partial_labeled, _records = annotate_meteor_sources(
                    partial16, scaled_annotations
                )
                self.work_queue.put((
                    "exact_preview_partial", signature, partial_rgb, partial_labeled,
                    index, len(selected), included,
                ))
                last_partial = now
            self.work_queue.put((
                "progress", index / max(1, len(selected)) * 90,
                f"原始像素精准预览 {index}/{len(selected)}：{source_path.name}",
            ))
        if available_preview_memory() < (3 << 30) and hasattr(self, "preview_cache_lock"):
            # Source frames are reloadable; keep the clean base but release the
            # completed source set before allocating full-size display outputs.
            with self.preview_cache_lock:
                for key in list(self.full_precision_cache):
                    if key[0] != str(first_base_path):
                        removed = self.full_precision_cache.pop(key)
                        self.full_precision_cache_bytes -= int(removed.nbytes)
            decoded_pair = aligned_source = original_source = None
        full_rgb = np.empty(result.shape, dtype=np.uint8)
        for y0 in range(0, height, 64):
            if token.cancelled or generation != self.exact_preview_generation:
                return "exact_preview_cancelled", signature
            y1 = min(height, y0 + 64)
            exposed = adjust_composite_base_exposure(
                result[y0:y1], clean_base[y0:y1], base_exposure_ev
            )
            full_rgb[y0:y1] = np.right_shift(exposed, 8).astype(np.uint8)
            if abs(base_exposure_ev) >= 1e-6:
                result[y0:y1] = exposed
        full_labeled_rgb, _records = annotate_meteor_sources(full_rgb, annotations)
        resized16 = cv2.resize(result, (preview_w, preview_h), interpolation=cv2.INTER_AREA)
        preview_rgb = np.right_shift(resized16, 8).astype(np.uint8)
        labeled_rgb = cv2.resize(full_labeled_rgb, (preview_w, preview_h), interpolation=cv2.INTER_AREA)
        return (
            "exact_preview", signature, preview_rgb, labeled_rgb,
            full_rgb, full_labeled_rgb, included, (width, height),
        )

    def _request_global_preview(self, signature: str) -> None:
        if getattr(self, "candidate_batch_active", False):
            return
        if getattr(self, "object_roi_pending_boxes", None):
            return
        if signature == getattr(self, "global_preview_failed_signature", None):
            return
        if getattr(self, "_parameter_busy", False) or getattr(self, "_parameter_pending", {}):
            return
        # Coalesce rapid slider/point edits before starting an expensive worker.
        # A running worker remains single-instance and its stale result is discarded.
        if self.preview_base is None or self.global_preview_loading_signature is not None:
            return
        self.global_preview_pending_signature = signature
        if self.global_preview_request_after_id is not None:
            try:
                self.after_cancel(self.global_preview_request_after_id)
            except tk.TclError:
                pass
        self.global_preview_request_after_id = self.after(220, self._start_global_preview_request)

    def _start_global_preview_request(self) -> None:
        if getattr(self, "candidate_batch_active", False):
            self.global_preview_request_after_id = None
            return
        if getattr(self, "object_roi_pending_boxes", None):
            self.global_preview_request_after_id = None
            self.global_preview_pending_signature = None
            return
        if getattr(self, "_parameter_busy", False) or getattr(self, "_parameter_pending", {}):
            return
        self.global_preview_request_after_id = None
        signature = self.global_preview_pending_signature
        self.global_preview_pending_signature = None
        if (
            signature is None or self.preview_base is None
            or self.global_preview_loading_signature is not None
            or signature != self._global_preview_state_signature()
            or signature == self.global_preview_signature
            or signature == getattr(self, "global_preview_failed_signature", None)
        ):
            return
        self.background_tasks.cancel("neighbor_prefetch")
        self.global_preview_failed_signature = None
        marked = {
            Path(key): self._clone_strokes(values)
            for key, values in self.strokes.items()
            if key in self.pairs and values
        }
        self.global_preview_loading_signature = signature
        self.global_preview_generation = getattr(self, "global_preview_generation", 0) + 1
        generation = self.global_preview_generation
        self.status.set(f"正在生成融合预览：合成 {len(marked)} 张已标记图片…")
        self._run_scheduled_worker(
            "global_preview_task", self._global_preview_worker_scheduled,
            signature, generation, self.preview_base, marked,
            {key: value.copy() for key, value in self.image_adjustments.items()},
            self.adjustment_defaults.copy(), self.blend_mode.get(),
            {str(path): self.original_sources.get(str(path), path) for path in marked},
        )

    def _global_preview_worker_scheduled(self, token: CancellationToken, *args):
        return self._global_preview_worker(*args, cancellation_token=token)

    def _global_preview_worker(
        self, signature: str, generation: int, base_preview: np.ndarray,
        marked: dict[Path, list[Stroke]], adjustments: dict[str, dict],
        adjustment_defaults: dict, blend_mode: str, original_paths: dict[str, Path],
        cancellation_token: CancellationToken | None = None,
    ):
        if not marked:
            # An untouched project already displays its clean base at source
            # resolution. Do not allocate another full frame or decode layers.
            return "global_preview", signature, base_preview, base_preview, 0
        result = base_preview.copy()
        preview_height, preview_width = result.shape[:2]
        total = max(1, len(marked))
        included = 0
        preview_annotations = []
        last_partial = 0.0
        for index, (source_path, strokes) in enumerate(marked.items(), start=1):
            if (
                (cancellation_token is not None and cancellation_token.cancelled)
                or generation != getattr(self, "global_preview_generation", generation)
            ):
                return "global_preview_cancelled", signature
            original_path = original_paths.get(str(source_path), source_path)
            aligned_preview = MeteorComposer._cached_layer_preview(
                self,
                source_path, preview_width, preview_height
            )
            original_preview = MeteorComposer._cached_layer_preview(
                self,
                original_path, preview_width, preview_height
            )
            if cancellation_token is not None and cancellation_token.cancelled:
                return "global_preview_cancelled", signature
            full_width, full_height, _depth, _channels = image_info(source_path)
            if aligned_preview is None or original_preview is None:
                aligned, original = read_uint16_pair(source_path, original_path)
                full_height, full_width = aligned.shape[:2]
                if aligned.shape[:2] != (preview_height, preview_width) and source_path == original_path:
                    aligned = place_source_on_canvas(aligned, preview_height, preview_width)
                    full_height, full_width = aligned.shape[:2]
                original = place_source_on_canvas(original, full_height, full_width)
                aligned_preview = np.right_shift(cv2.resize(
                    aligned, (preview_width, preview_height), interpolation=cv2.INTER_AREA
                ), 8).astype(np.uint8)
                original_preview = np.right_shift(cv2.resize(
                    original, (preview_width, preview_height), interpolation=cv2.INTER_AREA
                ), 8).astype(np.uint8)
                if hasattr(self, "preview_cache_lock") and hasattr(self, "layer_preview_cache"):
                    with self.preview_cache_lock:
                        for layer_path, layer_image in (
                            (source_path, aligned_preview), (original_path, original_preview),
                        ):
                            layer_stat = layer_path.stat()
                            key = (
                                str(layer_path), layer_stat.st_mtime_ns, layer_stat.st_size,
                                preview_width, preview_height,
                            )
                            self._store_layer_preview_locked(key, layer_image)
            scale_to_preview = preview_width / max(1, full_width)
            scaled = [scaled_stroke_copy(item, scale_to_preview) for item in strokes]
            adjustment = {**adjustment_defaults, **adjustments.get(str(source_path), {})}
            result, mask = compose_meteor_sources(
                aligned_preview, original_preview, result, scaled,
                bool(adjustment["match_exposure"]), bool(adjustment["curve_enabled"]),
                float(adjustment["curve_shadows"]), float(adjustment["curve_highlights"]),
                blend_mode, bool(adjustment.get("preserve_brightness", True)),
                float(adjustment.get("meteor_brightness", 100)),
                float(adjustment.get("background_cleanup", 70)),
                bool(adjustment.get("auto_optimize", True)),
                background=base_preview,
            )
            if cancellation_token is not None and cancellation_token.cancelled:
                return "global_preview_cancelled", signature
            if np.any(mask > 0.001):
                included += 1
                preview_annotations.extend(meteor_source_annotations(
                    source_path.stem, scaled, preview_width, preview_height,
                    False, mask,
                ))
            now = time.monotonic()
            if index == 1 or index == len(marked) or now - last_partial >= 0.65:
                partial = result.copy()
                partial_labeled, _records = annotate_meteor_sources(
                    partial, preview_annotations
                )
                self.work_queue.put((
                    "global_preview_partial", signature, partial, partial_labeled,
                    index, len(marked), included,
                ))
                last_partial = now
            self.work_queue.put((
                "progress", index / total * 100,
                f"正在生成融合预览 {index}/{len(marked)}：{source_path.name}",
            ))
        labeled, _records = annotate_meteor_sources(result, preview_annotations)
        return "global_preview", signature, result, labeled, included

    def _render_preview(self) -> None:
        if getattr(self, "candidate_batch_active", False):
            # Keep the already presented canvas stable while detection owns the
            # working set. Candidate progress does not require recomposition.
            return
        mode = self.view_mode.get()
        shared_composite = mode in {"blend", "labeled"} and self._uses_shared_base()
        if self.preview_base is None or (self.preview_source is None and not shared_composite):
            return
        height, width = (
            self.preview_source.shape[:2]
            if self.preview_source is not None else self.preview_base.shape[:2]
        )
        scale_to_preview = width / max(1, self.current_dims[0])
        scaled_strokes = [scaled_stroke_copy(item, scale_to_preview)
                          for item in self.strokes.get(str(self.current_path), [])]
        preview_mask_strokes = scaled_strokes
        live_stroke = self.live_erase_stroke
        if live_stroke is not None:
            preview_mask_strokes = [
                *scaled_strokes, self._preview_clone(live_stroke, self.current_dims[0])
            ]
        composite_mode = mode in {"blend", "labeled"}
        mask_edit_mode = mode == "source"
        self.preview_quality_status.set("当前画布：原始像素")
        self.preview_mask_overlay = None
        if mode == "base":
            shown = adjust_composite_base_exposure(
                self.preview_base, self.preview_base, self.base_exposure_tenths.get() / 10.0
            )
        elif composite_mode:
            exact_signature = self._exact_preview_state_signature()
            exact_full = (
                self.exact_labeled_preview_full_rgb
                if mode == "labeled" else self.exact_preview_full_rgb
            )
            exact_partial = (
                self.exact_labeled_preview_rgb if mode == "labeled" else self.exact_preview_rgb
            )
            exact_current = self.exact_preview_signature == exact_signature and exact_full is not None
            progressive_current = (
                self.exact_preview_loading_signature == exact_signature and exact_partial is not None
            )
            if exact_current:
                shown = exact_full
                self.preview_quality_status.set("当前画布：原始像素")
                self.exact_preview_status.set(f"精准预览：有效（{shown.shape[1]}×{shown.shape[0]}）")
            elif progressive_current and exact_partial.shape[:2] == self.preview_base.shape[:2]:
                shown = exact_partial
                self.preview_quality_status.set("当前画布：精准预览正在逐张累积…")
            else:
                # The progressive exact frame is intentionally smaller. Showing
                # it on the main canvas changed the image dimensions twice and
                # made every view switch appear to zoom by itself. Keep the
                # full-size fast composite visible until the exact full frame is
                # ready; progress remains visible in the status bar.
                global_signature = self._global_preview_state_signature()
                if self.global_preview_signature != global_signature:
                    self._request_global_preview(global_signature)
                fast = (
                    self.global_labeled_preview_rgb if mode == "labeled"
                    else self.global_preview_rgb
                )
                if mode == "labeled" and fast is None and self.global_preview_rgb is not None:
                    fast, _records = annotate_meteor_sources(
                        self.global_preview_rgb, self._global_annotations_from_state()
                    )
                    self.global_labeled_preview_rgb = fast
                pending_exposure = getattr(self, "base_exposure_pending_key", None) is not None
                shown = (
                    self.exact_preview_full_rgb if pending_exposure and self.exact_preview_full_rgb is not None
                    else fast if fast is not None else self.preview_base
                )
                self.preview_quality_status.set("当前画布：原始像素 · 后台精准更新中…")
                self._schedule_automatic_exact_preview()
            if not exact_current and not getattr(self, "base_exposure_pending_key", None) and not (
                progressive_current and exact_partial.shape[:2] == self.preview_base.shape[:2]
            ):
                shown = adjust_composite_base_exposure(
                    shown, self.preview_base, self.base_exposure_tenths.get() / 10.0
                )
        else:
            shown = self.preview_source
            # The original TIFF remains intact at the old position. For geometrically
            # transformed meteors, also render a non-destructive copy at the new
            # position so the source view explains exactly what will be composited.
            if any(stroke_is_transformed(item) for item in scaled_strokes if not item.erase):
                reference_strokes = []
                for item in scaled_strokes:
                    if normalized_source_mode(item) != self._current_source_mode():
                        continue
                    preview_item = replace(item, points=item.points.copy())
                    preview_item.brightness_override = None
                    preview_item.background_cleanup_override = None
                    preview_item.saturation_override = None
                    preview_item.preserve_brightness_override = None
                    preview_item.match_exposure_override = None
                    preview_item.blend_mode_override = None
                    reference_strokes.append(preview_item)
                if reference_strokes:
                    shown, _reference_mask = compose_meteor_objects(
                        self.preview_source, shown, reference_strokes,
                        False, False, 0, 0, "普通粘贴", False, 100, 0, False,
                    )
        mask_crop = None
        if mask_edit_mode:
            current_mode = self._current_source_mode()
            self.source_mask_overlay_strokes = tuple(
                item for item in preview_mask_strokes
                if normalized_source_mode(item) == current_mode
            )
            # Do not call transformed_mask_crop here.  Its union must span every
            # source-mask stroke, which is often most of an 8K canvas.  The
            # presentation path below builds the same ordered alpha only for the
            # visible viewport.
            self.source_mask_overlay_revision += 1
            self.source_mask_viewport_cache = None
        elif mode == "blend":
            self._refresh_blend_mask_overlay()
            mask_crop = self.preview_mask_overlay
        if mask_crop is not None:
            mask, (mx0, my0, mx1, my1) = mask_crop
            if np.any(mask > 0.001):
                self.preview_mask_overlay = mask_crop
        self._present_preview_image(shown, composite_mode, mask_edit_mode)

    def _force_refresh_composite(self) -> None:
        """Explicitly rebuild the visible shared composite without editing state."""
        if self.force_refresh_active or self.view_mode.get() not in {"blend", "labeled"}:
            return
        self.force_refresh_active = True
        self.background_tasks.cancel("object_roi")
        self.object_roi_pending_boxes = []
        self.region_clear_roi_queue = []
        self._cancel_deferred_full_preview_work()
        self.global_preview_generation += 1
        self.exact_preview_generation += 1
        self.background_tasks.cancel("global_preview_task")
        self.background_tasks.cancel("exact_preview_task")
        self.global_preview_signature = None
        self.global_preview_loading_signature = None
        self.exact_preview_signature = None
        self.exact_preview_loading_signature = None
        self.status.set("正在刷新完整融合预览…")
        self._render_preview()
        def release_when_settled():
            if (self.background_tasks.active_count("global_preview_task")
                    or self.background_tasks.active_count("exact_preview_task")
                    or self.global_preview_request_after_id is not None
                    or self.exact_preview_request_after_id is not None):
                self.after(100, release_when_settled)
                return
            self.force_refresh_active = False
        self.after(100, release_when_settled)

    def _force_refresh_with_feedback(self) -> None:
        """Run the explicit refresh once and keep its accelerator discoverable."""
        if not self.composite_panel.winfo_ismapped() or self.force_refresh_active:
            return
        self._force_refresh_composite()
        if self.force_refresh_active:
            self.status.set("正在刷新完整融合预览（F5）…")

    def _refresh_blend_mask_overlay(self) -> None:
        """Prepare only the selected photo's destination mask, never blend pixels."""
        self.preview_mask_overlay = None
        if self.view_mode.get() != "blend" or self.preview_base is None:
            return
        selection = self.tree.selection()
        key = (str(self.files[int(selection[0])])
               if selection and 0 <= int(selection[0]) < len(self.files)
               else str(self.current_path) if self.current_path else None)
        if key is None:
            return
        full_width = self._object_canvas_width(key)
        auto_enabled = bool(self.adjustment_defaults.get("auto_optimize", True))
        strokes = [replace(self._preview_clone(item, full_width), star_removal=0.0)
                   for item in self.strokes.get(key, [])]
        source = self.preview_base[:, :, 0]
        fragments = []
        seen_groups = set()
        for index, item in enumerate(strokes):
            if item.group_id is not None:
                if item.group_id in seen_groups:
                    continue
                seen_groups.add(item.group_id)
                members = [i for i, other in enumerate(strokes) if other.group_id == item.group_id]
                transformed = transformed_group_crop(
                    source, strokes, members, fast=True, auto_optimize=auto_enabled,
                )
                erase = False
            else:
                transformed = transformed_object_crop(
                    source, auto_optimized_stroke(item, auto_enabled), fast=True,
                )
                erase = item.erase
            if transformed is not None:
                fragments.append((erase, transformed[1], transformed[3]))
        if not fragments:
            return
        x0 = min(box[0] for _erase, _alpha, box in fragments)
        y0 = min(box[1] for _erase, _alpha, box in fragments)
        x1 = max(box[2] for _erase, _alpha, box in fragments)
        y1 = max(box[3] for _erase, _alpha, box in fragments)
        mask = np.zeros((y1 - y0, x1 - x0), np.float32)
        for erase, alpha, (fx0, fy0, fx1, fy1) in fragments:
            target = mask[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0]
            if erase:
                target *= 1.0 - alpha
            else:
                np.maximum(target, alpha, out=target)
        self.preview_mask_overlay = (mask, (x0, y0, x1, y1))

    def _canvas_fit_scale(self) -> float:
        if self.preview_rgb is None:
            return 1.0
        height, width = self.preview_rgb.shape[:2]
        return min(
            max(1, self.canvas.winfo_width()) / max(1, width),
            max(1, self.canvas.winfo_height()) / max(1, height),
        )

    def _canvas_view_origin(self) -> tuple[float, float]:
        return (
            self.canvas_center_x - self.canvas.winfo_width() / (2.0 * self.canvas_zoom),
            self.canvas_center_y - self.canvas.winfo_height() / (2.0 * self.canvas_zoom),
        )

    def _clamp_canvas_center(self) -> None:
        if self.preview_rgb is None:
            return
        height, width = self.preview_rgb.shape[:2]
        half_w = self.canvas.winfo_width() / (2.0 * self.canvas_zoom)
        half_h = self.canvas.winfo_height() / (2.0 * self.canvas_zoom)
        self.canvas_center_x = (
            width / 2.0 if half_w >= width / 2.0
            else float(np.clip(self.canvas_center_x, half_w, width - half_w))
        )
        self.canvas_center_y = (
            height / 2.0 if half_h >= height / 2.0
            else float(np.clip(self.canvas_center_y, half_h, height - half_h))
        )

    def _update_canvas_scrollbars(self) -> None:
        """Reflect the custom image viewport without moving canvas items."""
        bars = (
            (getattr(self, "canvas_x_scrollbar", None), 1, "x"),
            (getattr(self, "canvas_y_scrollbar", None), 0, "y"),
        )
        for bar, axis, direction in bars:
            if bar is None:
                continue
            if self.preview_rgb is None:
                bar.set(0.0, 1.0)
                bar.state(["disabled"])
                continue
            extent = float(self.preview_rgb.shape[axis])
            allocation = self.canvas.winfo_width() if direction == "x" else self.canvas.winfo_height()
            visible = max(1.0, allocation / max(1e-9, self.canvas_zoom))
            if visible >= extent - 1e-6:
                bar.set(0.0, 1.0)
                bar.state(["disabled"])
                continue
            center = self.canvas_center_x if direction == "x" else self.canvas_center_y
            first = float(np.clip((center - visible / 2.0) / extent, 0.0, 1.0))
            bar.set(first, min(1.0, first + visible / extent))
            bar.state(["!disabled"])

    def _canvas_scroll(self, direction: str, *args: str) -> None:
        if self.preview_rgb is None or not args:
            return
        extent = float(self.preview_rgb.shape[1 if direction == "x" else 0])
        allocation = self.canvas.winfo_width() if direction == "x" else self.canvas.winfo_height()
        visible = max(1.0, allocation / max(1e-9, self.canvas_zoom))
        if visible >= extent:
            return
        center = self.canvas_center_x if direction == "x" else self.canvas_center_y
        origin = center - visible / 2.0
        if args[0] == "moveto" and len(args) >= 2:
            origin = float(args[1]) * extent
        elif args[0] == "scroll" and len(args) >= 3:
            step = visible * 0.9 if args[2] == "pages" else 40.0 / self.canvas_zoom
            origin += int(args[1]) * step
        else:
            return
        center = float(np.clip(origin, 0.0, extent - visible)) + visible / 2.0
        if direction == "x":
            self.canvas_center_x = center
        else:
            self.canvas_center_y = center
        self.canvas_fit_mode = False
        self._clamp_canvas_center()
        self._update_canvas_scrollbars()
        self._queue_interactive_canvas_redraw()

    def _redraw_canvas_only(self, interactive: bool = False) -> None:
        if self.preview_rgb is None:
            return
        mode = self.view_mode.get()
        self._present_preview_image(
            self.preview_rgb, mode in {"blend", "labeled"}, mode == "source",
            interactive=interactive,
        )

    def _queue_interactive_canvas_redraw(self) -> None:
        """Coalesce wheel/pan bursts and refine once interaction becomes idle."""
        if self.canvas_interactive_after_id is None:
            self.canvas_interactive_after_id = self.after_idle(self._run_interactive_canvas_redraw)
        if self.canvas_refine_after_id is not None:
            try:
                self.after_cancel(self.canvas_refine_after_id)
            except tk.TclError:
                pass
        self.canvas_refine_after_id = self.after(160, self._refine_interactive_canvas)

    def _run_interactive_canvas_redraw(self) -> None:
        self.canvas_interactive_after_id = None
        self._redraw_canvas_only(interactive=True)

    def _refine_interactive_canvas(self) -> None:
        self.canvas_refine_after_id = None
        self._redraw_canvas_only(interactive=False)

    def _canvas_fit(self) -> None:
        if self.preview_rgb is None:
            return
        height, width = self.preview_rgb.shape[:2]
        self.canvas_center_x = width / 2.0
        self.canvas_center_y = height / 2.0
        self.canvas_zoom = self._canvas_fit_scale()
        self.canvas_zoom_reason = "explicit-fit"
        self.canvas_fit_mode = True
        self.canvas_preserve_fit_once = False
        self.canvas_last_allocation = (
            max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        )
        self._redraw_canvas_only()

    def _canvas_fit_with_feedback(self) -> None:
        self._canvas_fit()
        self.status.set("适合窗口（F）")

    def _canvas_actual_size(self) -> None:
        if self.preview_rgb is None:
            return
        self.canvas_zoom = 1.0
        self.canvas_zoom_reason = "explicit-actual-size"
        self.canvas_fit_mode = False
        self._clamp_canvas_center()
        self._redraw_canvas_only()

    def _canvas_actual_size_with_feedback(self) -> None:
        self._canvas_actual_size()
        self.status.set("1:1 原始大小（1）")

    def _canvas_zoom_by(self, factor: float, anchor: tuple[int, int] | None = None) -> None:
        if self.preview_rgb is None:
            return
        canvas_w = max(1, self.canvas.winfo_width())
        canvas_h = max(1, self.canvas.winfo_height())
        anchor_x, anchor_y = anchor or (canvas_w // 2, canvas_h // 2)
        origin_x, origin_y = self._canvas_view_origin()
        image_x = origin_x + anchor_x / self.canvas_zoom
        image_y = origin_y + anchor_y / self.canvas_zoom
        minimum = min(1.0, self._canvas_fit_scale())
        self.canvas_zoom = float(np.clip(self.canvas_zoom * factor, minimum, 8.0))
        self.canvas_zoom_reason = "explicit-zoom"
        new_origin_x = image_x - anchor_x / self.canvas_zoom
        new_origin_y = image_y - anchor_y / self.canvas_zoom
        self.canvas_center_x = new_origin_x + canvas_w / (2.0 * self.canvas_zoom)
        self.canvas_center_y = new_origin_y + canvas_h / (2.0 * self.canvas_zoom)
        self.canvas_fit_mode = False
        self._clamp_canvas_center()
        self._update_canvas_scrollbars()
        self._queue_interactive_canvas_redraw()

    def _canvas_zoom_with_feedback(self, factor: float) -> None:
        self._canvas_zoom_by(factor)
        self.status.set("放大（+）" if factor > 1 else "缩小（-）")

    def _canvas_wheel(self, event) -> str:
        return self._canvas_wheel_steps(event, 1 if event.delta > 0 else -1)

    def _canvas_wheel_steps(self, event, steps: int) -> str:
        self._canvas_zoom_by(1.25 ** steps, (int(event.x), int(event.y)))
        return "break"

    def _canvas_pan_start_event(self, event, with_left: bool = False) -> str:
        self._cancel_region_clear()
        if (self.preview_rgb is None or self.size_drag is not None
                or self.active_points or self.object_drag_mode is not None):
            return "break"
        if self.canvas_pan_start is not None:
            return "break"
        # A click on the canvas takes keyboard focus back from an inspector
        # Entry, so B/E work after a temporary Space pan.
        self.canvas.focus_set()
        self.canvas_pan_start = (
            int(event.x), int(event.y), self.canvas_center_x, self.canvas_center_y
        )
        self.canvas_pan_with_left = with_left
        self.canvas_pan_button = 1 if with_left else 2
        self._clear_candidate_hover()
        try:
            self.canvas.grab_set()
        except tk.TclError:
            pass
        self._update_brush_cursor()
        self.canvas.configure(cursor="fleur")
        return "break"

    def _canvas_pan_move_event(self, event) -> str:
        if self.canvas_pan_start is None:
            return "break"
        start_x, start_y, center_x, center_y = self.canvas_pan_start
        self.canvas_center_x = center_x - (event.x - start_x) / self.canvas_zoom
        self.canvas_center_y = center_y - (event.y - start_y) / self.canvas_zoom
        self.canvas_fit_mode = False
        self._clamp_canvas_center()
        self._update_canvas_scrollbars()
        self._queue_interactive_canvas_redraw()
        return "break"

    def _canvas_pan_end_event(self, _event=None) -> str:
        if self.canvas_pan_start is None:
            return "break"
        self.canvas_pan_start = None
        self.canvas_pan_with_left = False
        self.canvas_pan_button = None
        try:
            if self.canvas.grab_current() is self.canvas:
                self.canvas.grab_release()
        except tk.TclError:
            pass
        self._update_brush_cursor()
        return "break"

    def _global_pan_release(self, event) -> str | None:
        if self.canvas_pan_start is not None and self.canvas_pan_button == int(event.num):
            return self._canvas_pan_end_event()
        return None

    def _pan_focus_out(self, event) -> None:
        if event.widget in {self, self.canvas}:
            self.space_pan_held = False
            self._canvas_pan_end_event()

    def _space_pan_press(self, _event=None) -> str | None:
        if self.size_drag is not None:
            return "break"
        self.space_pan_held = True
        focused = self.focus_get()
        if focused is not None and focused.winfo_class() in {
            "Entry", "TEntry", "Text", "TCombobox", "Spinbox", "TSpinbox", "Scale", "TScale"
        }:
            return None
        hovered = self.winfo_containing(self.winfo_pointerx(), self.winfo_pointery())
        if focused is not self.canvas and hovered is not self.canvas:
            return None
        if hovered is self.canvas:
            self._update_brush_cursor()
            self.canvas.configure(cursor="fleur")
        return "break"

    def _space_pan_release(self, _event=None) -> str | None:
        if not self.space_pan_held:
            return None
        self.space_pan_held = False
        was_panning = self.canvas_pan_with_left
        if was_panning and not self.hand_tool.get():
            self._canvas_pan_end_event()
        self._update_brush_cursor()
        focused = self.focus_get()
        if not was_panning and focused is not None and focused.winfo_class() in {
            "Entry", "TEntry", "Text", "TCombobox", "Spinbox", "TSpinbox", "Scale", "TScale"
        }:
            return None
        return "break"

    def _canvas_configure(self, event=None) -> None:
        if self.preview_rgb is None:
            return
        window_allocation = (max(1, self.winfo_width()), max(1, self.winfo_height()))
        window_resized = window_allocation != getattr(self, "canvas_fit_window_allocation", None)
        self.canvas_fit_window_allocation = window_allocation
        allocation = (
            max(1, int(getattr(event, "width", self.canvas.winfo_width()))),
            max(1, int(getattr(event, "height", self.canvas.winfo_height()))),
        )
        self.canvas_last_allocation = allocation
        # A window resize updates a persistent fit. Showing a setup or side
        # panel also changes the canvas allocation, but is not a zoom action.
        if self.canvas_fit_mode and window_resized:
            if self.canvas_fit_after_id is not None:
                try:
                    self.after_cancel(self.canvas_fit_after_id)
                except tk.TclError:
                    pass
            self.canvas_fit_after_id = self.after(70, self._apply_continuous_canvas_fit)
            return
        if self.canvas_fit_after_id is not None and not window_resized:
            try:
                self.after_cancel(self.canvas_fit_after_id)
            except tk.TclError:
                pass
            self.canvas_fit_after_id = None
        self._clamp_canvas_center()
        self._redraw_canvas_only()

    def _apply_continuous_canvas_fit(self) -> None:
        self.canvas_fit_after_id = None
        if not self.canvas_fit_mode or self.preview_rgb is None:
            return
        height, width = self.preview_rgb.shape[:2]
        self.canvas_center_x = width / 2.0
        self.canvas_center_y = height / 2.0
        self.canvas_zoom = self._canvas_fit_scale()
        self.canvas_zoom_reason = "continuous-fit"
        self.canvas_last_allocation = (max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height()))
        self._redraw_canvas_only()

    def _source_mask_overlay_for_viewport(
        self, crop_box: tuple[int, int, int, int],
    ) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
        """Return ordered source-mask alpha for one displayed image viewport.

        A source view must show the same union/subtraction order as export, but
        it never needs a float alpha canvas for pixels outside the viewport.  In
        particular, fifty thin trails scattered around a 7952×5304 frame used to
        create a ~160 MiB temporary mask after every completed brush stroke.
        """
        if self.preview_source is None or not self.source_mask_overlay_strokes:
            return None
        x0, y0, x1, y1 = crop_box
        key = (self.source_mask_overlay_revision, x0, y0, x1, y1)
        cached = self.source_mask_viewport_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        if x1 <= x0 or y1 <= y0:
            self.source_mask_viewport_cache = (key, None)
            return None
        native_width = self.preview_source.shape[1]
        native_height = self.preview_source.shape[0]
        crop_area = (x1 - x0) * (y1 - y0)
        # At fit-to-window the logical viewport is the entire 8K frame even
        # though it occupies about a million screen pixels.  Build alpha on a
        # compact virtual canvas in that case.  At 1:1/zoomed editing, retain
        # native alpha so brush edges remain exact.
        virtual_scale = 1.0
        if crop_area > 3_000_000:
            virtual_scale = min(1.0, (1_500_000.0 / max(1, native_width * native_height)) ** 0.5)
        if virtual_scale < 0.999:
            virtual_width = max(1, int(round(native_width * virtual_scale)))
            virtual_height = max(1, int(round(native_height * virtual_scale)))
            source_plane = np.zeros((virtual_height, virtual_width), dtype=np.uint8)
            work_x0 = int(round(x0 * virtual_scale))
            work_y0 = int(round(y0 * virtual_scale))
            work_x1 = max(work_x0 + 1, int(round(x1 * virtual_scale)))
            work_y1 = max(work_y0 + 1, int(round(y1 * virtual_scale)))
            strokes = tuple(scaled_stroke_copy(item, virtual_scale)
                            for item in self.source_mask_overlay_strokes)
        else:
            # Alpha construction is independent of RGB pixels.  Passing one
            # source channel avoids making a three-channel temporary per stroke.
            source_plane = self.preview_source[:, :, 0]
            work_x0, work_y0, work_x1, work_y1 = x0, y0, x1, y1
            strokes = self.source_mask_overlay_strokes
        alpha_view = np.zeros((work_y1 - work_y0, work_x1 - work_x0), dtype=np.float32)
        for stroke in strokes:
            prepared = replace(stroke, star_removal=0.0)
            extent = transformed_object_crop(source_plane, prepared, bounds_only=True)
            if extent is None:
                continue
            sx0, sy0, sx1, sy1 = extent[3]
            ix0, iy0 = max(work_x0, sx0), max(work_y0, sy0)
            ix1, iy1 = min(work_x1, sx1), min(work_y1, sy1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            transformed = transformed_object_crop(source_plane, prepared, fast=True)
            if transformed is None:
                continue
            _patch, alpha, _validity, (sx0, sy0, sx1, sy1) = transformed
            ix0, iy0 = max(work_x0, sx0), max(work_y0, sy0)
            ix1, iy1 = min(work_x1, sx1), min(work_y1, sy1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            target = alpha_view[iy0-work_y0:iy1-work_y0, ix0-work_x0:ix1-work_x0]
            fragment = alpha[iy0-sy0:iy1-sy0, ix0-sx0:ix1-sx0]
            if stroke.erase:
                target *= 1.0 - fragment
            else:
                np.maximum(target, fragment, out=target)
        result = ((alpha_view, crop_box) if np.any(alpha_view > 0.001) else None)
        self.source_mask_viewport_cache = (key, result)
        return result

    def _present_preview_image(
        self, shown: np.ndarray, composite_mode: bool, mask_edit_mode: bool = False,
        interactive: bool = False,
    ) -> None:
        same_frame = shown is self.preview_rgb
        if not same_frame:
            self.preview_frame_serial += 1
        self.preview_rgb = shown
        canvas_w = max(10, self.canvas.winfo_width())
        canvas_h = max(10, self.canvas.winfo_height())
        h, w = self.preview_rgb.shape[:2]
        initial_frame = self.canvas_image_shape is None
        if self.canvas_image_shape != (h, w):
            previous_shape = self.canvas_image_shape
            if previous_shape is not None:
                old_h, old_w = previous_shape
                self.canvas_center_x = self.canvas_center_x / max(1, old_w) * w
                self.canvas_center_y = self.canvas_center_y / max(1, old_h) * h
                # Preserve the same normalized field of view when a background
                # render changes resolution. View buttons must not zoom or jump.
                self.canvas_zoom *= old_w / max(1, w)
                self.canvas_zoom_reason = "frame-resolution-preserve"
            else:
                self.canvas_center_x = w / 2.0
                self.canvas_center_y = h / 2.0
            self.canvas_image_shape = (h, w)
        preserve_fit = self.canvas_fit_mode and self.canvas_preserve_fit_once
        self.canvas_preserve_fit_once = False
        if self.canvas_fit_mode and initial_frame and not preserve_fit:
            self.canvas_zoom = self._canvas_fit_scale()
            self.canvas_zoom_reason = "first-frame-fit"
            self.canvas_center_x = w / 2.0
            self.canvas_center_y = h / 2.0
        self._clamp_canvas_center()
        self._update_canvas_scrollbars()
        origin_x, origin_y = self._canvas_view_origin()
        crop_x0 = max(0, int(np.floor(origin_x)))
        crop_y0 = max(0, int(np.floor(origin_y)))
        crop_x1 = min(w, int(np.ceil(origin_x + canvas_w / self.canvas_zoom)))
        crop_y1 = min(h, int(np.ceil(origin_y + canvas_h / self.canvas_zoom)))
        if crop_x1 <= crop_x0 or crop_y1 <= crop_y0:
            return
        dw = max(1, int(round((crop_x1 - crop_x0) * self.canvas_zoom)))
        dh = max(1, int(round((crop_y1 - crop_y0) * self.canvas_zoom)))
        viewport_key = (
            self.preview_frame_serial, crop_x0, crop_y0, crop_x1, crop_y1, dw, dh
        )
        cached_view = self.viewport_cache.get(viewport_key)
        if cached_view is not None:
            image = cached_view[0]
            self.last_viewport_render_source = "exact-cache"
            self.viewport_cache.move_to_end(viewport_key)
        else:
            image = None
            if interactive:
                # Reproject a previously rendered, wider viewport while the
                # wheel/pan gesture is active. This touches roughly one screen
                # of pixels instead of resampling a 42 MP source on every event.
                for candidate_key in reversed(self.viewport_cache):
                    serial, sx0, sy0, sx1, sy1, _sdw, _sdh = candidate_key
                    if (
                        serial == self.preview_frame_serial
                        and sx0 <= crop_x0 and sy0 <= crop_y0
                        and sx1 >= crop_x1 and sy1 >= crop_y1
                    ):
                        source_image = self.viewport_cache[candidate_key][0]
                        scale_x = source_image.width / max(1, sx1 - sx0)
                        scale_y = source_image.height / max(1, sy1 - sy0)
                        source_box = (
                            max(0, int(np.floor((crop_x0 - sx0) * scale_x))),
                            max(0, int(np.floor((crop_y0 - sy0) * scale_y))),
                            min(source_image.width, int(np.ceil((crop_x1 - sx0) * scale_x))),
                            min(source_image.height, int(np.ceil((crop_y1 - sy0) * scale_y))),
                        )
                        if source_box[2] > source_box[0] and source_box[3] > source_box[1]:
                            image = source_image.crop(source_box)
                            if image.size != (dw, dh):
                                image = image.resize((dw, dh), Image.Resampling.BILINEAR)
                            self.last_viewport_render_source = "cached-ancestor"
                            break
            if image is None:
                self.last_viewport_render_source = "source-roi"
                source_view = self.preview_rgb[crop_y0:crop_y1, crop_x0:crop_x1]
                source_h, source_w = source_view.shape[:2]
                if (source_w, source_h) != (dw, dh):
                    interpolation = (
                        cv2.INTER_AREA if dw < source_w or dh < source_h else cv2.INTER_LINEAR
                    )
                    display_array = cv2.resize(source_view, (dw, dh), interpolation=interpolation)
                    image = Image.fromarray(display_array)
                else:
                    image = Image.fromarray(source_view)
                if not interactive:
                    byte_size = max(1, dw * dh * 3)
                    self.viewport_cache[viewport_key] = (image, byte_size)
                    self.viewport_cache.move_to_end(viewport_key)
                    self.viewport_cache_bytes += byte_size
                    while self.viewport_cache_bytes > self.viewport_cache_budget and len(self.viewport_cache) > 1:
                        _old_key, (_old_image, old_size) = self.viewport_cache.popitem(last=False)
                        self.viewport_cache_bytes -= old_size
        mask_overlay = self.preview_mask_overlay
        if mask_edit_mode and self.show_mask.get():
            mask_overlay = self._source_mask_overlay_for_viewport(
                (crop_x0, crop_y0, crop_x1, crop_y1)
            )
        if (mask_edit_mode or (composite_mode and self.view_mode.get() == "blend")) \
                and self.show_mask.get() and mask_overlay is not None:
            mask, (mx0, my0, mx1, my1) = mask_overlay
            ix0, iy0 = max(crop_x0, mx0), max(crop_y0, my0)
            ix1, iy1 = min(crop_x1, mx1), min(crop_y1, my1)
            if ix1 > ix0 and iy1 > iy0:
                sx = dw / max(1, crop_x1 - crop_x0)
                sy = dh / max(1, crop_y1 - crop_y0)
                dx0 = max(0, int(round((ix0 - crop_x0) * sx)))
                dy0 = max(0, int(round((iy0 - crop_y0) * sy)))
                dx1 = min(dw, int(round((ix1 - crop_x0) * sx)))
                dy1 = min(dh, int(round((iy1 - crop_y0) * sy)))
                if dx1 > dx0 and dy1 > dy0:
                    alpha = mask[iy0 - my0:iy1 - my0, ix0 - mx0:ix1 - mx0]
                    alpha = cv2.resize(
                        alpha, (dx1 - dx0, dy1 - dy0), interpolation=cv2.INTER_AREA
                    )
                    alpha = (np.clip(alpha, 0.0, 1.0) * 0.55)[..., None]
                    display = np.asarray(image).copy()
                    region = display[dy0:dy1, dx0:dx1].astype(np.float32)
                    red = np.empty_like(region)
                    red[:] = (255, 35, 25)
                    display[dy0:dy1, dx0:dx1] = np.clip(
                        region * (1.0 - alpha) + red * alpha, 0, 255
                    ).astype(np.uint8)
                    image = Image.fromarray(display)
        draw_x = int(round((crop_x0 - origin_x) * self.canvas_zoom))
        draw_y = int(round((crop_y0 - origin_y) * self.canvas_zoom))
        full_x0 = draw_x - crop_x0 * self.canvas_zoom
        full_y0 = draw_y - crop_y0 * self.canvas_zoom
        self.display_box = (
            full_x0, full_y0, full_x0 + w * self.canvas_zoom,
            full_y0 + h * self.canvas_zoom,
        )
        reusable = False
        if (
            self.preview_photo is not None
            and self.preview_image_item is not None
            and self.preview_display_size == (dw, dh)
        ):
            try:
                reusable = bool(self.canvas.type(self.preview_image_item))
            except tk.TclError:
                reusable = False
        if reusable:
            # Keep the canvas image item alive. Deleting and recreating it made a
            # tiny local edit look like the entire photograph flashed/repainted.
            for item in self.canvas.find_all():
                if item != self.preview_image_item:
                    self.canvas.delete(item)
            self.preview_photo.paste(image)
            self.canvas.coords(self.preview_image_item, draw_x, draw_y)
        else:
            self.canvas.delete("all")
            self.preview_photo = ImageTk.PhotoImage(image)
            self.preview_image_item = self.canvas.create_image(
                draw_x, draw_y, anchor="nw", image=self.preview_photo, tags=("preview_image",)
            )
            self.preview_display_size = (dw, dh)
        self.canvas_zoom_label.set(f"{self.canvas_zoom * 100:.0f}%")
        self.context_highlight = None
        self.hover_candidate_items = []
        self.hover_candidate_index = None
        if composite_mode:
            self._draw_selected_object_overlay()
        if mask_edit_mode and self.show_mask.get():
            self._draw_candidate_guides()
            self._draw_mask_annotations()
            self._draw_transform_reference_guides()
        self._draw_region_clear_selection()
        self.cursor_items = []
        self._update_brush_cursor()
        if mask_edit_mode and self.cursor_position is not None and not self.active_points:
            self._update_candidate_hover(*self.cursor_position)

    def _draw_candidate_guides(self) -> None:
        """Keep every selectable AI candidate visible before it is chosen."""
        if not self.current_path:
            return
        x0, y0, x1, y1 = self.display_box
        threshold = self.candidate_thresholds.get(
            str(self.current_path), int(self.candidate_threshold.get())
        )
        for index, stroke in enumerate(self.candidates.get(str(self.current_path), [])):
            if stroke.locked or not stroke.points:
                continue
            transformed = transformed_stroke_points(stroke, *self.current_dims)
            points = [
                (x0 + px * (x1 - x0), y0 + py * (y1 - y0))
                for px, py in transformed
            ]
            score = int(stroke.auto_score or 0)
            color = "#55f29a" if score >= threshold else "#43c985"
            tags = ("candidate_guide", f"candidate_{index}")
            if len(points) == 1:
                px, py = points[0]
                self.canvas.create_oval(
                    px - 5, py - 5, px + 5, py + 5,
                    outline=color, width=2, dash=(4, 3), tags=tags,
                )
            else:
                coords = [coordinate for point in points for coordinate in point]
                self.canvas.create_line(
                    *coords, fill=color, width=2, dash=(7, 4),
                    capstyle="round", tags=tags,
                )
            px, py = points[len(points) // 2]
            self.canvas.create_text(
                px, py - 8, text=str(score), fill=color,
                font=("TkDefaultFont", 8, "bold"), tags=tags,
            )

    def _draw_mask_annotations(self) -> None:
        if not self.current_path:
            return
        x0, y0, x1, y1 = self.display_box
        for stroke in self.strokes.get(str(self.current_path), []):
            if stroke.erase or not stroke.points or (stroke.auto_score is None and not stroke.locked):
                continue
            transformed = transformed_stroke_points(stroke, *self.current_dims)
            px, py = transformed[len(transformed) // 2]
            label_parts = []
            if stroke.locked:
                label_parts.append("[锁]")
            if stroke.auto_score is not None:
                label_parts.append(f"{stroke.auto_score}分")
            self.canvas.create_text(
                x0 + px * (x1 - x0), y0 + py * (y1 - y0) - 12,
                text=" ".join(label_parts), fill="#ffe66d", font=("TkDefaultFont", 10, "bold")
            )

    def _draw_transform_reference_guides(self) -> None:
        """Show old geometry and transformed geometry together in the source view."""
        if not self.current_path:
            return
        x0, y0, x1, y1 = self.display_box
        for stroke in self.strokes.get(str(self.current_path), []):
            if stroke.erase or not stroke.points or not stroke_is_transformed(stroke):
                continue
            original = replace(stroke, points=stroke.points.copy())
            reset_stroke_geometry(original)
            original_points = transformed_stroke_points(original, *self.current_dims)
            moved_points = transformed_stroke_points(stroke, *self.current_dims)
            original_canvas = [
                (x0 + px * (x1 - x0), y0 + py * (y1 - y0)) for px, py in original_points
            ]
            moved_canvas = [
                (x0 + px * (x1 - x0), y0 + py * (y1 - y0)) for px, py in moved_points
            ]
            if len(original_canvas) == 1:
                ox, oy = original_canvas[0]
                self.canvas.create_oval(
                    ox - 7, oy - 7, ox + 7, oy + 7, outline="#55e6ff",
                    width=2, dash=(5, 4), tags=("transform_reference",),
                )
            else:
                self.canvas.create_line(
                    *(coordinate for point in original_canvas for coordinate in point),
                    fill="#55e6ff", width=3, dash=(8, 5), capstyle="round",
                    tags=("transform_reference",),
                )
            if len(moved_canvas) == 1:
                mx, my = moved_canvas[0]
                self.canvas.create_oval(
                    mx - 7, my - 7, mx + 7, my + 7, outline="#ff9635",
                    width=3, tags=("transform_reference",),
                )
            else:
                self.canvas.create_line(
                    *(coordinate for point in moved_canvas for coordinate in point),
                    fill="#ff9635", width=3, capstyle="round",
                    tags=("transform_reference",),
                )
            old_center = np.mean(np.asarray(original_canvas, dtype=np.float32), axis=0)
            new_center = np.mean(np.asarray(moved_canvas, dtype=np.float32), axis=0)
            if float(np.linalg.norm(new_center - old_center)) > 3.0:
                self.canvas.create_line(
                    float(old_center[0]), float(old_center[1]),
                    float(new_center[0]), float(new_center[1]),
                    fill="#55e6ff", width=2, arrow="last", dash=(5, 4),
                    tags=("transform_reference",),
                )
            self.canvas.create_text(
                float(new_center[0]), float(new_center[1]) - 16,
                text="[已人工变换] 橙=变换后  青虚线=原位置",
                fill="#ffb35c", font=("TkDefaultFont", 10, "bold"),
                tags=("transform_reference",),
            )

    def _tool_settings_changed(self) -> None:
        # A Shift anchor belongs to one tool and its current brush settings.
        self.shift_anchors.clear()
        self._update_brush_cursor()

    def _cursor_motion(self, event) -> None:
        self.cursor_position = (float(event.x), float(event.y))
        self._update_brush_cursor()
        if self.canvas_pan_start is not None or self.hand_tool.get() or self.space_pan_held:
            self._clear_candidate_hover()
            return
        if self.view_mode.get() in {"blend", "labeled"}:
            self._clear_candidate_hover()
            if self.selected_canvas_tool.get() == "region_clear":
                self.canvas.configure(cursor="crosshair")
                return
            if (self.view_mode.get() != "blend" or self.selected_object is None
                    or self.selected_canvas_tool.get() == "move"
                    or self._object_handle_at(event.x, event.y) is not None):
                self._update_object_cursor(event.x, event.y)
            return
        if self.view_mode.get() != "source":
            self._clear_candidate_hover()
            return
        if self.active_points:
            self._clear_candidate_hover()
            return
        now = time.monotonic()
        previous = self.last_candidate_hover_position
        if (
            previous is not None
            and now - self.last_candidate_hover_time < 0.03
            and np.hypot(event.x - previous[0], event.y - previous[1]) < 5.0
        ):
            return
        self.last_candidate_hover_time = now
        self.last_candidate_hover_position = (float(event.x), float(event.y))
        self._update_candidate_hover(event.x, event.y)

    def _cursor_leave(self, _event=None) -> None:
        self._finish_size_drag()
        self.alt_pressed_keys.clear()
        self._restore_alt_tool()
        self.cursor_position = None
        for item in self.cursor_items:
            self.canvas.delete(item)
        self.cursor_items = []
        self._clear_candidate_hover()
        self.canvas.configure(cursor="arrow")

    def _clear_candidate_hover(self) -> None:
        for item in self.hover_candidate_items:
            self.canvas.delete(item)
        self.hover_candidate_items = []
        self.hover_candidate_index = None

    def _find_candidate_near(self, canvas_x: float, canvas_y: float) -> int | None:
        if not self.current_path or self.preview_source is None:
            return None
        x0, y0, x1, y1 = self.display_box
        if not (x0 <= canvas_x <= x1 and y0 <= canvas_y <= y1):
            return None
        best_index = None
        best_distance = float("inf")
        for index, stroke in enumerate(self.candidates.get(str(self.current_path), [])):
            if stroke.locked or not stroke.points:
                continue
            transformed = transformed_stroke_points(stroke, *self.current_dims)
            points = [(x0 + px * (x1 - x0), y0 + py * (y1 - y0)) for px, py in transformed]
            if len(points) == 1:
                distance = float(np.hypot(canvas_x - points[0][0], canvas_y - points[0][1]))
            else:
                distance = min(
                    self._point_segment_distance(canvas_x, canvas_y, *start, *end)
                    for start, end in zip(points, points[1:])
                )
            if distance <= 14.0 and distance < best_distance:
                best_distance = distance
                best_index = index
        return best_index

    def _update_candidate_hover(self, canvas_x: float, canvas_y: float) -> None:
        # Keep the button alive while the pointer crosses the small gap from the
        # candidate line to the button. Previously Motion cleared it before the
        # subsequent click could reach the button area handled by the canvas.
        if self.hover_candidate_items:
            button_bbox = self.canvas.bbox("candidate_pick")
            if point_in_padded_bbox(canvas_x, canvas_y, button_bbox, padding=16.0):
                return
        index = self._find_candidate_near(canvas_x, canvas_y)
        if index is None:
            self._clear_candidate_hover()
            return
        if index == self.hover_candidate_index and self.hover_candidate_items:
            return
        self._clear_candidate_hover()
        self.hover_candidate_index = index
        candidate = self.candidates[str(self.current_path)][index]
        canvas_w = max(1, self.canvas.winfo_width())
        canvas_h = max(1, self.canvas.winfo_height())
        label = "＋"
        icon_x = min(canvas_w - 20, max(20, canvas_x + 28))
        icon_y = min(canvas_h - 17, max(17, canvas_y - 20))
        tag = "candidate_pick"
        rectangle = self.canvas.create_rectangle(
            icon_x - 15, icon_y - 14, icon_x + 15, icon_y + 14,
            fill="#176b3a", outline="#8dffb8", width=2, tags=(tag,)
        )
        text_item = self.canvas.create_text(
            icon_x, icon_y, text=label, fill="#ffffff", font=("TkDefaultFont", 9, "bold"), tags=(tag,)
        )
        self.hover_candidate_items = [rectangle, text_item]
        # The canvas widget owns the click. Binding the same press to both the
        # item tag and the canvas caused ordering differences across Tk builds:
        # one handler could redraw/delete the item before the other ran.

    def _pick_hover_candidate(self, _event=None):
        if not self.current_path or self.hover_candidate_index is None:
            return "break"
        key = str(self.current_path)
        pool = self.candidates.get(key, [])
        index = self.hover_candidate_index
        if not (0 <= index < len(pool)):
            return "break"
        candidate = pool[index]
        matching = next(
            (stroke for stroke in self.strokes.get(key, [])
             if stroke.auto_score == candidate.auto_score and stroke.points == candidate.points),
            None,
        )
        incremental = None
        if matching is not None:
            stroke_index = self.strokes[key].index(matching)
            before = replace(matching, points=matching.points.copy())
            matching.locked = True
            candidate.locked = True
            after = replace(matching, points=matching.points.copy())
            if before != after:
                self._record_edit(key, ("transform", stroke_index, (before, after)))
        else:
            candidate.locked = True
            values = self.strokes.setdefault(key, [])
            insert_at = next((i for i, stroke in enumerate(values) if stroke.erase), len(values))
            values.insert(insert_at, candidate)
            self._record_edit(key, ("add", insert_at, candidate))
            # The cached combined preview predates this object. Rebuild only its
            # footprint (and intersecting objects), treating the new stroke as
            # both the affected footprint and the current object to include.
            incremental = self._incremental_recomposed_object_image(
                (key, insert_at), candidate, include_selected=True
            )
        score = candidate.auto_score or 0
        button_box = self.canvas.bbox("candidate_pick")
        self._clear_candidate_hover()
        self.show_mask.set(True)
        self._update_candidate_summary(key)
        self._update_tree_status()
        if incremental is not None:
            self._commit_incremental_global_preview(
                incremental, validate=False, dirty_box=self.last_incremental_box
            )
            self.status.set(f"已加入并锁定 · {score} 分")
        else:
            self._render_preview()
            self.status.set(f"已加入并锁定 · {score} 分")
        self._schedule_autosave()
        if button_box:
            from action_icons import show_canvas_hint
            show_canvas_hint(self.canvas, "加入并锁定候选", (button_box[0], button_box[1]))
        return "break"

    def _update_brush_cursor(self) -> None:
        for item in self.cursor_items:
            self.canvas.delete(item)
        self.cursor_items = []
        if self.canvas_pan_start is not None or self.hand_tool.get() or self.space_pan_held:
            self.canvas.configure(cursor="fleur")
            return
        if (self.view_mode.get() in {"blend", "labeled"}
                and self.selected_canvas_tool.get() == "region_clear"):
            self.canvas.configure(cursor="crosshair")
            return
        selected_mask_mode = (
            self.view_mode.get() == "blend" and self.selected_object is not None
            and self.selected_canvas_tool.get() in {"paint", "erase"}
        )
        if (self.cursor_position is None or
                not (self.view_mode.get() == "source" and self.preview_source is not None
                     or selected_mask_mode)):
            self.canvas.configure(cursor="arrow")
            return
        x, y = self.size_drag_origin if self.size_drag_origin is not None else self.cursor_position
        x0, y0, x1, y1 = self.display_box
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            self.canvas.configure(cursor="arrow")
            return
        self.canvas.configure(cursor="none")
        pixel_scale = (x1 - x0) / max(1, self.current_dims[0])
        mode = self.size_drag[0] if self.size_drag is not None else self.edit_mode.get()
        width = int(self._mode_width_variable(mode).get())
        hard_radius = max(2.0, width * pixel_scale * 0.5)
        feather_radius = hard_radius + max(0.0, float(self.feather.get()) * pixel_scale)
        color = "#64d2ff" if mode == "erase" else "#ffffff"
        # A dark under-ring keeps the cursor visible over bright stars and terrain.
        self.cursor_items.append(self.canvas.create_oval(
            x - hard_radius - 1, y - hard_radius - 1, x + hard_radius + 1, y + hard_radius + 1,
            outline="#000000", width=3
        ))
        self.cursor_items.append(self.canvas.create_oval(
            x - hard_radius, y - hard_radius, x + hard_radius, y + hard_radius,
            outline=color, width=1
        ))
        if feather_radius > hard_radius + 1.0:
            self.cursor_items.append(self.canvas.create_oval(
                x - feather_radius, y - feather_radius, x + feather_radius, y + feather_radius,
                outline=color, width=1, dash=(3, 3)
            ))
        if mode == "erase":
            # Small tilted eraser glyph inside the size ring.
            self.cursor_items.append(self.canvas.create_polygon(
                x - 7, y + 2, x - 2, y - 6, x + 7, y - 1, x + 2, y + 7,
                fill="#64d2ff", outline="#000000", width=1
            ))
            self.cursor_items.append(self.canvas.create_line(
                x - 3, y + 4, x + 3, y - 4, fill="#ffffff", width=1
            ))
        else:
            center = 2.0
            self.cursor_items.append(self.canvas.create_oval(
                x - center, y - center, x + center, y + center, fill=color, outline="#000000"
            ))
        if self.size_drag is not None:
            label = self.canvas.create_text(
                x + hard_radius + 10, y - hard_radius - 5,
                text=f"{width} px", anchor="sw", fill=color,
                font=("TkDefaultFont", 10, "bold"),
            )
            box = self.canvas.bbox(label)
            right_edge = min(self.canvas.winfo_width() - 6, x1 - 6)
            left_edge = max(6, x0 + 6)
            if box is not None and box[2] > right_edge:
                self.canvas.coords(label, x - hard_radius - 10, y - hard_radius - 5)
                self.canvas.itemconfigure(label, anchor="se")
                box = self.canvas.bbox(label)
            if box is not None:
                self.canvas.move(
                    label, max(0, left_edge - box[0]) - max(0, box[2] - right_edge),
                    max(0, max(6, y0 + 6) - box[1]),
                )
            self.cursor_items.append(label)

    def _editable_object_refs(self) -> list[tuple[str, int]]:
        if self._uses_shared_base():
            sources = (
                (key, values) for key, values in self.strokes.items() if key in self.pairs
            )
        elif self.current_path:
            key = str(self.current_path)
            sources = ((key, self.strokes.get(key, [])),)
        else:
            sources = ()
        refs = []
        seen = set()
        for key, values in sources:
            for index, stroke in enumerate(values):
                if stroke.erase or not stroke.points:
                    continue
                identity = (key, stroke.group_id or f"stroke:{index}")
                if identity not in seen:
                    refs.append((key, index))
                    seen.add(identity)
        return refs

    def _group_member_indices(self, reference: tuple[str, int]) -> list[int]:
        key, index = reference
        values = self.strokes.get(key, [])
        if not (0 <= index < len(values)):
            return []
        group_id = values[index].group_id
        return ([i for i, item in enumerate(values) if item.group_id == group_id]
                if group_id is not None else [index])

    def _selected_stroke(self) -> Stroke | None:
        if self.selected_object is None:
            return None
        key, index = self.selected_object
        if key not in self.pairs:
            self.selected_object = None
            return None
        values = self.strokes.get(key, [])
        if not (0 <= index < len(values)) or values[index].erase:
            self.selected_object = None
            return None
        return values[index]

    def _object_canvas_geometry(
        self, reference: tuple[str, int], stroke_override: Stroke | None = None
    ) -> dict | None:
        key, index = reference
        values = self.strokes.get(key, [])
        if stroke_override is None:
            if not (0 <= index < len(values)):
                return None
            stroke = values[index]
        else:
            stroke = stroke_override
        if stroke.erase or not stroke.points:
            return None
        x0, y0, x1, y1 = self.display_box
        full_width, full_height = self.current_dims
        member_indices = self._group_member_indices(reference) if stroke.group_id else [index]
        group_originals = getattr(self, "object_drag_group_originals", None)
        group_values = group_originals if stroke_override is not None and group_originals is not None else values
        members = [group_values[i] for i in member_indices if i < len(group_values) and not group_values[i].erase]
        if stroke_override is not None and group_originals is None:
            members = [stroke_override]
        normalized = [point for item in members
                      for point in transformed_stroke_points(item, full_width, full_height)]
        points = np.asarray([
            (x0 + px * (x1 - x0), y0 + py * (y1 - y0)) for px, py in normalized
        ], dtype=np.float64)
        if not len(points):
            return None
        center = points.mean(axis=0)
        direction = points[-1] - points[0] if len(points) > 1 else np.asarray([1.0, 0.0])
        length = float(np.hypot(direction[0], direction[1]))
        axis = direction / length if length > 1e-6 else np.asarray([1.0, 0.0])
        normal = np.asarray([-axis[1], axis[0]])
        along = (points - center) @ axis
        across = (points - center) @ normal
        display_scale = (x1 - x0) / max(1, full_width)
        half_length = max(8.0, float(np.max(np.abs(along))) + 4.0)
        half_width = max(
            7.0,
            float(np.max(np.abs(across))) + max(item.width * item.width_scale for item in members) * display_scale * 0.5 + 4.0,
        )
        corners = [
            center - axis * half_length - normal * half_width,
            center + axis * half_length - normal * half_width,
            center + axis * half_length + normal * half_width,
            center - axis * half_length + normal * half_width,
        ]
        # Resize handles live outside the meteor body.  Previously eight handles
        # sat directly on a thin trail and used a 12 px hit radius, so an ordinary
        # move near the head/tail was frequently interpreted as a scale gesture.
        handle_length = half_length + 18.0
        handle_width = half_width + 18.0
        handles = {
            "length_start": center - axis * handle_length,
            "length_end": center + axis * handle_length,
            "width_neg": center - normal * handle_width,
            "width_pos": center + normal * handle_width,
            "scale_nw": center - axis * handle_length - normal * handle_width,
            "scale_ne": center + axis * handle_length - normal * handle_width,
            "scale_se": center + axis * handle_length + normal * handle_width,
            "scale_sw": center - axis * handle_length + normal * handle_width,
            "rotate": center - normal * (half_width + 42.0),
        }
        return {
            "points": points, "center": center, "axis": axis, "normal": normal,
            "half_length": half_length, "half_width": half_width, "corners": corners,
            "handles": handles, "display_scale": max(1e-9, display_scale),
        }

    def _set_selected_controls_state(self, has_selection: bool) -> None:
        for widget in self.selected_object_controls:
            state = ("readonly" if isinstance(widget, ttk.Combobox) else "normal") \
                if has_selection else "disabled"
            try:
                widget.configure(state=state)
            except tk.TclError:
                pass

    def _toggle_selected_advanced(self) -> None:
        self.selected_advanced_visible = not self.selected_advanced_visible
        for widget in self.selected_advanced_widgets:
            if self.selected_advanced_visible:
                widget.grid()
            else:
                widget.grid_remove()
        self.selected_more_button.configure(text="收起单颗设置" if self.selected_advanced_visible else "更多单颗设置")

    def _toggle_selected_cleanup(self) -> None:
        self.selected_cleanup_visible = not self.selected_cleanup_visible
        for widget in self.selected_cleanup_widgets:
            if self.selected_cleanup_visible:
                widget.grid()
            else:
                widget.grid_remove()
        self.selected_cleanup_button.configure(
            text="收起精细清理" if self.selected_cleanup_visible else "精细清理"
        )
        if self.selected_cleanup_visible:
            self.after_idle(self._show_selected_cleanup_in_view)

    def _show_selected_cleanup_in_view(self) -> None:
        canvas = self.selected_tools_tab._inspector_canvas
        content = self.selected_tools_tab._inspector_content
        canvas.update_idletasks()
        start = canvas.canvasy(0) + self.selected_cleanup_button.winfo_rooty() - canvas.winfo_rooty()
        total = max(1, content.winfo_reqheight())
        canvas.yview_moveto(min(1.0, max(0.0, start / total)))

    def _toggle_blend_advanced(self) -> None:
        """Expose infrequent project/image defaults without mixing their scope.

        These controls remain available for an intentional correction, but the
        first thing shown in the tab is always the filtered batch operation.
        This makes its target explicit and avoids two competing adjustment
        panels beside a selected meteor.
        """
        self.blend_advanced_visible = not self.blend_advanced_visible
        if self.blend_advanced_visible:
            content = getattr(self.blend_tools_tab, "_inspector_content", None)
            options = {"fill": "x", "pady": (7, 0), "before": self.blend_more_button}
            if content is not None:
                options["in_"] = content
            self.blend_advanced.pack(**options)
        else:
            self.blend_advanced.pack_forget()
        self.blend_more_button.configure(
            text="收起融合设置" if self.blend_advanced_visible else "更多融合设置"
        )

    def _refresh_batch_scope_summary(self, photos: int | None = None, meteors: int | None = None) -> None:
        """Keep the batch scope visible as material filters change."""
        if not hasattr(self, "batch_scope_summary"):
            return
        if photos is None or meteors is None:
            references = self.filtered_meteor_references()
            photos = len(self.filtered_keys())
            meteors = len(references)
        self.batch_scope_summary.set(f"将影响当前列表中的 {meteors} 颗流星")

    def _refresh_selected_source_labels(self, stroke: Stroke, key: str) -> None:
        image_values = self.image_adjustments.get(key, {})
        automatic = bool(self.adjustment_defaults.get("auto_optimize", True)) and stroke.auto_blend_enabled
        def inherited(field: str) -> str:
            return "当前图" if field in image_values else "全局"
        sources = {
            "亮度%": ("手动" if stroke.brightness_override is not None else
                       "自动" if automatic and stroke.auto_brightness is not None else
                       "待分析" if automatic else inherited("meteor_brightness")),
            "背景净化": ("手动" if stroke.background_cleanup_override is not None else
                         "自动" if automatic and stroke.auto_cleanup is not None else
                         "待分析" if automatic else inherited("background_cleanup")),
            "饱和度%": "手动" if stroke.saturation_override is not None else "默认",
            "保持亮部": ("手动" if stroke.preserve_brightness_override is not None else
                       inherited("preserve_brightness")),
            "局部曝光/颜色匹配": ("手动" if stroke.match_exposure_override is not None else
                              inherited("match_exposure")),
            "混合方式": "手动" if stroke.blend_mode_override is not None else "全局",
            "羽化px": "手动" if stroke.feather_manual else "自动" if automatic else "默认",
            "蒙版内去星%": "手动" if stroke.star_removal > 0 else "默认",
            "蒙版收缩%": "手动" if stroke.mask_choke > 0 else "默认",
            "黑场": ("手动" if stroke.black_point_override is not None else
                     "自动" if automatic and stroke.auto_black_point is not None else
                     "动态" if automatic else "关闭"),
        }
        for label, source in sources.items():
            self.selected_source_labels[label].set(f"{label} · {source}")

    def _load_selected_object_adjustments(self) -> None:
        stroke = self._selected_stroke()
        self.loading_selected_adjustments = True
        try:
            if stroke is None or self.selected_object is None:
                self.selected_object_summary.set("尚未选择流星")
                self.selected_auto_summary.set("自动参数：尚未分析")
                for label, text in self.selected_source_labels.items():
                    text.set(label)
                self._set_selected_controls_state(False)
                self.reset_selected_button.configure(state="disabled")
                self.selected_source_mode.set("对齐图")
                return
            key, index = self.selected_object
            image_values = {**self.adjustment_defaults, **self.image_adjustments.get(key, {})}
            prior = self.strokes.get(key, [])[:index]
            ordinal = 1 + len({item.group_id or f"stroke:{position}"
                               for position, item in enumerate(prior)
                               if not item.erase and item.points})
            transform_suffix = " · 已人工变换" if stroke_is_transformed(stroke) else ""
            source_suffix = " · 原始图" if normalized_source_mode(stroke) == "original" else " · 对齐图"
            self.selected_object_summary.set(f"{Path(key).stem} · 流星 {ordinal}{source_suffix}{transform_suffix}")
            self.selected_source_mode.set(
                "原始图" if normalized_source_mode(stroke) == "original" else "对齐图"
            )
            if not stroke.auto_blend_enabled:
                self.selected_auto_summary.set("自动参数：已关闭（使用原始/手动融合）")
            elif any(value is None for value in (
                stroke.auto_black_point, stroke.auto_cleanup,
                stroke.auto_brightness, stroke.auto_feather,
            )):
                self.selected_auto_summary.set("自动参数：动态标准值（建议执行原尺寸分析）")
            else:
                self.selected_auto_summary.set(
                    f"自动参数[{stroke.auto_strength}]：黑场 {stroke.auto_black_point:.2f} · "
                    f"净化 {stroke.auto_cleanup:.0f} · 亮度 {stroke.auto_brightness:.0f}% · "
                    f"有效羽化 {stroke.auto_feather}px"
                )
            self.reset_selected_button.configure(
                state="normal" if stroke_is_transformed(stroke) else "disabled"
            )
            self.selected_brightness.set(int(round(
                (
                    stroke.auto_brightness
                    if self.adjustment_defaults.get("auto_optimize", True)
                    and stroke.auto_blend_enabled and stroke.auto_brightness is not None
                    else image_values.get("meteor_brightness", 100)
                )
                if stroke.brightness_override is None else stroke.brightness_override
            )))
            self.selected_cleanup.set(int(round(
                (
                    stroke.auto_cleanup
                    if self.adjustment_defaults.get("auto_optimize", True)
                    and stroke.auto_blend_enabled and stroke.auto_cleanup is not None
                    else image_values.get("background_cleanup", 70)
                )
                if stroke.background_cleanup_override is None else stroke.background_cleanup_override
            )))
            self.selected_saturation.set(int(round(
                100 if stroke.saturation_override is None else stroke.saturation_override
            )))
            self.selected_preserve.set(bool(
                image_values.get("preserve_brightness", True)
                if stroke.preserve_brightness_override is None else stroke.preserve_brightness_override
            ))
            self.selected_match.set(bool(
                image_values.get("match_exposure", False)
                if stroke.match_exposure_override is None else stroke.match_exposure_override
            ))
            self.selected_blend.set(
                self.blend_mode.get() if stroke.blend_mode_override is None else stroke.blend_mode_override
            )
            # Show the actual painted edge. An older automatic mask can store
            # feather=3 while rendering at 31 px; the next slider gesture must
            # start from 31 and then become an exact manual value.
            self.selected_feather.set(int(auto_optimized_stroke(
                stroke, bool(self.adjustment_defaults.get("auto_optimize", True))
            ).feather))
            self.selected_star_removal.set(round(stroke.star_removal))
            self.selected_mask_choke.set(round(stroke.mask_choke))
            automatic_black = (
                float(stroke.auto_black_point)
                if self.adjustment_defaults.get("auto_optimize", True)
                and stroke.auto_blend_enabled and stroke.auto_black_point is not None
                else 0.0
            )
            black = automatic_black if stroke.black_point_override is None else stroke.black_point_override
            self.selected_black_point.set(float(np.clip(black, 0.0, 20.0)))
            self.selected_black_point_text.set(
                "动态" if stroke.black_point_override is None and automatic_black == 0.0
                and stroke.auto_blend_enabled and self.adjustment_defaults.get("auto_optimize", True)
                and stroke.auto_black_point is None
                else f"{self.selected_black_point.get():.2f}"
            )
            self._set_selected_controls_state(True)
            self._refresh_selected_source_labels(stroke, key)
        finally:
            self.loading_selected_adjustments = False

    def _selected_source_mode_changed(self, _event=None) -> None:
        if self.loading_selected_adjustments:
            return
        mode = "original" if self.selected_source_mode.get() == "原始图" else "aligned"
        self._set_selected_source_mode(mode)

    def _set_selected_source_mode(self, mode: str) -> None:
        stroke = self._selected_stroke()
        if stroke is None or self.selected_object is None:
            return
        key, index = self.selected_object
        mode = "original" if mode == "original" else "aligned"
        if mode == "original" and key not in self.original_sources:
            self.status.set("这张图片没有独立的原始图；当前图层本身就是原始状态")
            self.loading_selected_adjustments = True
            self.selected_source_mode.set("对齐图")
            self.loading_selected_adjustments = False
            return
        if normalized_source_mode(stroke) == mode:
            return
        before = replace(stroke, points=stroke.points.copy())
        stroke.source_mode = mode
        after = replace(stroke, points=stroke.points.copy())
        self._record_edit(key, ("source", index, (before, after)))
        incremental = self._incremental_parameter_change_image(before)
        if incremental is not None:
            self._commit_incremental_global_preview(
                incremental, validate=False, dirty_box=self.last_incremental_box
            )
        else:
            self._invalidate_global_preview()
            self._render_preview()
        self._update_tree_status_for_key(key)
        self._load_selected_object_adjustments()
        self._schedule_autosave()
        label = "原始图" if mode == "original" else "对齐图"
        self.status.set(f"当前流星已切换为{label}；其他流星保持原来的来源不变")

    def _selected_black_point_scale_changed(self, value: str) -> None:
        self.selected_black_point_text.set(f"{float(value):.2f}")
        self._selected_adjustment_changed(self.selected_black_point)

    def _commit_selected_black_point(self, _event=None) -> None:
        if self.loading_selected_adjustments:
            return
        try:
            value = float(self.selected_black_point_text.get())
        except ValueError:
            value = self.selected_black_point.get()
        value = round(float(np.clip(value, 0.0, 20.0)), 2)
        self.selected_black_point_text.set(f"{value:.2f}")
        self.selected_black_point.set(value)
        self._selected_adjustment_changed(self.selected_black_point)

    def _selected_adjustment_changed(self, edited: tk.Variable) -> None:
        if self.loading_selected_adjustments:
            return
        stroke = self._selected_stroke()
        if stroke is None or self.selected_object is None:
            return
        fields = (
            (self.selected_brightness, "brightness_override", float),
            (self.selected_cleanup, "background_cleanup_override", float),
            (self.selected_saturation, "saturation_override", float),
            (self.selected_preserve, "preserve_brightness_override", bool),
            (self.selected_match, "match_exposure_override", bool),
            (self.selected_blend, "blend_mode_override", str),
            (self.selected_feather, "feather", lambda value: int(round(value))),
            (self.selected_star_removal, "star_removal", float),
            (self.selected_mask_choke, "mask_choke", float),
            (self.selected_black_point, "black_point_override", lambda value: round(float(value), 2)),
        )
        matching = next(((field, convert) for variable, field, convert in fields if edited is variable), None)
        if matching is None:
            return
        field, convert = matching
        desired = convert(edited.get())
        effective_feather = auto_optimized_stroke(
            stroke, bool(self.adjustment_defaults.get("auto_optimize", True))
        ).feather if field == "feather" else None
        if (effective_feather if field == "feather" else getattr(stroke, field)) == desired:
            return
        key, index = self.selected_object
        members = self._group_member_indices(self.selected_object)
        if len(members) > 1:
            values = self.strokes[key]
            before_group = self._clone_strokes(values)
            feather_delta = int(desired) - effective_feather if field == "feather" else 0
            for member_index in members:
                member = values[member_index]
                if field == "feather":
                    prior = auto_optimized_stroke(
                        member, bool(self.adjustment_defaults.get("auto_optimize", True))
                    ).feather
                    member.feather = max(0, prior + feather_delta)
                else:
                    setattr(member, field, desired)
                if field == "feather":
                    member.feather_manual = True
            after_group = self._clone_strokes(values)
            if hasattr(self, "_refresh_selected_source_labels"):
                self._refresh_selected_source_labels(values[index], key)
            history = self.edit_history.get(key, [])
            if history and history[-1][0] == "group_adjust" and history[-1][1] == index \
                    and history[-1][2][1] == before_group and not self.edit_redo.get(key):
                history[-1] = ("group_adjust", index, (history[-1][2][0], after_group))
                self._refresh_history_ui(key)
            else:
                self._record_edit(key, ("group_adjust", index, (before_group, after_group)))
            self._schedule_group_adjustment_roi(
                (key, index), before_group,
                show_mask=edited in (self.selected_mask_choke, self.selected_star_removal),
            )
            self._schedule_autosave()
            return
        before = replace(stroke, points=stroke.points.copy())
        setattr(stroke, field, desired)
        if field == "feather":
            stroke.feather_manual = True
        if hasattr(self, "_refresh_selected_source_labels"):
            self._refresh_selected_source_labels(stroke, key)
        key, index = self.selected_object
        self._sync_matching_candidate(key, stroke)
        after = replace(stroke, points=stroke.points.copy())
        self._record_or_coalesce_adjustment(key, index, before, after)
        if edited in (self.selected_mask_choke, self.selected_star_removal):
            self._show_mask_choke_preview(stroke)
            if edited is self.selected_star_removal and stroke.mask_choke >= 50:
                self.status.set(f"蒙版已收缩 {stroke.mask_choke:.0f}%；去星仅作用于淡蓝色范围内")
        from incremental_parameters import schedule
        if schedule(self, before):
            self._schedule_autosave()
            return
        incremental = self._incremental_parameter_change_image(before)
        if incremental is not None:
            self._commit_incremental_global_preview(
                incremental, validate=False, realtime=True,
                dirty_box=self.last_incremental_box,
            )
        else:
            self._invalidate_global_preview()
            self._render_preview()
        self._schedule_autosave()

    def _schedule_group_adjustment_roi(
        self, reference: tuple[str, int], before_group: list[Stroke], *, show_mask: bool,
        fast_preview: bool = True,
    ) -> None:
        """Coalesce group sliders into one latest local exact patch off the Tk thread."""
        key, index = reference
        values = self.strokes[key]
        members = self._group_member_indices(reference)
        old_positive = [before_group[i] for i in members if not before_group[i].erase]
        new_positive = [values[i] for i in members if not values[i].erase]
        if show_mask:
            self._show_mask_choke_preview(values[index])
        cached_frame = (
            (self.global_preview_rgb if self.global_preview_rgb is not None
             else self.exact_preview_full_rgb) if not fast_preview else
            (self.global_preview_rgb if self.global_preview_rgb is not None else self.preview_rgb)
        )
        if self.preview_base is None or cached_frame is None:
            self.status.set("正在准备融合预览；参数已保存")
            self._render_preview()
            return
        full_width = self._object_canvas_width(key)
        boxes = list(getattr(self, "object_roi_pending_boxes", []))
        for item in [*old_positive, *new_positive]:
            extent = transformed_object_crop(
                self.preview_base, self._preview_clone(item, full_width), bounds_only=True,
            )
            if extent is not None:
                boxes.append(extent[3])
        if not boxes:
            self.status.set("流星位于当前画布外；参数已保存")
            return
        self.object_roi_reference = reference
        self.object_roi_delete_only = False
        self.object_roi_include_selected = True
        self.object_roi_before = self._clone_strokes([old_positive[0]])[0]
        self.object_roi_before_strokes = self._clone_strokes(old_positive)
        self.object_roi_after_strokes = self._clone_strokes(new_positive)
        self.object_roi_base = self.preview_base
        self.object_roi_pending_boxes = boxes
        self._cancel_deferred_full_preview_work()
        if fast_preview:
            from incremental_parameters import start_fast
            start_fast(self, old_positive[0])
        self._queue_object_roi_refinement()
        self.status.set("正在精算整颗流星的局部像素…")

    def _schedule_group_mask_stroke_roi(
        self, reference: tuple[str, int], before_group: list[Stroke], after_group: list[Stroke],
    ) -> bool:
        """Queue a paint/erase group patch without compositing a large ROI on Tk."""
        if self.preview_base is None or reference[0] not in self.pairs:
            return False
        old_positive = [item for item in before_group if item.points and not item.erase]
        new_positive = [item for item in after_group if item.points and not item.erase]
        footprint = old_positive or new_positive
        if not footprint:
            return False
        try:
            full_width = self._object_canvas_width(reference[0])
        except Exception:
            return False
        # Keep any not-yet-delivered local footprint in the next request.  A
        # second quick brush stroke must refine both strokes from the clean base,
        # rather than dropping the first pending patch.
        boxes = list(getattr(self, "object_roi_pending_boxes", []))
        for item in [*old_positive, *new_positive]:
            extent = transformed_object_crop(
                self.preview_base, self._preview_clone(item, full_width), bounds_only=True,
            )
            if extent is not None:
                boxes.append(extent[3])
        if not boxes:
            return True
        self.object_roi_reference = reference
        self.object_roi_delete_only = False
        self.object_roi_include_selected = True
        self.object_roi_before = self._clone_strokes([footprint[0]])[0]
        self.object_roi_before_strokes = self._clone_strokes(old_positive)
        self.object_roi_after_strokes = self._clone_strokes(new_positive)
        self.object_roi_base = self.preview_base
        self.object_roi_pending_boxes = boxes
        self.object_roi_recompute_full_boxes = []
        self.last_incremental_box = (
            min(box[0] for box in boxes), min(box[1] for box in boxes),
            max(box[2] for box in boxes), max(box[3] for box in boxes),
        )
        self._cancel_deferred_full_preview_work()
        self._queue_object_roi_refinement()
        return True

    def _clear_mask_choke_preview(self) -> None:
        if self.mask_choke_preview_after_id is not None:
            self.after_cancel(self.mask_choke_preview_after_id)
            self.mask_choke_preview_after_id = None
        if self.mask_choke_preview_item is not None:
            self.canvas.delete(self.mask_choke_preview_item)
            self.mask_choke_preview_item = None
        self.mask_choke_preview_photo = None

    def _show_mask_choke_preview(self, stroke: Stroke) -> None:
        """Temporarily overlay the effective mask on the current viewport."""
        self._clear_mask_choke_preview()
        if (
            self.selected_object is None or self.preview_base is None
            or self.preview_rgb is None or self.view_mode.get() not in {"blend", "labeled"}
        ):
            return
        key, _ = self.selected_object
        members = self._group_member_indices(self.selected_object)
        auto_enabled = bool(self.adjustment_defaults.get("auto_optimize", True))
        if len(members) > 1:
            scaled = [self._preview_clone(item, self._object_canvas_width(key))
                      for item in self.strokes[key]]
            transformed = transformed_group_crop(
                self.preview_base[:, :, 0],
                [replace(item, star_removal=0.0) for item in scaled], members,
                fast=True, auto_optimize=auto_enabled,
            )
        else:
            prepared = auto_optimized_stroke(
                self._preview_clone(stroke, self._object_canvas_width(key)), auto_enabled,
            )
            transformed = transformed_object_crop(
                self.preview_base[:, :, 0], replace(prepared, star_removal=0.0), fast=True,
            )
        if transformed is None:
            return
        _, alpha, _, (x0, y0, x1, y1) = transformed
        if alpha is None:
            return
        canvas_w, canvas_h = max(10, self.canvas.winfo_width()), max(10, self.canvas.winfo_height())
        origin_x, origin_y = self._canvas_view_origin()
        crop_x0, crop_y0 = max(0, int(np.floor(origin_x))), max(0, int(np.floor(origin_y)))
        vx0 = max(x0, crop_x0)
        vy0 = max(y0, crop_y0)
        vx1 = min(x1, int(np.ceil(origin_x + canvas_w / self.canvas_zoom)))
        vy1 = min(y1, int(np.ceil(origin_y + canvas_h / self.canvas_zoom)))
        if vx1 <= vx0 or vy1 <= vy0:
            return
        dx0 = int(round((vx0 - crop_x0) * self.canvas_zoom))
        dy0 = int(round((vy0 - crop_y0) * self.canvas_zoom))
        dx1 = int(round((vx1 - crop_x0) * self.canvas_zoom))
        dy1 = int(round((vy1 - crop_y0) * self.canvas_zoom))
        if dx1 <= dx0 or dy1 <= dy0:
            return
        local_alpha = alpha[vy0 - y0:vy1 - y0, vx0 - x0:vx1 - x0]
        coverage = np.clip(cv2.resize(local_alpha, (dx1 - dx0, dy1 - dy0), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
        boundary = cv2.morphologyEx((coverage > 0.12).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        rgba = np.empty((*coverage.shape, 4), dtype=np.uint8)
        rgba[:, :, :3] = (72, 184, 255)
        rgba[:, :, 3] = np.maximum((coverage * 32).astype(np.uint8), boundary * 90)
        self.mask_choke_preview_photo = ImageTk.PhotoImage(Image.fromarray(rgba, "RGBA"), master=self.canvas)
        self.mask_choke_preview_item = self.canvas.create_image(
            dx0, dy0, anchor="nw", image=self.mask_choke_preview_photo, tags=("mask_choke_preview",)
        )
        if self.object_overlay_items:
            self.canvas.tag_lower(self.mask_choke_preview_item, self.object_overlay_items[0])
        self.mask_choke_preview_after_id = self.after(850, self._clear_mask_choke_preview)

    def _draw_selected_object_overlay(self) -> None:
        for item in self.object_overlay_items:
            self.canvas.delete(item)
        self.object_overlay_items = []
        self.object_handle_centers = {}
        if self.view_mode.get() not in {"blend", "labeled"} or self.selected_object is None:
            self._clear_mask_choke_preview()
            self._load_selected_object_adjustments()
            return
        stroke = self._selected_stroke()
        if stroke is None:
            self._clear_mask_choke_preview()
            self._load_selected_object_adjustments()
            return
        geometry = self._object_canvas_geometry(self.selected_object)
        if geometry is None:
            return
        corners = geometry["corners"]
        polygon = [coordinate for point in corners for coordinate in point]
        color = "#ffb000" if stroke.locked else "#00e5ff"
        self.object_overlay_items.append(self.canvas.create_polygon(
            *polygon, fill="", outline=color, width=2, dash=(6, 3), tags=("object_overlay",)
        ))
        rotate = geometry["handles"]["rotate"]
        top = (corners[0] + corners[1]) * 0.5
        self.object_overlay_items.append(self.canvas.create_line(
            top[0], top[1], rotate[0], rotate[1], fill=color, width=2, tags=("object_overlay",)
        ))
        self.object_handle_centers = {
            name: (float(point[0]), float(point[1])) for name, point in geometry["handles"].items()
        }
        for name, (hx, hy) in self.object_handle_centers.items():
            radius = 7 if name == "rotate" else 5
            shape = self.canvas.create_oval if name == "rotate" else self.canvas.create_rectangle
            self.object_overlay_items.append(shape(
                hx - radius, hy - radius, hx + radius, hy + radius,
                fill="#181818", outline=color, width=2, tags=("object_overlay",),
            ))
        key, _index = self.selected_object
        original_warning = "  [原始状态/未对齐]" if key in self.use_original_sources else ""
        transformed_warning = "  [已人工变换]" if stroke_is_transformed(stroke) else ""
        label = Path(key).stem + original_warning + transformed_warning + ("  [已锁定]" if stroke.locked else "")
        label_x, label_y = corners[0]
        self.object_overlay_items.append(self.canvas.create_text(
            label_x, label_y - 12, text=label, anchor="sw", fill=color,
            font=("TkDefaultFont", 10, "bold"), tags=("object_overlay",),
        ))
        self._load_selected_object_adjustments()

    def _object_handle_at(self, canvas_x: float, canvas_y: float) -> str | None:
        best = None
        best_distance = 7.5
        for name, (hx, hy) in self.object_handle_centers.items():
            distance = float(np.hypot(canvas_x - hx, canvas_y - hy))
            if distance < best_distance:
                best, best_distance = name, distance
        return best

    def _find_object_near(self, canvas_x: float, canvas_y: float) -> tuple[str, int] | None:
        x0, y0, x1, y1 = self.display_box
        if not (x0 <= canvas_x <= x1 and y0 <= canvas_y <= y1):
            return None
        best_reference = None
        best_distance = float("inf")
        for reference in reversed(self._editable_object_refs()):
            geometry = self._object_canvas_geometry(reference)
            if geometry is None:
                continue
            points = geometry["points"]
            if len(points) == 1:
                distance = float(np.hypot(*(np.asarray((canvas_x, canvas_y)) - points[0])))
            else:
                distance = min(
                    self._point_segment_distance(canvas_x, canvas_y, *start, *end)
                    for start, end in zip(points, points[1:])
                )
            edge_distance = distance - geometry["half_width"]
            if edge_distance <= 12.0 and edge_distance < best_distance:
                best_reference, best_distance = reference, edge_distance
        return best_reference

    def _update_object_cursor(self, canvas_x: float, canvas_y: float) -> None:
        handle = self._object_handle_at(canvas_x, canvas_y)
        if handle == "rotate":
            cursor = "exchange"
        elif handle is not None:
            cursor = "sizing"
        elif self._find_object_near(canvas_x, canvas_y) is not None:
            cursor = "fleur"
        else:
            cursor = "arrow"
        try:
            self.canvas.configure(cursor=cursor)
        except tk.TclError:
            self.canvas.configure(cursor="crosshair" if handle else "arrow")

    def _select_blend_object(self, reference: tuple[str, int]) -> Stroke | None:
        """Enter the direct-edit state without beginning a transform gesture."""
        self._cancel_deferred_full_preview_work()
        previous_selection = self.selected_object
        self.selected_object = reference
        if self.selected_canvas_tool.get() == "region_clear":
            self._cancel_region_clear(clear_selection=True)
            self.selected_canvas_tool.set(self.edit_mode.get())
        elif previous_selection != reference and self.selected_canvas_tool.get() == "move":
            self.selected_canvas_tool.set(self.edit_mode.get())
        stroke = self._selected_stroke()
        self._draw_selected_object_overlay()
        if stroke is not None and hasattr(self, "control_notebook"):
            self.control_notebook.select(self.selected_tools_tab)
            # Selecting the inspector tab must not steal B/E from the canvas
            # that just selected this meteor.
            self.canvas.focus_set()
        return stroke

    def _object_pointer_start(self, event):
        self.background_tasks.cancel("object_roi")
        if getattr(self, "object_roi_base", self.preview_base) is not self.preview_base:
            self.object_roi_pending_boxes = []
        handle = self._object_handle_at(event.x, event.y)
        reference = self.selected_object if handle else self._find_object_near(event.x, event.y)
        if reference is None:
            self._clear_object_selection()
            self.status.set("未选中流星")
            if getattr(self, "object_roi_pending_boxes", None):
                self._queue_object_roi_refinement()
            return "break"
        if self.view_mode.get() == "blend":
            stroke = self._select_blend_object(reference)
        else:
            previous_selection = self.selected_object
            self.selected_object = reference
            if previous_selection != reference and self.selected_canvas_tool.get() == "move":
                # Keep the established labeled-view selection behavior intact.
                self.selected_canvas_tool.set(self.edit_mode.get())
            stroke = self._selected_stroke()
            self._draw_selected_object_overlay()
        if stroke is None:
            return "break"
        self.object_drag_group_before = None
        self.object_drag_group_originals = None
        members = self._group_member_indices(reference)
        if len(members) > 1:
            values = self.strokes[reference[0]]
            self.object_drag_group_before = self._clone_strokes(values)
            paint_points = [point for i in members if not values[i].erase for point in values[i].points]
            if paint_points:
                width, height = self.current_dims
                pixels = np.asarray([(x * (width - 1), y * (height - 1)) for x, y in paint_points])
                pivot = pixels.mean(axis=0)
                direction = pixels[-1] - pixels[0]
                axis_angle = float(np.rad2deg(np.arctan2(direction[1], direction[0])))
                for i in members:
                    values[i].group_pivot_x = float(pivot[0] / max(1, width - 1))
                    values[i].group_pivot_y = float(pivot[1] / max(1, height - 1))
                    values[i].group_axis_angle = axis_angle
            self.object_drag_group_originals = self._clone_strokes(values)
            stroke = values[reference[1]]
        self.object_drag_mode = handle or "move"
        self.object_drag_start = (float(event.x), float(event.y))
        self.object_drag_original = replace(stroke, points=stroke.points.copy())
        self._cancel_deferred_full_preview_work()
        self._prepare_live_object_drag(reference, self.object_drag_original)
        self.status.set("正在移动流星…")
        return "break"

    def _object_canvas_width(self, key: str) -> int:
        # Stroke geometry belongs to the base canvas, even when pixels come
        # from a smaller original photograph or a non-selected file row.
        if self._uses_shared_base() or (self.current_path is not None and key == str(self.current_path)):
            return self.current_dims[0]
        return image_info(self.pairs.get(key, Path(key)))[0]

    def _preview_clone(self, stroke: Stroke, full_width: int) -> Stroke:
        scale = self.preview_base.shape[1] / max(1, full_width)
        return scaled_stroke_copy(stroke, scale)

    def _object_composite_settings(self, key: str) -> tuple:
        adjustment = {**self.adjustment_defaults, **self.image_adjustments.get(key, {})}
        return (
            bool(adjustment["match_exposure"]), bool(adjustment["curve_enabled"]),
            float(adjustment["curve_shadows"]), float(adjustment["curve_highlights"]),
            self.blend_mode.get(), bool(adjustment.get("preserve_brightness", True)),
            float(adjustment.get("meteor_brightness", 100)),
            float(adjustment.get("background_cleanup", 70)),
            bool(adjustment.get("auto_optimize", True)),
        )

    def _prepare_live_object_drag(self, reference: tuple[str, int], original: Stroke) -> None:
        self.object_drag_live_source = None
        self.object_drag_live_background = None
        self.object_drag_live_frame = None
        self.object_drag_live_box = None
        self.object_drag_live_background_patch = None
        self.object_drag_live_background_box = None
        self.object_drag_live_last_patch = None
        self.object_drag_live_last_patch_box = None
        self.object_drag_live_last_patches = []
        self.object_drag_live_settings = None
        if self.preview_base is None:
            return
        key, selected_index = reference
        try:
            selected_mode = normalized_source_mode(original)
            if self.current_path is not None and key == str(self.current_path):
                selected_preview = (
                    self.preview_original_source if selected_mode == "original"
                    else self.preview_aligned_source
                )
                source_preview = selected_preview if selected_preview is not None else self.preview_source
                aligned_preview = (
                    self.preview_aligned_source if self.preview_aligned_source is not None
                    else self.preview_source
                )
                original_preview = (
                    self.preview_original_source if self.preview_original_source is not None
                    else self.preview_source
                )
                full_width = self.current_dims[0]
            else:
                preview_size = (self.preview_base.shape[1], self.preview_base.shape[0])
                aligned_path = Path(key)
                original_path = self.original_sources.get(key, aligned_path)
                full_width = self._object_canvas_width(key)
                aligned_preview = self._cached_layer_preview(
                    aligned_path, preview_size[0], preview_size[1]
                )
                original_preview = self._cached_layer_preview(
                    original_path, preview_size[0], preview_size[1]
                )
                # Never decode a 300–500 MB TIFF synchronously inside ButtonPress.
                # Total-preview generation fills this cache.  If a very old layer
                # was evicted, drag the lightweight outline now and calculate the
                # accurate pixels after release instead of freezing the pointer.
                if aligned_preview is None or original_preview is None:
                    return
                source_preview = original_preview if selected_mode == "original" else aligned_preview
            settings = self._object_composite_settings(key)
            cached = self.global_preview_rgb if self._uses_shared_base() else self.preview_rgb
            if cached is None or cached.shape != self.preview_base.shape:
                return
            # Keep the committed frame borrowed and build only the selected
            # object's small removal patch. Copying two complete 8K arrays here
            # previously blocked ButtonPress before the first drag frame.
            background = cached
            old_scaled = auto_optimized_stroke(
                self._preview_clone(original, full_width),
                bool(self.adjustment_defaults.get("auto_optimize", True)),
            )
            group_originals = getattr(self, "object_drag_group_originals", None)
            if group_originals is not None:
                members = self._group_member_indices(reference)
                scaled_group = [self._preview_clone(item, full_width) for item in group_originals]
                old_crop = transformed_group_crop(
                    self.preview_base, scaled_group, members, fast=True,
                    auto_optimize=bool(self.adjustment_defaults.get("auto_optimize", True)),
                )
            else:
                old_crop = transformed_object_crop(self.preview_base, replace(old_scaled, star_removal=0), fast=True)
            if old_crop is not None:
                _old_patch, old_alpha, _validity, old_box = old_crop
                ox0, oy0, ox1, oy1 = old_box
                removal = np.clip(old_alpha * 4.0, 0.0, 1.0)[..., None]
                destination = cached[oy0:oy1, ox0:ox1].astype(np.float32)
                clean = self.preview_base[oy0:oy1, ox0:ox1].astype(np.float32)
                self.object_drag_live_background_patch = np.clip(
                    destination * (1.0 - removal) + clean * removal, 0, 255
                ).astype(np.uint8)
                self.object_drag_live_background_box = old_box
            self.object_drag_live_source = source_preview
            self.object_drag_live_background = background
            self.object_drag_live_frame = None
            self.object_drag_live_full_width = full_width
            self.object_drag_live_settings = settings
            self.object_drag_last_render = 0.0
        except Exception:
            # Live feedback is optional; the accurate render on mouse release
            # remains available even if a source file cannot be read here.
            self.object_drag_live_source = None
            self.object_drag_live_background = None
            self.object_drag_live_settings = None

    def _render_live_object_drag(self, force: bool = False) -> None:
        if (
            self.object_drag_live_source is None
            or self.object_drag_live_background is None
            or self.object_drag_live_settings is None
        ):
            return
        now = time.monotonic()
        if not force and now - self.object_drag_last_render < 0.012:
            return
        stroke = self._selected_stroke()
        if stroke is None:
            return
        self.object_drag_last_render = now
        auto_enabled = bool(self.adjustment_defaults.get("auto_optimize", True))
        if getattr(self, "object_drag_group_originals", None) is not None and self.selected_object is not None:
            key, _index = self.selected_object
            members = self._group_member_indices(self.selected_object)
            scaled_group = [self._preview_clone(item, self.object_drag_live_full_width)
                            for item in self.strokes[key]]
            transformed_source = transformed_group_crop(
                self.object_drag_live_source, scaled_group, members, fast=True,
                auto_optimize=auto_enabled,
            )
            transformed_base = transformed_group_crop(
                self.preview_base, [replace(item, star_removal=0) for item in scaled_group],
                members, fast=True, auto_optimize=auto_enabled,
            )
        else:
            scaled = auto_optimized_stroke(
                self._preview_clone(stroke, self.object_drag_live_full_width), auto_enabled,
            )
            transformed_source = transformed_object_crop(
                self.object_drag_live_source, scaled, fast=True
            )
            transformed_base = transformed_object_crop(self.preview_base, replace(scaled, star_removal=0), fast=True)
        if transformed_source is None or transformed_base is None:
            old_box = self.object_drag_live_background_box
            old_patch = self.object_drag_live_background_patch
            if old_box is not None and old_patch is not None:
                self.object_drag_live_last_patch = old_patch
                self.object_drag_live_last_patch_box = old_box
                self.object_drag_live_last_patches = [(old_patch, old_box)]
                self._paste_live_drag_patch(old_patch, old_box)
            self._draw_selected_object_overlay()
            return
        source_patch, alpha, validity, box = transformed_source
        base_patch, _base_alpha, _base_validity, base_box = transformed_base
        if base_box != box:
            self._draw_selected_object_overlay()
            return
        old_box = self.object_drag_live_background_box
        old_patch = self.object_drag_live_background_patch

        def clean_background_patch(target_box: tuple[int, int, int, int]) -> np.ndarray:
            tx0, ty0, tx1, ty1 = target_box
            result = self.object_drag_live_background[ty0:ty1, tx0:tx1].copy()
            if old_box is None or old_patch is None:
                return result
            ox0, oy0, ox1, oy1 = old_box
            ix0, iy0 = max(tx0, ox0), max(ty0, oy0)
            ix1, iy1 = min(tx1, ox1), min(ty1, oy1)
            if ix1 > ix0 and iy1 > iy0:
                result[iy0 - ty0:iy1 - ty0, ix0 - tx0:ix1 - tx0] = old_patch[
                    iy0 - oy0:iy1 - oy0, ix0 - ox0:ix1 - ox0
                ]
            return result

        previous_box = self.object_drag_live_box
        if previous_box is not None and previous_box != box:
            self._paste_live_drag_patch(clean_background_patch(previous_box), previous_box)
        if old_box is not None and old_patch is not None:
            self._paste_live_drag_patch(old_patch, old_box)

        x0, y0, x1, y1 = box
        shown = clean_background_patch(box)
        destination = shown.astype(np.float32)
        # The drag frame deliberately skips the expensive cleanup/continuity
        # analysis, but it must share the exact source-local colour model with
        # the settled/export compositor.  Destination RGB clipping here made a
        # trail turn cyan during a drag and jump back on mouse-up.
        positive = source_local_meteor_signal(
            source_patch.astype(np.float32), alpha, validity,
        )
        live_alpha = np.clip(alpha * validity, 0.0, 1.0)[..., None]
        live_mode = stroke.blend_mode_override or self.blend_mode.get()
        shown[:] = (blend_signal(destination, positive, live_alpha[..., 0], 255., live_mode)
                    if blend_kind(live_mode) != 'legacy' else np.clip(destination + positive * live_alpha, 0, 255)).astype(np.uint8)
        self.object_drag_live_box = box
        self.object_drag_live_last_patch = shown
        self.object_drag_live_last_patch_box = box
        self.object_drag_live_last_patches = []
        if old_box is not None and old_patch is not None:
            self.object_drag_live_last_patches.append((old_patch, old_box))
        self.object_drag_live_last_patches.append((shown, box))
        self._paste_live_drag_patch(shown, box)
        self._draw_selected_object_overlay()

    def _paste_live_drag_patch(
        self, patch: np.ndarray, dirty_box: tuple[int, int, int, int],
    ) -> bool:
        """Display a sparse drag patch without rebuilding the viewport image."""
        if self.preview_photo is None or self.preview_rgb is None or self.preview_display_size is None:
            return False
        try:
            height, width = self.preview_rgb.shape[:2]
            canvas_w = max(10, self.canvas.winfo_width())
            canvas_h = max(10, self.canvas.winfo_height())
            origin_x, origin_y = self._canvas_view_origin()
            crop_x0 = max(0, int(np.floor(origin_x)))
            crop_y0 = max(0, int(np.floor(origin_y)))
            crop_x1 = min(width, int(np.ceil(origin_x + canvas_w / self.canvas_zoom)))
            crop_y1 = min(height, int(np.ceil(origin_y + canvas_h / self.canvas_zoom)))
            x0, y0, x1, y1 = dirty_box
            ix0, iy0 = max(x0, crop_x0), max(y0, crop_y0)
            ix1, iy1 = min(x1, crop_x1), min(y1, crop_y1)
            if ix1 <= ix0 or iy1 <= iy0:
                return True
            dx0 = int(round((ix0 - crop_x0) * self.canvas_zoom))
            dy0 = int(round((iy0 - crop_y0) * self.canvas_zoom))
            dx1 = int(round((ix1 - crop_x0) * self.canvas_zoom))
            dy1 = int(round((iy1 - crop_y0) * self.canvas_zoom))
            if dx1 <= dx0 or dy1 <= dy0:
                return True
            local = patch[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
            image = Image.fromarray(local)
            if image.size != (dx1 - dx0, dy1 - dy0):
                image = image.resize((dx1 - dx0, dy1 - dy0), Image.Resampling.BILINEAR)
            patch_photo = ImageTk.PhotoImage(image, master=self.canvas)
            self.canvas.tk.call(
                str(self.preview_photo), "copy", str(patch_photo),
                "-from", 0, 0, dx1 - dx0, dy1 - dy0,
                "-to", dx0, dy0,
            )
            return True
        except (tk.TclError, ValueError):
            return False

    def _materialize_live_drag_image(self) -> np.ndarray | None:
        """Create a full frame only for the rare release-time cache-miss fallback."""
        background = self.object_drag_live_background
        patches = self.object_drag_live_last_patches
        if background is None or not patches:
            return None
        image = background.copy()
        for patch, (x0, y0, x1, y1) in patches:
            image[y0:y1, x0:x1] = patch
        return image

    def _clear_live_object_drag(self) -> None:
        self.object_drag_live_source = None
        self.object_drag_live_background = None
        self.object_drag_live_frame = None
        self.object_drag_live_box = None
        self.object_drag_live_background_patch = None
        self.object_drag_live_background_box = None
        self.object_drag_live_last_patch = None
        self.object_drag_live_last_patch_box = None
        self.object_drag_live_last_patches = []
        self.object_drag_live_settings = None
        self.object_drag_last_render = 0.0

    def _incremental_selected_object_image(self, before: Stroke) -> np.ndarray | None:
        if self.selected_object is None:
            return None
        return self._incremental_recomposed_object_image(
            self.selected_object, before, include_selected=True
        )

    def _incremental_parameter_change_image(self, before: Stroke) -> np.ndarray | None:
        adjusted = self._incremental_adjusted_object_image(before)
        if adjusted is not None:
            return adjusted
        return self._incremental_selected_object_image(before)

    def _incremental_adjusted_object_image(
        self, before: Stroke, reference: tuple[str, int] | None = None,
    ) -> np.ndarray | None:
        """Apply one object's parameter delta without rebuilding overlapping meteors.

        Brightness/cleanup/feather sliders do not change scene topology.  Rebuilding
        a clean ROI forced every overlapping source layer back into memory and could
        fall through to a full-project render.  Isolated before/after composites
        provide the selected object's pixel delta while preserving every other
        already-composited meteor in the visible canvas.
        """
        self.last_incremental_box = None
        # This delta path writes the unexposed global buffer. In separate mode
        # with base exposure the authoritative canvas is exposed instead.
        if not self._uses_shared_base() and self.base_exposure_tenths.get():
            return None
        reference = reference or self.selected_object
        if reference is None or self.preview_base is None:
            return None
        key, index = reference
        values = self.strokes.get(key, [])
        if not (0 <= index < len(values)) or key not in self.pairs:
            return None
        current = values[index]
        # global_preview_rgb is always the unexposed composite. Prefer it even
        # in per-image output mode: exact_preview_full_rgb may already contain
        # the user's base-exposure display adjustment, and adding an unexposed
        # meteor delta to that image would produce the wrong pixels.
        cached = self.global_preview_rgb
        if cached is None:
            if abs(self.base_exposure_tenths.get()) >= 1:
                return None
            cached = self.exact_preview_full_rgb if self.exact_preview_full_rgb is not None else self.preview_rgb
        if cached is None or cached.shape[:2] != self.preview_base.shape[:2]:
            return None
        if blend_kind(self.blend_mode.get()) != 'legacy' or any(
            blend_kind(item.blend_mode_override) != 'legacy'
            for values in self.strokes.values() for item in values
        ) or blend_kind(before.blend_mode_override) != 'legacy':
            return None
        try:
            preview_h, preview_w = self.preview_base.shape[:2]
            if self.current_path is not None and key == str(self.current_path):
                full_width = self.current_dims[0]
            else:
                full_width = self._object_canvas_width(key)
            auto_enabled = bool(self.adjustment_defaults.get("auto_optimize", True))
            old_scaled = auto_optimized_stroke(self._preview_clone(before, full_width), auto_enabled)
            new_scaled = auto_optimized_stroke(self._preview_clone(current, full_width), auto_enabled)
            boxes = []
            for prepared in (old_scaled, new_scaled):
                box = stroke_annotation_box(prepared, preview_w, preview_h)
                if box is not None:
                    boxes.append(box)
            if not boxes:
                # Annotation bounds are intentionally compact. A profiled feather
                # may still reach the canvas; then use the exact ROI path.
                if any(transformed_object_crop(self.preview_base, item, bounds_only=True)
                       is not None for item in (old_scaled, new_scaled)):
                    return None
                return NO_VISIBLE_PIXEL_UPDATE

            if self.current_path is not None and key == str(self.current_path):
                aligned = self.preview_aligned_source if self.preview_aligned_source is not None else self.preview_source
                original = self.preview_original_source if self.preview_original_source is not None else self.preview_source
            else:
                aligned_path = Path(key)
                original_path = self.original_sources.get(key, aligned_path)
                aligned = self._cached_layer_preview(aligned_path, preview_w, preview_h)
                original = self._cached_layer_preview(original_path, preview_w, preview_h)
                # Selecting an old layer can outlive the rolling preview cache.
                # Decode only that layer once; never launch a full composite merely
                # because the user moved a per-meteor slider.
                if aligned is None:
                    aligned = self._cached_full_image(aligned_path, False)
                if original is None:
                    original = self._cached_full_image(original_path, False)
            if aligned is None or original is None:
                return None
            if aligned.shape[:2] != (preview_h, preview_w):
                aligned = cv2.resize(aligned, (preview_w, preview_h), interpolation=cv2.INTER_AREA)
            if original.shape[:2] != (preview_h, preview_w):
                original = place_source_on_canvas(original, preview_h, preview_w)

            margin = max(old_scaled.feather, new_scaled.feather, 3) * 2 + 6
            x0 = max(0, min(box[0] for box in boxes) - margin)
            y0 = max(0, min(box[1] for box in boxes) - margin)
            x1 = min(preview_w, max(box[2] for box in boxes) + margin)
            y1 = min(preview_h, max(box[3] for box in boxes) + margin)
            self.last_incremental_box = (x0, y0, x1, y1)
            crop_w, crop_h = x1 - x0, y1 - y0
            old_local = stroke_for_image_crop(old_scaled, preview_w, preview_h, x0, y0, crop_w, crop_h)
            new_local = stroke_for_image_crop(new_scaled, preview_w, preview_h, x0, y0, crop_w, crop_h)
            base_crop = self.preview_base[y0:y1, x0:x1]
            settings = self._object_composite_settings(key)
            old_layer, _ = compose_meteor_sources(
                aligned[y0:y1, x0:x1], original[y0:y1, x0:x1],
                base_crop.copy(), [old_local], *settings,
            )
            new_layer, _ = compose_meteor_sources(
                aligned[y0:y1, x0:x1], original[y0:y1, x0:x1],
                base_crop.copy(), [new_local], *settings,
            )
            # This cached image is the committed composite state. Updating its
            # small ROI in place avoids copying an 8K frame on every slider tick.
            result = cached
            if result is self.preview_base:
                # Detach the borrowed clean base only when pixels will change.
                result = result.copy()
            destination = result[y0:y1, x0:x1].astype(np.int16)
            delta = new_layer.astype(np.int16) - old_layer.astype(np.int16)
            result[y0:y1, x0:x1] = np.clip(destination + delta, 0, 255).astype(np.uint8)
            return result
        except Exception:
            self.last_incremental_delete_error = traceback.format_exc()
            return None

    def _incremental_deleted_object_image(
        self, reference: tuple[str, int], deleted: Stroke
    ) -> np.ndarray | None:
        return self._incremental_recomposed_object_image(
            reference, deleted, include_selected=False
        )

    def _incremental_recomposed_object_image(
        self, reference: tuple[str, int], before: Stroke,
        include_selected: bool, *, roi_only: bool = False,
        before_strokes: list[Stroke] | None = None,
        after_strokes: list[Stroke] | None = None,
        changed_pixels_only: bool = False,
    ) -> np.ndarray | None:
        """Exactly rebuild the union of one object's old and new footprints."""
        self.last_incremental_delete_error = None
        self.last_incremental_box = None
        shared = self._uses_shared_base()
        cached_display = self.global_preview_rgb
        if shared and cached_display is None:
            cached_display = (
                self.exact_preview_full_rgb
                if self.exact_preview_full_rgb is not None else self.preview_rgb
            )
        elif not shared:
            cached_display = (
                self.exact_preview_full_rgb
                if self.exact_preview_full_rgb is not None else self.preview_rgb
            )
        if (
            self.preview_base is None
            or cached_display is None
            or reference[0] not in self.pairs
            or (not shared and (
                self.current_path is None or reference[0] != str(self.current_path)
            ))
        ):
            return None
        key, deleted_index = reference
        try:
            if self.current_path is not None and key == str(self.current_path):
                full_width = self.current_dims[0]
            else:
                full_width = self._object_canvas_width(key)
            auto_enabled = bool(self.adjustment_defaults.get("auto_optimize", True))
            scaled_before = auto_optimized_stroke(
                self._preview_clone(before, full_width), auto_enabled
            )
            transformed = transformed_object_crop(self.preview_base, scaled_before, bounds_only=True)
            old_box = transformed[3] if transformed is not None else None
            preview_h, preview_w = self.preview_base.shape[:2]
            affected_boxes = ([old_box] if old_box is not None else [])
            affected_boxes.extend(getattr(self, "object_roi_pending_boxes", []))
            for extra in before_strokes or []:
                if not extra.points or extra.erase:
                    continue
                scaled = self._preview_clone(extra, full_width)
                extent = transformed_object_crop(self.preview_base, scaled, bounds_only=True)
                if extent is not None:
                    affected_boxes.append(extent[3])
            for extra in after_strokes or []:
                if not extra.points or extra.erase:
                    continue
                scaled = self._preview_clone(extra, full_width)
                extent = transformed_object_crop(self.preview_base, scaled, bounds_only=True)
                if extent is not None:
                    affected_boxes.append(extent[3])

            values_for_key = self.strokes.get(key, [])
            if include_selected and 0 <= deleted_index < len(values_for_key):
                current = values_for_key[deleted_index]
                transformed_current = transformed_object_crop(
                    self.preview_base, auto_optimized_stroke(
                        self._preview_clone(current, full_width), auto_enabled
                    ), bounds_only=True,
                )
                if transformed_current is not None:
                    _new_patch, _new_alpha, _new_validity, new_box = transformed_current
                    affected_boxes.append(new_box)
            if not affected_boxes:
                return NO_VISIBLE_PIXEL_UPDATE
            x0 = min(box[0] for box in affected_boxes)
            y0 = min(box[1] for box in affected_boxes)
            x1 = max(box[2] for box in affected_boxes)
            y1 = max(box[3] for box in affected_boxes)

            # The old/new boxes are broad rectangles around thin masks. Limit
            # replay and the final write to pixels that the edited object can
            # actually change; other meteors inside the box stay untouched.
            dirty = np.ones((y1 - y0, x1 - x0), dtype=bool)
            if changed_pixels_only:
                dirty.fill(False)
                dirty_strokes = [before, *(before_strokes or []), *(after_strokes or [])]
                if include_selected and 0 <= deleted_index < len(values_for_key):
                    dirty_strokes.append(values_for_key[deleted_index])
                for item in dirty_strokes:
                    if not item.points:
                        continue
                    prepared = auto_optimized_stroke(
                        self._preview_clone(item, full_width), auto_enabled,
                    )
                    extent = transformed_object_crop(
                        self.preview_base[:, :, 0], replace(prepared, star_removal=0.0),
                        fast=True,
                    )
                    if extent is None:
                        continue
                    _patch, alpha, _validity, (mx0, my0, mx1, my1) = extent
                    ix0, iy0, ix1, iy1 = max(x0, mx0), max(y0, my0), min(x1, mx1), min(y1, my1)
                    if ix1 > ix0 and iy1 > iy0:
                        dirty[iy0-y0:iy1-y0, ix0-x0:ix1-x0] |= (
                            alpha[iy0-my0:iy1-my0, ix0-mx0:ix1-mx0] > 1e-8
                        )
                for px0, py0, px1, py1 in getattr(self, "object_roi_recompute_full_boxes", []):
                    dirty[max(0, py0-y0):min(y1-y0, py1-y0),
                          max(0, px0-x0):min(x1-x0, px1-x0)] = True
            if not dirty.any():
                return NO_VISIBLE_PIXEL_UPDATE

            # Read source patches in original canvas coordinates. Other layers
            # that cross this rectangle are replayed inside it, but their
            # distant pixels must not enlarge the rectangle being written.
            bounds_by_key: dict[str, tuple[int, list[tuple[Stroke, Stroke, tuple[int, int, int, int]]]]] = {}
            for other_key, other_values in self.strokes.items():
                if other_key not in self.pairs or (not shared and other_key != key):
                    continue
                try:
                    other_width = (
                        self.current_dims[0]
                        if self.current_path is not None and other_key == str(self.current_path)
                        else self._object_canvas_width(other_key)
                    )
                except Exception:
                    return None
                records = []
                for other_index, other in enumerate(other_values):
                    if not other.points:
                        continue
                    # Direct delete computes its local frame just before the
                    # list item is popped. History redo computes after it was
                    # popped, where the same numeric index may already name the
                    # following meteor. Exclude only the recorded object that
                    # still equals the before-state, never an index alone.
                    if (
                        not include_selected
                        and other_key == key
                        and other_index == deleted_index
                        and other == before
                    ):
                        continue
                    prepared = auto_optimized_stroke(
                        self._preview_clone(other, other_width), auto_enabled
                    )
                    destination = transformed_object_crop(
                        self.preview_base, prepared, bounds_only=True
                    )
                    if destination is None:
                        continue
                    destination_box = destination[3]
                    records.append((other, prepared, destination_box))
                bounds_by_key[other_key] = (other_width, records)

            self.last_incremental_box = (x0, y0, x1, y1)

            # Gather only objects whose footprints intersect the deleted one.
            # They are recomposited in original source order over a clean base;
            # the rest of the cached sky is never touched.
            intersecting: list[tuple[str, int, list[Stroke]]] = []
            for other_key, (other_width, records) in bounds_by_key.items():
                values = self.strokes.get(other_key, [])
                relevant_positive_indices = []
                destination_by_identity = {
                    id(item): (prepared, destination_box)
                    for item, prepared, destination_box in records
                }
                for other_index, other in enumerate(values):
                    if other.erase or not other.points:
                        continue
                    if (
                        not include_selected
                        and other_key == key
                        and other_index == deleted_index
                        and other == before
                    ):
                        continue
                    # Use the compositor's real transformed mask extent here.
                    # The annotation box is intentionally compact for labels
                    # and can exclude antialiased/warped feather pixels.  Using
                    # it to select intersecting layers made undo restore the red
                    # mask while leaving some meteor pixels stale.
                    record = destination_by_identity.get(id(other))
                    if record is None:
                        continue
                    prepared, box = record
                    ox0, oy0, ox1, oy1 = box
                    if ox0 < x1 and ox1 > x0 and oy0 < y1 and oy1 > y0:
                        if not changed_pixels_only:
                            relevant_positive_indices.append(other_index)
                            continue
                        extent = transformed_object_crop(
                            self.preview_base[:, :, 0],
                            replace(prepared, star_removal=0.0), fast=True,
                        )
                        if extent is not None:
                            alpha = extent[1]
                            mx0, my0, mx1, my1 = extent[3]
                            ix0, iy0, ix1, iy1 = max(x0, mx0), max(y0, my0), min(x1, mx1), min(y1, my1)
                            if (ix1 > ix0 and iy1 > iy0 and np.any(
                                (alpha[iy0-my0:iy1-my0, ix0-mx0:ix1-mx0] > 1e-8)
                                & dirty[iy0-y0:iy1-y0, ix0-x0:ix1-x0]
                            )):
                                relevant_positive_indices.append(other_index)
                if relevant_positive_indices:
                    touching_groups = {
                        values[index].group_id for index in relevant_positive_indices
                        if values[index].group_id is not None
                    }
                    relevant_positive_indices.extend(
                        index for index, item in enumerate(values)
                        if not item.erase and item.group_id in touching_groups
                        and index not in relevant_positive_indices
                    )
                    # Preserve chronological erase semantics for intersecting
                    # positive objects, retaining the erasers that can affect
                    # this ROI. Fully distant strokes cannot be normalized into
                    # a cropped canvas (their local bounds are intentionally
                    # outside it), so they must remain excluded.
                    relevant = []
                    for item_index, item in enumerate(values):
                        if item_index in relevant_positive_indices:
                            relevant.append(item)
                            continue
                        if not item.erase or not item.points:
                            continue
                        if item.group_id is not None and item.group_id in touching_groups:
                            relevant.append(item)
                            continue
                        transformed_eraser = transformed_object_crop(
                            self.preview_base,
                            self._preview_clone(item, other_width),
                            bounds_only=True,
                        )
                        if transformed_eraser is None:
                            continue
                        _patch, _alpha, _validity, erase_box = transformed_eraser
                        ex0, ey0, ex1, ey1 = erase_box
                        if ex0 < x1 and ex1 > x0 and ey0 < y1 and ey1 > y0:
                            relevant.append(item)
                    intersecting.append((other_key, other_width, relevant))

            # Separate mode first detaches the exact/source frame. After that
            # local commit, the detached frame is ours and further edits can
            # replace just its ROI, as the shared-base editor already does.
            # The identity and source checks matter: an exact preview or a
            # cached display can replace this buffer without changing shape.
            exposed_separate = not shared and bool(self.base_exposure_tenths.get())
            owned_separate = (
                not shared
                and not roi_only
                and cached_display is self.exact_preview_full_rgb
                and self._owns_separate_preview(cached_display)
            )
            image = None if roi_only else (
                cached_display
                if (shared and cached_display is self.global_preview_rgb) or owned_separate
                else cached_display.copy()
            )
            replacement = self.preview_base[y0:y1, x0:x1].copy()
            crop_h, crop_w = replacement.shape[:2]
            for other_key, other_width, relevant in intersecting:
                aligned_path = Path(other_key)
                original_path = self.original_sources.get(other_key, aligned_path)
                current_layer = self.current_path is not None and other_key == str(self.current_path)
                required_modes = {
                    normalized_source_mode(item) for item in relevant
                    if not item.erase and item.points
                }
                # The other source mode is never sampled by this photograph's
                # relevant meteors. In particular, do not decode a 270 MB
                # original TIFF merely because an aligned meteor crosses ROI.
                with ExitStack() as sources:
                    def needed_source(mode: str):
                        path = aligned_path if mode == "aligned" else original_path
                        cached = None
                        if current_layer:
                            cached = (
                                self.preview_aligned_source if mode == "aligned"
                                else self.preview_original_source
                            )
                            if cached is None:
                                cached = self.preview_source
                        if cached is None:
                            cached = self._cached_layer_preview(path, preview_w, preview_h)
                        if cached is None:
                            try:
                                cached = sources.enter_context(
                                    _TiffDisplayRoiSource(path, preview_h, preview_w)
                                )
                            except (ValueError, OSError, tifffile.TiffFileError):
                                # Compressed, tiled, resized and other formats
                                # retain the existing exact full-image path.
                                cached = self._cached_full_image(path, False)
                        if cached is None:
                            return None
                        if cached.shape[:2] != (preview_h, preview_w):
                            if mode == "aligned" and path != original_path:
                                return None
                            cached = place_source_on_canvas(cached, preview_h, preview_w)
                        return cached

                    aligned_preview = needed_source("aligned") if "aligned" in required_modes else None
                    original_preview = needed_source("original") if "original" in required_modes else None
                    if aligned_preview is None and original_preview is None:
                        return None
                    if aligned_preview is None:
                        aligned_preview = original_preview
                    if original_preview is None:
                        original_preview = aligned_preview
                    scaled_relevant = [
                        self._preview_clone(item, other_width) for item in relevant
                    ]
                    replacement, _mask = compose_source_roi(
                        aligned_preview, original_preview,
                        replacement, scaled_relevant,
                        self._object_composite_settings(other_key),
                        self.preview_base[y0:y1, x0:x1],
                        canvas_origin=(x0, y0),
                        context_base=self.preview_base,
                        compositor=compose_meteor_sources,
                    )
            if exposed_separate:
                replacement = adjust_composite_base_exposure(
                    replacement, self.preview_base[y0:y1, x0:x1],
                    self.base_exposure_tenths.get() / 10.0,
                )
            if changed_pixels_only:
                replacement[~dirty] = cached_display[y0:y1, x0:x1][~dirty]
            if roi_only:
                return replacement, (x0, y0, x1, y1)
            image[y0:y1, x0:x1] = replacement
            return image
        except Exception:
            self.last_incremental_delete_error = traceback.format_exc()
            return None

    def _object_pointer_move(self, event):
        stroke = self._selected_stroke()
        original = self.object_drag_original
        start = self.object_drag_start
        if stroke is None or original is None or start is None or self.selected_object is None:
            return "break"
        geometry = self._object_canvas_geometry(self.selected_object, original)
        if geometry is None:
            return "break"
        cursor = np.asarray((float(event.x), float(event.y)))
        start_point = np.asarray(start)
        center = geometry["center"]
        mode = self.object_drag_mode or "move"
        if mode != "move" and float(np.hypot(*(cursor - start_point))) < 4.0:
            return "break"
        if mode == "move":
            delta = (cursor - start_point) / geometry["display_scale"]
            stroke.offset_x = original.offset_x + float(delta[0])
            stroke.offset_y = original.offset_y + float(delta[1])
        elif mode == "rotate":
            first = float(np.arctan2(start_point[1] - center[1], start_point[0] - center[0]))
            current = float(np.arctan2(cursor[1] - center[1], cursor[0] - center[0]))
            delta = np.rad2deg(current - first)
            stroke.rotation = original.rotation + float((delta + 180.0) % 360.0 - 180.0)
        elif mode.startswith("length"):
            start_distance = abs(float((start_point - center) @ geometry["axis"]))
            current_distance = abs(float((cursor - center) @ geometry["axis"]))
            stroke.length_scale = max(0.05, original.length_scale * current_distance / max(3.0, start_distance))
        elif mode.startswith("width"):
            start_distance = abs(float((start_point - center) @ geometry["normal"]))
            current_distance = abs(float((cursor - center) @ geometry["normal"]))
            stroke.width_scale = max(0.05, original.width_scale * current_distance / max(3.0, start_distance))
        elif mode.startswith("scale"):
            start_distance = float(np.hypot(*(start_point - center)))
            current_distance = float(np.hypot(*(cursor - center)))
            ratio = current_distance / max(3.0, start_distance)
            stroke.length_scale = max(0.05, original.length_scale * ratio)
            stroke.width_scale = max(0.05, original.width_scale * ratio)
        group_originals = getattr(self, "object_drag_group_originals", None)
        if group_originals is not None:
            key, _index = self.selected_object
            values = self.strokes[key]
            for member_index in self._group_member_indices(self.selected_object):
                if member_index >= len(group_originals):
                    continue
                member, saved = values[member_index], group_originals[member_index]
                member.offset_x = saved.offset_x + (stroke.offset_x - original.offset_x)
                member.offset_y = saved.offset_y + (stroke.offset_y - original.offset_y)
                member.rotation = saved.rotation + (stroke.rotation - original.rotation)
                member.length_scale = saved.length_scale * stroke.length_scale / max(0.05, original.length_scale)
                member.width_scale = saved.width_scale * stroke.width_scale / max(0.05, original.width_scale)
        self._render_live_object_drag()
        if self.object_drag_live_source is None:
            self._draw_selected_object_overlay()
        return "break"

    def _object_pointer_end(self, _event=None):
        stroke = self._selected_stroke()
        before = self.object_drag_original
        group_before = getattr(self, "object_drag_group_before", None)
        if group_before is not None and self.selected_object is not None:
            key, index = self.selected_object
            values = self.strokes.get(key, [])
            live_patches = list(self.object_drag_live_last_patches)
            committed_frame = self.object_drag_live_background
            if committed_frame is None:
                committed_frame = self.global_preview_rgb if self._uses_shared_base() else self.preview_rgb
            if (committed_frame is not None and not self._uses_shared_base()
                    and self.base_exposure_tenths.get()
                    and not self._owns_separate_preview(committed_frame)):
                committed_frame = committed_frame.copy()
            moved = (stroke is not None and before is not None and any(
                getattr(stroke, field) != getattr(before, field)
                for field in ("offset_x", "offset_y", "rotation", "length_scale", "width_scale")
            ))
            changed = self._history_changed_strokes(group_before, values) if moved else []
            self.object_drag_mode = None
            self.object_drag_start = None
            self.object_drag_original = None
            self.object_drag_group_before = None
            self.object_drag_group_originals = None
            self._clear_live_object_drag()
            if not changed:
                values[:] = self._clone_strokes(group_before)
                self._draw_selected_object_overlay()
                return "break"
            if (committed_frame is None or self.preview_base is None
                    or committed_frame.shape != self.preview_base.shape
                    or not committed_frame.flags.writeable
                    or any(array is not None and np.shares_memory(committed_frame, array)
                           for array in (self.preview_base, self.preview_source,
                                         self.preview_aligned_source, self.preview_original_source))):
                values[:] = self._clone_strokes(group_before)
                self._render_preview()
                self.status.set("局部像素缓存未就绪，本次变换未提交")
                return "break"
            old_positive = [item for item in group_before if not item.erase and item in changed]
            new_positive = [item for item in values if not item.erase and item in changed]
            footprint = old_positive[0] if old_positive else new_positive[0]
            full_width = self._object_canvas_width(key)
            boxes = list(getattr(self, "object_roi_pending_boxes", []))
            for item in [*old_positive, *new_positive]:
                scaled = self._preview_clone(item, full_width)
                extent = transformed_object_crop(self.preview_base, scaled, bounds_only=True)
                if extent is not None:
                    boxes.append(extent[3])
            for patch, box in live_patches:
                x0, y0, x1, y1 = box
                committed_frame[y0:y1, x0:x1] = patch
                boxes.append(box)
            if not boxes:
                values[:] = self._clone_strokes(group_before)
                self._render_preview()
                self.status.set("流星不在当前画布范围内，本次变换未提交")
                return "break"
            self.object_roi_reference = (key, index)
            self.object_roi_delete_only = False
            self.object_roi_include_selected = True
            self.object_roi_before = self._clone_strokes([footprint])[0]
            self.object_roi_before_strokes = self._clone_strokes(old_positive)
            self.object_roi_after_strokes = self._clone_strokes(new_positive)
            self.object_roi_base = self.preview_base
            self.object_roi_pending_boxes = boxes
            self.last_incremental_box = (
                min(box[0] for box in boxes), min(box[1] for box in boxes),
                max(box[2] for box in boxes), max(box[3] for box in boxes),
            )
            self._record_edit(key, ("group_transform", index,
                                    (group_before, self._clone_strokes(values))))
            self._commit_incremental_global_preview(
                committed_frame, validate=False, realtime=True, dirty_box=self.last_incremental_box,
            )
            self.status.set("整颗流星已移动；正在精算局部像素…")
            self._schedule_autosave()
            return "break"
        live_box = self.object_drag_live_box
        incremental = None
        committed_frame = getattr(self, "object_drag_live_background", None)
        if committed_frame is None and getattr(self, "preview_base", None) is not None and self.preview_base.size > 6_000_000:
            committed_frame = self.global_preview_rgb if self._uses_shared_base() else self.preview_rgb
        asynchronous_roi = (
            stroke is not None and before is not None and stroke != before
            and getattr(self, "preview_base", None) is not None and self.preview_base.size > 6_000_000
            and committed_frame is not None
            and committed_frame.flags.writeable
            and all(
                array is None or not np.shares_memory(committed_frame, array)
                for array in (self.preview_base, self.preview_source,
                              self.preview_aligned_source, self.preview_original_source)
            )
        )
        if asynchronous_roi:
            if (not self._uses_shared_base() and self.base_exposure_tenths.get()
                    and not self._owns_separate_preview(committed_frame)):
                committed_frame = committed_frame.copy()
            self.object_roi_reference = self.selected_object
            self.object_roi_delete_only = False
            self.object_roi_include_selected = True
            self.object_roi_before = replace(before, points=before.points.copy())
            self.object_roi_before_strokes = []
            self.object_roi_after_strokes = []
            self.object_roi_base = self.preview_base
            self.last_incremental_delete_error = None
            boxes = list(getattr(self, "object_roi_pending_boxes", []))
            for patch, box in self.object_drag_live_last_patches:
                x0, y0, x1, y1 = box
                committed_frame[y0:y1, x0:x1] = patch
                boxes.append(box)
            full_width = self._object_canvas_width(self.selected_object[0])
            for geometry in (before, stroke):
                bounds = transformed_object_crop(self.preview_base, auto_optimized_stroke(
                    self._preview_clone(geometry, full_width), bool(self.adjustment_defaults.get("auto_optimize", True))
                ), bounds_only=True)
                if bounds is not None:
                    boxes.append(bounds[3])
            self.object_roi_pending_boxes = boxes
            self.last_incremental_box = (
                min(b[0] for b in boxes), min(b[1] for b in boxes),
                max(b[2] for b in boxes), max(b[3] for b in boxes),
            )
            incremental = committed_frame
        elif stroke is not None and before is not None and stroke != before:
            incremental = self._incremental_selected_object_image(before)
        self.object_drag_mode = None
        self.object_drag_start = None
        self.object_drag_original = None
        if stroke is not None and before is not None and stroke != before:
            self._record_object_transform(before)
            if incremental is not None:
                self._commit_incremental_global_preview(
                    incremental, validate=False, realtime=True, dirty_box=self.last_incremental_box
                )
                self.status.set("流星位置已更新；正在精算局部像素…" if asynchronous_roi
                                else "流星局部已精确更新；未重绘画面其他区域")
                if asynchronous_roi:
                    self.exact_preview_status.set("精准预览：正在更新流星局部像素…")
            else:
                # A cache/decode miss must never promote one-object editing to a
                # complete project rebuild. Commit the already-visible local drag
                # frame as a temporary display cache; export still recomputes the
                # complete 16-bit result from source files.
                live_visual = self._materialize_live_drag_image()
                if live_visual is not None:
                    self._commit_incremental_global_preview(
                        live_visual, validate=False, realtime=True,
                        dirty_box=self.last_incremental_box or live_box,
                    )
                    self.status.set(
                        "流星局部拖动结果已保留；局部精算缓存未命中，未启动全图重建"
                    )
                else:
                    self._cancel_deferred_full_preview_work()
                    self._draw_selected_object_overlay()
                    self.status.set(
                        "流星位置已更新；局部像素层尚未就绪，未启动全图重建"
                    )
        else:
            self._draw_selected_object_overlay()
        self._clear_live_object_drag()
        if getattr(self, "object_roi_pending_boxes", None) and not asynchronous_roi:
            self._queue_object_roi_refinement()
        return "break"

    def _record_object_transform(self, before: Stroke) -> None:
        if self.selected_object is None:
            return
        key, index = self.selected_object
        stroke = self._selected_stroke()
        if stroke is None:
            return
        self._sync_matching_candidate(key, stroke)
        after = replace(stroke, points=stroke.points.copy())
        self._record_edit(key, ("transform", index, (before, after)))

    def _commit_group_state_change(
        self, reference: tuple[str, int], before: list[Stroke], kind: str,
    ) -> bool:
        """Record one logical-meteor edit and update only its old/new footprint."""
        key, index = reference
        values = self.strokes.get(key, [])
        after = self._clone_strokes(values)
        if before == after:
            return True
        self._record_edit(key, (kind, index, (before, after)))
        changed = self._history_changed_strokes(before, after)
        old_positive = [item for item in before if not item.erase and item in changed]
        new_positive = [item for item in after if not item.erase and item in changed]
        footprint = old_positive or new_positive
        if not footprint:
            return True
        incremental = self._incremental_recomposed_object_image(
            reference, footprint[0], include_selected=kind != "group_delete",
            before_strokes=old_positive, after_strokes=new_positive,
        )
        if incremental is None:
            return False
        self._commit_incremental_global_preview(
            incremental, validate=False, realtime=True, dirty_box=self.last_incremental_box,
        )
        return True

    def _matching_candidate(self, key: str, stroke: Stroke) -> tuple[int, Stroke] | None:
        for index, candidate in enumerate(self.candidates.get(key, [])):
            if candidate.auto_score == stroke.auto_score and candidate.points == stroke.points:
                return index, candidate
        return None

    def _sync_matching_candidate(self, key: str, stroke: Stroke) -> None:
        match = self._matching_candidate(key, stroke)
        if match is None:
            return
        _index, candidate = match
        candidate.locked = stroke.locked
        candidate.offset_x = stroke.offset_x
        candidate.offset_y = stroke.offset_y
        candidate.rotation = stroke.rotation
        candidate.length_scale = stroke.length_scale
        candidate.width_scale = stroke.width_scale
        candidate.opacity = stroke.opacity
        candidate.feather = stroke.feather
        candidate.brightness_override = stroke.brightness_override
        candidate.background_cleanup_override = stroke.background_cleanup_override
        candidate.saturation_override = stroke.saturation_override
        candidate.preserve_brightness_override = stroke.preserve_brightness_override
        candidate.match_exposure_override = stroke.match_exposure_override
        candidate.blend_mode_override = stroke.blend_mode_override
        candidate.star_removal = stroke.star_removal
        candidate.mask_choke = stroke.mask_choke
        candidate.auto_blend_enabled = stroke.auto_blend_enabled
        candidate.auto_strength = stroke.auto_strength
        candidate.auto_black_point = stroke.auto_black_point
        candidate.black_point_override = stroke.black_point_override
        candidate.auto_cleanup = stroke.auto_cleanup
        candidate.auto_brightness = stroke.auto_brightness
        candidate.auto_feather = stroke.auto_feather
        candidate.feather_manual = stroke.feather_manual
        candidate.source_mode = stroke.source_mode
        candidate.auto_profile = None if stroke.auto_profile is None else list(stroke.auto_profile)

    def _invalidate_global_preview(self) -> None:
        self.global_preview_signature = None
        self.global_preview_generation = getattr(self, "global_preview_generation", 0) + 1
        self.exact_preview_generation = getattr(self, "exact_preview_generation", 0) + 1
        scheduler = getattr(self, "background_tasks", None)
        if scheduler is not None:
            scheduler.cancel("global_preview_task")
            scheduler.cancel("exact_preview_task")
        self.global_preview_loading_signature = None
        self.exact_preview_loading_signature = None
        if self.global_exact_after_id is not None:
            try:
                self.after_cancel(self.global_exact_after_id)
            except tk.TclError:
                pass
            self.global_exact_after_id = None

    def _global_annotations_from_state(self) -> list[dict]:
        if self.preview_base is None:
            return []
        preview_height, preview_width = self.preview_base.shape[:2]
        annotations = []
        for key, values in self.strokes.items():
            if key not in self.pairs:
                continue
            if not any(not item.erase and item.points for item in values):
                continue
            try:
                if self.current_path is not None and key == str(self.current_path):
                    full_width = self.current_dims[0]
                else:
                    full_width = self._object_canvas_width(key)
            except Exception:
                full_width = self.current_dims[0]
            scaled = [self._preview_clone(item, full_width) for item in values]
            annotations.extend(meteor_source_annotations(
                Path(key).stem, scaled, preview_width, preview_height,
                key in self.use_original_sources,
            ))
        return annotations

    def _commit_incremental_global_preview(
        self, image: np.ndarray, validate: bool = False,
        realtime: bool = False, dirty_box: tuple[int, int, int, int] | None = None,
        refresh_mask: bool = False,
    ) -> None:
        """Commit the one-object live result without blanking/rebuilding the full sky."""
        if image is NO_VISIBLE_PIXEL_UPDATE:
            self._commit_no_visible_pixel_update()
            return
        # A local result supersedes every deferred whole-frame request. Leaving
        # one of these timers alive was why the UI looked correct immediately,
        # then restarted total-composite and exact-preview passes moments later.
        self._cancel_deferred_full_preview_work()
        # An empty project may display the clean-base cache directly. Detach it
        # on the first actual edit so a local meteor never modifies that base.
        if self._shares_clean_preview_cache(image):
            image = image.copy()
        exposed_separate = not self._uses_shared_base() and bool(self.base_exposure_tenths.get())
        # An exposed single-photo canvas is never a valid raw source for the
        # next global exposure change. Keep only its exact display frame.
        self.global_preview_rgb = None if exposed_separate else image
        self.separate_raw_preview_ref = None if exposed_separate else weakref.ref(image)
        self.separate_raw_preview_key = (
            (str(self.current_path), id(self.preview_base))
            if not self._uses_shared_base() and not exposed_separate else None
        )
        if not self._uses_shared_base():
            self.separate_owned_preview_ref = weakref.ref(image)
            self.separate_owned_preview_key = (
                str(self.current_path), id(self.preview_base), self.base_exposure_tenths.get()
            )
        else:
            self.separate_owned_preview_ref = None
            self.separate_owned_preview_key = None
        self.global_labeled_preview_rgb = None
        if self.view_mode.get() == "labeled" and not realtime:
            self.global_labeled_preview_rgb, _records = annotate_meteor_sources(
                image, self._global_annotations_from_state()
            )
        signature = self._global_preview_state_signature()
        self.global_preview_signature = signature
        # A local commit supersedes every older full-composite generation.
        self.global_preview_generation = getattr(self, "global_preview_generation", 0) + 1
        if not hasattr(self, "local_preview_commit_log"):
            self.local_preview_commit_log = deque()
        self.local_preview_revision = getattr(self, "local_preview_revision", 0) + 1
        self.local_preview_commit_log.append((self.local_preview_revision, dirty_box))
        # Retain every newer ROI while an exposure frame is in flight. Otherwise
        # bound this small metadata history, independently of full-worker epochs.
        exposure_revision = getattr(self, "base_exposure_pending_revision", None)
        while len(self.local_preview_commit_log) > 64 and (
            exposure_revision is None or self.local_preview_commit_log[0][0] <= exposure_revision
        ):
            self.local_preview_commit_log.popleft()
        # The main canvas stores an 8-bit display of the 16-bit exact result.
        # A one-object recomposition already updates that display at full source
        # resolution, so promote it to the current exact-view state instead of
        # invalidating and recomputing every meteor twice. Export still performs
        # the complete 16-bit pipeline from source files.
        if (
            self.preview_base is not None
            and image.shape[:2] == self.preview_base.shape[:2]
        ):
            exposure_ev = self.base_exposure_tenths.get() / 10.0
            if exposed_separate or abs(exposure_ev) < 1e-6:
                exact_image = image
            elif (
                dirty_box is not None
                and self.exact_preview_full_rgb is not None
                and self.exact_preview_full_rgb.shape == image.shape
            ):
                # The prior exact frame is still correct outside the edited
                # footprint. Re-expose only the changed pixels instead of
                # recompositing (or even re-exposing) the complete 8K canvas.
                exact_image = self.exact_preview_full_rgb
                if self._shares_clean_preview_cache(exact_image):
                    exact_image = exact_image.copy()
                x0, y0, x1, y1 = dirty_box
                exact_image[y0:y1, x0:x1] = adjust_composite_base_exposure(
                    image[y0:y1, x0:x1], self.preview_base[y0:y1, x0:x1], exposure_ev
                )
            else:
                exact_image = adjust_composite_base_exposure(
                    image, self.preview_base, exposure_ev
                )
            self.exact_preview_full_rgb = exact_image
            self.exact_preview_rgb = exact_image
            if realtime:
                # Labels are a derived diagnostic view. Do not regenerate the
                # full labeled frame for every slider tick; it will be rebuilt
                # only if the user actually opens that view.
                self.exact_labeled_preview_full_rgb = None
                self.exact_labeled_preview_rgb = None
            elif self.view_mode.get()=="labeled":
                annotations = self._global_annotations_from_state()
                labeled, _records = annotate_meteor_sources(exact_image, annotations)
                self.exact_labeled_preview_full_rgb = labeled.astype(np.uint8, copy=False)
                self.exact_labeled_preview_rgb = self.exact_labeled_preview_full_rgb
            self.exact_preview_signature = (
                None if exposed_separate and getattr(self, "base_exposure_pending_key", None) is not None
                else self._exact_preview_state_signature()
            )
            self.exact_preview_status.set("精准预览：当前流星已局部更新")
            # Stop an older full-frame worker at its next meteor boundary. Its
            # stale partial/final frames must never repaint this local result.
            self.exact_preview_generation = getattr(self, "exact_preview_generation", 0) + 1
        display_image = self.exact_preview_full_rgb if self.exact_preview_full_rgb is not None else image
        if refresh_mask and self.view_mode.get() == "blend":
            self._refresh_blend_mask_overlay()
        if realtime and self.view_mode.get() == "labeled" and dirty_box is not None:
            labeled=self.preview_rgb
            if labeled is None or labeled.shape!=image.shape or labeled is image:
                labeled=image.copy()
            height,width=image.shape[:2]
            font_scale=float(np.clip(max(width,height)/3600.,.65,2.4))
            # Include text and leader lines around the edited footprint. Draw
            # with full-canvas coordinates into this ROI; no delayed 8K copy.
            x0,y0,x1,y1=dirty_box
            x0=max(0,x0-int(1000*font_scale));x1=min(width,x1+int(1000*font_scale))
            y0=max(0,y0-int(100*font_scale));y1=min(height,y1+int(100*font_scale))
            local,_=annotate_meteor_sources(display_image[y0:y1,x0:x1],self._global_annotations_from_state(),
                origin=(x0,y0),full_shape=(height,width))
            labeled[y0:y1,x0:x1]=local
            self.global_labeled_preview_rgb=self.exact_labeled_preview_full_rgb=self.exact_labeled_preview_rgb=labeled
            display_image=labeled;dirty_box=(x0,y0,x1,y1)
        if not (
            realtime and dirty_box is not None
            and self._paste_realtime_preview_patch(
                display_image, dirty_box, show_mask_overlay=refresh_mask,
            )
        ):
            self._render_preview()
        if validate:
            self._schedule_global_exact_validation(signature)
        if getattr(self, "object_roi_pending_boxes", None) and not getattr(self, "object_roi_delivery_active", False):
            self._queue_object_roi_refinement()

    def _commit_no_visible_pixel_update(self) -> None:
        """Record an off-canvas edit without allocating or presenting a frame."""
        self._cancel_deferred_full_preview_work()
        self.last_incremental_box = None
        signature = self._global_preview_state_signature()
        self.global_preview_generation = getattr(self, "global_preview_generation", 0) + 1
        self.exact_preview_generation = getattr(self, "exact_preview_generation", 0) + 1
        self.local_preview_revision = getattr(self, "local_preview_revision", 0) + 1
        if not hasattr(self, "local_preview_commit_log"):
            self.local_preview_commit_log = deque()
        # An empty box is a valid, contiguous no-pixel edit for an in-flight
        # global EV frame. Its completion can keep all pixels as calculated.
        self.local_preview_commit_log.append((self.local_preview_revision, (0, 0, 0, 0)))
        exposure_revision = getattr(self, "base_exposure_pending_revision", None)
        while len(self.local_preview_commit_log) > 64 and (
            exposure_revision is None or self.local_preview_commit_log[0][0] <= exposure_revision
        ):
            self.local_preview_commit_log.popleft()
        self.global_labeled_preview_rgb = None
        self.exact_labeled_preview_full_rgb = None
        self.exact_labeled_preview_rgb = None
        shared = self._uses_shared_base()
        expected_owner = (
            self.output_mode.get(),
            None if shared else str(self.current_path),
            self.base_exposure_tenths.get() / 10.0,
        )
        try:
            exact_state = json.loads(self.exact_preview_signature)
            actual_owner = (
                exact_state.get("output_mode"), exact_state.get("current"),
                exact_state.get("base_exposure_ev"),
            )
        except (TypeError, ValueError):
            actual_owner = None
        exact_owned = (
            self.preview_base is not None
            and self.exact_preview_full_rgb is not None
            and self.exact_preview_full_rgb.shape == self.preview_base.shape
            and actual_owner == expected_owner
        )
        exposure_pending = getattr(self, "base_exposure_pending_key", None) is not None
        if exact_owned or (exposure_pending and not shared):
            self.global_preview_signature = signature
            self.exact_preview_signature = (
                None if exposure_pending else self._exact_preview_state_signature()
            )
        else:
            # The visible frame belongs to another source/EV or an unfinished
            # exact request. Keep its pixels, and let that genuine refresh run.
            self.global_preview_signature = None
            self.exact_preview_signature = None
            self.after_idle(self._render_preview)
        if exact_owned and not exposure_pending:
            self.exact_preview_status.set("精准预览：当前流星位置已更新")
        self._draw_selected_object_overlay()

    def _shares_clean_preview_cache(self, image: np.ndarray) -> bool:
        if self.preview_base is not None and np.shares_memory(image, self.preview_base):
            return True
        cache = getattr(self, "full_display_cache", None)
        lock = getattr(self, "preview_cache_lock", None)
        if cache is None or lock is None:
            return False
        with lock:
            return any(np.shares_memory(image, cached) for cached in cache.values())

    def _owns_separate_preview(self, image: np.ndarray) -> bool:
        reference = getattr(self, "separate_owned_preview_ref", None)
        return bool(
            image is not None and reference is not None and image is reference()
            and getattr(self, "separate_owned_preview_key", None) == (
                str(self.current_path), id(self.preview_base), self.base_exposure_tenths.get()
            )
            and not self._shares_clean_preview_cache(image)
            and all(source is None or not np.shares_memory(image, source)
                    for source in (self.preview_source, self.preview_aligned_source,
                                   self.preview_original_source))
        )

    def _has_separate_raw_preview(self, image: np.ndarray) -> bool:
        reference = getattr(self, "separate_raw_preview_ref", None)
        return bool(
            reference is not None and image is reference()
            and getattr(self, "separate_raw_preview_key", None)
            == (str(self.current_path), id(self.preview_base))
        )

    def _queue_object_roi_refinement(self) -> None:
        """Snapshot Tk state now; compute only a destination patch off-thread."""
        if self.object_drag_mode is not None:
            return
        if getattr(self, "object_roi_base", None) is not self.preview_base:
            self.object_roi_pending_boxes = []
            self.background_tasks.cancel("object_roi")
            return
        reference = self.object_roi_reference
        if reference is None or reference[0] not in self.pairs:
            self.object_roi_pending_boxes = []
            return
        state = SimpleNamespace(**self.__dict__)
        state.strokes = {key: [replace(s, points=s.points.copy()) for s in values] for key, values in self.strokes.items()}
        state.pairs = dict(self.pairs)
        state.original_sources = dict(self.original_sources)
        state.image_adjustments = {key: dict(values) for key, values in self.image_adjustments.items()}
        state.adjustment_defaults = dict(self.adjustment_defaults)
        state.object_roi_pending_boxes = list(self.object_roi_pending_boxes)
        state.object_roi_recompute_full_boxes = list(
            getattr(self, "object_roi_recompute_full_boxes", []),
        )
        state.object_roi_delete_only = bool(getattr(self, "object_roi_delete_only", False))
        state.object_roi_include_selected = bool(getattr(self, "object_roi_include_selected", True))
        state.output_mode = SimpleNamespace(get=lambda value=self.output_mode.get(): value)
        state.blend_mode = SimpleNamespace(get=lambda value=self.blend_mode.get(): value)
        state.base_exposure_tenths = SimpleNamespace(
            get=lambda value=self.base_exposure_tenths.get(): value
        )
        for name in ("_uses_shared_base", "_object_canvas_width", "_preview_clone", "_object_composite_settings"):
            setattr(state, name, MethodType(getattr(MeteorComposer, name), state))
        # These cache methods already protect array access with their cache lock;
        # neither reads Tk variables nor writes material pixels.
        state._cached_layer_preview = self._cached_layer_preview
        state._cached_full_image = self._cached_full_image
        signature = self._object_roi_state_signature()
        before = replace(self.object_roi_before, points=self.object_roi_before.points.copy())
        before_strokes = self._clone_strokes(getattr(self, "object_roi_before_strokes", []))
        after_strokes = self._clone_strokes(getattr(self, "object_roi_after_strokes", []))
        base = self.preview_base

        def work(token):
            if token.cancelled:
                return None
            result = MeteorComposer._incremental_recomposed_object_image(
                state, reference, before, state.object_roi_include_selected, roi_only=True,
                before_strokes=before_strokes, after_strokes=after_strokes,
                changed_pixels_only=state.object_roi_delete_only,
            )
            if token.cancelled:
                return None
            return ("object_roi", signature, base, result, state.last_incremental_delete_error)

        self._run_scheduled_worker("object_roi", work)

    def _object_roi_state_signature(self) -> str:
        # Shared composition does not depend on the navigation selection.
        # Separate outputs do, so switching photographs rejects the old patch.
        return json.dumps({
            "composition": self._global_preview_state_signature(),
            "exposure": self.base_exposure_tenths.get(),
            "output": self.output_mode.get(),
            "current": "" if self._uses_shared_base() else str(self.current_path),
        }, sort_keys=True, ensure_ascii=False)

    def _fail_object_roi_update(self, details: str | None) -> None:
        """Release local busy state and surface a failed pixel update explicitly."""
        self.object_roi_pending_boxes = []
        self.object_roi_recompute_full_boxes = []
        self.region_clear_roi_queue = []
        self.region_clear_roi_scheduling = False
        self.object_roi_delete_only = False
        self.object_roi_include_selected = True
        self.last_incremental_delete_error = details or "局部像素精算未返回结果"
        self.status.set("编辑已记录，但局部预览未完成；请用 F5 刷新完整融合预览")
        from runtime_log import append_runtime_log
        append_runtime_log("流星局部预览更新失败", self.last_incremental_delete_error)
        show_copyable_error(
            APP_NAME, "编辑已记录，但局部预览更新失败",
            parent=self, details=self.last_incremental_delete_error,
        )

    def _cancel_deferred_full_preview_work(self) -> None:
        """Cancel whole-project work superseded by a local object edit."""
        for attribute in (
            "global_preview_request_after_id",
            "exact_preview_request_after_id",
            "global_exact_after_id",
        ):
            after_id = getattr(self, attribute, None)
            if after_id is not None:
                try:
                    self.after_cancel(after_id)
                except tk.TclError:
                    pass
                setattr(self, attribute, None)
        self.global_preview_pending_signature = None
        self.exact_preview_pending_signature = None
        scheduler = getattr(self, "background_tasks", None)
        if scheduler is not None:
            scheduler.cancel("global_preview_task")
            scheduler.cancel("exact_preview_task")
        self.global_preview_loading_signature = None
        self.exact_preview_loading_signature = None
        self.global_preview_generation = getattr(self, "global_preview_generation", 0) + 1
        self.exact_preview_generation = getattr(self, "exact_preview_generation", 0) + 1

    def _paste_realtime_preview_patch(
        self, image: np.ndarray, dirty_box: tuple[int, int, int, int],
        *, show_mask_overlay: bool = False,
    ) -> bool:
        """Paste one changed image ROI into the existing Tk photo without a redraw."""
        if (
            self.view_mode.get() not in {"blend", "labeled"}
            or self.preview_photo is None
            or self.preview_rgb is None
            or image.shape != self.preview_rgb.shape
            or self.preview_display_size is None
        ):
            return False
        try:
            height, width = image.shape[:2]
            canvas_w = max(10, self.canvas.winfo_width())
            canvas_h = max(10, self.canvas.winfo_height())
            origin_x, origin_y = self._canvas_view_origin()
            crop_x0 = max(0, int(np.floor(origin_x)))
            crop_y0 = max(0, int(np.floor(origin_y)))
            crop_x1 = min(width, int(np.ceil(origin_x + canvas_w / self.canvas_zoom)))
            crop_y1 = min(height, int(np.ceil(origin_y + canvas_h / self.canvas_zoom)))
            x0, y0, x1, y1 = dirty_box
            # Include a couple of display pixels so resampling cannot leave a seam.
            pad = max(2, int(np.ceil(2.0 / max(self.canvas_zoom, 1e-6))))
            x0, y0 = max(crop_x0, x0 - pad), max(crop_y0, y0 - pad)
            x1, y1 = min(crop_x1, x1 + pad), min(crop_y1, y1 + pad)
            if x1 <= x0 or y1 <= y0:
                self.preview_rgb = image
                return True
            dx0 = int(round((x0 - crop_x0) * self.canvas_zoom))
            dy0 = int(round((y0 - crop_y0) * self.canvas_zoom))
            dx1 = int(round((x1 - crop_x0) * self.canvas_zoom))
            dy1 = int(round((y1 - crop_y0) * self.canvas_zoom))
            if dx1 <= dx0 or dy1 <= dy0:
                return False
            patch = Image.fromarray(image[y0:y1, x0:x1])
            if patch.size != (dx1 - dx0, dy1 - dy0):
                patch = patch.resize(
                    (dx1 - dx0, dy1 - dy0),
                    Image.Resampling.LANCZOS if self.canvas_zoom < 1.0 else Image.Resampling.BILINEAR,
                )
            if (show_mask_overlay and self.view_mode.get() == "blend"
                    and self.show_mask.get() and self.preview_mask_overlay is not None):
                mask, (mx0, my0, mx1, my1) = self.preview_mask_overlay
                ix0, iy0 = max(x0, mx0), max(y0, my0)
                ix1, iy1 = min(x1, mx1), min(y1, my1)
                if ix1 > ix0 and iy1 > iy0:
                    scale_x = (dx1 - dx0) / max(1, x1 - x0)
                    scale_y = (dy1 - dy0) / max(1, y1 - y0)
                    px0 = max(0, int(round((ix0 - x0) * scale_x)))
                    py0 = max(0, int(round((iy0 - y0) * scale_y)))
                    px1 = min(dx1 - dx0, int(round((ix1 - x0) * scale_x)))
                    py1 = min(dy1 - dy0, int(round((iy1 - y0) * scale_y)))
                    if px1 > px0 and py1 > py0:
                        alpha = cv2.resize(
                            mask[iy0 - my0:iy1 - my0, ix0 - mx0:ix1 - mx0],
                            (px1 - px0, py1 - py0), interpolation=cv2.INTER_AREA,
                        )
                        alpha = (np.clip(alpha, 0.0, 1.0) * 0.55)[..., None]
                        pixels = np.asarray(patch).copy()
                        target = pixels[py0:py1, px0:px1].astype(np.float32)
                        pixels[py0:py1, px0:px1] = np.clip(
                            target * (1.0 - alpha) + np.array((255, 35, 25)) * alpha,
                            0, 255,
                        ).astype(np.uint8)
                        patch = Image.fromarray(pixels)
            self.preview_rgb = image
            self.preview_frame_serial += 1
            self.viewport_cache.clear()
            patch_photo = ImageTk.PhotoImage(patch, master=self.canvas)
            self.canvas.tk.call(
                str(self.preview_photo), "copy", str(patch_photo),
                "-from", 0, 0, dx1 - dx0, dy1 - dy0,
                "-to", dx0, dy0,
            )
            self._draw_selected_object_overlay()
            return True
        except (tk.TclError, ValueError):
            return False

    def _paste_display_preview_patch(
        self, patch: np.ndarray, bounds: tuple[int, int, int, int],
    ) -> bool:
        """Show a coarse local result in the existing photo; exact state stays untouched."""
        if (
            self.view_mode.get() != "blend" or self.preview_photo is None
            or self.preview_rgb is None or self.preview_display_size is None
        ):
            return False
        try:
            height, width = self.preview_rgb.shape[:2]
            canvas_w = max(10, self.canvas.winfo_width())
            canvas_h = max(10, self.canvas.winfo_height())
            origin_x, origin_y = self._canvas_view_origin()
            crop_x0 = max(0, int(np.floor(origin_x)))
            crop_y0 = max(0, int(np.floor(origin_y)))
            crop_x1 = min(width, int(np.ceil(origin_x + canvas_w / self.canvas_zoom)))
            crop_y1 = min(height, int(np.ceil(origin_y + canvas_h / self.canvas_zoom)))
            bx0, by0, bx1, by1 = bounds
            x0, y0 = max(crop_x0,bx0), max(crop_y0,by0)
            x1, y1 = min(crop_x1,bx1), min(crop_y1,by1)
            if x1<=x0 or y1<=y0:
                return True
            dx0 = int(round((x0-crop_x0)*self.canvas_zoom))
            dy0 = int(round((y0-crop_y0)*self.canvas_zoom))
            dx1 = int(round((x1-crop_x0)*self.canvas_zoom))
            dy1 = int(round((y1-crop_y0)*self.canvas_zoom))
            if dx1<=dx0 or dy1<=dy0:
                return False
            source_h, source_w = patch.shape[:2]
            px0 = int(round((x0-bx0)*source_w/max(1,bx1-bx0)))
            py0 = int(round((y0-by0)*source_h/max(1,by1-by0)))
            px1 = int(round((x1-bx0)*source_w/max(1,bx1-bx0)))
            py1 = int(round((y1-by0)*source_h/max(1,by1-by0)))
            px0,py0 = min(source_w-1,max(0,px0)),min(source_h-1,max(0,py0))
            px1,py1 = min(source_w,max(px0+1,px1)),min(source_h,max(py0+1,py1))
            small = Image.fromarray(patch[py0:py1,px0:px1])
            if small.size != (dx1-dx0,dy1-dy0):
                small = small.resize((dx1-dx0,dy1-dy0),
                    Image.Resampling.LANCZOS if self.canvas_zoom < 1.0 else Image.Resampling.BILINEAR)
            photo = ImageTk.PhotoImage(small,master=self.canvas)
            self.canvas.tk.call(str(self.preview_photo),"copy",str(photo),
                                "-from",0,0,dx1-dx0,dy1-dy0,"-to",dx0,dy0)
            return True
        except (tk.TclError,ValueError):
            return False

    def _schedule_realtime_label_refresh(self) -> None:
        if self.realtime_label_after_id is not None:
            try:
                self.after_cancel(self.realtime_label_after_id)
            except tk.TclError:
                pass

        def refresh() -> None:
            self.realtime_label_after_id = None
            if self.global_preview_rgb is None or self.view_mode.get() != "labeled":
                return
            labeled, _records = annotate_meteor_sources(
                self.global_preview_rgb, self._global_annotations_from_state()
            )
            self.global_labeled_preview_rgb = labeled
            self.exact_labeled_preview_full_rgb = labeled
            self.exact_labeled_preview_rgb = labeled
            self._render_preview()

        self.realtime_label_after_id = self.after(420, refresh)

    def _schedule_global_exact_validation(self, signature: str) -> None:
        if self.global_exact_after_id is not None:
            try:
                self.after_cancel(self.global_exact_after_id)
            except tk.TclError:
                pass

        def validate() -> None:
            self.global_exact_after_id = None
            if (
                not self._uses_shared_base()
                or signature != self._global_preview_state_signature()
                or self.global_preview_signature != signature
            ):
                return
            # Keep the incremental image visible while one exact background
            # verification is coalesced and calculated off the UI thread.
            self.global_preview_signature = None
            self._render_preview()

        self.global_exact_after_id = self.after(1200, validate)

    def _clear_object_selection(self) -> None:
        self._clear_live_object_drag()
        self._clear_mask_choke_preview()
        self.selected_object = None
        self.object_drag_mode = None
        self.object_drag_start = None
        self.object_drag_original = None
        for item in self.object_overlay_items:
            self.canvas.delete(item)
        self.object_overlay_items = []
        self.object_handle_centers = {}
        if hasattr(self, "selected_object_controls"):
            self._load_selected_object_adjustments()

    def _delete_selected_shortcut(self, event):
        widget_class = event.widget.winfo_class() if event.widget else ""
        if widget_class in {"Entry", "TEntry", "Text", "TCombobox", "Spinbox", "TSpinbox"}:
            return None
        return self._delete_selected_object()

    def _delete_selected_object(self):
        if self.view_mode.get() not in {"blend", "labeled"} or self.selected_object is None:
            return None
        key, index = self.selected_object
        values = self.strokes.get(key, [])
        if not (0 <= index < len(values)):
            self._clear_object_selection()
            return "break"
        members = self._group_member_indices(self.selected_object)
        if len(members) > 1:
            before_group = self._clone_strokes(values)
            before_candidates = self._clone_strokes(self.candidates.get(key, []))
            removed = [before_group[i] for i in members if not before_group[i].erase]
            for member_index in reversed(members):
                del values[member_index]
            pool = self.candidates.get(key, [])
            for stroke in removed:
                match = self._matching_candidate(key, stroke)
                if match is not None:
                    pool.pop(match[0])
            self._record_edit(key, ("group_delete", index, (
                before_group, self._clone_strokes(values),
                before_candidates, self._clone_strokes(pool),
            )))
            updated = self._schedule_deleted_object_roi((key, index), removed)
            self._clear_object_selection()
            self._update_tree_status_for_key(key)
            self.status.set("已删除整颗流星；正在精算局部像素，可撤销" if updated
                            else "已删除整颗流星；局部预览尚未就绪，可撤销")
            return "break"
        before = replace(values[index], points=values[index].points.copy())
        stroke = values.pop(index)
        candidate_match = self._matching_candidate(key, stroke)
        if candidate_match is None:
            self._record_edit(key, ("delete", index, stroke))
        else:
            candidate_index, candidate = candidate_match
            self.candidates[key].pop(candidate_index)
            self._record_edit(key, ("delete_object", index, (stroke, candidate_index, candidate)))
        self._clear_object_selection()
        self._update_tree_status_for_key(key)
        queued = self._schedule_deleted_object_roi((key, index), [before])
        self.status.set("已删除这颗流星；正在精算局部像素，可用 Ctrl/Command+Z 恢复" if queued
                        else "已删除这颗流星；局部预览尚未就绪，可用 Ctrl/Command+Z 恢复")
        return "break"

    def _schedule_deleted_object_roi(
        self, reference: tuple[str, int], removed: list[Stroke],
        added: list[Stroke] | None = None,
    ) -> bool:
        """Keep a delete responsive while rebuilding only its old footprint."""
        if not getattr(self, "region_clear_roi_scheduling", False):
            self.region_clear_roi_queue = []
        self._cancel_deferred_full_preview_work()
        if self.preview_base is None or reference[0] not in self.pairs:
            return False
        full_width = self._object_canvas_width(reference[0])
        boxes = list(getattr(self, "object_roi_pending_boxes", []))
        self.object_roi_recompute_full_boxes = boxes.copy()
        added = added or []
        for stroke in [*removed, *added]:
            extent = transformed_object_crop(
                self.preview_base,
                auto_optimized_stroke(
                    self._preview_clone(stroke, full_width),
                    bool(self.adjustment_defaults.get("auto_optimize", True)),
                ),
                bounds_only=True,
            )
            if extent is not None:
                boxes.append(extent[3])
        if not boxes:
            # Nothing from this meteor falls on the displayed canvas.
            self.global_preview_signature = self._global_preview_state_signature()
            self.exact_preview_signature = self._exact_preview_state_signature()
            return True
        self.object_roi_reference = reference
        self.object_roi_delete_only = True
        # A deleted slot may now hold the following stroke. Only history undo
        # re-inserts the selected object into that slot.
        self.object_roi_include_selected = bool(added)
        footprint = (removed or added)[0]
        self.object_roi_before = replace(footprint, points=footprint.points.copy())
        self.object_roi_before_strokes = self._clone_strokes(removed)
        self.object_roi_after_strokes = self._clone_strokes(added)
        self.object_roi_base = self.preview_base
        self.object_roi_pending_boxes = boxes
        self.last_incremental_box = (
            min(box[0] for box in boxes), min(box[1] for box in boxes),
            max(box[2] for box in boxes), max(box[3] for box in boxes),
        )
        self._queue_object_roi_refinement()
        return True

    def _reset_selected_object(self) -> None:
        stroke = self._selected_stroke()
        if stroke is None:
            self.status.set("没有可重置的流星")
            return
        if self.selected_object is not None:
            members = self._group_member_indices(self.selected_object)
            if len(members) > 1:
                key, _index = self.selected_object
                before_group = self._clone_strokes(self.strokes[key])
                for member_index in members:
                    reset_stroke_geometry(self.strokes[key][member_index])
                self._commit_group_state_change(self.selected_object, before_group, "group_transform")
                self._draw_selected_object_overlay()
                self.status.set("已恢复整颗流星的原始位置和形态")
                return
        before = replace(stroke, points=stroke.points.copy())
        reset_stroke_geometry(stroke)
        if stroke != before:
            incremental = self._incremental_selected_object_image(before)
            self._record_object_transform(before)
            if incremental is not None:
                self._commit_incremental_global_preview(
                    incremental, validate=False, realtime=self.view_mode.get() == "blend",
                    dirty_box=self.last_incremental_box
                )
            else:
                self._invalidate_global_preview()
                self._render_preview()
        self.status.set("已恢复这颗流星的原始位置和形态；蒙版及融合参数保持不变")

    def _transform_selected_object(self) -> None:
        if self.selected_object is not None:
            self._open_transform_dialog(*self.selected_object)

    def _event_normalized(self, event) -> tuple[float, float] | None:
        x0, y0, x1, y1 = self.display_box
        if not (x0 <= event.x <= x1 and y0 <= event.y <= y1):
            return None
        return ((event.x - x0) / max(1, x1 - x0), (event.y - y0) / max(1, y1 - y0))

    def _clear_region_clear_selection(self, status: str | None = None) -> None:
        """Forget the completed marquee without changing project data."""
        self._close_region_clear_popup()
        if self.region_clear_item is not None:
            self.canvas.delete(self.region_clear_item)
        self.region_clear_item = None
        self.region_clear_selection = None
        if status:
            self.status.set(status)

    def _release_canvas_gesture_grab(self) -> None:
        """Best-effort release for every non-modal canvas gesture exit path."""
        try:
            if self.canvas.grab_current() is self.canvas:
                self.canvas.grab_release()
        except tk.TclError:
            pass

    def _snapshot_canvas_edit_state(self, key: str) -> dict[str, object]:
        """Keep an in-progress pointer commit atomic if local compositing raises."""
        return {
            "strokes": self._clone_strokes(self.strokes.get(key, [])),
            "candidates": self._clone_strokes(self.candidates.get(key, [])),
            "history": list(self.edit_history.get(key, [])),
            "redo": list(self.edit_redo.get(key, [])),
            "last_edit_key": self.last_edit_key,
            "shift_anchor": self.shift_anchors.get(key),
        }

    def _restore_canvas_edit_state(self, key: str, snapshot: dict[str, object]) -> None:
        self.strokes[key] = self._clone_strokes(snapshot["strokes"])
        self.candidates[key] = self._clone_strokes(snapshot["candidates"])
        self.edit_history[key] = list(snapshot["history"])
        self.edit_redo[key] = list(snapshot["redo"])
        self.last_edit_key = snapshot["last_edit_key"]
        anchor = snapshot["shift_anchor"]
        if anchor is None:
            self.shift_anchors.pop(key, None)
        else:
            self.shift_anchors[key] = anchor
        self._refresh_history_ui(key)
        self._update_tree_status_for_key(key)
        self._update_candidate_summary(key)

    def _clear_transient_canvas_capture(self) -> None:
        if self.active_canvas_line is not None:
            try:
                self.canvas.delete(self.active_canvas_line)
            except tk.TclError:
                pass
        self.active_canvas_line = None
        self.active_points = []
        self.active_selected_mask = None
        self.active_tool_mode = None
        self.active_tool_width = 0
        self.active_tool_feather = 0
        self.active_shift_line = False
        self.live_erase_stroke = None
        self.active_action_index = -1
        self._release_canvas_gesture_grab()
        self._update_brush_cursor()

    def _discard_failed_canvas_roi(self) -> None:
        self.background_tasks.cancel("object_roi")
        self.object_roi_pending_boxes = []
        self.object_roi_recompute_full_boxes = []

    def _report_canvas_commit_failure(self, label: str, error: Exception) -> None:
        details = traceback.format_exc()
        from runtime_log import append_runtime_log
        append_runtime_log(f"{label}未提交", details)
        self.status.set(f"{label}未提交；画布已恢复可操作，请查看运行日志")

    def _close_region_clear_popup(self) -> None:
        """Remove the in-canvas region palette without changing its marquee."""
        self.region_clear_menu_items = {}
        self.region_clear_menu_actions = {}
        try:
            self.canvas.delete("region_clear_menu")
        except tk.TclError:
            pass

    def _show_region_clear_popup(self, event) -> None:
        """Show an always-visible, non-modal palette inside the canvas."""
        self._close_region_clear_popup()
        # Canvas items cannot hide behind the main window or disappear from a
        # FocusOut race.  No Menu, Toplevel, focus transfer, or grab is used.
        panel_width, row_height, margin = 196, 30, 4
        panel_height = row_height * 2 + margin * 3
        viewport_width = max(1, int(self.canvas.winfo_width()))
        viewport_height = max(1, int(self.canvas.winfo_height()))
        left = int(np.clip(event.x + 10, margin, max(margin, viewport_width - panel_width - margin)))
        top = int(np.clip(event.y + 10, margin, max(margin, viewport_height - panel_height - margin)))
        right, bottom = left + panel_width, top + panel_height
        common = ("region_clear_menu",)
        self.canvas.create_rectangle(
            left, top, right, bottom, fill="#303030", outline="#ffb35c", width=1,
            tags=common,
        )
        remove_box = self.canvas.create_rectangle(
            left + margin, top + margin, right - margin, top + margin + row_height,
            fill="#51372b", outline="#bf7b45", width=1,
            tags=(*common, "region_clear_menu_remove"),
        )
        remove_text = self.canvas.create_text(
            (left + right) / 2, top + margin + row_height / 2, text="删除区域内所有流星",
            fill="#fff3e8", font=("TkDefaultFont", 10, "bold"),
            tags=(*common, "region_clear_menu_remove"),
        )
        cancel_box = self.canvas.create_rectangle(
            left + margin, top + margin * 2 + row_height, right - margin, bottom - margin,
            fill="#3c3c3c", outline="#6d6d6d", width=1,
            tags=(*common, "region_clear_menu_cancel"),
        )
        cancel_text = self.canvas.create_text(
            (left + right) / 2, top + margin * 2 + row_height * 1.5, text="取消选择",
            fill="#f0f0f0", font=("TkDefaultFont", 10),
            tags=(*common, "region_clear_menu_cancel"),
        )
        self.region_clear_menu_items = {"remove": remove_text, "cancel": cancel_text}
        self.region_clear_menu_actions = {
            remove_box: "remove", remove_text: "remove",
            cancel_box: "cancel", cancel_text: "cancel",
        }
        self.status.set("区域已选中：点击面板“移除所有”，或点“取消选择”")

    def _region_clear_menu_action_at(self, event) -> str | None:
        """Return the canvas-palette action under a real left-click, if any."""
        if not self.region_clear_menu_actions:
            return None
        try:
            items = self.canvas.find_overlapping(event.x, event.y, event.x, event.y)
        except tk.TclError:
            return None
        for item in reversed(items):
            action = self.region_clear_menu_actions.get(item)
            if action is not None:
                return action
        return None

    def _cancel_region_clear(self, status: str | None = None, *, clear_selection: bool = False) -> None:
        """Cancel only an in-progress drag, optionally also clearing its marquee."""
        active = self.region_clear_start is not None
        if active and self.region_clear_item is not None:
            self.canvas.delete(self.region_clear_item)
            self.region_clear_item = None
        self.region_clear_start = None
        self.region_clear_press_object = None
        self.region_clear_press_canvas = None
        self.region_clear_dragged = False
        if clear_selection:
            self._clear_region_clear_selection()
        self._release_canvas_gesture_grab()
        if active and status:
            self.status.set(status)
        self._update_brush_cursor()

    def _region_clear_focus_out(self, event) -> None:
        if self.region_clear_start is not None and event.widget in {self, self.canvas}:
            self._cancel_region_clear("已取消区域清理")

    def _canvas_gesture_focus_out(self, event) -> None:
        """A lost pointer release must never leave the canvas holding Tk input."""
        if event.widget not in {self, self.canvas}:
            return
        if self.active_selected_mask is not None:
            self._finish_selected_mask_stroke()
            self.status.set("已取消当前蒙版笔画")
        elif self.active_points:
            self._clear_transient_canvas_capture()
            self.status.set("已取消当前蒙版笔画")
        self._release_canvas_gesture_grab()

    def _region_clear_display_point(self, event) -> tuple[float, float] | None:
        x0, y0, x1, y1 = self.display_box
        if x1 <= x0 or y1 <= y0:
            return None
        return (
            float(np.clip(event.x, x0, x1)),
            float(np.clip(event.y, y0, y1)),
        )

    def _start_region_clear(self, event) -> str:
        if self.view_mode.get() not in {"blend", "labeled"} or self.preview_base is None:
            self.status.set("区域清理仅在显示融合或显示来源画布可用")
            return "break"
        x0, y0, x1, y1 = self.display_box
        if not (x0 <= event.x <= x1 and y0 <= event.y <= y1):
            return "break"
        point = self._event_normalized(event)
        if point is None:
            return "break"
        self._cancel_deferred_full_preview_work()
        self._cancel_region_clear()
        self._clear_region_clear_selection()
        self.region_clear_start = point
        self.region_clear_selection = (*point, *point)
        self.region_clear_press_canvas = (float(event.x), float(event.y))
        self.region_clear_dragged = False
        reference = self._find_object_near(event.x, event.y)
        self.region_clear_press_object = (
            reference if (self.view_mode.get() == "blend" and reference is not None
                          and self._object_has_final_alpha_at_event(reference, event)) else None
        )
        self._draw_region_clear_selection()
        try:
            self.canvas.grab_set()
        except tk.TclError:
            pass
        return "break"

    def _move_region_clear(self, event) -> str:
        if self.region_clear_start is None:
            return "break"
        point = self._event_normalized(event)
        if point is not None:
            press = self.region_clear_press_canvas
            if press is not None and np.hypot(float(event.x) - press[0], float(event.y) - press[1]) > 3.0:
                self.region_clear_dragged = True
            self.region_clear_selection = (*self.region_clear_start, *point)
            self._draw_region_clear_selection()
        return "break"

    def _draw_region_clear_selection(self) -> None:
        """Restore the normalized marquee after every canvas image redraw."""
        selection = self.region_clear_selection
        if selection is None:
            return
        x0, y0, x1, y1 = self.display_box
        left, top, right, bottom = selection
        coords = (
            x0 + left * (x1 - x0), y0 + top * (y1 - y0),
            x0 + right * (x1 - x0), y0 + bottom * (y1 - y0),
        )
        if self.region_clear_item is not None:
            try:
                if self.canvas.type(self.region_clear_item):
                    self.canvas.coords(self.region_clear_item, *coords)
                    return
            except tk.TclError:
                pass
        self.region_clear_item = self.canvas.create_rectangle(
            *coords, outline="#ffb35c", width=2, dash=(5, 3),
            tags=("region_clear",),
        )

    def _region_clear_image_box(
        self, first: tuple[float, float], second: tuple[float, float],
    ) -> tuple[int, int, int, int] | None:
        x0, y0, x1, y1 = self.display_box
        if x1 <= x0 or y1 <= y0 or self.preview_base is None:
            return None
        height, width = self.preview_base.shape[:2]
        left, right = sorted((first[0], second[0]))
        top, bottom = sorted((first[1], second[1]))
        ix0 = int(np.clip(np.floor((left - x0) * width / (x1 - x0)), 0, width))
        iy0 = int(np.clip(np.floor((top - y0) * height / (y1 - y0)), 0, height))
        ix1 = int(np.clip(np.ceil((right - x0) * width / (x1 - x0)), 0, width))
        iy1 = int(np.clip(np.ceil((bottom - y0) * height / (y1 - y0)), 0, height))
        return (ix0, iy0, ix1, iy1) if ix1 > ix0 and iy1 > iy0 else None

    def _selected_region_image_box(self) -> tuple[int, int, int, int] | None:
        selection = self.region_clear_selection
        if selection is None or self.preview_base is None:
            return None
        left, top, right, bottom = selection
        height, width = self.preview_base.shape[:2]
        x0, x1 = sorted((left, right))
        y0, y1 = sorted((top, bottom))
        ix0 = int(np.clip(np.floor(x0 * width), 0, width))
        iy0 = int(np.clip(np.floor(y0 * height), 0, height))
        ix1 = int(np.clip(np.ceil(x1 * width), 0, width))
        iy1 = int(np.clip(np.ceil(y1 * height), 0, height))
        return (ix0, iy0, ix1, iy1) if ix1 > ix0 and iy1 > iy0 else None

    def _region_clear_contains_event(self, event) -> bool:
        selection = self.region_clear_selection
        point = self._event_normalized(event)
        if selection is None or point is None:
            return False
        left, top, right, bottom = selection
        return min(left, right) <= point[0] <= max(left, right) and min(top, bottom) <= point[1] <= max(top, bottom)

    def _object_has_final_alpha_at_event(self, reference: tuple[str, int], event) -> bool:
        """Check the displayed object's effective alpha at one canvas point.

        Geometry hit testing intentionally has a generous tolerance for thin
        trails.  When the bulk rectangle tool is armed, do not let that broad
        tolerance steal a click in a spot that a later eraser has made empty.
        """
        if self.preview_base is None:
            return False
        point = self._event_normalized(event)
        if point is None:
            return False
        height, width = self.preview_base.shape[:2]
        px = int(np.clip(np.floor(point[0] * width), 0, width - 1))
        py = int(np.clip(np.floor(point[1] * height), 0, height - 1))
        return any(
            (key, index) == reference
            for key, index, _members in self._region_clear_hit_objects((px, py, px + 1, py + 1))
        )

    def _region_clear_hit_objects(
        self, selection: tuple[int, int, int, int],
    ) -> list[tuple[str, int, list[int]]]:
        """Find whole logical objects whose final transformed alpha hits selection."""
        if self.preview_base is None:
            return []
        sx0, sy0, sx1, sy1 = selection
        source_plane = self.preview_base[:, :, 0]
        auto_enabled = bool(self.adjustment_defaults.get("auto_optimize", True))
        hits = []
        for key, index in self._editable_object_refs():
            values = self.strokes.get(key, [])
            members = self._group_member_indices((key, index))
            if not members:
                continue
            try:
                # Region hit testing only consumes alpha.  Star removal changes
                # source pixels, and passing the one-channel base plane to
                # that optional color operation is both unnecessary and
                # invalid for a hit test.
                preview_values = [replace(
                    self._preview_clone(item, self._object_canvas_width(key)), star_removal=0.0,
                ) for item in values]
            except Exception:
                continue
            transformed = transformed_group_crop(
                source_plane, preview_values, members, fast=True, auto_optimize=auto_enabled,
            )
            if transformed is None:
                continue
            _patch, alpha, _validity, (mx0, my0, mx1, my1) = transformed
            # Old projects can contain an ungrouped chronological eraser.  The
            # compositor applies every such *later* eraser to this object, but
            # ``transformed_group_crop`` only sees the explicit group members.
            # Reproduce that final-alpha rule here so an erased-away spot does
            # not count as a region-clear hit.
            later_erasers = [
                replace(preview_values[position], erase=False,
                        points=preview_values[position].points.copy())
                for position in range(index + 1, len(preview_values))
                if preview_values[position].erase and preview_values[position].group_id is None
            ]
            if later_erasers:
                erased = build_mask_crop(later_erasers, source_plane.shape[1], source_plane.shape[0])
                if erased is not None:
                    erase_alpha, (ex0, ey0, ex1, ey1) = erased
                    ox0, oy0 = max(mx0, ex0), max(my0, ey0)
                    ox1, oy1 = min(mx1, ex1), min(my1, ey1)
                    if ox1 > ox0 and oy1 > oy0:
                        alpha = alpha.copy()
                        alpha[oy0-my0:oy1-my0, ox0-mx0:ox1-mx0] *= 1.0 - erase_alpha[
                            oy0-ey0:oy1-ey0,
                            ox0-ex0:ox1-ex0,
                        ]
            ix0, iy0 = max(sx0, mx0), max(sy0, my0)
            ix1, iy1 = min(sx1, mx1), min(sy1, my1)
            if alpha is not None and ix1 > ix0 and iy1 > iy0 and np.any(
                alpha[iy0-my0:iy1-my0, ix0-mx0:ix1-mx0] > 0.001
            ):
                hits.append((key, index, members))
        return hits

    def _region_clear_hit_candidates(
        self, selection: tuple[int, int, int, int],
    ) -> dict[str, set[int]]:
        """Find uncommitted candidates in every photo by their actual alpha."""
        if self.preview_base is None:
            return {}
        sx0, sy0, sx1, sy1 = selection
        source_plane = self.preview_base[:, :, 0]
        auto_enabled = bool(self.adjustment_defaults.get("auto_optimize", True))
        hits: dict[str, set[int]] = {}
        for key, candidates in self.candidates.items():
            try:
                preview_values = [self._preview_clone(item, self._object_canvas_width(key)) for item in candidates]
            except Exception:
                continue
            # A pool entry belonging to a committed meteor is not a separate
            # candidate-only object.  Its fate follows that meteor's final
            # alpha (including later legacy erasers) through
            # ``_region_clear_hit_objects``.  Testing it independently would
            # resurrect an erased-away accepted candidate as a false hit.
            committed = [
                stroke for stroke in self.strokes.get(key, [])
                if stroke.points and not stroke.erase
            ]
            for index, candidate in enumerate(preview_values):
                if candidate.erase or not candidate.points:
                    continue
                if any(
                    candidate.auto_score == stroke.auto_score
                    and candidate.points == stroke.points
                    for stroke in committed
                ):
                    continue
                transformed = transformed_group_crop(
                    source_plane, preview_values, [index], fast=True, auto_optimize=auto_enabled,
                )
                if transformed is None:
                    continue
                _patch, alpha, _validity, (mx0, my0, mx1, my1) = transformed
                ix0, iy0 = max(sx0, mx0), max(sy0, my0)
                ix1, iy1 = min(sx1, mx1), min(sy1, my1)
                if ix1 > ix0 and iy1 > iy0 and np.any(
                    alpha[iy0-my0:iy1-my0, ix0-mx0:ix1-mx0] > 0.001
                ):
                    hits.setdefault(key, set()).add(index)
        return hits

    def _finish_region_clear(self, event) -> str:
        first = self.region_clear_start
        point = self._event_normalized(event)
        if first is None or point is None:
            self._cancel_region_clear()
            return "break"
        press = self.region_clear_press_canvas
        moved = self.region_clear_dragged or (
            press is not None and np.hypot(float(event.x) - press[0], float(event.y) - press[1]) > 3.0
        )
        pressed_object = self.region_clear_press_object
        self.region_clear_start = None
        self.region_clear_press_canvas = None
        self.region_clear_press_object = None
        self.region_clear_dragged = False
        if not moved and pressed_object is not None:
            released_object = self._find_object_near(event.x, event.y)
            if (released_object == pressed_object
                    and self._object_has_final_alpha_at_event(pressed_object, event)):
                self._clear_region_clear_selection()
                self._release_canvas_gesture_grab()
                self.selected_canvas_tool.set(self.edit_mode.get())
                self._select_blend_object(pressed_object)
                self.status.set("已选中流星；可用画笔或橡皮擦直接编辑")
                return "break"
        if not moved:
            self._clear_region_clear_selection()
            self._release_canvas_gesture_grab()
            self.status.set("此处没有可选流星")
            return "break"
        self.region_clear_selection = (*first, *point)
        self._release_canvas_gesture_grab()
        selection = self._selected_region_image_box()
        if selection is None:
            self._clear_region_clear_selection("区域选择无效：请拖出一个区域")
            return "break"
        self._draw_region_clear_selection()
        self.status.set("已选择区域，在选框内右键可移除所有")
        self._update_brush_cursor()
        return "break"

    def _remove_selected_region_meteors(self) -> None:
        """Commit the explicit region-menu action, never the drag gesture."""
        selection = self._selected_region_image_box()
        if selection is None:
            self.status.set("区域选择无效；项目未修改")
            return
        hits = self._region_clear_hit_objects(selection)
        candidate_hits = self._region_clear_hit_candidates(selection)
        if not hits and not candidate_hits:
            self.status.set("区域清理未命中流星；项目未修改")
            return
        self._clear_region_clear_selection()
        self._commit_region_clear(hits, candidate_hits)

    def _commit_region_clear(
        self, hits: list[tuple[str, int, list[int]]], candidate_hits: dict[str, set[int]] | None = None,
    ) -> None:
        """Delete all hit logical meteors as one cross-photo history action."""
        by_key: dict[str, list[tuple[int, list[int]]]] = {}
        for key, index, members in hits:
            by_key.setdefault(key, []).append((index, members))
        states: dict[str, dict[str, list[Stroke]]] = {}
        roi_specs: list[tuple[tuple[str, int], list[Stroke], list[Stroke]]] = []
        candidate_hits = candidate_hits or {}
        for key in set(by_key) | set(candidate_hits):
            objects = by_key.get(key, [])
            before_strokes = self._clone_strokes(self.strokes.get(key, []))
            before_candidates = self._clone_strokes(self.candidates.get(key, []))
            removed_indices = {member for _index, members in objects for member in members}
            removed_positive = [
                before_strokes[position] for position in sorted(removed_indices)
                if not before_strokes[position].erase and before_strokes[position].points
            ]
            if not removed_positive and not candidate_hits.get(key):
                continue
            # Keep candidate behaviour identical to direct object deletion:
            # a locked/accepted candidate disappears with its meteor and is
            # restored by the same atomic undo payload.
            consumed_candidates: set[int] = set()
            for stroke in removed_positive:
                matching = next((
                    position for position, candidate in enumerate(before_candidates)
                    if position not in consumed_candidates
                    and candidate.auto_score == stroke.auto_score
                    and candidate.points == stroke.points
                ), None)
                if matching is not None:
                    consumed_candidates.add(matching)
            consumed_candidates.update(candidate_hits.get(key, set()))
            after_strokes = [
                stroke for position, stroke in enumerate(before_strokes)
                if position not in removed_indices
            ]
            after_candidates = [
                candidate for position, candidate in enumerate(before_candidates)
                if position not in consumed_candidates
            ]
            self.strokes[key] = self._clone_strokes(after_strokes)
            self.candidates[key] = self._clone_strokes(after_candidates)
            states[key] = {
                "before_strokes": before_strokes,
                "after_strokes": self._clone_strokes(after_strokes),
                "before_candidates": before_candidates,
                "after_candidates": self._clone_strokes(after_candidates),
            }
            for index, members in objects:
                object_before = [
                    before_strokes[position] for position in members
                    if not before_strokes[position].erase and before_strokes[position].points
                ]
                if object_before:
                    roi_specs.append(((key, index), self._clone_strokes(object_before), []))
        if not states:
            self.status.set("区域清理未命中流星；项目未修改")
            return
        anchor_key = self.last_edit_key or (str(self.current_path) if self.current_path else next(iter(states)))
        payload = {"states": states, "roi_specs": roi_specs}
        self._record_edit(anchor_key, ("batch_region_delete", 0, payload))
        # Only the anchor owns this global history action, but a state change
        # in another photo invalidates any redo branch that belonged to it.
        for key in states:
            if key != anchor_key:
                self.edit_redo.pop(key, None)
            self._update_tree_status_for_key(key)
            self._update_candidate_summary(key)
        if self.selected_object is not None and self.selected_object[0] in states:
            self._clear_object_selection()
        queued = self._queue_region_clear_roi(roi_specs)
        count = len(hits)
        self.status.set(
            f"已区域清理 {count} 颗流星/候选；正在精算局部像素，可撤销"
            if queued else f"已区域清理 {count} 颗流星/候选；局部预览尚未就绪，可撤销"
        )

    def _queue_region_clear_roi(
        self, specs: list[tuple[tuple[str, int], list[Stroke], list[Stroke]]],
    ) -> bool:
        """Run one compact delete ROI at a time for a cross-photo operation."""
        self.background_tasks.cancel("object_roi")
        self.object_roi_pending_boxes = []
        self.object_roi_recompute_full_boxes = []
        self.region_clear_roi_queue = [
            (reference, self._clone_strokes(removed), self._clone_strokes(added))
            for reference, removed, added in specs
        ]
        self._cancel_deferred_full_preview_work()
        return self._start_next_region_clear_roi()

    def _start_next_region_clear_roi(self) -> bool:
        while self.region_clear_roi_queue:
            reference, removed, added = self.region_clear_roi_queue.pop(0)
            self.region_clear_roi_scheduling = True
            try:
                queued = self._schedule_deleted_object_roi(reference, removed, added)
            finally:
                self.region_clear_roi_scheduling = False
            if not queued:
                continue
            if self.object_roi_pending_boxes:
                return True
        # All selected objects were outside the visible canvas, or every
        # compact patch has completed.  Metadata is already final either way.
        self.global_preview_signature = self._global_preview_state_signature()
        self.exact_preview_signature = self._exact_preview_state_signature()
        return True

    @staticmethod
    def _point_segment_distance(
        px: float, py: float, ax: float, ay: float, bx: float, by: float
    ) -> float:
        dx, dy = bx - ax, by - ay
        length2 = dx * dx + dy * dy
        if length2 <= 1e-12:
            return float(np.hypot(px - ax, py - ay))
        amount = np.clip(((px - ax) * dx + (py - ay) * dy) / length2, 0.0, 1.0)
        return float(np.hypot(px - (ax + amount * dx), py - (ay + amount * dy)))

    def _find_stroke_near(self, canvas_x: float, canvas_y: float) -> int | None:
        """Return the closest positive stroke under/near the pointer."""
        if not self.current_path or self.preview_source is None:
            return None
        x0, y0, x1, y1 = self.display_box
        if not (x0 <= canvas_x <= x1 and y0 <= canvas_y <= y1):
            return None
        display_scale = (x1 - x0) / max(1, self.current_dims[0])
        best_index: int | None = None
        best_edge_distance = float("inf")
        for index, stroke in enumerate(self.strokes.get(str(self.current_path), [])):
            if stroke.erase or not stroke.points:
                continue
            transformed = transformed_stroke_points(stroke, *self.current_dims)
            points = [(x0 + px * (x1 - x0), y0 + py * (y1 - y0)) for px, py in transformed]
            if len(points) == 1:
                distance = float(np.hypot(canvas_x - points[0][0], canvas_y - points[0][1]))
            else:
                distance = min(
                    self._point_segment_distance(canvas_x, canvas_y, *start, *end)
                    for start, end in zip(points, points[1:])
                )
            edge_distance = distance - max(2.0, stroke.width * stroke.width_scale * display_scale * 0.5)
            if edge_distance <= 12.0 and edge_distance < best_edge_distance:
                best_edge_distance = edge_distance
                best_index = index
        return best_index

    def _highlight_stroke(self, index: int) -> None:
        if self.context_highlight is not None:
            self.canvas.delete(self.context_highlight)
            self.context_highlight = None
        if not self.current_path:
            return
        values = self.strokes.get(str(self.current_path), [])
        if not (0 <= index < len(values)) or not values[index].points:
            return
        x0, y0, x1, y1 = self.display_box
        transformed = transformed_stroke_points(values[index], *self.current_dims)
        coords = [value for point in transformed
                  for value in (x0 + point[0] * (x1 - x0), y0 + point[1] * (y1 - y0))]
        if len(coords) == 2:
            x, y = coords
            self.context_highlight = self.canvas.create_oval(
                x - 6, y - 6, x + 6, y + 6, outline="#ffd60a", width=3
            )
        else:
            self.context_highlight = self.canvas.create_line(
                *coords, fill="#ffd60a", width=3, capstyle="round", joinstyle="round"
            )

    def _show_mask_menu(self, event):
        if self.view_mode.get() in {"blend", "labeled"}:
            # A completed marquee owns right-clicks inside itself even if a
            # preceding click changed the active canvas tool.  The marquee is
            # a pending, non-destructive selection until its canvas command
            # is explicitly clicked.
            if (self.region_clear_selection is not None
                    and self._region_clear_contains_event(event)):
                self._show_region_clear_popup(event)
                return "break"
            reference = self._find_object_near(event.x, event.y)
            if reference is not None:
                previous_selection = self.selected_object
                self.selected_object = reference
                if (self.view_mode.get() == "blend" and previous_selection != reference
                        and self.selected_canvas_tool.get() in {"move", "region_clear"}):
                    if self.selected_canvas_tool.get() == "region_clear":
                        self._cancel_region_clear(clear_selection=True)
                    self.selected_canvas_tool.set(self.edit_mode.get())
                elif previous_selection != reference and self.selected_canvas_tool.get() == "move":
                    self.selected_canvas_tool.set(self.edit_mode.get())
                self._draw_selected_object_overlay()
                if self.view_mode.get() == "blend" and hasattr(self, "control_notebook"):
                    self.control_notebook.select(self.selected_tools_tab)
            if self._selected_stroke() is None:
                self.status.set("此处附近没有可编辑的流星")
                self._draw_selected_object_overlay()
                return "break"
            self._draw_selected_object_overlay()
            try:
                self.object_menu.tk_popup(event.x_root, event.y_root)
            finally:
                self.object_menu.grab_release()
            return "break"
        if self.view_mode.get() != "source":
            self.status.set("干净底图仅用于检查；请在 1 流星素材图中编辑蒙版")
            return "break"
        index = self._find_stroke_near(event.x, event.y)
        if index is None:
            self.status.set("此处附近没有可整条删除的蒙版")
            return "break"
        self.context_stroke_index = index
        self._highlight_stroke(index)
        stroke = self.strokes[str(self.current_path)][index]
        self.mask_menu.entryconfigure(0, state="disabled" if stroke.locked else "normal")
        self.mask_menu.entryconfigure(1, label="解除锁定" if stroke.locked else "锁定这条蒙版")
        self.mask_menu.entryconfigure(
            3, state="normal" if any(stroke_is_transformed(self.strokes[str(self.current_path)][i])
                                     for i in self._group_member_indices((str(self.current_path), index)))
            else "disabled",
        )
        self.status.set("已选中锁定蒙版；可解除锁定" if stroke.locked else "已选中整条蒙版；可删除或锁定")
        try:
            self.mask_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self.mask_menu.grab_release()
        return "break"

    def _delete_mask_at_event(self, event):
        if self.view_mode.get() in {"blend", "labeled"}:
            reference = self._find_object_near(event.x, event.y)
            if reference is not None:
                self.selected_object = reference
                return self._delete_selected_object()
            return "break"
        if self.view_mode.get() != "source":
            return "break"
        index = self._find_stroke_near(event.x, event.y)
        if index is None:
            self.status.set("此处附近没有可整条删除的蒙版")
            return "break"
        self.context_stroke_index = index
        self._delete_context_stroke()
        return "break"

    def _restore_context_stroke_geometry(self) -> None:
        """Restore the hit logical meteor without changing its strokes or settings."""
        if self.current_path is None or self.context_stroke_index is None:
            return
        key, index = str(self.current_path), self.context_stroke_index
        values = self.strokes.get(key, [])
        if not (0 <= index < len(values)) or values[index].erase:
            return
        members = self._group_member_indices((key, index))
        if not any(stroke_is_transformed(values[i]) for i in members):
            return
        before = self._clone_strokes(values)
        for i in members:
            reset_stroke_geometry(values[i])
        self._record_edit(key, ("group_transform", index, (before, self._clone_strokes(values))))
        self.context_stroke_index = None
        if self.context_highlight is not None:
            self.canvas.delete(self.context_highlight)
            self.context_highlight = None
        self._render_preview()
        self._schedule_group_adjustment_roi((key, index), before, show_mask=False, fast_preview=False)
        self.status.set("已还原整颗流星的原始位置和形态；蒙版及融合参数保持不变")

    def _record_edit(self, key: str, action: tuple[str, int, object]) -> None:
        history = self.edit_history.setdefault(key, [])
        history.append(action)
        if len(history) > EDIT_HISTORY_LIMIT:
            del history[:-EDIT_HISTORY_LIMIT]
        self.edit_redo.pop(key, None)
        self.last_edit_key = key
        self._refresh_history_ui(key)
        self._schedule_autosave()

    def _record_or_coalesce_adjustment(
        self, key: str, index: int, before: Stroke, after: Stroke,
    ) -> None:
        """Treat a continuous slider drag as one user-visible history step."""
        history = self.edit_history.get(key, [])
        if history and not self.edit_redo.get(key):
            kind, previous_index, payload = history[-1]
            if kind == "adjust" and previous_index == index:
                original_before, previous_after = payload
                if previous_after == before:
                    history[-1] = ("adjust", index, (original_before, after))
                    self.last_edit_key = key
                    self._refresh_history_ui(key)
                    self._schedule_autosave()
                    return
        self._record_edit(key, ("adjust", index, (before, after)))

    def _active_history_key(self) -> str | None:
        if self.view_mode.get() in {"blend", "labeled"} and self.last_edit_key:
            return self.last_edit_key
        return str(self.current_path) if self.current_path else None

    @staticmethod
    def _history_action_label(action: tuple[str, int, object]) -> str:
        kind, _index, payload = action
        if kind == "extend":
            return "续接橡皮擦修改" if payload[1].erase else "续接画笔蒙版"
        if kind == "batch_source":
            return "切换本图全部流星来源"
        if kind == "batch_region_delete":
            return "区域清理流星"
        if kind == "batch_remeasure_masks":
            return "重算自动蒙版宽度"
        if kind == "batch_adjust":
            return "批量调整（当前筛选）"
        if kind in {"group_add", "group_edit"}:
            return "补画同一颗流星" if kind == "group_add" else "续接同一颗流星"
        if kind == "group_transform":
            return "变换整颗流星"
        if kind == "group_adjust":
            return "调整整颗流星参数"
        if kind == "group_delete":
            return "删除整颗流星"
        if kind == "group_lock":
            return "锁定/解除锁定整颗流星"
        labels = {
            "add": "添加画笔蒙版" if not getattr(payload, "erase", False) else "添加橡皮擦修改",
            "delete": "删除蒙版",
            "delete_object": "删除单颗流星",
            "clear": "清除未锁定蒙版",
            "transform": "变换单颗流星",
            "adjust": "调整单颗流星参数",
            "source": "切换单颗流星素材来源",
            "lock": "锁定/解除锁定蒙版",
            "threshold": "调整候选数量",
            "detect": "运行候选检测",
        }
        return labels.get(kind, "编辑")

    @staticmethod
    def _clone_strokes(values: Iterable[Stroke]) -> list[Stroke]:
        return [replace(item, points=item.points.copy()) for item in values]

    def _refresh_history_ui(self, key: str | None = None) -> None:
        tree = getattr(self, "history_tree", None)
        if tree is None:
            return
        active_key = self._active_history_key()
        if key is not None and active_key != key:
            return
        history = self.edit_history.get(active_key, []) if active_key else []
        redo = self.edit_redo.get(active_key, []) if active_key else []
        timeline = list(history) + list(reversed(redo))
        position = len(history)
        self.undo_button.configure(state="normal" if history else "disabled")
        self.redo_button.configure(state="normal" if redo else "disabled")
        notebook = getattr(self, "control_notebook", None)
        history_tab = getattr(self, "history_tools_tab", None)
        if notebook is not None and history_tab is not None:
            try:
                if notebook.select() != str(history_tab):
                    return
            except tk.TclError:
                return
        self.history_ui_updating = True
        try:
            tree.delete(*tree.get_children())
            start_label = "历史窗口起点" if len(timeline) >= EDIT_HISTORY_LIMIT else "初始状态"
            if position == 0:
                start_label += "  ← 当前"
            tree.insert("", "end", iid="0", values=("0", start_label))
            for step, action in enumerate(timeline, 1):
                label = self._history_action_label(action)
                if step == position:
                    label += "  ← 当前"
                elif step > position:
                    label += "  （可重做）"
                tree.insert("", "end", iid=str(step), values=(str(step), label))
            selected = str(position)
            tree.selection_set(selected)
            tree.focus(selected)
            tree.see(selected)
            self.history_position_label.configure(text=f"{position} / {len(timeline)}")
        finally:
            self.history_ui_updating = False

    def _control_tab_changed(self, _event=None) -> None:
        try:
            if self.control_notebook.select() == str(self.history_tools_tab):
                self._refresh_history_ui()
        except tk.TclError:
            return

    def _show_history_panel(self) -> None:
        """Expose the selectable 100-step timeline from the main toolbar."""
        self.control_notebook.select(self.history_tools_tab)
        self._refresh_history_ui()
        self.history_tree.focus_set()
        self.status.set("操作历史已展开")

    def _history_selection_changed(self, _event=None) -> None:
        if self.history_ui_updating or self.history_batch_navigation:
            return
        selection = self.history_tree.selection()
        if not selection:
            return
        try:
            target = int(selection[0])
        except (TypeError, ValueError):
            return
        key = self._active_history_key()
        if key is None:
            return
        current = len(self.edit_history.get(key, []))
        total = current + len(self.edit_redo.get(key, []))
        target = max(0, min(total, target))
        if target == current:
            return
        before_state = self._clone_strokes(self.strokes.get(key, []))
        region_specs: list[tuple[tuple[str, int], list[Stroke], list[Stroke]]] = []
        region_keys: set[str] = set()
        self.history_batch_navigation = True
        try:
            while len(self.edit_history.get(key, [])) > target:
                action = self.edit_history[key][-1]
                if action[0] == "batch_region_delete":
                    region_specs.extend(
                        (reference, added, removed)
                        for reference, removed, added in action[2].get("roi_specs", [])
                    )
                    region_keys.update(action[2].get("states", {}))
                before = len(self.edit_history.get(key, []))
                self.undo_stroke()
                if len(self.edit_history.get(key, [])) >= before:
                    break
            while len(self.edit_history.get(key, [])) < target and self.edit_redo.get(key):
                action = self.edit_redo[key][-1]
                if action[0] == "batch_region_delete":
                    region_specs.extend(action[2].get("roi_specs", []))
                    region_keys.update(action[2].get("states", {}))
                before = len(self.edit_history.get(key, []))
                self.redo_stroke()
                if len(self.edit_history.get(key, [])) <= before:
                    break
        finally:
            self.history_batch_navigation = False
        self._restore_shift_anchor()
        self._update_tree_status_for_key(key)
        if self.selected_object is not None and self.selected_object[0] == key:
            self._load_selected_object_adjustments()
        after_state = self._clone_strokes(self.strokes.get(key, []))
        local_updated = self._commit_history_action_locally(
            key, ("detect", 0, (before_state, after_state)), undo=False,
        )
        if region_specs:
            region_updated = self._queue_region_clear_roi(region_specs)
            local_updated = local_updated or region_updated
            for affected_key in region_keys:
                self._update_tree_status_for_key(affected_key)
                self._update_candidate_summary(affected_key)
        self._refresh_history_ui(key)
        self._schedule_autosave()
        self.status.set(
            f"已回到操作历史版本 {target}；像素已局部同步，继续修改将丢弃后续记录"
            if local_updated else
            f"已回到操作历史版本 {target}；已阻止全部融合重建，继续修改将丢弃后续记录"
        )

    @staticmethod
    def _resolve_transform_action_index(
        values: list[Stroke], recorded_index: int, expected: Stroke
    ) -> int | None:
        """Find the transformed object even if later insertions shifted its index."""
        if 0 <= recorded_index < len(values) and values[recorded_index] == expected:
            return recorded_index
        return next((i for i, item in enumerate(values) if item == expected), None)

    def _delete_context_stroke(self) -> None:
        if not self.current_path or self.context_stroke_index is None:
            return
        key = str(self.current_path)
        values = self.strokes.get(key, [])
        index = self.context_stroke_index
        if not (0 <= index < len(values)) or values[index].erase:
            self.context_stroke_index = None
            return
        if values[index].locked:
            self.status.set("这条蒙版已锁定；请先右键解除锁定")
            return
        stroke = values.pop(index)
        self._record_edit(key, ("delete", index, stroke))
        self.context_stroke_index = None
        if self.context_highlight is not None:
            self.canvas.delete(self.context_highlight)
            self.context_highlight = None
        self._restore_shift_anchor()
        self._update_tree_status()
        self._render_preview()
        self.status.set("已删除整条蒙版；可用 Ctrl/Command+Z 恢复")

    def _toggle_context_lock(self) -> None:
        if not self.current_path or self.context_stroke_index is None:
            return
        key = str(self.current_path)
        values = self.strokes.get(key, [])
        index = self.context_stroke_index
        if not (0 <= index < len(values)) or values[index].erase:
            return
        members = self._group_member_indices((key, index))
        if len(members) > 1:
            before_group = self._clone_strokes(values)
            locked = not values[index].locked
            for member_index in members:
                values[member_index].locked = locked
            self._record_edit(key, ("group_lock", index, (before_group, self._clone_strokes(values))))
            self.context_stroke_index = None
            self._render_preview()
            self.status.set("已锁定整颗流星" if locked else "已解除整颗流星锁定")
            return
        before = replace(values[index], points=values[index].points.copy())
        values[index].locked = not values[index].locked
        locked = values[index].locked
        for candidate in self.candidates.get(key, []):
            if candidate.auto_score == values[index].auto_score and candidate.points == values[index].points:
                candidate.locked = locked
        after = replace(values[index], points=values[index].points.copy())
        self._record_edit(key, ("lock", index, (before, after)))
        self.context_stroke_index = None
        self._update_candidate_summary(key)
        self._render_preview()
        self.status.set("已锁定这条蒙版，调阈值或清除此图时都会保留" if locked else "已解除这条蒙版的锁定")
        self._schedule_autosave()

    def _transform_context_stroke(self) -> None:
        if not self.current_path or self.context_stroke_index is None:
            return
        key = str(self.current_path)
        index = self.context_stroke_index
        values = self.strokes.get(key, [])
        if not (0 <= index < len(values)) or values[index].erase:
            self.context_stroke_index = None
            return
        self.context_stroke_index = None
        if self.context_highlight is not None:
            self.canvas.delete(self.context_highlight)
            self.context_highlight = None
        self.selected_object = (key, index)
        self.view_mode.set("blend")
        self._render_preview()
        self._load_selected_object_adjustments()
        self._draw_selected_object_overlay()
        scope = "融合预览" if self._uses_shared_base() else "当前图融合预览"
        self.status.set(
            f"已进入{scope}并选中流星：拖动主体移动，拖动手柄旋转或拉伸；"
            "右键可输入精确数值"
        )

    def _open_transform_dialog(self, object_key: str, index: int) -> None:
        values = self.strokes.get(object_key, [])
        if not (0 <= index < len(values)) or values[index].erase:
            return
        stroke = values[index]
        group_members = self._group_member_indices((object_key, index))
        before = replace(stroke, points=stroke.points.copy())
        dialog = tk.Toplevel(self)
        dialog.title("变换这颗流星")
        dialog.transient(self)
        dialog.grab_set()
        frame = ttk.Frame(dialog, padding=12)
        frame.pack(fill="both", expand=True)
        variables = {
            "offset_x": tk.DoubleVar(value=stroke.offset_x),
            "offset_y": tk.DoubleVar(value=stroke.offset_y),
            "rotation": tk.DoubleVar(value=stroke.rotation),
            "length_scale": tk.DoubleVar(value=stroke.length_scale),
            "width_scale": tk.DoubleVar(value=stroke.width_scale),
            "opacity": tk.DoubleVar(value=stroke.opacity * 100.0),
        }
        rows = [
            ("水平移动(px)", "offset_x", -10000, 10000, 1),
            ("垂直移动(px)", "offset_y", -10000, 10000, 1),
            ("旋转(度)", "rotation", -180, 180, 0.1),
            ("沿流星方向拉伸", "length_scale", 0.05, 10, 0.01),
            ("横向宽度缩放", "width_scale", 0.05, 10, 0.01),
            ("不透明度(%)", "opacity", 0, 100, 1),
        ]
        for row, (label, key, minimum, maximum, increment) in enumerate(rows):
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=3)
            ttk.Spinbox(
                frame, from_=minimum, to=maximum, increment=increment,
                textvariable=variables[key], width=14,
            ).grid(row=row, column=1, sticky="ew", padx=(10, 0), pady=3)
        ttk.Label(
            frame,
            text="所有变换都是非破坏性的；“恢复真实位置”会清除移动、旋转和拉伸。",
        ).grid(row=len(rows), column=0, columnspan=2, sticky="w", pady=(8, 4))
        buttons = ttk.Frame(frame)
        buttons.grid(row=len(rows) + 1, column=0, columnspan=2, sticky="e", pady=(8, 0))

        def apply_values(reset: bool = False) -> None:
            before_group = self._clone_strokes(values) if len(group_members) > 1 else None
            try:
                if reset:
                    for member_index in group_members:
                        reset_stroke_geometry(values[member_index])
                else:
                    changes = {
                        "offset_x": float(variables["offset_x"].get()),
                        "offset_y": float(variables["offset_y"].get()),
                        "rotation": float(variables["rotation"].get()),
                        "length_scale": max(0.05, float(variables["length_scale"].get())),
                        "width_scale": max(0.05, float(variables["width_scale"].get())),
                        "opacity": float(np.clip(float(variables["opacity"].get()) / 100.0, 0.0, 1.0)),
                    }
                    if len(group_members) > 1 and stroke.group_pivot_x is None:
                        width, height = self.current_dims
                        points = np.asarray([
                            (x * (width - 1), y * (height - 1))
                            for member_index in group_members if not values[member_index].erase
                            for x, y in values[member_index].points
                        ])
                        pivot = points.mean(axis=0)
                        angle = float(np.rad2deg(np.arctan2(
                            points[-1, 1] - points[0, 1], points[-1, 0] - points[0, 0]
                        )))
                        for member_index in group_members:
                            member = values[member_index]
                            member.group_pivot_x = float(pivot[0] / max(1, width - 1))
                            member.group_pivot_y = float(pivot[1] / max(1, height - 1))
                            member.group_axis_angle = angle
                    for member_index in group_members:
                        for field, value in changes.items():
                            setattr(values[member_index], field, value)
            except (ValueError, tk.TclError):
                show_copyable_error(APP_NAME, "变换参数无效", parent=dialog)
                return
            self.context_stroke_index = None
            if before_group is not None:
                self._commit_group_state_change((object_key, index), before_group, "group_transform")
                self._draw_selected_object_overlay()
                dialog.destroy()
                return
            incremental = None
            if stroke != before:
                if self.selected_object == (object_key, index):
                    incremental = self._incremental_selected_object_image(before)
                self._sync_matching_candidate(object_key, stroke)
                after = replace(stroke, points=stroke.points.copy())
                self._record_edit(object_key, ("transform", index, (before, after)))
            if incremental is not None:
                self._commit_incremental_global_preview(
                    incremental, validate=False, realtime=self.view_mode.get() == "blend",
                    dirty_box=self.last_incremental_box
                )
            else:
                self._invalidate_global_preview()
                self._render_preview()
            dialog.destroy()

        ttk.Button(buttons, text="恢复真实位置", command=lambda: apply_values(True)).pack(side="left")
        ttk.Button(buttons, text="取消", command=dialog.destroy).pack(side="left", padx=6)
        ttk.Button(buttons, text="应用", command=apply_values).pack(side="left")
        from action_icons import iconize_actions
        iconize_actions(dialog)

    def _selected_mask_geometry(self, reference: tuple[str, int]):
        """Return the fixed group pivot and its source-to-canvas linear map."""
        key, index = reference
        values = self.strokes[key]
        members = self._group_member_indices(reference)
        positive = [values[i] for i in members if not values[i].erase and values[i].points]
        if not positive:
            return None
        representative = values[index]
        width, height = self.current_dims
        points = np.asarray([
            (x * max(1, width - 1), y * max(1, height - 1))
            for item in positive for x, y in item.points
        ], np.float64)
        pivot = (np.asarray((representative.group_pivot_x * max(1, width - 1),
                             representative.group_pivot_y * max(1, height - 1)))
                 if representative.group_pivot_x is not None and representative.group_pivot_y is not None
                 else points.mean(axis=0))
        direction = points[-1] - points[0] if len(points) > 1 else np.asarray((1.0, 0.0))
        axis_angle = (float(representative.group_axis_angle)
                      if representative.group_axis_angle is not None else
                      float(np.rad2deg(np.arctan2(direction[1], direction[0]))))
        theta = np.deg2rad(axis_angle)
        rotation = np.deg2rad(representative.rotation)
        def rot(angle):
            return np.asarray(((np.cos(angle), -np.sin(angle)),
                               (np.sin(angle), np.cos(angle))), np.float64)
        axis = rot(theta)
        linear = rot(rotation) @ axis @ np.diag((
            max(0.05, representative.length_scale), max(0.05, representative.width_scale),
        )) @ axis.T
        return pivot, axis_angle, linear, np.linalg.inv(linear)

    def _start_selected_mask_stroke(self, event) -> str:
        if self.preview_base is None or self._selected_stroke() is None:
            return "break"
        # Let a completed previous brush patch publish while the next stroke is
        # being drawn.  Its successor replaces the worker on release and keeps
        # the accumulated boxes, so rapid strokes cannot lose an earlier ROI.
        self._cancel_deferred_full_preview_work()
        if self.active_points:
            self._commit_selected_mask_capture_safely()
        if self.alt_previous_mode is not None and not self._alt_held(event):
            self._restore_alt_tool()
        point = self._event_normalized(event)
        if point is None:
            return "break"
        self.active_selected_mask = self.selected_object
        self.active_tool_mode = self.edit_mode.get()
        self.active_tool_width = self._tool_width()
        self.active_tool_feather = int(self.feather.get())
        self.active_shift_line = False
        self.active_points = [point]
        self.active_canvas_line = None
        self.cursor_position = (float(event.x), float(event.y))
        try:
            self.canvas.grab_set()
        except tk.TclError:
            pass
        self._draw_active_stroke()
        return "break"

    def _finish_selected_mask_stroke(self) -> None:
        if self.active_canvas_line is not None:
            self.canvas.delete(self.active_canvas_line)
        self.active_canvas_line = None
        self.active_points = []
        self.active_selected_mask = None
        self.active_tool_mode = None
        self.active_tool_width = 0
        self.active_tool_feather = 0
        self.active_shift_line = False
        self._release_canvas_gesture_grab()
        self._update_brush_cursor()

    def _commit_selected_mask_stroke(self) -> bool:
        reference = self.active_selected_mask
        if reference is None or not self.active_points or self.preview_base is None:
            self._finish_selected_mask_stroke()
            return False
        key, index = reference
        values = self.strokes.get(key, [])
        if not (0 <= index < len(values)) or values[index].erase:
            self._finish_selected_mask_stroke()
            return False
        geometry = self._selected_mask_geometry(reference)
        if geometry is None:
            self._finish_selected_mask_stroke()
            return False
        pivot, axis_angle, linear, inverse = geometry
        width, height = self.current_dims
        displacement = np.asarray((values[index].offset_x, values[index].offset_y), np.float64)
        source_points = []
        for x, y in self.active_points:
            destination = np.asarray((x * max(1, width - 1), y * max(1, height - 1)))
            source = inverse @ (destination - pivot - displacement) + pivot
            if not (0 <= source[0] < width and 0 <= source[1] < height):
                self._finish_selected_mask_stroke()
                self.status.set("画笔位置超出原素材，蒙版未修改")
                return False
            source_points.append((float(source[0] / max(1, width - 1)),
                                  float(source[1] / max(1, height - 1))))
        group_id = values[index].group_id or uuid.uuid4().hex
        brush_shape = valid_brush_shape(inverse.flat)
        if brush_shape is None:
            self._finish_selected_mask_stroke()
            self.status.set("当前变换比例超出画笔可编辑范围；蒙版未修改")
            return False
        candidate = replace(
            values[index], points=source_points, width=self.active_tool_width,
            feather=self.active_tool_feather, erase=self.active_tool_mode == "erase",
            auto_score=None, group_id=group_id, feather_manual=True,
            group_pivot_x=float(pivot[0] / max(1, width - 1)),
            group_pivot_y=float(pivot[1] / max(1, height - 1)),
            group_axis_angle=axis_angle,
            brush_shape=brush_shape,
        )
        members = self._group_member_indices(reference)
        preview_values = [self._preview_clone(item, width) for item in values]
        source_plane = self.preview_base[:, :, 0]
        current = transformed_group_crop(
            source_plane, preview_values, members, fast=True,
            auto_optimize=bool(self.adjustment_defaults.get("auto_optimize", True)),
        )
        # ``transformed_object_crop`` deliberately returns an empty alpha for
        # an eraser: that is right for composition, but wrong for this
        # geometric admission check.  Test the eraser's positive brush shape
        # against the selected object's effective alpha, then append the
        # original ``erase=True`` candidate so its chronological erase
        # semantics are retained.
        proposed = transformed_object_crop(
            source_plane,
            self._preview_clone(replace(candidate, erase=False), width),
            fast=True,
        )
        connected = False
        if current is not None and proposed is not None:
            existing, existing_box = current[1], current[3]
            fresh, fresh_box = proposed[1], proposed[3]
            x0, y0 = max(existing_box[0], fresh_box[0]), max(existing_box[1], fresh_box[1])
            x1, y1 = min(existing_box[2], fresh_box[2]), min(existing_box[3], fresh_box[3])
            if x1 > x0 and y1 > y0:
                connected = bool(np.any(
                    (existing[y0-existing_box[1]:y1-existing_box[1],
                              x0-existing_box[0]:x1-existing_box[0]] > 0.04) &
                    (fresh[y0-fresh_box[1]:y1-fresh_box[1],
                           x0-fresh_box[0]:x1-fresh_box[0]] > 0.04)
                ))
        if not connected:
            x0, y0, x1, y1 = self.display_box
            px, py = self.active_points[-1]
            from action_icons import show_canvas_hint
            show_canvas_hint(
                self.canvas, "请连接所选蒙版",
                (int(round(x0 + px * (x1 - x0))),
                 int(round(y0 + py * (y1 - y0)))),
            )
            self._finish_selected_mask_stroke()
            self.status.set("新笔画须接触所选流星的有效蒙版；已忽略这笔")
            return False
        before = self._clone_strokes(values)
        old_group = [before[i] for i in members]
        for member_index in members:
            member = values[member_index]
            member.group_id = group_id
            member.group_pivot_x = candidate.group_pivot_x
            member.group_pivot_y = candidate.group_pivot_y
            member.group_axis_angle = axis_angle
        values.append(candidate)
        new_group = [values[i] for i in members] + [candidate]
        self._record_edit(key, ("group_add", 0, (before, self._clone_strokes(values))))
        self._finish_selected_mask_stroke()
        self._update_tree_status_for_key(key)
        self.show_mask.set(True)
        # Compositing a 6M+ preview ROI synchronously here froze Tk for seconds
        # when a transformed meteor spanned much of the canvas.  The edit is
        # already atomically recorded; refine just its old/new footprint in the
        # existing object ROI worker.
        if self.preview_base.size > 6_000_000:
            queued = self._schedule_group_mask_stroke_roi(reference, old_group, new_group)
            self.status.set(
                ("已补画所选流星蒙版；正在精算局部像素…" if not candidate.erase
                 else "已擦除所选流星蒙版；正在精算局部像素…")
                if queued else
                ("蒙版已保存；局部预览尚未就绪，请用 F5 刷新完整融合预览" if not candidate.erase
                 else "橡皮擦已保存；局部预览尚未就绪，请用 F5 刷新完整融合预览")
            )
            return True
        incremental = self._incremental_recomposed_object_image(
            reference, old_group[0], include_selected=True,
            before_strokes=old_group, after_strokes=new_group,
        )
        if incremental is None:
            # The stroke remains in history/project state.  A cache miss must
            # never undo a user edit nor start a full recomposition on Tk.
            self.status.set("蒙版已保存；局部预览尚未就绪，请用 F5 刷新完整融合预览")
            return True
        self._commit_incremental_global_preview(
            incremental, validate=False, dirty_box=self.last_incremental_box,
        )
        self.status.set("已补画所选流星蒙版" if not candidate.erase else "已擦除所选流星蒙版")
        return True

    def _stroke_start(self, event) -> None:
        if self.size_drag is not None:
            return "break"
        region_action = self._region_clear_menu_action_at(event)
        if region_action == "remove":
            self._close_region_clear_popup()
            self._remove_selected_region_meteors()
            return "break"
        if region_action == "cancel":
            self._clear_region_clear_selection("已取消区域选择")
            return "break"
        if self.region_clear_menu_items:
            # A click beside the palette only dismisses it.  It must not begin
            # another marquee or make any project change.
            self._close_region_clear_popup()
            return "break"
        self.canvas.focus_set()
        self._sync_temporary_alt_from_pointer(event)
        if self.hand_tool.get() or self.space_pan_held:
            return self._canvas_pan_start_event(event, with_left=True)
        if sys.platform == "darwin" and (int(event.state) & 0x0004) and self._alt_held(event):
            return self._start_size_drag(event, button=1)
        if not self.current_path:
            return
        if (self.selected_canvas_tool.get() == "region_clear"
                and self.view_mode.get() in {"blend", "labeled"}):
            # Do not decide between a rectangle and object editing until
            # release.  Starting a marquee directly on a meteor must never
            # turn its drag into a transform.
            return self._start_region_clear(event)
        if self.view_mode.get() == "blend" and self.selected_object is not None:
            handle = self._object_handle_at(event.x, event.y)
            nearby = self._find_object_near(event.x, event.y)
            if (self.selected_canvas_tool.get() in {"paint", "erase"}
                    and handle is None and (nearby is None or nearby == self.selected_object)):
                return self._start_selected_mask_stroke(event)
        if self.view_mode.get() in {"blend", "labeled"}:
            return self._object_pointer_start(event)
        if self.view_mode.get() != "source":
            self.status.set("干净底图是只读检查视图；请切换到 1 流星素材图绘制蒙版")
            return "break"
        # Defensive Photoshop-style transaction boundary. If Windows/Tk lost the
        # previous mouse-up while the preview was repainting, never replace that
        # live stroke: commit it before beginning the next one.
        if getattr(self, "active_points", []):
            self._commit_source_mask_capture_safely()
        # Alt/Option key-up can be swallowed by the OS menu/focus handling. If
        # the next mouse-down no longer carries Mod1, restore the visible tool
        # before deciding whether this stroke paints or erases.
        alt_is_physically_held = self._alt_held(event)
        if getattr(self, "alt_previous_mode", None) is not None and not alt_is_physically_held:
            self._restore_alt_tool()
        # The floating candidate button is handled only by the canvas, so selecting a
        # candidate and painting can never compete for the same press.
        if self.hover_candidate_items and point_in_padded_bbox(
            float(event.x), float(event.y), self.canvas.bbox("candidate_pick"), padding=2.0
        ):
            self._pick_hover_candidate(event)
            return "break"
        point = self._event_normalized(event)
        if point is None:
            return
        self._clear_candidate_hover()
        self.active_tool_mode = self.edit_mode.get()
        self.active_tool_width = self._tool_width()
        self.active_tool_feather = int(self.feather.get())
        key = str(self.current_path)
        anchor = self.shift_anchors.get(key)
        self.active_shift_line = bool(event.state & 0x0001) and anchor is not None and self._shift_extension_index(
            key, anchor, self.active_tool_mode, self.active_tool_width, self.active_tool_feather,
        ) is not None
        self.active_points = [anchor, point] if self.active_shift_line else [point]
        self.active_canvas_line = None
        self.cursor_position = (float(event.x), float(event.y))
        try:
            self.canvas.grab_set()
        except (tk.TclError, AttributeError):
            pass
        values = self.strokes.setdefault(str(self.current_path), [])
        self.active_action_index = len(values)
        if self.active_tool_mode == "erase":
            self.live_erase_stroke = Stroke(
                self.active_points.copy(), self.active_tool_width,
                self.active_tool_feather, True,
                source_mode=self._current_source_mode(), feather_manual=True,
            )
            self._refresh_live_mask(force=True)
        else:
            self.live_erase_stroke = None
            # Paint behaves like a regular bitmap brush: draw a lightweight
            # foreground trace while dragging, then union it into the mask once
            # on mouse-up.  A Shift connection is visible immediately.
            if self.active_shift_line:
                self._draw_active_stroke()
        # Left-button painting owns this event completely. Do not let it fall
        # through to a second canvas binding that can reinterpret the same
        # press using platform-specific modifier state.
        return "break"

    def _draw_active_stroke(self) -> None:
        if not self.active_points:
            return
        x0, y0, x1, y1 = self.display_box
        coords = []
        for x, y in self.active_points:
            coords.extend((x0 + x * (x1 - x0), y0 + y * (y1 - y0)))
        color = "#64d2ff" if self.active_tool_mode == "erase" else "#ff3b30"
        active_width = self.active_tool_width or self._tool_width()
        shown_width = max(3, int(active_width * (x1 - x0) / max(1, self.current_dims[0])))
        if len(coords) == 2:
            radius = shown_width / 2.0
            oval_coords = (
                coords[0] - radius, coords[1] - radius,
                coords[0] + radius, coords[1] + radius,
            )
            if self.active_canvas_line and self.canvas.type(self.active_canvas_line) == "oval":
                self.canvas.coords(self.active_canvas_line, *oval_coords)
                self.canvas.itemconfigure(self.active_canvas_line, fill=color)
            else:
                if self.active_canvas_line:
                    self.canvas.delete(self.active_canvas_line)
                self.active_canvas_line = self.canvas.create_oval(
                    *oval_coords, fill=color, outline="",
                )
        else:
            if self.active_canvas_line and self.canvas.type(self.active_canvas_line) == "line":
                self.canvas.coords(self.active_canvas_line, *coords)
                self.canvas.itemconfigure(
                    self.active_canvas_line, fill=color, width=shown_width
                )
            else:
                if self.active_canvas_line:
                    self.canvas.delete(self.active_canvas_line)
                self.active_canvas_line = self.canvas.create_line(
                    *coords, fill=color, width=shown_width,
                    capstyle="round", joinstyle="round",
                )

    def _refresh_live_mask(self, force: bool = False) -> None:
        if self.live_erase_stroke is None:
            return
        now = time.monotonic()
        if force or now - self.last_live_render >= 0.012:
            self.last_live_render = now
            # Erasing uses the same lightweight foreground trace as painting.
            # Rebuilding the feathered full-frame mask on every pointer event made
            # the brush visibly lag; the actual local mask is committed on release.
            self._draw_active_stroke()

    def _tool_width(self) -> int:
        return int(self.eraser_width.get() if self.edit_mode.get() == "erase" else self.brush_width.get())

    def _stroke_move(self, event) -> None:
        if self.size_drag is not None and self.size_drag[3] == 1:
            return self._move_size_drag(event)
        if getattr(self, "canvas_pan_with_left", False):
            return self._canvas_pan_move_event(event)
        if self.region_clear_start is not None:
            return self._move_region_clear(event)
        if self.object_drag_mode is not None:
            return self._object_pointer_move(event)
        if not self.active_points:
            return
        point = self._event_normalized(event)
        if point is None:
            return
        self.cursor_position = (float(event.x), float(event.y))
        if self.active_shift_line:
            self.active_points[-1] = point
        else:
            x0, y0, x1, y1 = self.display_box
            last = self.active_points[-1]
            screen_distance = np.hypot(
                (point[0] - last[0]) * (x1 - x0),
                (point[1] - last[1]) * (y1 - y0),
            )
            if screen_distance < 1.5:
                return "break"
            self.active_points.append(point)
        if self.live_erase_stroke is not None:
            self.live_erase_stroke.points = self.active_points.copy()
            self._refresh_live_mask()
        else:
            self._draw_active_stroke()
        return "break"

    def _commit_selected_mask_capture_safely(self) -> bool:
        if self.active_selected_mask is None:
            return False
        selected_key = self.active_selected_mask[0]
        snapshot = self._snapshot_canvas_edit_state(selected_key)
        self._release_canvas_gesture_grab()
        try:
            return self._commit_selected_mask_stroke()
        except Exception as error:
            self._restore_canvas_edit_state(selected_key, snapshot)
            self._discard_failed_canvas_roi()
            self._report_canvas_commit_failure("所选流星蒙版", error)
            return False
        finally:
            self._clear_transient_canvas_capture()

    def _commit_source_mask_capture_safely(self) -> bool:
        if not self.current_path:
            self._clear_transient_canvas_capture()
            return False
        source_key = str(self.current_path)
        snapshot = self._snapshot_canvas_edit_state(source_key)
        self._release_canvas_gesture_grab()
        try:
            return self._commit_active_stroke()
        except Exception as error:
            self._restore_canvas_edit_state(source_key, snapshot)
            self._discard_failed_canvas_roi()
            self._report_canvas_commit_failure("蒙版笔画", error)
            return False
        finally:
            self._clear_transient_canvas_capture()

    def _stroke_end(self, event) -> None:
        if self.size_drag is not None and self.size_drag[3] == 1:
            return self._release_size_drag(event, button=1)
        if getattr(self, "canvas_pan_with_left", False):
            return self._canvas_pan_end_event(event)
        if self.region_clear_start is not None:
            return self._finish_region_clear(event)
        if self.object_drag_mode is not None:
            return self._object_pointer_end(event)
        if self.active_selected_mask is not None:
            point = self._event_normalized(event)
            if point is not None and not self.active_shift_line and (
                    not self.active_points or point != self.active_points[-1]):
                self.active_points.append(point)
            self._commit_selected_mask_capture_safely()
            return "break"
        if not self.active_points or not self.current_path:
            return
        point = self._event_normalized(event)
        if point is not None:
            if self.active_shift_line:
                self.active_points[-1] = point
            elif not self.active_points or np.hypot(point[0] - self.active_points[-1][0], point[1] - self.active_points[-1][1]) > 1e-6:
                self.active_points.append(point)
        self._commit_source_mask_capture_safely()
        return "break"

    def _global_pointer_release(self, event) -> None:
        """Finish a canvas gesture even when mouse-up lands outside the canvas."""
        if (not self.active_points and self.object_drag_mode is None and self.region_clear_start is None
                and not getattr(self, "canvas_pan_with_left", False)):
            return
        proxy = type("CanvasReleaseEvent", (), {})()
        proxy.x = int(event.x_root - self.canvas.winfo_rootx())
        proxy.y = int(event.y_root - self.canvas.winfo_rooty())
        self._stroke_end(proxy)

    def _shift_extension_index(
        self, key: str, anchor: tuple[float, float], mode: str, width: int, feather: int,
    ) -> int | None:
        """Only the latest unchanged manual stroke can accept a Shift segment."""
        values = self.strokes.get(key, [])
        history = self.edit_history.get(key, [])
        if not values or not history:
            return None
        last = values[-1]
        kind, index, payload = history[-1]
        if kind in {"group_add", "group_edit"}:
            if not isinstance(payload, tuple) or payload[1][-1] != last:
                return None
            index = len(values) - 1
        if index != len(values) - 1 or kind not in {"add", "extend", "group_add", "group_edit"}:
            return None
        if kind == "add" and payload != last:
            return None
        if kind == "extend" and payload[1] != last:
            return None
        if (
            not last.points or last.points[-1] != anchor or last.locked
            or last.auto_score is not None or stroke_is_transformed(last)
            or last.erase != (mode == "erase") or last.width != width
            or last.feather != feather
            or normalized_source_mode(last) != self._current_source_mode()
        ):
            return None
        return index

    @staticmethod
    def _group_settings(stroke: Stroke) -> tuple:
        """Parameters that must agree before two painted paths become one meteor."""
        return (
            normalized_source_mode(stroke), stroke.opacity, stroke.brightness_override,
            stroke.background_cleanup_override, stroke.saturation_override,
            stroke.preserve_brightness_override, stroke.match_exposure_override,
            stroke.blend_mode_override, stroke.auto_blend_enabled, stroke.auto_strength,
            stroke.auto_black_point, stroke.auto_cleanup, stroke.auto_brightness,
            stroke.auto_feather, stroke.star_removal, stroke.mask_choke,
            stroke.black_point_override,
        )

    def _ensure_connected_groups(self, key: str) -> bool:
        """Assign compatible manual paint strokes by local core-mask contact."""
        values = self.strokes.get(key, [])
        if not values:
            return False
        width, height = (
            self.current_dims if self.current_path is not None and key == str(self.current_path)
            else image_info(Path(key))[:2]
        )
        eligible = lambda _index, item: (
            not item.erase and item.points and item.auto_score is None
            and not item.locked and not stroke_is_transformed(item)
        )
        components = connected_components_for_paints(
            values, width, height, eligible,
            lambda item, w, h: build_mask_crop([item], w, h),
            lambda a, b: self._group_settings(a) == self._group_settings(b),
        )
        changed = False
        for indices in components:
            prior_ids = [values[index].group_id for index in indices if values[index].group_id]
            chosen = prior_ids[0] if prior_ids else uuid.uuid4().hex
            merged_ids = set(prior_ids) - {chosen}
            for index in indices:
                if values[index].group_id != chosen:
                    values[index].group_id = chosen
                    changed = True
            for item in values:
                if item.erase and item.group_id in merged_ids:
                    item.group_id = chosen
                    changed = True
        return changed

    def _attach_eraser_to_group(self, key: str, index: int) -> None:
        values = self.strokes[key]
        eraser = values[index]
        if not eraser.erase or not eraser.points:
            return
        probe = [*values[:index], replace(eraser, erase=False), *values[index + 1:]]
        width, height = self.current_dims
        components = connected_components_for_paints(
            probe, width, height,
            lambda i, item: i == index or (
                not item.erase and item.group_id is not None
                and normalized_source_mode(item) == normalized_source_mode(eraser)
            ),
            lambda item, w, h: build_mask_crop([item], w, h),
        )
        touched = next((part for part in components if index in part), [])
        groups = [values[i].group_id for i in touched if i != index and values[i].group_id]
        if groups:
            eraser.group_id = groups[0]

    def _inherit_contacted_group_settings(self, key: str, index: int) -> None:
        """A new paint path inherits one touched editable meteor's blend settings."""
        values = self.strokes[key]
        fresh = values[index]
        if fresh.erase or not fresh.points:
            return
        width, height = self.current_dims
        touched = directly_touching_paints(
            values, index, width, height,
            lambda i, item: (
                not item.erase and item.points and item.auto_score is None
                and not item.locked and not stroke_is_transformed(item)
                and normalized_source_mode(item) == normalized_source_mode(fresh)
            ),
            lambda item, w, h: build_mask_crop([item], w, h),
        )
        groups = {values[i].group_id for i in touched if values[i].group_id}
        if len(groups) != 1:
            return
        existing = next(values[i] for i in touched if values[i].group_id in groups)
        if any(self._group_settings(values[i]) != self._group_settings(existing)
               for i in touched):
            return
        for field in (
            "opacity", "brightness_override", "background_cleanup_override",
            "saturation_override", "preserve_brightness_override", "match_exposure_override",
            "blend_mode_override", "auto_blend_enabled", "auto_strength", "auto_black_point",
            "auto_cleanup", "auto_brightness", "auto_feather", "star_removal",
            "mask_choke", "black_point_override",
        ):
            setattr(fresh, field, getattr(existing, field))

    def _commit_active_stroke(self) -> bool:
        if not self.active_points or not self.current_path:
            return False
        key = str(self.current_path)
        self._ensure_connected_groups(key)
        prior_values = self._clone_strokes(self.strokes.get(key, []))
        extend_index = (
            self._shift_extension_index(
                key, self.active_points[0], self.active_tool_mode,
                self.active_tool_width, self.active_tool_feather,
            ) if self.active_shift_line else None
        )
        live_stroke = self.live_erase_stroke
        if extend_index is not None:
            values = self.strokes[key]
            before = replace(values[extend_index], points=values[extend_index].points.copy())
            stroke = replace(before, points=[*before.points, *self.active_points[1:]])
            values[extend_index] = stroke
            self.active_action_index = extend_index
        elif live_stroke is not None:
            live_stroke.points = self.active_points.copy()
            stroke = live_stroke
            values = self.strokes.setdefault(str(self.current_path), [])
            self.active_action_index = len(values)
            values.append(stroke)
            self._attach_eraser_to_group(key, self.active_action_index)
        else:
            stroke = Stroke(
                self.active_points.copy(), self.active_tool_width or self._tool_width(),
                self.active_tool_feather, False,
                source_mode=self._current_source_mode(),
                star_removal=NEW_METEOR_STAR_REMOVAL,
                group_id=uuid.uuid4().hex,
                feather_manual=True,
            )
            values = self.strokes.setdefault(str(self.current_path), [])
            self.active_action_index = len(values)
            values.append(stroke)
            self._inherit_contacted_group_settings(key, self.active_action_index)
            self._ensure_connected_groups(key)
        reference = (key, self.active_action_index)
        group_members = [i for i, item in enumerate(values) if stroke.group_id and item.group_id == stroke.group_id]
        grouped = len(group_members) > 1
        if grouped:
            action = ("group_edit" if extend_index is not None else "group_add", 0,
                      (prior_values, self._clone_strokes(values)))
            self._record_edit(key, action)
        elif extend_index is not None:
            self._record_edit(key, ("extend", extend_index, (before, stroke)))
        elif extend_index is None:
            self._record_edit(key, ("add", self.active_action_index, stroke))
        # The new paint/eraser stroke changes only its own footprint. Updating
        # that region here keeps the combined preview cache exact and avoids a
        # full composite the next time the user switches to the blend view.
        incremental = None
        if not stroke.erase and not grouped:
            # A new brush stroke is an isolated object delta: its "before"
            # state is simply the same object with no painted points. This is
            # exact for the affected ROI and does not require decoding every
            # overlapping meteor layer from the rolling cache.
            incremental = self._incremental_adjusted_object_image(
                before if extend_index is not None else replace(stroke, points=[]), reference
            )
        if incremental is None:
            old_group = [prior_values[i] for i in group_members if i < len(prior_values)] if grouped else []
            new_group = [values[i] for i in group_members] if grouped else []
            old_footprint = (old_group[0] if old_group else before if extend_index is not None else stroke)
            incremental = self._incremental_recomposed_object_image(
                reference, old_footprint,
                include_selected=True,
                before_strokes=old_group, after_strokes=new_group,
            )
        self.shift_anchors[str(self.current_path)] = self.active_points[-1]
        committed_mode = "橡皮擦" if stroke.erase else "画笔"
        if self.active_canvas_line:
            self.canvas.delete(self.active_canvas_line)
        self.active_points = []
        self.active_canvas_line = None
        self.active_shift_line = False
        self.active_tool_mode = None
        self.active_tool_width = 0
        self.active_tool_feather = 0
        self.live_erase_stroke = None
        self.active_action_index = -1
        try:
            self.canvas.grab_release()
        except tk.TclError:
            pass
        self._update_tree_status()
        self.show_mask.set(True)
        if incremental is not None:
            self._commit_incremental_global_preview(
                incremental, validate=False, dirty_box=self.last_incremental_box
            )
        else:
            self._render_preview()
        positive_count = len({item.group_id or f"stroke:{index}" for index, item in enumerate(
            self.strokes.get(str(self.current_path), [])) if not item.erase and item.points})
        self.status.set(
            f"{committed_mode}已提交并局部即时融合；当前累计 {positive_count} 颗流星。"
            "红色区域为保留范围，按住 H 可临时隐藏"
        )
        self._schedule_autosave()
        return True

    def _history_action_local_specs(
        self, key: str, action: tuple[str, int, object], undo: bool,
    ) -> list[tuple[tuple[str, int], Stroke, bool]]:
        """Describe only the object footprints changed by one history action."""
        kind, recorded_index, payload = action
        values = self.strokes.get(key, [])
        if kind == "batch_source":
            before, after, _old_view, _new_view = payload
            previous = after if undo else before
            current = before if undo else after
            return [
                ((key, index), old, True)
                for index, (old, new) in enumerate(zip(previous, current))
                if old != new and not old.erase and old.points
            ]
        if kind in {"group_add", "group_edit", "group_transform", "group_adjust", "group_delete"}:
            before, after = payload[:2]
            strokes = self._history_changed_strokes(before, after)
        elif kind in {"transform", "adjust", "source", "lock", "extend"}:
            before, after = payload
            expected = before if undo else after
            current_index = next(
                (index for index, current in enumerate(values) if current == expected), None
            )
            if current_index is None:
                current_index = max(0, min(recorded_index, max(0, len(values) - 1)))
            # Recompose the previous displayed footprint. On undo that is
            # the action's after-state, which may be the only visible side
            # of an off-canvas transform.
            footprint = after if undo else before
            return [((key, current_index), footprint, bool(values))]
        elif kind == "add":
            strokes = [payload]
        elif kind == "delete":
            strokes = [payload]
        elif kind == "delete_object":
            strokes = [payload[0]]
        elif kind in {"clear", "detect"}:
            before, after = payload
            strokes = self._history_changed_strokes(before, after)
        elif kind == "threshold":
            before, after, _old_threshold, _new_threshold = payload
            strokes = self._history_changed_strokes(before, after)
        else:
            return []
        specs = []
        seen: list[Stroke] = []
        for stroke in strokes:
            if any(stroke == previous for previous in seen):
                continue
            seen.append(stroke)
            current_index = next(
                (index for index, current in enumerate(values) if current is stroke or current == stroke),
                None,
            )
            specs.append((
                (key, recorded_index if current_index is None else current_index),
                stroke,
                current_index is not None,
            ))
        return specs

    @staticmethod
    def _history_changed_strokes(before: list[Stroke], after: list[Stroke]) -> list[Stroke]:
        """Return a duplicate-safe symmetric difference for multi-object actions."""
        def unmatched(left: list[Stroke], right: list[Stroke]) -> list[Stroke]:
            used = [False] * len(right)
            result = []
            for item in left:
                match = next(
                    (index for index, candidate in enumerate(right)
                     if not used[index] and candidate == item),
                    None,
                )
                if match is None:
                    result.append(item)
                else:
                    used[match] = True
            return result

        return [*unmatched(before, after), *unmatched(after, before)]

    def _commit_history_action_locally(
        self, key: str, action: tuple[str, int, object], undo: bool,
    ) -> bool:
        """Update history pixels footprint-by-footprint without global workers."""
        if action[0] == "batch_region_delete":
            specs = action[2].get("roi_specs", [])
            if undo:
                specs = [(reference, added, removed) for reference, removed, added in specs]
            return self._queue_region_clear_roi(specs)
        if action[0] == "batch_remeasure_masks":
            # A batch remeasure changes many independent corridors. Do one
            # explicit refresh instead of pretending each changed object has a
            # shared small ROI; deferred stale previews are cancelled first.
            self._invalidate_global_preview()
            self._render_preview()
            return True
        if action[0] == "batch_adjust":
            self._cancel_deferred_full_preview_work()
            self._draw_selected_object_overlay()
            return True
        if action[0] == "group_lock":
            self._draw_selected_object_overlay()
            return True
        if action[0] in {"group_add", "group_edit", "group_transform", "group_adjust", "group_delete"}:
            before, after = action[2][:2]
            previous, current = (after, before) if undo else (before, after)
            changed = self._history_changed_strokes(previous, current)
            erased_groups = {item.group_id for item in changed if item.erase and item.group_id}
            old_positive = [item for item in previous if not item.erase and
                            (item in changed or item.group_id in erased_groups)]
            new_positive = [item for item in current if not item.erase and
                            (item in changed or item.group_id in erased_groups)]
            footprint = (old_positive or new_positive)
            if not footprint:
                return True
            current_index = next(
                (index for index, current_stroke in enumerate(self.strokes.get(key, []))
                 if any(current_stroke == item for item in new_positive or old_positive)),
                0,
            )
            reference = (key, current_index)
            if action[0] == "group_delete" and self.view_mode.get() in {"blend", "labeled"}:
                return self._schedule_deleted_object_roi(
                    reference, old_positive, new_positive,
                )
            if (self.view_mode.get() in {"blend", "labeled"}
                    and self.preview_base is not None and self.preview_base.size > 6_000_000):
                # Undo/redo of a brush group must use the same deferred local
                # transaction as the original paint/erase release.
                return self._schedule_group_mask_stroke_roi(
                    reference, old_positive, new_positive,
                )
            image = self._incremental_recomposed_object_image(
                reference, footprint[0], include_selected=True,
                before_strokes=old_positive, after_strokes=new_positive,
            )
            if image is None:
                return False
            self._commit_incremental_global_preview(
                image, validate=False, realtime=True, dirty_box=self.last_incremental_box,
            )
            return True
        if action[0] in {"delete", "delete_object"} and self.view_mode.get() in {"blend", "labeled"}:
            stroke = action[2][0] if action[0] == "delete_object" else action[2]
            return self._schedule_deleted_object_roi(
                (key, action[1]), [] if undo else [stroke],
                [stroke] if undo else [],
            )
        specs = self._history_action_local_specs(key, action, undo)
        if not specs:
            self._cancel_deferred_full_preview_work()
            if self.view_mode.get() == "source":
                self._render_preview()
            else:
                self._draw_selected_object_overlay()
            return True
        for reference, footprint, include_selected in specs:
            image = self._incremental_recomposed_object_image(
                reference, footprint, include_selected=include_selected,
            )
            if image is None:
                self._cancel_deferred_full_preview_work()
                if self.view_mode.get() == "source":
                    self._render_preview()
                else:
                    self._draw_selected_object_overlay()
                return False
            self._commit_incremental_global_preview(
                image, validate=False, realtime=True, dirty_box=self.last_incremental_box,
            )
        return True

    def undo_stroke(self) -> None:
        if self._undo_project_material_removal():
            return
        if not self.current_path:
            return
        key = (
            self.last_edit_key
            if self.view_mode.get() in {"blend", "labeled"} and self.last_edit_key
            else str(self.current_path)
        )
        values = self.strokes.setdefault(key, [])
        history = self.edit_history.setdefault(key, [])
        if history:
            action = history.pop()
            kind, index, payload = action
            if kind == "add":
                if 0 <= index < len(values) and values[index] is payload:
                    values.pop(index)
                elif payload in values:
                    values.remove(payload)
            elif kind == "delete":
                values.insert(min(index, len(values)), payload)
            elif kind == "delete_object":
                stroke, candidate_index, candidate = payload
                values.insert(min(index, len(values)), stroke)
                pool = self.candidates.setdefault(key, [])
                pool.insert(min(candidate_index, len(pool)), candidate)
            elif kind == "batch_region_delete":
                for affected_key, state in payload["states"].items():
                    self.strokes[affected_key] = self._clone_strokes(state["before_strokes"])
                    self.candidates[affected_key] = self._clone_strokes(state["before_candidates"])
            elif kind == "batch_remeasure_masks":
                for affected_key, state in payload["states"].items():
                    self.strokes[affected_key] = self._clone_strokes(state["before_strokes"])
            elif kind == "batch_adjust":
                for affected_key, state in payload["states"].items():
                    self.strokes[affected_key] = self._clone_strokes(state["before_strokes"])
            elif kind == "group_delete":
                values[:] = self._clone_strokes(payload[0])
                if len(payload) > 2:
                    self.candidates[key] = self._clone_strokes(payload[2])
            elif kind in {"clear", "detect", "group_add", "group_edit", "group_transform", "group_adjust", "group_lock"}:
                before, _after = payload
                values[:] = self._clone_strokes(before)
            elif kind in {"transform", "adjust", "source", "lock", "extend"}:
                before, after = payload
                target_index = self._resolve_transform_action_index(values, index, after)
                if target_index is None:
                    history.append(action)
                    self.status.set("无法定位要撤销的流星；已保留蒙版，没有执行删除")
                    return
                values[target_index] = replace(before, points=before.points.copy())
                self._sync_matching_candidate(key, values[target_index])
                if self.selected_object == (key, index):
                    self.selected_object = (key, target_index)
            elif kind == "batch_source":
                before, _after, old_view, _new_view = payload
                values[:] = self._clone_strokes(before)
                self._restore_photo_source_view(key, old_view)
            elif kind == "threshold":
                before, _after, old_threshold, _new_threshold = payload
                values[:] = self._clone_strokes(before)
                self.candidate_thresholds[key] = int(old_threshold)
                if self.current_path and str(self.current_path) == key:
                    self.setting_candidate_threshold = True
                    self.candidate_threshold.set(int(old_threshold))
                    self.setting_candidate_threshold = False
                self._update_candidate_summary(key)
        else:
            self.status.set("当前没有可撤销的操作；蒙版保持不变")
            return
        redo = self.edit_redo.setdefault(key, [])
        redo.append(action)
        if len(redo) > EDIT_HISTORY_LIMIT:
            del redo[:-EDIT_HISTORY_LIMIT]
        if self.history_batch_navigation:
            return
        self._restore_shift_anchor()
        if kind in {"batch_region_delete", "batch_remeasure_masks", "batch_adjust"}:
            for affected_key in payload["states"]:
                self._update_tree_status_for_key(affected_key)
                if kind == "batch_region_delete":
                    self._update_candidate_summary(affected_key)
            if kind != "batch_adjust" and self.selected_object is not None and self.selected_object[0] in payload["states"]:
                self._clear_object_selection()
        else:
            self._update_tree_status_for_key(key)
        if self.selected_object is not None and self.selected_object[0] == key:
            self._load_selected_object_adjustments()
        local_updated = self._commit_history_action_locally(key, action, undo=True)
        asynchronous_delete = kind in {"delete", "delete_object", "group_delete", "batch_region_delete"} and self.view_mode.get() in {"blend", "labeled"}
        self.status.set(
            ("撤销完成：正在精算流星局部像素；未启动全部融合" if asynchronous_delete else
             "撤销完成：蒙版与流星像素已局部同步更新；未启动全部融合")
            if local_updated else
            "撤销完成：像素局部缓存暂不可用；已阻止全部融合重建"
        )
        self._refresh_history_ui(key)
        self._schedule_autosave()

    def redo_stroke(self) -> None:
        if self._redo_project_material_removal():
            return
        if not self.current_path:
            return
        key = (
            self.last_edit_key
            if self.view_mode.get() in {"blend", "labeled"} and self.last_edit_key
            else str(self.current_path)
        )
        if not self.edit_redo.get(key):
            return
        action = self.edit_redo[key].pop()
        kind, index, payload = action
        values = self.strokes.setdefault(key, [])
        if kind == "add":
            values.insert(min(index, len(values)), payload)
        elif kind == "delete":
            if 0 <= index < len(values) and values[index] is payload:
                values.pop(index)
            elif payload in values:
                values.remove(payload)
        elif kind == "delete_object":
            stroke, _candidate_index, candidate = payload
            if 0 <= index < len(values) and values[index] is stroke:
                values.pop(index)
            elif stroke in values:
                values.remove(stroke)
            pool = self.candidates.get(key, [])
            if candidate in pool:
                pool.remove(candidate)
        elif kind == "batch_region_delete":
            for affected_key, state in payload["states"].items():
                self.strokes[affected_key] = self._clone_strokes(state["after_strokes"])
                self.candidates[affected_key] = self._clone_strokes(state["after_candidates"])
        elif kind == "batch_remeasure_masks":
            for affected_key, state in payload["states"].items():
                self.strokes[affected_key] = self._clone_strokes(state["after_strokes"])
        elif kind == "batch_adjust":
            for affected_key, state in payload["states"].items():
                self.strokes[affected_key] = self._clone_strokes(state["after_strokes"])
        elif kind == "group_delete":
            values[:] = self._clone_strokes(payload[1])
            if len(payload) > 2:
                self.candidates[key] = self._clone_strokes(payload[3])
        elif kind in {"clear", "detect", "group_add", "group_edit", "group_transform", "group_adjust", "group_lock"}:
            _before, after = payload
            values[:] = self._clone_strokes(after)
        elif kind in {"transform", "adjust", "source", "lock", "extend"}:
            before, after = payload
            target_index = self._resolve_transform_action_index(values, index, before)
            if target_index is None:
                self.edit_redo.setdefault(key, []).append(action)
                self.status.set("无法定位要重做的流星；已保留当前蒙版")
                return
            values[target_index] = replace(after, points=after.points.copy())
            self._sync_matching_candidate(key, values[target_index])
            if self.selected_object == (key, index):
                self.selected_object = (key, target_index)
        elif kind == "batch_source":
            _before, after, _old_view, new_view = payload
            values[:] = self._clone_strokes(after)
            self._restore_photo_source_view(key, new_view)
        elif kind == "threshold":
            _before, after, _old_threshold, new_threshold = payload
            values[:] = self._clone_strokes(after)
            self.candidate_thresholds[key] = int(new_threshold)
            if self.current_path and str(self.current_path) == key:
                self.setting_candidate_threshold = True
                self.candidate_threshold.set(int(new_threshold))
                self.setting_candidate_threshold = False
            self._update_candidate_summary(key)
        history = self.edit_history.setdefault(key, [])
        history.append(action)
        if len(history) > EDIT_HISTORY_LIMIT:
            del history[:-EDIT_HISTORY_LIMIT]
        if self.history_batch_navigation:
            return
        self._restore_shift_anchor()
        if kind in {"batch_region_delete", "batch_remeasure_masks", "batch_adjust"}:
            for affected_key in payload["states"]:
                self._update_tree_status_for_key(affected_key)
                if kind == "batch_region_delete":
                    self._update_candidate_summary(affected_key)
            if kind != "batch_adjust" and self.selected_object is not None and self.selected_object[0] in payload["states"]:
                self._clear_object_selection()
        else:
            self._update_tree_status_for_key(key)
        if self.selected_object is not None and self.selected_object[0] == key:
            self._load_selected_object_adjustments()
        local_updated = self._commit_history_action_locally(key, action, undo=False)
        asynchronous_delete = kind in {"delete", "delete_object", "group_delete", "batch_region_delete"} and self.view_mode.get() in {"blend", "labeled"}
        self.status.set(
            ("重做完成：正在精算流星局部像素；未启动全部融合" if asynchronous_delete else
             "重做完成：蒙版与流星像素已局部同步更新；未启动全部融合")
            if local_updated else
            "重做完成：像素局部缓存暂不可用；已阻止全部融合重建"
        )
        self._refresh_history_ui(key)
        self._schedule_autosave()

    def _restore_shift_anchor(self) -> None:
        if not self.current_path:
            return
        key = str(self.current_path)
        values = self.strokes.get(key, [])
        history = self.edit_history.get(key, [])
        if values and values[-1].points and history and history[-1][0] in {"add", "extend", "group_add", "group_edit"}:
            self.shift_anchors[key] = values[-1].points[-1]
        else:
            self.shift_anchors.pop(key, None)

    def _cancel_active_stroke(self):
        if self.region_clear_menu_items:
            # Escape closes only the in-canvas action palette.  Keep the
            # completed marquee available so no selection is lost before an
            # explicit remove/cancel choice.
            self._close_region_clear_popup()
            self.status.set("已关闭区域操作面板")
            return "break"
        if self.region_clear_start is not None or self.region_clear_selection is not None:
            self._cancel_region_clear("已取消区域清理", clear_selection=True)
            return "break"
        if self.size_drag is not None:
            self._finish_size_drag(cancel=True)
            return "break"
        if self.active_selected_mask is not None:
            self._finish_selected_mask_stroke()
            self.status.set("已取消当前蒙版笔画")
            return "break"
        if self.object_drag_mode is not None and self.object_drag_original is not None and self.selected_object:
            key, index = self.selected_object
            values = self.strokes.get(key, [])
            group_before = getattr(self, "object_drag_group_before", None)
            if group_before is not None:
                values[:] = self._clone_strokes(group_before)
            elif 0 <= index < len(values):
                values[index] = replace(self.object_drag_original, points=self.object_drag_original.points.copy())
            self.object_drag_group_before = None
            self.object_drag_group_originals = None
            self.object_drag_mode = None
            self.object_drag_start = None
            self.object_drag_original = None
            self._clear_live_object_drag()
            self._render_preview()
            self.status.set("已取消当前流星变换")
            return "break"
        if self.selected_object is not None:
            self._clear_object_selection()
            self.status.set("已取消选择")
            return "break"
        live_stroke = self.live_erase_stroke
        if self.current_path and live_stroke is not None:
            key = str(self.current_path)
            values = self.strokes.get(key, [])
            if values and values[-1] is live_stroke:
                values.pop()
            elif live_stroke in values:
                values.remove(live_stroke)
        if self.active_canvas_line:
            self.canvas.delete(self.active_canvas_line)
        had_active = bool(self.active_points)
        self.active_points = []
        self.active_canvas_line = None
        self.active_shift_line = False
        self.active_tool_mode = None
        self.active_tool_width = 0
        self.active_tool_feather = 0
        self.live_erase_stroke = None
        self.active_action_index = -1
        try:
            self.canvas.grab_release()
        except tk.TclError:
            pass
        if had_active:
            self._restore_shift_anchor()
            self._update_tree_status()
            self._render_preview()
            self.status.set("已取消当前操作")
        return "break"

    def clear_strokes(self) -> None:
        if self.current_path:
            key = str(self.current_path)
            existing = self.strokes.get(key, []).copy()
            remaining = [stroke for stroke in existing if stroke.locked]
            if existing == remaining:
                if remaining:
                    self.status.set("当前蒙版都已锁定；解除锁定后才能清除")
                return
            self._record_edit(key, ("clear", 0, (existing, remaining)))
            self.strokes[key] = remaining
            self.shift_anchors.pop(key, None)
            self._update_tree_status()
            self._update_candidate_summary(key)
            self._render_preview()
            self.status.set(f"已清除未锁定蒙版；保留 {len(remaining)} 条锁定蒙版")

    def _update_tree_status(self) -> None:
        if not self.current_path:
            return
        self._update_tree_status_for_key(str(self.current_path))

    def _update_tree_status_for_key(self, key: str) -> None:
        if hasattr(self, "material_list"):
            # MaterialList owns the visible status cell. Its targeted refresh
            # computes the logical group count and updates that row once.
            self.material_list.refresh(key)
            return
        for index, path in enumerate(self.files):
            if str(path) == key and self.tree.exists(str(index)):
                meteors = []
                seen_groups = set()
                for stroke_index, item in enumerate(self.strokes.get(key, [])):
                    if item.erase or not item.points:
                        continue
                    identity = item.group_id or f"stroke:{stroke_index}"
                    if identity not in seen_groups:
                        meteors.append(item)
                        seen_groups.add(identity)
                original = sum(normalized_source_mode(item) == "original" for item in meteors)
                aligned = len(meteors) - original
                detail = (
                    f"{len(meteors)}（对{aligned}/原{original}）"
                    if meteors and original else (str(len(meteors)) if meteors else "—")
                )
                self.tree.set(str(index), "status", detail)

    def _setup_autosave(self) -> None:
        variables = (
            self.source_dir, self.base_dir, self.output_dir, self.brush_width,
            self.eraser_width, self.feather, self.default_match_exposure, self.curve_enabled,
            self.curve_shadows, self.curve_highlights, self.export_tiff, self.blend_mode,
            self.output_mode, self.default_preserve_brightness,
            self.default_meteor_brightness, self.meteor_brightness,
            self.default_background_cleanup,
            self.base_exposure_tenths,
            self.auto_optimize, self.auto_optimize_strength,
        )
        for variable in variables:
            variable.trace_add("write", lambda *_args: self._schedule_autosave())
        for variable in (
            self.curve_enabled, self.curve_shadows, self.curve_highlights
        ):
            variable.trace_add("write", self._current_adjustment_changed)
        self.autosave_suspended = False

    def _project_data(self) -> dict:
        active = set(self.pairs) or {str(path) for path in self.files}
        return {
            "version": PROJECT_VERSION,
            "source_dir": self.source_dir.get(),
            "screening_source_paths": list(self.screening_source_paths),
            "explicit_source_paths": bool(getattr(self, 'explicit_source_paths', False)),
            "explicit_source_root": str(getattr(self, 'explicit_source_root', '')),
            "screening_reviews": dict(self.screening_reviews),
            "base_dir": self.base_dir.get(),
            "base_files": [str(path) for path in self.selected_base_files],
            "output_dir": self.output_dir.get(),
            "output_mode": self.output_mode.get(),
            "match_exposure": self.default_match_exposure.get(),
            "curve_enabled": self.curve_enabled.get(),
            "curve_shadows": self.curve_shadows.get(),
            "curve_highlights": self.curve_highlights.get(),
            "preserve_brightness": self.default_preserve_brightness.get(),
            "meteor_brightness": self.default_meteor_brightness.get(),
            "background_cleanup": self.default_background_cleanup.get(),
            "base_exposure_ev": self.base_exposure_tenths.get() / 10.0,
            "auto_optimize": self.auto_optimize.get(),
            "auto_optimize_strength": self.auto_optimize_strength.get(),
            "adjustment_defaults": self.adjustment_defaults,
            "image_adjustments": {
                key: value for key, value in self.image_adjustments.items() if key in active
            },
            "export_tiff": self.export_tiff.get(),
            "blend_mode": self.blend_mode.get(),
            "brush_width": self.brush_width.get(),
            "eraser_width": self.eraser_width.get(),
            "feather": self.feather.get(),
            "candidate_thresholds": {
                key: value for key, value in self.candidate_thresholds.items() if key in active
            },
            "original_sources": {
                key: str(value) for key, value in self.original_sources.items() if key in active
            },
            "use_original_sources": sorted(self.use_original_sources & active),
            "alignment_statuses": {
                key: value for key, value in self.alignment_statuses.items() if key in active
            },
            "material_color_tags": {
                key: value for key, value in self.material_color_tags.items()
                if key in active and value in {"red", "orange", "yellow", "green", "blue", "purple"}
            },
            "removed_materials": sorted(self.removed_materials),
            "candidates": {
                key: [asdict(item) for item in value]
                for key, value in self.candidates.items() if key in active
            },
            "strokes": {
                key: [asdict(item) for item in value]
                for key, value in self.strokes.items() if key in active
            },
        }

    def _apply_project_data(self, data: dict) -> None:
        self._canvas_pan_end_event()
        self.space_pan_held = False
        # A project switch owns the autosave barrier for its whole transition.
        # Do not unconditionally re-enable writes midway through loading: a
        # variable trace from the workspace can otherwise save a half-loaded
        # project under whichever project path happened to be active.
        previous_autosave_suspension = self.autosave_suspended
        self.autosave_suspended = True
        self.loading_adjustments = True
        try:
            self.unaligned_migrated_auto_count = 0
            self._clear_object_selection()
            self.last_edit_key = None
            self.current_path = None
            self.preview_source = None
            self.preview_base = None
            self.source_dir.set(data.get("source_dir", ""))
            self.screening_source_paths = [str(path) for path in data.get("screening_source_paths", [])]
            self.explicit_source_paths = bool(data.get('explicit_source_paths', False))
            self.explicit_source_root = str(data.get('explicit_source_root', ''))
            self.screening_reviews = dict(data.get("screening_reviews", {}))
            self.pending_screening_summary.set(
                f"已带入 {len(self.screening_source_paths)} 张（含自动保留）；选择干净底图后扫描。"
                if self.screening_source_paths else ""
            )
            if self.screening_source_paths:
                self.pending_summary_slot.grid()
            else:
                self.pending_summary_slot.grid_remove()
            self.removed_materials = {str(key) for key in data.get("removed_materials", [])}
            self.project_remove_undo.clear()
            self.project_remove_redo.clear()
            self.base_dir.set(data.get("base_dir", ""))
            saved_base = Path(data.get("base_dir", "")).expanduser()
            inferred_mode = "combined" if saved_base.is_file() else "separate"
            self.output_mode.set(data.get("output_mode", inferred_mode))
            self.selected_base_files = [Path(value) for value in data.get("base_files", [])]
            if not self.selected_base_files and saved_base.is_file():
                self.selected_base_files = [saved_base]
            self.base_selection_summary.set(
                f"已选 {len(self.selected_base_files)} 张" if self.selected_base_files
                else ("按文件夹同名匹配" if saved_base.is_dir() else "")
            )
            self._update_output_mode_ui()
            self.output_dir.set(data.get("output_dir", ""))
            self.match_exposure.set(bool(data.get("match_exposure", False)))
            self.curve_enabled.set(bool(data.get("curve_enabled", False)))
            self.curve_shadows.set(int(data.get("curve_shadows", 15)))
            self.curve_highlights.set(int(data.get("curve_highlights", 25)))
            legacy_defaults = {
                "match_exposure": bool(data.get("match_exposure", False)),
                "curve_enabled": bool(data.get("curve_enabled", False)),
                "curve_shadows": int(data.get("curve_shadows", 15)),
                "curve_highlights": int(data.get("curve_highlights", 25)),
                "preserve_brightness": bool(data.get("preserve_brightness", True)),
                "meteor_brightness": int(data.get("meteor_brightness", 100)),
                "background_cleanup": int(data.get("background_cleanup", 70)),
                "auto_optimize": bool(data.get("auto_optimize", True)),
            }
            self.adjustment_defaults = {
                **legacy_defaults, **data.get("adjustment_defaults", {})
            }
            self.default_match_exposure.set(bool(self.adjustment_defaults["match_exposure"]))
            self.default_preserve_brightness.set(bool(self.adjustment_defaults["preserve_brightness"]))
            self.default_meteor_brightness.set(int(self.adjustment_defaults["meteor_brightness"]))
            self.default_background_cleanup.set(int(self.adjustment_defaults["background_cleanup"]))
            self.auto_optimize.set(bool(self.adjustment_defaults.get("auto_optimize", True)))
            self.auto_optimize_strength.set(str(data.get("auto_optimize_strength", "标准")))
            self.base_exposure_tenths.set(int(round(float(data.get("base_exposure_ev", 0.0)) * 10.0)))
            self._base_exposure_changed()
            self.brightness_override.set(False)
            self.meteor_brightness.set(int(self.adjustment_defaults["meteor_brightness"]))
            if hasattr(self, "current_brightness_scale"):
                self.current_brightness_scale.configure(state="disabled")
            self.image_adjustments = {}
            for key, value in data.get("image_adjustments", {}).items():
                normalized = {
                    "curve_enabled": bool(value.get("curve_enabled", self.adjustment_defaults["curve_enabled"])),
                    "curve_shadows": int(value.get("curve_shadows", self.adjustment_defaults["curve_shadows"])),
                    "curve_highlights": int(value.get("curve_highlights", self.adjustment_defaults["curve_highlights"])),
                }
                # Absence means "follow global". Preserve it instead of turning
                # the current global value into a permanent per-image override.
                if "match_exposure" in value:
                    normalized["match_exposure"] = bool(value["match_exposure"])
                if "meteor_brightness" in value:
                    normalized["meteor_brightness"] = int(np.clip(value["meteor_brightness"], 50, 250))
                self.image_adjustments[key] = normalized
            self.export_tiff.set(bool(data.get("export_tiff", False)))
            self.blend_mode.set(str(data.get("blend_mode", "自然融合")))
            self.brush_width.set(int(data.get("brush_width", 18)))
            self.eraser_width.set(int(data.get("eraser_width", 40)))
            self.feather.set(int(data.get("feather", 10)))
            self.candidate_thresholds = {
                key: int(value) for key, value in data.get("candidate_thresholds", {}).items()
            }
            self.original_sources = {
                key: Path(value) for key, value in data.get("original_sources", {}).items()
            }
            self.use_original_sources = set(data.get("use_original_sources", []))
            self.alignment_statuses = {
                str(key): str(value) for key, value in data.get("alignment_statuses", {}).items()
            }
            self.material_color_tags = {
                str(key): str(value) for key, value in data.get("material_color_tags", {}).items()
                if str(value) in {"red", "orange", "yellow", "green", "blue", "purple"}
            }

            def decode_strokes(values, default_source_mode="aligned"):
                return [Stroke(
                    points=[tuple(p) for p in item["points"]], width=item["width"],
                    feather=item["feather"], erase=bool(item.get("erase", False)),
                    locked=bool(item.get("locked", False)), auto_score=item.get("auto_score"),
                    offset_x=float(item.get("offset_x", 0.0)), offset_y=float(item.get("offset_y", 0.0)),
                    rotation=float(item.get("rotation", 0.0)),
                    length_scale=float(item.get("length_scale", 1.0)),
                    width_scale=float(item.get("width_scale", 1.0)),
                    opacity=float(item.get("opacity", 1.0)),
                    brightness_override=(
                        None if item.get("brightness_override") is None
                        else float(item["brightness_override"])
                    ),
                    background_cleanup_override=(
                        None if item.get("background_cleanup_override") is None
                        else float(item["background_cleanup_override"])
                    ),
                    saturation_override=(
                        None if item.get("saturation_override") is None
                        else float(item["saturation_override"])
                    ),
                    preserve_brightness_override=item.get("preserve_brightness_override"),
                    match_exposure_override=item.get("match_exposure_override"),
                    blend_mode_override=item.get("blend_mode_override"),
                    star_removal=float(item.get("star_removal", 0)),
                    mask_choke=float(item.get("mask_choke", 0)),
                    auto_blend_enabled=bool(item.get("auto_blend_enabled", True)),
                    auto_strength=str(item.get("auto_strength", "标准")),
                    auto_black_point=(
                        None if item.get("auto_black_point") is None
                        else float(item["auto_black_point"])
                    ),
                    black_point_override=(
                        None if item.get("black_point_override") is None
                        else float(item["black_point_override"])
                    ),
                    auto_cleanup=(
                        None if item.get("auto_cleanup") is None else float(item["auto_cleanup"])
                    ),
                    auto_brightness=(
                        None if item.get("auto_brightness") is None else float(item["auto_brightness"])
                    ),
                    auto_feather=(
                        None if item.get("auto_feather") is None else int(item["auto_feather"])
                    ),
                    feather_manual=bool(item.get("feather_manual", False)),
                    source_mode=(
                        "original" if item.get("source_mode", default_source_mode) == "original"
                        else "aligned"
                    ),
                    group_id=item.get("group_id"),
                    group_pivot_x=item.get("group_pivot_x"),
                    group_pivot_y=item.get("group_pivot_y"),
                    group_axis_angle=item.get("group_axis_angle"),
                    brush_shape=valid_brush_shape(item.get("brush_shape")),
                    auto_profile=(
                        [tuple(value) for value in item.get("auto_profile", [])]
                        if isinstance(item.get("auto_profile"), list) else None
                    ),
                ) for item in values]

            self.candidates = {
                key: decode_strokes(
                    values, "original" if key in self.use_original_sources else "aligned"
                ) for key, values in data.get("candidates", {}).items()
            }
            self.strokes = {
                key: decode_strokes(
                    values, "original" if key in self.use_original_sources else "aligned"
                ) for key, values in data.get("strokes", {}).items()
            }
            self._normalize_unaligned_source_modes()
            for key in self.strokes:
                if Path(key).is_file():
                    self._ensure_connected_groups(key)
            self.edit_history.clear()
            self.edit_redo.clear()
            self.shift_anchors.clear()
            self.pending_batch_source = None
        finally:
            self.loading_adjustments = False
            self.autosave_suspended = previous_autosave_suspension

    def _refresh_project_context(self) -> None:
        project = self.active_project_path
        name = project.name if project is not None else "未命名项目"
        display = name.removesuffix(".json") if project is not None else name
        if hasattr(self, "project_context_label"):
            from tkinter import font as tkfont
            measure = tkfont.nametofont("TkDefaultFont", root=self).measure
            width = self.header_panel.winfo_width()
            budget = min(175, max(95, width // 8)) if width > 100 else 150
            if measure(display) > budget:
                while display and measure(display + "…") > budget:
                    display = display[:-1]
                display += "…"
        self.project_context.set(display)
        if hasattr(self, "project_context_label"):
            target = (f"项目文件：{project}；恢复记录：{self.autosave_path}"
                      if project is not None else f"恢复记录：{self.autosave_path}")
            self.project_context_label._action_hint_text = f"当前项目：{name} · 自动保存目标：{target}"
            self.project_context_hint.update_text()

    def _schedule_autosave(self) -> None:
        self._refresh_project_context()
        if hasattr(self, "composite_workflow"):
            self.composite_workflow.refresh()
        if self.autosave_suspended:
            return
        if self.autosave_after_id is not None:
            self.after_cancel(self.autosave_after_id)
        self.autosave_status.set("自动保存：等待写入…")
        self.autosave_after_id = self.after(800, self._write_autosave)

    @staticmethod
    def _write_project_atomic(path: Path, data: dict) -> None:
        """Replace a complete JSON file only after its new contents are written."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".writing", dir=path.parent,
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                json.dump(data, output, ensure_ascii=False, indent=2)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def _write_autosave(self) -> bool:
        self.autosave_after_id = None
        failures = []
        from runtime_log import append_runtime_log
        try:
            data = self._project_data()
            recovery = dict(data)
            if self.active_project_path is not None:
                recovery["active_project_path"] = str(self.active_project_path)
        except Exception as exc:
            append_runtime_log("自动保存项目数据失败", str(exc))
            self.autosave_status.set(f"自动保存失败：项目数据：{exc}")
            return False
        try:
            self._write_project_atomic(self.autosave_path, recovery)
        except Exception as exc:
            failures.append(f"恢复记录：{exc}")
            append_runtime_log("自动保存恢复记录失败", str(exc))
        if self.active_project_path is not None:
            try:
                self._write_project_atomic(self.active_project_path, data)
            except Exception as exc:
                failures.append(f"当前项目：{exc}")
                append_runtime_log("自动保存当前项目失败", f"{self.active_project_path}: {exc}")
        if failures:
            self.autosave_status.set("自动保存失败：" + "；".join(failures))
            return False
        self.autosave_status.set("自动保存：已保存 " + datetime.now().strftime("%H:%M:%S"))
        return True

    def _flush_pending_autosave(self) -> bool:
        if self.autosave_after_id is None:
            return True
        self.after_cancel(self.autosave_after_id)
        self.autosave_after_id = None
        return self._write_autosave()

    def _restore_autosave(self) -> None:
        if not self.autosave_path.is_file():
            self.autosave_status.set("自动保存：已开启")
            return
        try:
            data = json.loads(self.autosave_path.read_text(encoding="utf-8"))
            self._apply_project_data(data)
            linked_path = data.get("active_project_path")
            self.active_project_path = (
                Path(linked_path) if isinstance(linked_path, str) and Path(linked_path).is_file()
                else None
            )
            self._refresh_project_context()
            source = Path(self.source_dir.get()).expanduser()
            base = Path(self.base_dir.get()).expanduser()
            if source.is_dir() and (base.is_dir() or base.is_file()):
                self.scan_inputs()
            migrated = int(getattr(self, "unaligned_migrated_auto_count", 0))
            self.autosave_status.set(
                "自动保存：已恢复上次会话"
                + (f"；{migrated} 条原始状态流星已改用保守融合，可用‘自动优化全部流星’重新分析"
                   if migrated else "")
            )
        except Exception as exc:
            self.autosave_status.set(f"自动恢复失败：{exc}")

    def save_project(self) -> None:
        path = filedialog.asksaveasfilename(title="保存项目", defaultextension=".json", filetypes=[("流星项目", "*.json")])
        if not path:
            return
        try:
            self._write_project_atomic(Path(path), self._project_data())
        except (OSError, UnicodeError, ValueError, TypeError) as exc:
            show_copyable_error("保存项目", str(exc), parent=self)
            return
        self.active_project_path = Path(path)
        self._refresh_project_context()
        self._schedule_autosave()
        self._remember_project(path)
        self.status.set(f"项目已保存：{path}")

    def load_project(self) -> None:
        if self.export_running:
            self.status.set("导出完成后再载入项目")
            return
        path = filedialog.askopenfilename(title="载入项目", filetypes=[("流星项目", "*.json")])
        if not path:
            return
        self._load_project_path(Path(path))

    def _recent_project_paths(self) -> list[Path]:
        from recent_projects import history_path, recent_projects
        try:
            return recent_projects(history_path(self.autosave_path))
        except OSError:
            return []

    def _remember_project(self, path: str | Path) -> None:
        from recent_projects import history_path, remember_project
        try:
            remember_project(history_path(self.autosave_path), path)
        except OSError as exc:
            from runtime_log import append_runtime_log
            append_runtime_log("最近项目记录失败", str(exc))

    def _populate_recent_projects_menu(self) -> None:
        menu = self.recent_projects_menu
        menu.delete(0, "end")
        projects = self._recent_project_paths()
        if not projects:
            menu.add_command(label="暂无最近项目", state="disabled")
        for path in projects:
            menu.add_command(
                label=f"{path.name}  ·  {path.parent.name}",
                command=lambda selected=path: self._load_project_path(selected),
            )

    def _load_project_path(self, path: Path) -> None:
        if self.export_running:
            self.status.set("导出完成后再载入项目")
            return
        if not self._flush_pending_autosave():
            self.status.set("当前项目自动保存失败，请查看运行日志；未切换项目")
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if (
                not isinstance(data, dict)
                or not isinstance(data.get("source_dir"), str)
                or not isinstance(data.get("base_dir"), str)
                or not isinstance(data.get("strokes", {}), dict)
            ):
                raise ValueError("项目文件内容无效")
        except (OSError, UnicodeError, ValueError) as exc:
            show_copyable_error("载入项目", str(exc), parent=self)
            return
        # Cancel every timer left by workspace construction before installing
        # new state.  ``show_composite_workspace`` configures traced variables;
        # without this barrier one of those old callbacks could write a
        # partially applied source batch into the newly selected project.
        if self.autosave_after_id is not None:
            try:
                self.after_cancel(self.autosave_after_id)
            except tk.TclError:
                pass
            self.autosave_after_id = None
        prior_suspension = self.autosave_suspended
        self.autosave_suspended = True
        self.active_project_path = None
        self._refresh_project_context()
        try:
            self.show_composite_workspace()
            self._apply_project_data(data)
            paired = self.scan_inputs()
            # Keep this unset through scanning as well. Metadata discovery and
            # variable traces are allowed to rebuild only in-memory state;
            # they must never have a project file target until the resulting
            # source/key namespace is fully established.
            if paired:
                self.active_project_path = Path(path)
                self._refresh_project_context()
        finally:
            self.autosave_suspended = prior_suspension
        # ``scan_inputs`` may import alignment metadata, but it must not write
        # during the transition.  Persist one complete, already-paired state
        # only after the target project is established.
        if paired:
            self._schedule_autosave()
        self._remember_project(path)
        migrated = int(getattr(self, "unaligned_migrated_auto_count", 0))
        self.status.set(
            (f"项目已载入：{path}" if paired
             else "项目设置已载入；素材未配对，请检查项目中的素材路径")
            + (f"；{migrated} 条原始状态流星已改用保守融合，可用‘自动优化全部流星’重新分析"
               if migrated else "")
        )

    def export(self) -> None:
        if self.export_running:
            self.status.set("导出任务正在运行，请等待完成")
            return
        if (
            self.pairing_signature != self._base_selection_signature()
            or not self.pairs
        ):
            self.status.set("底图选择已变化，正在重新建立导出配对…")
            if not self.scan_inputs(reload_current=True):
                return
        marked = {
            Path(key): self._clone_strokes(value)
            for key, value in self.strokes.items()
            if key in self.pairs and value
        }
        from composite_workflow import usable_mark
        marked = {key: marks for key, marks in marked.items() if any(usable_mark(mark) for mark in marks)}
        if not marked:
            self.control_notebook.select(self.mask_tools_tab)
            self.composite_workflow.refresh()
            self.status.set("请先检测或画出流星蒙版")
            return
        source = Path(self.source_dir.get())
        base_dir = Path(self.base_dir.get())
        output_text = self.output_dir.get().strip()
        if not output_text:
            output = source / "MeteorStudio_Output"
            self.output_dir.set(str(output))
        else:
            output = Path(output_text)
        combined = self.output_mode.get() == "combined"
        export_summary = (
            f"将把 {len(marked)} 张图片中的全部流星累计拼合到一张底图。\n"
            if combined else f"将分别处理 {len(marked)} 组同名 TIFF/底图。\n"
        )
        learning_choice = messagebox.askyesnocancel(
            APP_NAME + " — 导出与 AI 学习",
            export_summary +
            f"结果输出到：\n{output}\n\n"
            "是否在导出完成后，用本次最终蒙版继续训练本地 AI？\n\n"
            "是：导出并自动学习\n否：仅导出\n取消：停止",
        )
        if learning_choice is None:
            return
        self.progress["value"] = 0
        self.status.set("正在停止预览任务并准备导出…")
        self.export_running = True
        self.export_button.configure(state="disabled", text="导出中…")
        self._release_large_caches_for_export()
        export_args = (
            output, marked, self.pairs.copy(),
            {key: value.copy() for key, value in self.image_adjustments.items()},
            self.adjustment_defaults.copy(),
            bool(self.export_tiff.get()), bool(learning_choice), self.blend_mode.get(),
            {str(path): self.original_sources.get(str(path), path) for path in marked},
            self.output_mode.get(), self.base_exposure_tenths.get() / 10.0,
        )
        self._start_export_when_preview_workers_stop(export_args)

    def _start_export_when_preview_workers_stop(self, export_args: tuple, attempt: int = 0) -> None:
        """Do not overlap multi-gigabyte preview and 16-bit export workers."""
        if (
            self.exact_preview_loading_signature is not None
            or self.global_preview_loading_signature is not None
            or self.prefetch_active_count > 0
        ):
            if attempt < 300:
                self.after(100, self._start_export_when_preview_workers_stop, export_args, attempt + 1)
                return
            self.export_running = False
            self.export_button.configure(state="normal", text="导出合成结果")
            self.status.set("导出已停止：预览任务未能及时退出")
            show_copyable_error(
                APP_NAME + " — 无法安全开始导出",
                "后台预览或预取任务在 30 秒内没有退出。为避免内存冲突，本次没有开始导出；"
                "请稍候后重试，并可从运行日志复制详细信息。",
                parent=self,
            )
            return
        # A cancelled prefetch may have completed its current decode after the
        # first purge. Clear that reloadable data once more before export owns RAM.
        self._release_large_caches_for_export()
        self.status.set("开始导出…")
        self._run_worker(self._export_worker, *export_args, error_kind="export_error")

    def _release_large_caches_for_export(self) -> None:
        """Free decoded source caches before OpenCV starts the 16-bit export.

        An exact 8K preview plus the rolling TIFF cache can occupy several GB.
        Keeping those decoded source frames while the exporter creates its own
        16-bit working buffers caused OpenCV allocation failures at the first
        meteor. The visible canvas/photo remains intact; only reloadable source
        caches and redundant labeled copies are discarded.
        """
        self.exact_preview_generation += 1
        self.global_preview_generation += 1
        self.prefetch_generation += 1
        scheduler = getattr(self, "background_tasks", None)
        if scheduler is not None:
            scheduler.cancel("neighbor_prefetch")
            scheduler.cancel("global_preview_task")
            scheduler.cancel("exact_preview_task")
        self.global_preview_loading_signature = None
        self.exact_preview_loading_signature = None
        with self.preview_cache_lock:
            self.full_display_cache.clear()
            self.full_precision_cache.clear()
            self.full_display_cache_bytes = 0
            self.full_precision_cache_bytes = 0
            self.preview_cache.clear()
            self.preview_cache_bytes = 0
            self.base_preview_cache.clear()
            self.layer_preview_cache.clear()
            self.layer_preview_cache_bytes = 0
            self.viewport_cache.clear()
            self.viewport_cache_bytes = 0
        self.global_labeled_preview_rgb = None
        self.exact_labeled_preview_rgb = None
        self.exact_labeled_preview_full_rgb = None
        gc.collect()

    def _export_worker(
        self, output_dir: Path, marked: dict[Path, list[Stroke]], pairs: dict[str, Path],
        adjustments: dict[str, dict], adjustment_defaults: dict,
        export_tiff: bool, learn_after_export: bool, blend_mode: str,
        original_paths: dict[str, Path], output_mode: str, base_exposure_ev: float = 0.0,
    ):
        return export_composite_layers(
            output_dir, marked, pairs, adjustments, adjustment_defaults,
            export_tiff, learn_after_export, blend_mode, original_paths,
            output_mode, base_exposure_ev, progress_event=self.work_queue.put,
            image_reader=read_image,
        )

    def _learn_worker(self, marked: dict[Path, list[Stroke]], pairs: dict[str, Path]):
        try:
            if self.ranker_model is None:
                raise ValueError("找不到可继续训练的基础 AI 模型")
            dataset_path = bundled_resource_path("candidate_dataset.npz")
            if not dataset_path.is_file():
                raise ValueError("安装包缺少基础训练数据 candidate_dataset.npz")
            from meteor_learning import learn_from_feedback
            toolkit = learning_toolkit(
                __import__('meteor_screening').screening_feedback_file_path()
            )
            report = learn_from_feedback(
                marked, pairs, toolkit, dataset_path, self.ranker_model,
                user_model_file_path(),
                lambda value, text: self.work_queue.put(("progress", value, text)),
                user_dataset_file_path(),
            )
            return "learned", report
        except Exception as exc:
            return "learning_failed", str(exc), traceback.format_exc()

    def _run_worker(self, function, *args, error_kind: str = "error") -> None:
        self.background_task_sequence += 1
        channel = f"worker:{self.background_task_sequence}"

        def work(_token: CancellationToken):
            return function(*args)

        def failed(exc: Exception, details: str) -> None:
            self.work_queue.put((error_kind, str(exc), details))

        self.background_tasks.submit(
            channel, work, on_result=self.work_queue.put, on_error=failed,
            replace=False, retain_current=False,
        )

    def _run_scheduled_worker(
        self, channel: str, function, *args, error_kind: str = "error"
    ) -> CancellationToken:
        scheduler = self.background_tasks

        def work(token: CancellationToken):
            try:
                return token, False, function(token, *args)
            except Exception as exc:
                return token, True, (error_kind, str(exc), traceback.format_exc())

        def publish(delivery) -> None:
            self.work_queue.put(("scheduled_delivery", channel, *delivery))

        return scheduler.submit(
            channel, work, on_result=publish, replace=True
        )

    def _poll_queue(self) -> None:
        try:
            while True:
                item = self.work_queue.get_nowait()
                kind = item[0]
                if kind == "scheduled_progress":
                    _, token, value, text = item
                    scheduler = getattr(self, "background_tasks", None)
                    if scheduler is not None and scheduler.is_current(token):
                        self.progress["value"] = value
                        self.status.set(text)
                    continue
                if kind == "scheduled_delivery":
                    _, channel, token, failed, payload = item
                    scheduler = getattr(self, "background_tasks", None)
                    if scheduler is None or not scheduler.is_current(token):
                        continue
                    if channel == "candidate_batch":
                        self.auto_detect_button.configure(state="normal", text="自动找全部流星")
                        self.detect_current_button.configure(state="normal")
                    elif channel == "candidate_current":
                        self.detect_current_button.configure(
                            state="normal", text="检测当前图"
                        )
                    if failed:
                        error_kind, text, details = payload
                        if channel == "candidate_batch":
                            self.candidate_batch_active = False
                            self._render_preview()
                        elif channel == "exact_preview_task":
                            self.exact_preview_failed_signature = self.exact_preview_loading_signature
                            self.exact_preview_loading_signature = None
                            self.exact_preview_pending_signature = None
                            self.exact_preview_status.set("精准预览失败；请检查运行日志或重试")
                        elif channel == "global_preview_task":
                            self.global_preview_failed_signature = self.global_preview_loading_signature
                            self.global_preview_loading_signature = None
                            self.global_preview_pending_signature = None
                        elif channel == "object_roi":
                            self._fail_object_roi_update(details or text)
                            continue
                        self.status.set("处理失败")
                        show_copyable_error(APP_NAME, text, parent=self, details=details)
                        continue
                    if payload is None:
                        continue
                    item = payload
                    kind = item[0]
                if kind == "object_roi":
                    _, signature, base, result, error = item
                    if base is not self.preview_base or signature != self._object_roi_state_signature() or self.object_drag_mode is not None:
                        continue
                    if result is None:
                        self._fail_object_roi_update(error)
                        continue
                    if result is NO_VISIBLE_PIXEL_UPDATE:
                        self.object_roi_pending_boxes = []
                        self.object_roi_recompute_full_boxes = []
                        self.object_roi_delete_only = False
                        self.object_roi_include_selected = True
                        self.object_roi_delivery_active = True
                        try:
                            self._commit_incremental_global_preview(
                                NO_VISIBLE_PIXEL_UPDATE, validate=False, realtime=True,
                            )
                        finally:
                            self.object_roi_delivery_active = False
                        if self.region_clear_roi_queue:
                            self._start_next_region_clear_roi()
                        else:
                            self.status.set("流星编辑已记录；画面内像素未变化")
                        continue
                    patch, box = result
                    exposed_separate = not self._uses_shared_base() and bool(self.base_exposure_tenths.get())
                    image = (
                        self.exact_preview_full_rgb if exposed_separate
                        else self.global_preview_rgb if self.global_preview_rgb is not None else self.preview_rgb
                    )
                    if image is None or image.shape != base.shape:
                        continue
                    owned = exposed_separate and self._owns_separate_preview(image)
                    if image is base or (exposed_separate and not owned):
                        image = image.copy()
                    x0, y0, x1, y1 = box
                    image[y0:y1, x0:x1] = patch
                    self.last_incremental_box = box
                    self.object_roi_pending_boxes = []
                    self.object_roi_recompute_full_boxes = []
                    self.object_roi_delete_only = False
                    self.object_roi_include_selected = True
                    self.object_roi_delivery_active = True
                    try:
                        self._commit_incremental_global_preview(
                            image, validate=False, realtime=True, dirty_box=box,
                            refresh_mask=True,
                        )
                    finally:
                        self.object_roi_delivery_active = False
                    if self.region_clear_roi_queue:
                        self._start_next_region_clear_roi()
                        self.status.set("区域清理正在精算下一颗流星的局部像素…")
                    else:
                        self.status.set("流星局部已精确更新；未重绘画面其他区域")
                elif kind == "shared_base_preview":
                    _, base_preview, dims, base_path, pairing_signature = item
                    if self.shared_base_loading_signature == pairing_signature:
                        self.shared_base_loading_signature = None
                    if (
                        pairing_signature != self.pairing_signature
                        or base_path not in self.pairs.values()
                    ):
                        continue
                    self.preview_base = base_preview
                    self.current_dims = dims
                    self.full_cache_pinned_paths = {str(base_path)}
                    if self.view_mode.get() in {"blend", "labeled"} and self._uses_shared_base():
                        self._render_preview()
                elif kind == "preview":
                    (
                        _, request_id, path, source_preview, aligned_preview, original_preview,
                        base_preview, dims, base_path, pairing_signature,
                    ) = item
                    if (
                        request_id != self.preview_request_id
                        or
                        pairing_signature != self.pairing_signature
                        or self.pairs.get(str(path)) != base_path
                    ):
                        continue
                    if path != self.current_path or base_preview is not self.preview_base:
                        # A pending exposure belongs to the old photo/base.
                        # Its late callback must not block or repaint this one,
                        # including after an A -> B -> A navigation sequence.
                        self.base_exposure_pending_key = None
                        self.base_exposure_pending_revision = None
                    self.current_path = path
                    self.preview_source = source_preview
                    self.preview_aligned_source = aligned_preview
                    self.preview_original_source = original_preview
                    self.preview_base = base_preview
                    self.current_dims = dims
                    pending_source = self.pending_batch_source
                    if (pending_source is not None and pending_source[0] == request_id
                            and pending_source[1] == str(path)):
                        self.pending_batch_source = None
                        self._apply_photo_source_change(str(path), pending_source[2])
                    self.full_cache_pinned_paths = {
                        str(path), str(self._effective_source_path(path)),
                        str(self.original_sources.get(str(path), path)), str(base_path),
                    }
                    self._update_source_state_ui(path)
                    key = str(path)
                    self._load_image_adjustments(key)
                    self.setting_candidate_threshold = True
                    self.candidate_threshold.set(self.candidate_thresholds.get(key, 55))
                    self.setting_candidate_threshold = False
                    self._update_candidate_summary(key)
                    self._refresh_history_ui()
                    self.status.set(f"已加载 {path.name}")
                    self._render_preview()
                    self._schedule_neighbor_prefetch(path)
                elif kind == "global_preview_partial":
                    if self.candidate_batch_active:
                        continue
                    _, signature, image, labeled_image, completed, total, included = item
                    if signature != self._global_preview_state_signature():
                        continue
                    self.global_preview_rgb = image
                    self.separate_raw_preview_ref = None
                    self.separate_raw_preview_key = None
                    self.global_labeled_preview_rgb = labeled_image
                    self.progress["value"] = completed / max(1, total) * 100
                    self.status.set(
                        f"融合预览正在累积 {completed}/{total}：已加入 {included} 张流星素材"
                    )
                    if self.view_mode.get() in {"blend", "labeled"}:
                        self._render_preview()
                elif kind == "global_preview":
                    _, signature, image, labeled_image, included = item
                    if self.global_preview_loading_signature == signature:
                        self.global_preview_loading_signature = None
                    current_signature = self._global_preview_state_signature()
                    if signature == current_signature:
                        self.global_preview_signature = signature
                        self.global_preview_rgb = image
                        self.separate_raw_preview_ref = None
                        self.separate_raw_preview_key = None
                        self.global_labeled_preview_rgb = labeled_image
                        self.progress["value"] = 100
                        self.status.set(f"融合预览完成：已合成 {included} 张图片中的全部流星")
                        if self.view_mode.get() in {"blend", "labeled"}:
                            self._render_preview()
                    elif self.view_mode.get() in {"blend", "labeled"}:
                        # The controls changed while this worker was running.
                        # Discard its stale image and schedule exactly one render
                        # for the newest state instead of starting overlapping jobs.
                        self.after_idle(self._render_preview)
                elif kind == "global_preview_cancelled":
                    _, signature = item
                    if self.global_preview_loading_signature == signature:
                        self.global_preview_loading_signature = None
                    if self.view_mode.get() in {"blend", "labeled"}:
                        self.after_idle(self._render_preview)
                elif kind == "exact_preview_cancelled":
                    _, signature = item
                    if self.exact_preview_loading_signature == signature:
                        self.exact_preview_loading_signature = None
                    if self.exact_preview_signature != self._exact_preview_state_signature():
                        self.after_idle(self._schedule_automatic_exact_preview)
                elif kind == "exact_preview_partial":
                    if self.candidate_batch_active:
                        continue
                    _, signature, image, labeled_image, completed, total, included = item
                    if signature != self._exact_preview_state_signature():
                        continue
                    self.exact_preview_rgb = image
                    self.exact_labeled_preview_rgb = labeled_image
                    self.progress["value"] = completed / max(1, total) * 90
                    self.exact_preview_status.set(f"精准预览：逐张累积 {completed}/{total}")
                    self.status.set(
                        f"精确预览正在生成 {completed}/{total}：已加入 {included} 张流星素材"
                    )
                    if self.view_mode.get() in {"blend", "labeled"}:
                        self._render_preview()
                elif kind == "exact_preview":
                    (
                        _, signature, image, labeled_image,
                        full_image, full_labeled_image, included, full_dims,
                    ) = item
                    if self.exact_preview_loading_signature == signature:
                        self.exact_preview_loading_signature = None
                    if signature == self._exact_preview_state_signature():
                        self.exact_preview_rgb = image
                        self.exact_labeled_preview_rgb = labeled_image
                        self.exact_preview_full_rgb = full_image
                        self.exact_labeled_preview_full_rgb = full_labeled_image
                        self.exact_preview_signature = signature
                        self.exact_preview_pending_signature = None
                        if self.exact_preview_request_after_id is not None:
                            self.after_cancel(self.exact_preview_request_after_id)
                            self.exact_preview_request_after_id = None
                        if abs(self.base_exposure_tenths.get()) < 1:
                            self.global_preview_rgb = full_image
                            if not self._uses_shared_base():
                                self.separate_raw_preview_ref = weakref.ref(full_image)
                                self.separate_raw_preview_key = (
                                    str(self.current_path), id(self.preview_base)
                                )
                            self.global_labeled_preview_rgb = full_labeled_image
                            self.global_preview_signature = self._global_preview_state_signature()
                        self.progress["value"] = 100
                        self.exact_preview_status.set(
                            f"精准预览：有效（原图 {full_dims[0]}×{full_dims[1]}）"
                        )
                        self.status.set(
                            f"精准预览完成：按原始尺寸、16 位合成了 {included} 张流星素材"
                        )
                        self._render_preview()
                        if self.current_path is not None:
                            self._schedule_neighbor_prefetch(self.current_path)
                        if self.exact_preview_open_when_ready:
                            self.open_exact_preview()
                    else:
                        if self.exact_preview_signature != self._exact_preview_state_signature():
                            self.exact_preview_status.set("精准预览：参数已变化，正在重新计算…")
                    self.exact_preview_open_when_ready = False
                    if self.exact_preview_signature != self._exact_preview_state_signature():
                        self.after_idle(self._schedule_automatic_exact_preview)
                elif kind == "mask_remeasure_failed":
                    self.remeasure_masks_button.configure(state="normal")
                    self.progress["value"] = 0
                    self.status.set("自动蒙版重新测量失败；现有项目未修改")
                    show_copyable_error(APP_NAME, item[1], parent=self, details=item[2])
                elif kind == "masks_remeasured":
                    _, results, requested = item
                    self.remeasure_masks_button.configure(state="normal")
                    states: dict[str, dict[str, list[Stroke]]] = {}
                    applied = 0
                    for key, index, expected, profile, width, feather in results:
                        values = self.strokes.get(key, [])
                        if not (
                            0 <= index < len(values)
                            and values[index] == expected
                            and self._is_remeasurable_automatic_mask(values[index])
                        ):
                            continue
                        if key not in states:
                            states[key] = {"before_strokes": self._clone_strokes(values)}
                        current = values[index]
                        current.width = int(width)
                        # ``feather`` is the rendered value; ``auto_feather``
                        # documents its automatic origin for future selected
                        # object controls. Manual feathered objects are skipped.
                        current.feather = int(feather)
                        current.auto_feather = int(feather)
                        current.auto_profile = list(profile) if profile else None
                        applied += 1
                    for key, state in states.items():
                        state["after_strokes"] = self._clone_strokes(self.strokes[key])
                    states = {
                        key: state for key, state in states.items()
                        if state["before_strokes"] != state["after_strokes"]
                    }
                    self.progress["value"] = 100
                    if not states:
                        self.status.set("自动蒙版重新测量完成；没有可应用的变化")
                        continue
                    anchor_key = (
                        self.last_edit_key or (str(self.current_path) if self.current_path else next(iter(states)))
                    )
                    self._record_edit(anchor_key, ("batch_remeasure_masks", 0, {"states": states}))
                    for key in states:
                        if key != anchor_key:
                            self.edit_redo.pop(key, None)
                        self._update_tree_status_for_key(key)
                    if self.selected_object is not None and self.selected_object[0] in states:
                        self._load_selected_object_adjustments()
                    # This intentional batch operation changes many separate
                    # footprints, so one cancelled/rebuilt global preview is
                    # safer than issuing dozens of overlapping ROI workers.
                    self._invalidate_global_preview()
                    self._render_preview()
                    self.status.set(
                        f"已重新测量 {applied}/{requested} 个自动蒙版；仅更新未锁定自动候选，可撤销"
                    )
                elif kind == "blend_optimized":
                    _, results, strength, requested = item
                    applied = 0
                    local_change = None
                    for key, index, expected_members, parameters in results:
                        values = self.strokes.get(key, [])
                        member_indices = [member_index for member_index, _ in expected_members]
                        if (not (0 <= index < len(values))
                                or self._group_member_indices((key, index)) != member_indices
                                or any(member_index >= len(values) or values[member_index] != expected
                                       for member_index, expected in expected_members)):
                            continue
                        before_group = self._clone_strokes(values) if len(member_indices) > 1 else None
                        stroke = values[index]
                        before = replace(stroke, points=stroke.points.copy())
                        feather_factor = int(parameters["feather"]) / max(1, before.feather)
                        for member_index in member_indices:
                            member = values[member_index]
                            proposal = (
                                int(round(max(1, member.feather) * feather_factor))
                                if before_group is not None else int(parameters["feather"])
                            )
                            apply_auto_blend_parameters(member, parameters, proposal)
                            if not member.erase:
                                self._sync_matching_candidate(key, member)
                        if before_group is not None:
                            if before_group != values:
                                self._record_edit(key, ("group_adjust", index,
                                                        (before_group, self._clone_strokes(values))))
                        else:
                            after = replace(stroke, points=stroke.points.copy())
                            if before != after:
                                self._record_edit(key, ("adjust", index, (before, after)))
                        applied += 1
                        if requested == 1:
                            local_change = ((key, index), before, before_group)
                    self.progress["value"] = 100
                    incremental = None
                    if applied == 1 and local_change is not None:
                        reference, before, before_group = local_change
                        if before_group is not None:
                            self._schedule_group_adjustment_roi(reference, before_group, show_mask=False)
                        else:
                            # One ungrouped meteor retains the existing local path.
                            incremental = self._incremental_adjusted_object_image(
                                before, reference
                            )
                            if incremental is None:
                                incremental = self._incremental_recomposed_object_image(
                                    reference, before, include_selected=True
                                )
                    if incremental is not None:
                        self._commit_incremental_global_preview(
                            incremental, validate=False, dirty_box=self.last_incremental_box
                        )
                    elif applied and requested > 1:
                        self._invalidate_global_preview()
                        self._render_preview()
                    self._load_selected_object_adjustments()
                    self._update_tree_status()
                    self._schedule_autosave()
                    if applied == 1 and requested == 1:
                        self.status.set(
                            f"当前流星自动融合优化完成（{strength}）；仅更新该流星局部，"
                            "未启动融合或原始像素整图任务"
                        )
                    else:
                        self.status.set(
                            f"逐流星自动融合优化完成（{strength}）：已更新 {applied}/{requested} 颗"
                        )
                elif kind == "progress":
                    if self.candidate_batch_active:
                        continue
                    _, value, text = item
                    self.progress["value"] = value
                    self.status.set(text)
                elif kind == "autodetected":
                    # Older queued test fixtures and a cancelled worker can
                    # still carry the four-field payload.  The optional count
                    # keeps that boundary compatible while exposing the new
                    # fixed-position cleanup independently from aircraft.
                    _, found, plane_count, detected_modes, *extra = item
                    fixed_count = int(extra[0]) if extra else 0
                    before_detection = {
                        key: self._clone_strokes(values) for key, values in self.strokes.items()
                    }
                    updated: dict[str, list[Stroke]] = {
                        key: values.copy() for key, values in self.strokes.items()
                    }
                    for key in {str(path) for path in self.files}:
                        mode = "original" if self._alignment_requires_original(key) else detected_modes.get(key, "aligned")
                        preserved = [
                            stroke for stroke in updated.get(key, [])
                            if normalized_source_mode(stroke) != mode or stroke.locked
                        ]
                        detected = [stroke for stroke in found.get(key, []) if not
                                    screening_rejected_track_match(
                                        stroke, self.screening_reviews.get(key, {}))]
                        self._initialize_detected_auto_parameters(detected)
                        updated[key] = detected + [
                            stroke for stroke in preserved
                            if not any(
                                existing.points == stroke.points
                                and normalized_source_mode(existing) == normalized_source_mode(stroke)
                                for existing in detected
                            )
                        ]
                    self.strokes = updated
                    self.candidate_batch_active = False
                    self._invalidate_global_preview()
                    for key in sorted({str(path) for path in self.files}):
                        before = before_detection.get(key, [])
                        after = self._clone_strokes(updated.get(key, []))
                        if before != after:
                            self._record_edit(key, ("detect", 0, (before, after)))
                    self._schedule_autosave()
                    self.shift_anchors.clear()
                    for index, path in enumerate(self.files):
                        if self.tree.exists(str(index)):
                            count = len(self.strokes.get(str(path), []))
                            self.tree.set(str(index), "status", count or "—")
                    meteor_count = sum(len(value) for value in found.values())
                    fresh_references = [
                        (key, index) for key, detected in found.items()
                        for index, stroke in enumerate(self.strokes.get(key, []))
                        if stroke in detected and not stroke.locked
                    ]
                    self.progress["value"] = 100
                    fixed_note = (
                        f"；固定位置重复轨迹已排除 {fixed_count} 条" if fixed_count else ""
                    )
                    self.status.set(
                        f"自动检测完成：候选流星 {meteor_count} 条，"
                        f"疑似飞机线 {plane_count} 条已排除{fixed_note}。请抽查红色蒙版。"
                    )
                    if found:
                        first_path = Path(next(iter(found)))
                        first_index = self.files.index(first_path)
                        MeteorComposer._select_tree_item(
                            self, str(first_index), load=True, focus=True
                        )
                        self._queue_detected_auto_optimization(fresh_references)
                    else:
                        self._render_preview()
                        messagebox.showinfo(APP_NAME, "没有检测到可靠的流星候选。可调整素材或用画笔补充。")
                elif kind == "candidates":
                    _, path, candidates, plane_count, analyzed_mode = item
                    key = str(path)
                    retained_candidates = [
                        stroke for stroke in self.candidates.get(key, [])
                        if normalized_source_mode(stroke) != analyzed_mode
                    ]
                    before = self._clone_strokes(self.strokes.get(key, []))
                    self.candidates[key] = retained_candidates + candidates
                    self._initialize_detected_auto_parameters(candidates)
                    self.candidate_thresholds.setdefault(key, int(self.candidate_threshold.get()))
                    self._apply_candidate_threshold(key)
                    after = self._clone_strokes(self.strokes.get(key, []))
                    if before != after:
                        self._record_edit(key, ("detect", 0, (before, after)))
                    self._schedule_autosave()
                    self.progress["value"] = 100
                    if self.current_path == path:
                        self.setting_candidate_threshold = True
                        self.candidate_threshold.set(self.candidate_thresholds[key])
                        self.setting_candidate_threshold = False
                        self._update_tree_status()
                        self._render_preview()
                    fresh_references = [
                        (key, index) for index, stroke in enumerate(self.strokes.get(key, []))
                        if stroke in candidates and not stroke.locked
                    ]
                    self._queue_detected_auto_optimization(fresh_references)
                    self.status.set(
                        f"单张候选分析完成：{len(candidates)} 条候选，排除疑似飞机线 {plane_count} 条；"
                        "拖动分数阈值筛选，确认后右键锁定。"
                    )
                elif kind == "exported":
                    _, run_dir, count, learn_after_export, marked, pairs, original_paths, output_mode = item
                    self.export_running = False
                    self.export_button.configure(state="normal", text="导出合成结果")
                    self.last_export_path = Path(run_dir)
                    self.progress["value"] = 100
                    self.status.set(f"导出完成：{run_dir}")
                    result_summary = (
                        f"已累计处理 {count} 张流星素材，输出 1 张总合成图。"
                        if output_mode == "combined" else f"已分别输出 {count} 张合成图。"
                    )
                    if learn_after_export:
                        should_open = messagebox.askyesno(
                            APP_NAME,
                            f"导出完成，{result_summary}\n\n结果目录：\n{run_dir}\n\n"
                            "现在开始在后台验证并训练个性化 AI。导出结果不受训练成败影响。\n\n"
                            "是否打开导出文件夹？",
                        )
                        if should_open:
                            self._open_output_folder(run_dir)
                        self.progress["value"] = 0
                        self.status.set("正在从本次最终蒙版学习…")
                        learning_marked: dict[Path, list[Stroke]] = {}
                        learning_pairs: dict[str, Path] = {}
                        for path, strokes in marked.items():
                            for mode in ("aligned", "original"):
                                selected = [
                                    stroke for stroke in strokes
                                    if normalized_source_mode(stroke) == mode
                                ]
                                if not any(not stroke.erase for stroke in selected):
                                    continue
                                actual = (
                                    original_paths.get(str(path), path)
                                    if mode == "original" else path
                                )
                                learning_marked.setdefault(actual, []).extend(selected)
                                learning_pairs[str(actual)] = pairs[str(path)]
                        self._run_worker(self._learn_worker, learning_marked, learning_pairs)
                    else:
                        if messagebox.askyesno(
                            APP_NAME,
                            f"导出完成，{result_summary}\n\n结果目录：\n{run_dir}\n\n是否打开导出文件夹？",
                        ):
                            self._open_output_folder(run_dir)
                elif kind == "learned":
                    _, report = item
                    self.progress["value"] = 100
                    validation = report["validation"]
                    if report["accepted"]:
                        self.ranker_model = load_meteor_ranker()
                        self.ai_model_status.set(meteor_model_status(self.ranker_model))
                        self.status.set("个性化 AI 学习完成并已启用")
                        messagebox.showinfo(
                            APP_NAME + " — AI 学习完成",
                            f"新模型已通过留图验证并启用。\n"
                            f"反馈样本：{report['feedback_samples']}（正样本 {report['feedback_positive']}）\n"
                            f"平均精确率：{validation['average_precision']:.3f}\n"
                            f"逐图最高分正确率：{validation['top1_hit']}/{validation['top1_total']} "
                            f"({validation['top1_accuracy']:.1%})\n\n旧模型已自动备份。",
                        )
                    else:
                        self.status.set("新模型验证未通过，继续使用原模型")
                        messagebox.showwarning(
                            APP_NAME + " — 未替换 AI",
                            f"训练已完成，但新模型验证没有达到安全标准，因此未替换原模型。\n"
                            f"平均精确率：{validation['average_precision']:.3f}\n"
                            f"逐图最高分正确率：{validation['top1_accuracy']:.1%}",
                        )
                elif kind == "learning_failed":
                    _, text, details = item
                    self.progress["value"] = 100
                    self.status.set("AI 学习失败；导出结果不受影响")
                    show_copyable_error(
                        APP_NAME + " — AI 学习失败",
                        f"照片已经正常导出，但 AI 学习没有完成：\n{text}\n\n原模型保持不变。",
                        parent=self,
                        details=details,
                    )
                elif kind == "export_error":
                    _, text, details = item
                    self.export_running = False
                    self.export_button.configure(state="normal", text="导出合成结果")
                    self.status.set("导出失败")
                    show_copyable_error(APP_NAME + " — 导出失败", text, parent=self, details=details)
                elif kind.startswith("source_switch_error:"):
                    _, text, details = item
                    pending = self.pending_batch_source
                    if pending is None or str(pending[0]) != kind.rsplit(":", 1)[-1]:
                        continue
                    self.pending_batch_source = None
                    if pending is not None and hasattr(self, "material_list"):
                        self.material_list.refresh(pending[1])
                    self.status.set("图像来源未切换：加载失败")
                    show_copyable_error(APP_NAME, text, parent=self, details=details)
                elif kind == "error":
                    _, text, details = item
                    self.shared_base_loading_signature = None
                    self.global_preview_loading_signature = None
                    if self.exact_preview_loading_signature is not None:
                        self.exact_preview_loading_signature = None
                        self.exact_preview_status.set("精准预览：后台更新失败")
                    self.status.set("处理失败")
                    show_copyable_error(APP_NAME, text, parent=self, details=details)
        except queue.Empty:
            pass
        self.composite_workflow.refresh()
        self.after(150, self._poll_queue)


if __name__ == "__main__":
    detection_case_project = os.environ.get("METEOR_DETECTION_CASE_PROJECT")
    smoke_project = os.environ.get("METEOR_INTERACTION_SMOKE_PROJECT")
    editable_smoke_report = os.environ.get("METEOR_EDITABLE_SMOKE_REPORT")
    real_pointer_smoke_report = os.environ.get("METEOR_REAL_POINTER_SMOKE_REPORT")
    if os.environ.get("METEOR_SCREENING_RAW_SMOKE_REPORT"):
        # Explicit, headless packaged check of the same RAW decoder and
        # temporal path used by batch screening. Inputs are always read-only.
        import hashlib
        import time
        from meteor_screening import screening_preview, temporal_reference
        output = Path(os.environ["METEOR_SCREENING_RAW_SMOKE_REPORT"])
        inputs = [Path(item) for item in json.loads(os.environ["METEOR_SCREENING_RAW_SMOKE_INPUTS"])]
        try:
            if len(inputs) < 3:
                raise ValueError("RAW smoke requires at least three adjacent files")
            frames = []
            records = []
            for raw_path in inputs:
                started = time.perf_counter()
                frame = screening_preview(raw_path)
                frames.append(frame)
                records.append({"path": str(raw_path), "shape": list(frame.shape),
                                "pixel_sha256": hashlib.sha256(frame.data).hexdigest(),
                                "decode_seconds": time.perf_counter() - started})
            started = time.perf_counter()
            reference, displacement = temporal_reference(frames[1], [frames[0], frames[2]])
            result = {"frames": records, "temporal": {
                "shape": list(reference.shape),
                "pixel_sha256": hashlib.sha256(reference.data).hexdigest(),
                "displacement": displacement,
                "seconds": time.perf_counter() - started,
            }}
            output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            output.write_text(json.dumps({"failure": traceback.format_exc()}, ensure_ascii=False), encoding="utf-8")
            raise SystemExit(1)
    elif os.environ.get("METEOR_PRETRAINED_SMOKE_REPORT"):
        from pretrained_detection import smoke_report
        path = Path(os.environ["METEOR_PRETRAINED_SMOKE_REPORT"])
        try:
            path.write_text(json.dumps(smoke_report(), ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            path.write_text(json.dumps({"failure": traceback.format_exc()}, ensure_ascii=False), encoding="utf-8")
            raise SystemExit(1)
    elif os.environ.get('METEOR_VIDEO_INTERVAL_SMOKE_REPORT'):
        from video_interval_smoke import run
        from unittest.mock import patch
        with patch.object(MeteorComposer, '_restore_autosave'), patch.object(MeteorComposer, '_setup_autosave'):
            application = MeteorComposer()
        try:
            result = run(application)
            Path(os.environ['METEOR_VIDEO_INTERVAL_SMOKE_REPORT']).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        except Exception:
            Path(os.environ['METEOR_VIDEO_INTERVAL_SMOKE_REPORT']).write_text(json.dumps({'failure': traceback.format_exc()}), encoding='utf-8')
            raise SystemExit(1)
        finally:
            application.destroy()
    elif os.environ.get('METEOR_CONTROL_POINTS_SMOKE_REPORT'):
        from control_points_smoke import run
        from unittest.mock import patch
        with patch.object(MeteorComposer, '_restore_autosave'), patch.object(MeteorComposer, '_setup_autosave'):
            application = MeteorComposer()
        try:
            result = run(application)
            Path(os.environ['METEOR_CONTROL_POINTS_SMOKE_REPORT']).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        except Exception:
            Path(os.environ['METEOR_CONTROL_POINTS_SMOKE_REPORT']).write_text(json.dumps({'failure': traceback.format_exc()}), encoding='utf-8')
            raise SystemExit(1)
        finally:
            application.destroy()
    elif os.environ.get("METEOR_PROJECT_IMPORT_SMOKE_REPORT"):
        from project_import_smoke import run
        try:
            result = run()
            Path(os.environ["METEOR_PROJECT_IMPORT_SMOKE_REPORT"]).write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception:
            Path(os.environ["METEOR_PROJECT_IMPORT_SMOKE_REPORT"]).write_text(
                json.dumps({"failure": traceback.format_exc()}), encoding="utf-8"
            )
            raise SystemExit(1)
    elif os.environ.get("METEOR_PARAMETER_SMOKE_REPORT"):
        from parameter_controls_smoke import run
        try:
            result=run()
            Path(os.environ['METEOR_PARAMETER_SMOKE_REPORT']).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        except Exception:
            Path(os.environ['METEOR_PARAMETER_SMOKE_REPORT']).write_text(json.dumps({'failure':traceback.format_exc()}),encoding='utf-8')
            raise SystemExit(1)
    elif os.environ.get("METEOR_STAR_LAB_SMOKE_REPORT"):
        from star_reduction_smoke import run_smoke
        from unittest.mock import patch
        with patch.object(MeteorComposer, '_restore_autosave'), patch.object(MeteorComposer, '_setup_autosave'):
            application = MeteorComposer()
        try:
            result = run_smoke(application)
            Path(os.environ['METEOR_STAR_LAB_SMOKE_REPORT']).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        except Exception:
            Path(os.environ['METEOR_STAR_LAB_SMOKE_REPORT']).write_text(json.dumps({'failure': traceback.format_exc()}), encoding='utf-8')
            raise SystemExit(1)
        finally:
            application.destroy()
    elif os.environ.get("METEOR_DRAG_SMOKE_REPORT"):
        from meteor_drag_smoke import run_smoke
        from unittest.mock import patch
        with patch.object(MeteorComposer, '_restore_autosave'), patch.object(MeteorComposer, '_setup_autosave'):
            application = MeteorComposer()
        try:
            result = run_smoke(application)
            Path(os.environ['METEOR_DRAG_SMOKE_REPORT']).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        except Exception:
            Path(os.environ['METEOR_DRAG_SMOKE_REPORT']).write_text(json.dumps({'failure': traceback.format_exc()}), encoding='utf-8')
            raise SystemExit(1)
        finally:
            application.destroy()
    elif os.environ.get("METEOR_MATERIAL_LIST_SMOKE_REPORT"):
        from material_list_smoke import run_smoke
        from unittest.mock import patch
        with patch.object(MeteorComposer, "_restore_autosave"), patch.object(MeteorComposer, "_setup_autosave"):
            application = MeteorComposer()
        try:
            result = run_smoke(application)
            Path(os.environ['METEOR_MATERIAL_LIST_SMOKE_REPORT']).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        except Exception:
            Path(os.environ['METEOR_MATERIAL_LIST_SMOKE_REPORT']).write_text(json.dumps({'failure': traceback.format_exc()}), encoding='utf-8')
            raise SystemExit(1)
        finally:
            application.destroy()
    elif os.environ.get("METEOR_BLEND_SMOKE_REPORT"):
        from composite_workflow_smoke import run_smoke
        from unittest.mock import patch
        with patch.object(MeteorComposer, "_restore_autosave"), patch.object(MeteorComposer, "_setup_autosave"):
            application = MeteorComposer()
        try:
            result = run_smoke(application, exercise_blending=True)
            result['blend_controls_roi_history_cleanup_save_load_16bit_exports'] = 'passed'
            Path(os.environ['METEOR_BLEND_SMOKE_REPORT']).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        except Exception:
            Path(os.environ['METEOR_BLEND_SMOKE_REPORT']).write_text(json.dumps({'failure': traceback.format_exc()}), encoding='utf-8')
            raise SystemExit(1)
        finally:
            application.destroy()
    elif os.environ.get("METEOR_WORKFLOW_SMOKE_REPORT"):
        from composite_workflow_smoke import run_smoke
        from unittest.mock import patch
        with patch.object(MeteorComposer, "_restore_autosave"), patch.object(MeteorComposer, "_setup_autosave"):
            application = MeteorComposer()
        try:
            result = run_smoke(application)
            Path(os.environ["METEOR_WORKFLOW_SMOKE_REPORT"]).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            Path(os.environ["METEOR_WORKFLOW_SMOKE_REPORT"]).write_text(json.dumps({"failure": traceback.format_exc()}), encoding="utf-8")
            raise SystemExit(1)
        finally:
            application.destroy()
    elif os.environ.get("METEOR_ALIGNMENT_SMOKE_REPORT"):
        from alignment_regression_smoke import run_case
        from unittest.mock import patch
        with patch.object(MeteorComposer, "_restore_autosave"), patch.object(MeteorComposer, "_setup_autosave"):
            application = MeteorComposer()
        try:
            result = run_case(application)
            Path(os.environ["METEOR_ALIGNMENT_SMOKE_REPORT"]).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            Path(os.environ["METEOR_ALIGNMENT_SMOKE_REPORT"]).write_text(json.dumps({"failure": traceback.format_exc()}), encoding="utf-8")
            raise SystemExit(1)
        finally:
            application.destroy()
    elif os.environ.get("NIGHTSCAPE_SMOKE_REPORT"):
        from toolbox_smoke import run_smoke
        from unittest.mock import patch
        with patch.object(MeteorComposer, "_restore_autosave"):
            application = MeteorComposer()
        try:
            Path(os.environ["NIGHTSCAPE_SMOKE_REPORT"]).write_text(json.dumps(run_smoke(application)), encoding="utf-8")
        except Exception:
            Path(os.environ["NIGHTSCAPE_SMOKE_REPORT"]).write_text(json.dumps({"failure": traceback.format_exc()}), encoding="utf-8")
            raise SystemExit(1)
        finally:
            application.destroy()
    elif detection_case_project:
        from detection_case_smoke import run_case

        application = MeteorComposer()
        try:
            result = run_case(application, detection_case_project, "DSC06021")
            Path(os.environ["METEOR_DETECTION_CASE_REPORT"]).write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        finally:
            application.destroy()
    elif real_pointer_smoke_report:
        from editable_composite_smoke import run_real_pointer_smoke

        application = MeteorComposer()
        try:
            smoke_result = run_real_pointer_smoke(application)
            Path(real_pointer_smoke_report).write_text(
                json.dumps(smoke_result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        finally:
            application.destroy()
    elif editable_smoke_report:
        from editable_composite_smoke import run_smoke
        from unittest.mock import patch
        import tempfile
        isolated_profile = tempfile.TemporaryDirectory()
        with patch.object(MeteorComposer, '_restore_autosave'), patch.object(MeteorComposer, '_setup_autosave'):
            application = MeteorComposer()
        application.autosave_path = Path(isolated_profile.name) / 'autosave.json'
        try:
            smoke_result = run_smoke(application)
            Path(editable_smoke_report).write_text(
                json.dumps(smoke_result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception:
            Path(editable_smoke_report).write_text(json.dumps({'failure': traceback.format_exc()}), encoding='utf-8')
            raise SystemExit(1)
        finally:
            application.destroy()
            isolated_profile.cleanup()
    elif smoke_project:
        from gui_interaction_smoke import run_smoke

        application = MeteorComposer()
        try:
            smoke_result = run_smoke(application, Path(smoke_project))
            report_path = Path(os.environ.get("METEOR_INTERACTION_SMOKE_REPORT", "interaction-smoke.json"))
            report_path.write_text(json.dumps(smoke_result, ensure_ascii=False, indent=2), encoding="utf-8")
        finally:
            application.destroy()
    else:
        application = MeteorComposer()
        application.show_toolbox()
        application.mainloop()
