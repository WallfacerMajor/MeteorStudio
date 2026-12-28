"""Tk workspace for sparse RAW meteors on a large PTGui panorama."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk
import tifffile

from panorama_composite import (attach_alignment, create_project, export_project,
                                load_project, save_project, selection_rows, _prepare_track,
                                read_base_roi, _track_box, iter_base_strips, _blend_roi)


class PanoramaCompositeWindow(tk.Toplevel):
    def __init__(self, master):
        super().__init__(master)
        self.title("MeteorStudio · 银拱合成")
        self.geometry("1360x850")
        self.minsize(950, 620)
        self.protocol("WM_DELETE_WINDOW", self._request_close)
        self.project_path: Path | None = None
        self.project: dict | None = None
        self.base_preview: np.ndarray | None = None
        self.image_item = None
        self.photo_image = None
        self.detail_center = None
        self.detail_box = None
        self.detail_base = None
        self.detail_loading_box = None
        self.drag_start = None
        self.preview_layers = {}
        self.preview_errors = set()
        self.anchor_mode = False
        self.star_name = tk.StringVar()
        self.external_color = tk.StringVar()
        self.display_geometry = None
        self.ui_queue = queue.Queue()
        self.pending_guide = None
        self.busy = False
        self.csv_path = tk.StringVar()
        self.base_path = tk.StringVar(value=master.base_dir.get() if Path(master.base_dir.get()).is_file() else "")
        self.pts_path = tk.StringVar()
        self.output_path = tk.StringVar()
        self.night = tk.StringVar()
        self.group = tk.StringVar(value="全部组")
        self.status = tk.StringVar(value="选择已选真流星 CSV 与银拱 TIFF 或原始 PTS 工程")
        self.preview_mode = tk.StringVar(value="blend")
        self.enabled = tk.BooleanVar(value=True)
        self.width = tk.StringVar(value="16")
        self.feather = tk.StringVar(value="5")
        self.exposure = tk.StringVar(value="0")
        self.star_removal = tk.StringVar(value="0")
        self.global_exposure = tk.StringVar(value="0")
        self.export_meteor_layer = tk.BooleanVar(value=False)
        self.xy_vars = [tk.StringVar() for _ in range(4)]
        self.rows = []
        self._build()
        self.after(80, self._poll_queue)

    def _build(self):
        top = ttk.Frame(self, padding=6)
        top.pack(fill="x")
        ttk.Label(top, text="输入方式：已有银拱底图，选择 TIFF；只有 PTGui 工程，留空 TIFF 并选择 PTS。",
                  style="Muted.TLabel").pack(anchor="w")
        for pair in (
            (("已选轨迹 CSV", self.csv_path, self._choose_csv),
             ("已有底图 TIFF", self.base_path, self._choose_base)),
            (("PTGui 工程 PTS", self.pts_path, self._choose_pts),
             ("输出目录", self.output_path, self._choose_output)),
        ):
            row = ttk.Frame(top)
            row.pack(fill="x", pady=1)
            for label, variable, browse in pair:
                cell = ttk.Frame(row)
                cell.pack(side="left", fill="x", expand=True, padx=(0, 8))
                ttk.Label(cell, text=label, width=11).pack(side="left")
                ttk.Entry(cell, textvariable=variable).pack(side="left", fill="x", expand=True)
                ttk.Button(cell, text="…", width=3, command=browse).pack(side="left", padx=(3, 0))
        actions = ttk.Frame(top)
        actions.pack(fill="x", pady=(4, 2))
        ttk.Label(actions, text="夜晚").pack(side="left")
        self.night_box = ttk.Combobox(actions, textvariable=self.night, values=[], width=8,
                                     state="readonly")
        self.night_box.pack(side="left", padx=4)
        self.night_box.bind("<<ComboboxSelected>>", lambda _e: self._load_rows())
        ttk.Button(actions, text="读取已选记录", command=self._load_rows).pack(side="left", padx=4)
        ttk.Label(actions, text="组").pack(side="left", padx=(10, 0))
        self.group_box = ttk.Combobox(actions, textvariable=self.group, values=["全部组"], width=20,
                                      state="readonly")
        self.group_box.pack(side="left", padx=4)
        self.group_box.bind("<<ComboboxSelected>>", lambda _e: self._show_rows())
        ttk.Button(actions, text="建立项目", command=self._new_project).pack(side="left", padx=4)
        ttk.Button(actions, text="打开项目", command=self._open_project).pack(side="left", padx=4)
        ttk.Button(actions, text="保存项目", command=self._save).pack(side="left", padx=4)
        ttk.Button(actions, text="星点对齐", command=self._align_selected).pack(side="left", padx=4)
        ttk.Button(actions, text="同星点引导", command=self._guide_star_pairs).pack(side="left", padx=4)
        star_actions = ttk.Frame(top)
        star_actions.pack(fill="x", pady=(1, 2))
        ttk.Label(star_actions, text="亮星").pack(side="left", padx=(2, 1))
        self.star_box = ttk.Combobox(star_actions, textvariable=self.star_name, width=18)
        self.star_box.pack(side="left")
        ttk.Button(star_actions, text="点选锚星", command=self._toggle_anchor_mode).pack(side="left", padx=3)
        ttk.Button(star_actions, text="撤销锚星", command=self._remove_anchor).pack(side="left", padx=2)
        ttk.Label(star_actions, text="旧星表对齐方式才需点选至少四颗亮星；无 PTS 时从底图实星匹配。",
                  style="Muted.TLabel").pack(side="left", padx=10)
        ttk.Label(star_actions, text="无 ICC 外调色彩").pack(side="left", padx=(8, 2))
        ttk.Combobox(star_actions, textvariable=self.external_color, values=["", "srgb"],
                     width=7, state="readonly").pack(side="left")
        output_actions = ttk.Frame(top)
        output_actions.pack(fill="x", pady=(1, 2))
        ttk.Button(output_actions, text="替换外调素材", command=self._replace_sources).pack(side="left", padx=4)
        ttk.Button(output_actions, text="恢复原片", command=self._restore_sources).pack(side="left", padx=4)
        ttk.Button(output_actions, text="导出 16 位 TIFF", command=self._export).pack(side="left", padx=4)
        ttk.Button(output_actions, text="导出 Photoshop 图层", command=self._export_ps_layers).pack(side="left", padx=4)
        ttk.Checkbutton(output_actions, text="同时导出黑底流星层",
                        variable=self.export_meteor_layer).pack(side="left", padx=4)
        ttk.Button(output_actions, text="应用", command=self._apply_global_exposure).pack(side="right", padx=2)
        global_entry = ttk.Entry(output_actions, textvariable=self.global_exposure, width=7)
        global_entry.pack(side="right", padx=2)
        global_entry.bind("<Return>", lambda _e: self._apply_global_exposure())
        ttk.Label(output_actions, text="全部流星曝光 / EV").pack(side="right", padx=(6, 2))

        body = ttk.Panedwindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=6)
        left = ttk.Frame(body, width=265)
        body.add(left, weight=0)
        ttk.Label(left, text="同夜真实轨迹 · Ctrl/Shift 多选").pack(anchor="w")
        self.listbox = tk.Listbox(left, selectmode="extended", exportselection=False)
        self.listbox.pack(fill="both", expand=True)
        self.listbox.bind("<<ListboxSelect>>", self._select_track)
        center = ttk.Frame(body)
        body.add(center, weight=1)
        toolbar = ttk.Frame(center)
        toolbar.pack(fill="x")
        for text, mode in (("干净底图", "base"), ("显示融合", "blend"), ("显示来源", "source")):
            ttk.Radiobutton(toolbar, text=text, value=mode, variable=self.preview_mode,
                            command=self._redraw).pack(side="left", padx=3)
        ttk.Button(toolbar, text="适合窗口", command=self._fit_view).pack(side="right", padx=2)
        ttk.Button(toolbar, text="1:1", command=self._actual_view).pack(side="right", padx=2)
        self.canvas = tk.Canvas(center, background="#484848", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _e: self._redraw())
        self.canvas.bind("<ButtonPress-1>", self._pan_start)
        self.canvas.bind("<ButtonRelease-1>", self._pan_end)
        right_outer = ttk.Frame(body, width=260)
        body.add(right_outer, weight=0)
        right_canvas = tk.Canvas(right_outer, highlightthickness=0, width=240)
        right_canvas.pack(side="left", fill="both", expand=True)
        right_scroll = ttk.Scrollbar(right_outer, orient="vertical", command=right_canvas.yview)
        right_scroll.pack(side="right", fill="y")
        right_canvas.configure(yscrollcommand=right_scroll.set)
        right = ttk.Frame(right_canvas, padding=7)
        right_item = right_canvas.create_window((0, 0), window=right, anchor="nw")
        right.bind("<Configure>", lambda _e: right_canvas.configure(scrollregion=right_canvas.bbox("all")))
        right_canvas.bind("<Configure>", lambda e: right_canvas.itemconfigure(right_item, width=e.width))
        ttk.Label(right, text="所选流星", style="Section.TLabel").pack(anchor="w", pady=(0, 7))
        self.track_name = ttk.Label(right, text="未选择", wraplength=225)
        self.track_name.pack(anchor="w")
        self.track_state = ttk.Label(right, text="", wraplength=225)
        self.track_state.pack(anchor="w", pady=(4, 12))
        ttk.Checkbutton(right, text="启用此流星", variable=self.enabled,
                        command=self._apply_controls).pack(anchor="w")
        ttk.Button(right, text="已核对目标可见", command=self._confirm_visible).pack(fill="x", pady=(4, 3))
        for label, variable in (("蒙版宽度 / 目标像素", self.width),
                                ("羽化 / 目标像素", self.feather),
                                ("流星曝光 / EV", self.exposure),
                                ("去星强度 / %", self.star_removal)):
            ttk.Label(right, text=label).pack(anchor="w", pady=(9, 1))
            entry = ttk.Entry(right, textvariable=variable)
            entry.pack(fill="x")
            entry.bind("<Return>", lambda _e: self._apply_controls())
            entry.bind("<FocusOut>", lambda _e: self._apply_controls())
        ttk.Label(right, text="目标端点 X1, Y1, X2, Y2").pack(anchor="w", pady=(12, 2))
        for variable in self.xy_vars:
            entry = ttk.Entry(right, textvariable=variable)
            entry.pack(fill="x", pady=1)
            entry.bind("<Return>", lambda _e: self._apply_controls())
        ttk.Button(right, text="应用单颗调整", command=self._apply_controls).pack(fill="x", pady=7)
        ttk.Label(right, text="投影待处理条目保留在项目中；底图原像素、ICC 与 alpha 在导出时逐条带保留。",
                  wraplength=225).pack(anchor="w", pady=12)
        ttk.Label(self, textvariable=self.status, relief="sunken", anchor="w",
                  padding=(7, 3)).pack(fill="x")

    def _choose_csv(self):
        chosen = filedialog.askopenfilename(parent=self, filetypes=[("CSV", "*.csv")])
        if chosen:
            self.csv_path.set(chosen)
            self._load_rows()

    def _choose_base(self):
        chosen = filedialog.askopenfilename(parent=self, filetypes=[("TIFF", "*.tif *.tiff")])
        if chosen:
            self.base_path.set(chosen)
            self.pts_path.set("")
            self.base_preview = None
            self.preview_layers.clear()
            self.detail_center = None
            self.detail_base = None
            self._load_base_preview()

    def _choose_pts(self):
        chosen = filedialog.askopenfilename(parent=self, filetypes=[("PTGui", "*.pts")])
        if chosen:
            self.pts_path.set(chosen)
            self.base_path.set("")
            self.base_preview = None

    def _choose_output(self):
        chosen = filedialog.askdirectory(parent=self)
        if chosen:
            self.output_path.set(chosen)

    def _load_rows(self):
        try:
            if not self.csv_path.get():
                raise ValueError("请先选择已选真流星 CSV")
            with Path(self.csv_path.get()).open("r", encoding="utf-8-sig", newline="") as stream:
                nights = sorted({row.get("夜晚", "") for row in csv.DictReader(stream)
                                 if row.get("夜晚") and row.get("判断") == "meteor"})
            self.night_box.configure(values=nights)
            if self.night.get() not in nights:
                self.rows = []
                self._show_rows()
                self.status.set("请选择该 CSV 实际记录中的夜晚，再读取已确认轨迹")
                return
            self.rows = selection_rows(self.csv_path.get(), self.night.get(), check_duplicates=False)
            groups = sorted({row["group"] for row in self.rows})
            self.group_box.configure(values=["全部组", *groups])
            self.group.set("全部组")
            self._show_rows()
            self.status.set(f"已读取 {len(self.rows)} 条该夜已确认轨迹；只导入选中行")
        except Exception as exc:
            self._error(exc)

    def _show_rows(self):
        self.listbox.delete(0, "end")
        selected_group = self.group.get()
        self.visible_rows = [row for row in self.rows
                             if selected_group == "全部组" or row["group"] == selected_group]
        for row in self.visible_rows:
            self.listbox.insert("end", f"{row['id']}  ·  {row['group']}")

    def _new_project(self):
        if self.busy:
            self.status.set("当前读取/对齐/导出任务完成后再切换项目")
            return
        try:
            selected = [self.visible_rows[i] for i in self.listbox.curselection()]
            if not selected:
                raise ValueError("请在左侧选择至少一条真实轨迹")
            out = Path(self.output_path.get())
            if not out.is_dir():
                raise ValueError("请先选择独立输出目录")
            path = out / ("银拱项目_" + __import__("datetime").datetime.now().strftime("%Y%m%d_%H%M%S") + ".json")
            night = self.night.get()
            if not self.base_path.get().strip():
                pts = Path(self.pts_path.get())
                if not pts.is_file():
                    raise ValueError("请选择银拱 TIFF，或选择可访问原片的 PTGui PTS 工程")
                def work():
                    from panorama_pts_canvas import generate_base_from_pts
                    canvas = generate_base_from_pts(pts, out / "原生底图")
                    project_path = create_project(canvas["base_path"], selected, path, night)
                    self.ui_queue.put(("new_project", str(project_path)))
                self._run_async(work, "正在从 PTS 原片生成原生 16 位底图…")
                return
            self.project_path = create_project(self.base_path.get(), selected, path, night)
            self.project = load_project(self.project_path)
            self.global_exposure.set(str(self.project.get("global_exposure_ev", 0)))
            self.base_preview = None
            self.preview_layers.clear()
            self.detail_center = None
            self.detail_base = None
            self._show_project()
            self._refresh_star_names()
            self._load_base_preview()
            self.status.set(f"项目已建立：{self.project_path}")
        except Exception as exc:
            self._error(exc)

    def _open_project(self):
        if self.busy:
            self.status.set("当前读取/对齐/导出任务完成后再切换项目")
            return
        chosen = filedialog.askopenfilename(parent=self, filetypes=[("银拱项目", "*.json")])
        if not chosen:
            return
        try:
            self.project_path = Path(chosen)
            self.project = load_project(chosen)
            self.global_exposure.set(str(self.project.get("global_exposure_ev", 0)))
            self.base_path.set(self.project["base_path"])
            self.pts_path.set("")
            self.output_path.set(self.project.get("output_dir") or str(self.project_path.parent))
            self.base_preview = None
            self.preview_layers.clear()
            self.detail_center = None
            self.detail_base = None
            self.night.set(self.project["night"])
            self._show_project()
            self._refresh_star_names()
            self._load_base_preview()
            self.status.set(f"项目已载入：{chosen}")
        except Exception as exc:
            self._error(exc)

    def _show_project(self):
        self.listbox.delete(0, "end")
        self.visible_rows = self.project["tracks"]
        for row in self.visible_rows:
            sign = "●" if row.get("enabled") else "○"
            origin = " · 外调" if row.get("external_source_path") else " · 原 RAW"
            self.listbox.insert("end", f"{sign} {row['id']} · {row.get('status', '')}{origin}")
        self._redraw()

    def _current_track(self):
        if self.project is None or len(self.listbox.curselection()) != 1:
            return None
        return self.visible_rows[self.listbox.curselection()[0]]

    def _select_track(self, _event=None):
        track = self._current_track()
        if track is None:
            return
        self.track_name.configure(text=track["id"])
        source = track.get("external_source_path") or track["source_raw"]
        self.track_state.configure(text=f"{track.get('status', '')} · {track.get('reason', '')}\n来源：{source}")
        self.enabled.set(bool(track.get("enabled", True)))
        self.width.set(str(track.get("mask_width_px", 16)))
        self.feather.set(str(track.get("feather_px", 5)))
        self.exposure.set(str(track.get("exposure_ev", 0)))
        self.star_removal.set(str(track.get("star_removal", 0)))
        points = track.get("target_endpoints_xy") or [["", ""], ["", ""]]
        for variable, value in zip(self.xy_vars, [*points[0], *points[1]]):
            variable.set(str(value))

    def _apply_controls(self):
        track = self._current_track()
        if track is None:
            return
        try:
            width, feather, exposure, star_removal = (float(self.width.get()), float(self.feather.get()),
                                                       float(self.exposure.get()), float(self.star_removal.get()))
            if not 0.5 <= width <= 1000 or not 0 <= feather <= 1000 or not -8 <= exposure <= 8 or not 0 <= star_removal <= 100:
                raise ValueError("宽度、羽化、曝光或去星强度超出可用范围")
            if self.enabled.get() and track.get("status") != "verified":
                raise ValueError("请先核对目标天空/地景可见性，再启用此流星")
            track.update(enabled=bool(self.enabled.get()), mask_width_px=width,
                         feather_px=feather, exposure_ev=exposure, star_removal=star_removal)
            if all(v.get().strip() for v in self.xy_vars):
                values = [float(v.get()) for v in self.xy_vars]
                track["target_endpoints_xy"] = [values[:2], values[2:]]
            self._save(quiet=True)
            self.preview_layers.pop(track["id"], None)
            selected = self.listbox.curselection()[0]
            self._show_project()
            self.listbox.selection_set(selected)
            self._redraw()
        except Exception as exc:
            self._error(exc)

    def _confirm_visible(self):
        track = self._current_track()
        if track is None:
            return
        if track.get("geometry_status", track.get("status")) != "verified":
            self._error(ValueError("该流星尚未通过真实星点几何核验"))
            return
        track.update(status="verified", visibility_status="explicit_review",
                     visibility_source="explicit_review", enabled=True,
                     reason="已在目标底图核对可见")
        self.enabled.set(True)
        self._save(quiet=True)
        self._select_track()
        self._redraw()
        self.status.set(f"已核对并启用 {track['id']}")

    def _save(self, quiet=False):
        if self.project is None or self.project_path is None:
            return
        save_project(self.project, self.project_path)
        if not quiet:
            self.status.set(f"项目已保存：{self.project_path}")

    def _apply_global_exposure(self):
        if self.project is None:
            return
        try:
            value = float(self.global_exposure.get())
            if not np.isfinite(value) or not -8 <= value <= 8:
                raise ValueError("全部流星曝光必须在 -8 到 +8 EV")
            self.project["global_exposure_ev"] = value
            self.preview_layers.clear()
            self._save(quiet=True)
            self._redraw()
            self.status.set(f"全部流星曝光设为 {value:+.2f} EV；每颗独立差异继续叠加")
        except Exception as exc:
            self._error(exc)

    def _guide_star_pairs(self):
        if self.project is None or self.base_preview is None:
            self._error(ValueError("请先建立项目并等待底图预览载入"))
            return
        selected = [self.visible_rows[i] for i in self.listbox.curselection()]
        if not selected or len({item["source_raw"] for item in selected}) != 1:
            self._error(ValueError("请先选中同一张原 RAW 的流星轨迹"))
            return
        source = selected[0]["source_raw"]
        base = Path(self.project["base_path"])
        cache = self.project_path.parent / "star_pair_guidance"
        key = hashlib.sha256((str(base.resolve())+str(base.stat().st_mtime_ns)).encode()).hexdigest()[:12]
        proxy = cache / f"base_{key}_8000.jpg"
        def work():
            from panorama_alignment import make_panorama_proxy
            if not proxy.is_file():
                make_panorama_proxy(base, proxy, width=8000)
            self.ui_queue.put(("guide_proxy", (source, str(proxy))))
        self._run_async(work, "正在后台生成 8K 宽底图星点视图…")

    def _open_guide_dialog(self):
        if self.pending_guide is None or self.busy:
            return
        source, proxy = self.pending_guide
        self.pending_guide = None
        from panorama_star_pair_dialog import select_star_pairs
        pixels = cv2.imdecode(np.fromfile(proxy, np.uint8), cv2.IMREAD_COLOR)
        if pixels is None:
            self._error(ValueError("无法读取 8K 底图星点视图"))
            return
        pixels = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
        base_h, base_w = self.project["base_shape"][:2]
        pairs = select_star_pairs(self, source, pixels, (base_w, base_h))
        if pairs:
            self._align_selected(star_pairs_by_source={source: pairs})

    def _align_selected(self, star_pairs_by_source=None):
        if self.project is None:
            self._error(ValueError("请先建立项目"))
            return
        pts = Path(self.pts_path.get())
        selected = [self.visible_rows[i] for i in self.listbox.curselection()]
        if not selected:
            selected = [item for item in self.project["tracks"] if item["status"] == "awaiting_alignment"]
        if not selected:
            self._error(ValueError("没有待对齐轨迹"))
            return
        def work():
            by_source = {}
            for track in selected:
                by_source.setdefault(track["source_raw"], []).append(track)
            for source, tracks in by_source.items():
                if pts.is_file() and not (star_pairs_by_source or {}).get(source):
                    from panorama_alignment import solve_panorama_alignment
                    result = solve_panorama_alignment(
                        self.project["base_path"], str(pts), source,
                        [{"id": t["id"], "endpoints_xy": t["source_endpoints_xy"]} for t in tracks],
                        str(self.project_path.parent / "alignment"),
                        anchors=self.project.get("anchors", []))
                else:
                    from panorama_relative_alignment import solve_relative_alignment
                    result = solve_relative_alignment(
                        self.project["base_path"], source,
                        [{"id": t["id"], "raw_endpoints_xy": t["source_endpoints_xy"]}
                         for t in tracks], str(self.project_path.parent / "alignment"),
                        star_pairs=(star_pairs_by_source or {}).get(source))
                if isinstance(result, (str, Path)):
                    result = json.loads(Path(result).read_text(encoding="utf-8"))
                self.ui_queue.put(("alignment", result))
        self._run_async(work, "正在用原 RAW 和 PTGui 底图重新解算星点…")

    def _export_ps_layers(self):
        if self.project is None or self.project_path is None:
            self._error(ValueError("请先建立或打开银拱项目"))
            return
        output = Path(self.output_path.get())
        if not output.is_dir():
            self._error(ValueError("请选择独立输出目录"))
            return
        self._save(quiet=True)
        def work():
            from panorama_ps_layers import cli_export_ps_layers
            result = cli_export_ps_layers({"project_path": str(self.project_path),
                                           "output_dir": str(output), "export_psb": True})
            self.ui_queue.put(("ps_layers", result))
        self._run_async(work, "正在导出 Photoshop 分层工程…")

    def _export(self):
        if self.project is None or self.project_path is None:
            self._error(ValueError("请先建立或打开银拱项目"))
            return
        output = Path(self.output_path.get())
        if not output.is_dir():
            self._error(ValueError("请选择独立输出目录"))
            return
        self._save(quiet=True)
        layer = self.export_meteor_layer.get()
        self._run_async(lambda: self.ui_queue.put(("export", export_project(self.project_path, output, layer))),
                        "正在逐条带合成 16 位 TIFF…")

    def _replace_sources(self):
        if self.project is None or self.project_path is None:
            self._error(ValueError("请先建立或打开项目"))
            return
        if not Path(self.output_path.get()).is_dir():
            self._error(ValueError("请先选择独立输出目录"))
            return
        folder = filedialog.askdirectory(parent=self, title="选择同主名外调 16 位 TIFF 文件夹")
        if not folder:
            return
        selected = [self.visible_rows[i]["id"] for i in self.listbox.curselection()] or None
        self._save(quiet=True)
        def work():
            from panorama_replacement import replace_sources
            result = replace_sources(str(self.project_path), folder,
                                     str(Path(self.output_path.get()) / "来源项目副本"),
                                     track_ids=selected, declared_color_space=self.external_color.get())
            self.ui_queue.put(("replacement", result))
        self._run_async(work, "正在核对外调素材并重投影预览 ROI…")

    def _restore_sources(self):
        if self.project is None or self.project_path is None:
            return
        if not Path(self.output_path.get()).is_dir():
            self._error(ValueError("请先选择独立输出目录"))
            return
        selected = [self.visible_rows[i]["id"] for i in self.listbox.curselection()] or None
        self._save(quiet=True)
        def work():
            from panorama_replacement import restore_sources
            result = restore_sources(str(self.project_path),
                                     str(Path(self.output_path.get()) / "来源项目副本"), track_ids=selected)
            self.ui_queue.put(("replacement", result))
        self._run_async(work, "正在恢复原 RAW 来源并重投影预览 ROI…")

    def _run_async(self, work, message):
        if self.busy:
            return
        self.busy = True
        self.status.set(message)
        def run():
            try:
                work()
            except Exception as exc:
                self.ui_queue.put(("error", str(exc)))
            finally:
                self.ui_queue.put(("done", None))
        threading.Thread(target=run, daemon=True).start()

    def _load_base_preview(self):
        base = Path(self.base_path.get())
        if not base.is_file() or self.busy:
            return
        def work():
            with tifffile.TiffFile(base) as tif:
                page = tif.pages[0]
                height, width = page.shape[:2]
                scale = min(1600 / width, 1200 / height, 1)
                dw, dh = max(1, round(width * scale)), max(1, round(height * scale))
                preview = np.empty((dh, dw, 3), np.uint8)
            for row, block in iter_base_strips(base):
                count = len(block)
                a, b = round(row*scale), min(dh, round((row+count)*scale))
                if b > a:
                    preview[a:b] = cv2.resize((block[:, :, :3] >> 8).astype(np.uint8),
                                               (dw, b-a), interpolation=cv2.INTER_AREA)
            self.ui_queue.put(("base", preview))
        self._run_async(work, "正在分块读取银拱预览…")

    def _redraw(self):
        if self.base_preview is None:
            return
        detailed = self.detail_center is not None
        base_h, base_w = (self.project["base_shape"][:2] if self.project else
                          self._base_dimensions())
        if detailed:
            box = self._wanted_detail_box(base_w, base_h)
            if self.detail_box != box or self.detail_base is None:
                if self.detail_loading_box != box and not self.busy:
                    self.detail_loading_box = box
                    self._run_async(lambda: self.ui_queue.put(("detail", (box, read_base_roi(self.base_path.get(), box)))),
                                    "正在读取原始像素 1:1 视口…")
                return
            detail_pixels = self.detail_base.copy()
            image = np.right_shift(detail_pixels[:, :, :3], 8).astype(np.uint8)
            x_origin, y_origin = box[:2]
            sx = sy = 1.0
        else:
            image = self.base_preview.copy()
            sx, sy = image.shape[1] / base_w, image.shape[0] / base_h
            x_origin = y_origin = 0
        mode = self.preview_mode.get()
        if self.project is not None and mode == "blend":
            for track in self.project["tracks"]:
                if not track.get("enabled") or track.get("status") != "verified":
                    continue
                try:
                    if detailed:
                        track_box = _track_box(track, self.project["base_shape"])
                        if track_box is None or (track_box[2] <= box[0] or track_box[0] >= box[2]
                                                 or track_box[3] <= box[1] or track_box[1] >= box[3]):
                            continue
                        prepared = _prepare_track(track, self.project["base_shape"],
                                                  self.project.get("global_exposure_ev", 0))
                        if prepared is None:
                            continue
                        (x0, y0, x1, y1), signal, _weight = prepared
                        ax, ay, bx, by = max(x0, box[0]), max(y0, box[1]), min(x1, box[2]), min(y1, box[3])
                        if bx <= ax or by <= ay:
                            continue
                        delta = signal[ay-y0:by-y0, ax-x0:bx-x0]
                        ry = slice(ay-box[1], by-box[1])
                        rx = slice(ax-box[0], bx-box[0])
                        if detail_pixels.shape[2] == 4:
                            transparent = self.detail_base[ry, rx, 3] == 0
                            if transparent.any():
                                delta = delta.copy()
                                delta[transparent] = 0
                        _blend_roi(detail_pixels[ry, rx, :3], delta,
                                   track.get("blend_mode", "screen"))
                    else:
                        cache_key = (track["id"], track.get("mask_width_px"), track.get("feather_px"),
                                     track.get("exposure_ev"), self.project.get("global_exposure_ev", 0),
                                     str(track.get("target_endpoints_xy")))
                        cached = self.preview_layers.get(track["id"])
                        if cached is None or cached[0] != cache_key:
                            prepared = _prepare_track(track, self.project["base_shape"],
                                                      self.project.get("global_exposure_ev", 0))
                            if prepared is None:
                                continue
                            (x0, y0, x1, y1), signal, _weight = prepared
                            ax, ay, bx, by = round(x0*sx), round(y0*sy), round(x1*sx), round(y1*sy)
                            if bx <= ax or by <= ay:
                                continue
                            delta = cv2.resize(signal / 257, (bx-ax, by-ay), interpolation=cv2.INTER_AREA)
                            self.preview_layers[track["id"]] = (cache_key, (ax, ay, bx, by), delta)
                            cached = self.preview_layers[track["id"]]
                        _, (ax, ay, bx, by), delta = cached
                        target = image[ay:by, ax:bx].astype(np.float32)
                        if track.get("blend_mode", "screen") == "add":
                            image[ay:by, ax:bx] = np.clip(target + delta, 0, 255).astype(np.uint8)
                        else:
                            image[ay:by, ax:bx] = np.clip(
                                target + delta * (1-target/255), 0, 255).astype(np.uint8)
                except Exception as exc:
                    if track["id"] not in self.preview_errors:
                        self.preview_errors.add(track["id"])
                        self.status.set(f"{track['id']} 融合预览失败：{exc}")
            if detailed:
                image = np.right_shift(detail_pixels[:, :, :3], 8).astype(np.uint8)
        if self.project is not None and mode == "source":
            for track in self.project["tracks"]:
                points = track.get("target_endpoints_xy")
                if not points:
                    continue
                p0, p1 = [tuple(round((v-o)*f) for v, o, f in zip(point, (x_origin, y_origin), (sx, sy))) for point in points]
                color = ((95, 210, 110) if track.get("enabled") and track.get("status") == "verified"
                         else (140, 140, 140) if not track.get("enabled") else (245, 165, 80))
                cv2.line(image, p0, p1, color, 2, cv2.LINE_AA)
                cv2.putText(image, track["id"][-15:], p0, cv2.FONT_HERSHEY_SIMPLEX,
                            .45, color, 1, cv2.LINE_AA)
            for anchor in self.project.get("anchors", []):
                px = round((anchor["x"]-x_origin)*sx)
                py = round((anchor["y"]-y_origin)*sy)
                cv2.circle(image, (px, py), 7, (255, 210, 90), 2, cv2.LINE_AA)
                cv2.putText(image, anchor["name"], (px+9, py-5),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 210, 90), 1, cv2.LINE_AA)
        cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        ratio = min(cw/image.shape[1], ch/image.shape[0], 1)
        if ratio < 1:
            image = cv2.resize(image, (max(1, round(image.shape[1]*ratio)),
                                       max(1, round(image.shape[0]*ratio))), interpolation=cv2.INTER_AREA)
        self.photo_image = ImageTk.PhotoImage(Image.fromarray(image))
        self.display_geometry = ((cw-image.shape[1])/2, (ch-image.shape[0])/2,
                                 sx*ratio, sy*ratio, x_origin, y_origin,
                                 image.shape[1], image.shape[0])
        self.canvas.delete("all")
        self.canvas.create_image(cw//2, ch//2, image=self.photo_image, anchor="center")

    def _fit_view(self):
        self.detail_center = None
        self.detail_box = None
        self.detail_base = None
        self._redraw()

    def _actual_view(self):
        if self.project is None and not Path(self.base_path.get()).is_file():
            return
        track = self._current_track()
        if track and track.get("target_endpoints_xy"):
            points = track["target_endpoints_xy"]
            self.detail_center = [(points[0][0]+points[-1][0])/2, (points[0][1]+points[-1][1])/2]
        else:
            h, w = self.project["base_shape"][:2] if self.project else self._base_dimensions()
            self.detail_center = [w/2, h/2]
        self._redraw()

    def _wanted_detail_box(self, width, height):
        cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        w, h = min(width, cw), min(height, ch)
        x = max(0, min(width-w, round(self.detail_center[0] - w/2)))
        y = max(0, min(height-h, round(self.detail_center[1] - h/2)))
        return (x, y, x+w, y+h)

    def _pan_start(self, event):
        if self.anchor_mode:
            self._add_anchor_at(event.x, event.y)
            return
        if self.detail_center is not None:
            self.drag_start = (event.x, event.y, tuple(self.detail_center))

    def _pan_end(self, event):
        if self.anchor_mode:
            return
        if self.drag_start is None:
            return
        x, y, center = self.drag_start
        self.drag_start = None
        if abs(x-event.x) + abs(y-event.y) >= 3:
            self.detail_center = [center[0]+x-event.x, center[1]+y-event.y]
            self._redraw()

    def _refresh_star_names(self):
        try:
            from panorama_alignment import list_reference_stars
            stars = list_reference_stars()
            self.star_box.configure(values=[item["name"] for item in stars])
        except (ImportError, FileNotFoundError, AttributeError) as exc:
            self.status.set(f"亮星表暂不可用：{exc}")

    def _toggle_anchor_mode(self):
        self.anchor_mode = not self.anchor_mode
        if self.anchor_mode:
            self.preview_mode.set("source")
            self.status.set("选择亮星名后单击底图上的对应恒星；坐标写入当前项目")
        else:
            self.status.set("已退出锚星点选")
        self._redraw()

    def _add_anchor_at(self, px, py):
        if self.project is None or self.display_geometry is None:
            return
        try:
            from panorama_alignment import lookup_star
            star = lookup_star(self.star_name.get())
            if not star:
                raise ValueError("请先选择星表中的亮星名")
            left, top, sx, sy, x0, y0, dw, dh = self.display_geometry
            if not (left <= px < left+dw and top <= py < top+dh):
                return
            x = (px-left)/sx + x0
            y = (py-top)/sy + y0
            if not (0 <= x < self.project["base_shape"][1] and
                    0 <= y < self.project["base_shape"][0]):
                return
            anchors = self.project.setdefault("anchors", [])
            anchors[:] = [item for item in anchors if item["name"] != star["name"]]
            anchors.append({"name": star["name"], "ra_deg": float(star["ra_deg"]),
                            "dec_deg": float(star["dec_deg"]), "x": x, "y": y})
            self._save(quiet=True)
            self._redraw()
            self.status.set(f"已记录 {star['name']}：底图原像素 ({x:.1f}, {y:.1f})；当前 {len(anchors)} 个锚星")
        except Exception as exc:
            self._error(exc)

    def _remove_anchor(self):
        if self.project is None:
            return
        name = self.star_name.get()
        anchors = self.project.setdefault("anchors", [])
        anchors[:] = [item for item in anchors if item["name"] != name]
        self._save(quiet=True)
        self._redraw()
        self.status.set(f"已移除 {name} 锚星")

    def _base_dimensions(self):
        with tifffile.TiffFile(self.base_path.get()) as tif:
            return tif.pages[0].shape[:2]

    def _poll_queue(self):
        try:
            while True:
                kind, value = self.ui_queue.get_nowait()
                if kind == "done":
                    self.busy = False
                    if self.detail_center is not None:
                        self._redraw()
                    if self.pending_guide is not None:
                        self.after(10, self._open_guide_dialog)
                elif kind == "guide_proxy":
                    self.pending_guide = value
                elif kind == "base":
                    self.base_preview = value
                    self._redraw()
                    self.status.set("银拱预览已载入")
                elif kind == "detail":
                    self.detail_box, self.detail_base = value
                    self.detail_loading_box = None
                    self._redraw()
                    self.status.set("原始像素 1:1 视口已载入")
                elif kind == "alignment":
                    count = attach_alignment(self.project, value)
                    self._save(quiet=True)
                    self._show_project()
                    self._redraw()
                    self.status.set(f"已接入 {count} 条星点对齐轨迹")
                elif kind == "new_project":
                    self.project_path = Path(value)
                    self.project = load_project(value)
                    self.base_path.set(self.project["base_path"])
                    self.global_exposure.set(str(self.project.get("global_exposure_ev", 0)))
                    self.base_preview = None
                    self.preview_layers.clear()
                    self.detail_center = None
                    self.detail_base = None
                    self._show_project()
                    self._refresh_star_names()
                    self.after(10, self._load_base_preview)
                    self.status.set(f"PTS 原生底图与项目已建立：{value}")
                elif kind == "replacement":
                    if value.get("status") != "complete" or not value.get("project_path"):
                        reasons = [str(item.get("reason")) for item in value.get("items", [])
                                   if item.get("status") != "compatible" and item.get("reason")]
                        self.status.set("外调替换未执行：" + "；".join(reasons[:3])
                                        + f"；报告：{value.get('report_path', '')}")
                        continue
                    self.project_path = Path(value["project_path"])
                    self.project = load_project(self.project_path)
                    self.preview_layers.clear()
                    self._show_project()
                    warnings = [f"{entry.get('id', '流星')} 外调高光裁切"
                                f" {entry.get('original_saturated_percent', 0):.2f}% →"
                                f" {entry.get('replacement_saturated_percent', 0):.2f}%；请以 1:1 检查亮核与尾迹"
                                for item in value.get("items", [])
                                for entry in item.get("tracks", [])
                                if entry.get("highlight_clipping_warning")]
                    self.status.set(("；".join(warnings) + "；" if warnings else "")
                                    + f"素材来源已更新并保存项目副本：{self.project_path}")
                elif kind == "export":
                    layer_note = (f"；黑底流星层：{value['meteor_layer_tiff']}"
                                  if value.get("meteor_layer_tiff") else "")
                    self.status.set(f"16 位 TIFF 已导出：{value['output_tiff']}{layer_note}")
                elif kind == "ps_layers":
                    self.status.set(f"Photoshop 图层已导出：{value.get('psb_path') or value['manifest_path']}")
                elif kind == "error":
                    self._error(ValueError(value))
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(80, self._poll_queue)

    def _error(self, exc):
        self.status.set(str(exc))
        messagebox.showerror("银拱合成", str(exc), parent=self)

    def _request_close(self):
        if self.busy:
            self.status.set("当前读取/对齐/导出任务仍在运行，请完成后关闭")
            return
        if self.project is not None:
            self._save(quiet=True)
        self.destroy()
