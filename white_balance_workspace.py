"""White balance workspace with replaceable viewport jobs and 16-bit export."""
import json
import queue
import tkinter as tk
from pathlib import Path
from tkinter import ttk, filedialog
from PIL import Image, ImageTk
from background_tasks import BackgroundTaskScheduler
from error_dialog import show_copyable_error, show_runtime_log, append_runtime_log
from platform_utils import open_folder
from ui_navigation import cancel_widget_timers
from neutral_candidates import suggest_neutral_points
from white_balance import read_source, make_pyramid, render_view, sample_neutral, export_image, export_batch, validate_settings, RAW_SUFFIXES, calibration_for_reference, reset_calibration, load_calibration_preset, save_calibration_preset


class WhiteBalanceWindow(tk.Toplevel):
    def __init__(self, master):
        super().__init__(master)
        self.title("白平衡 · 星野工具箱")
        self.geometry("1180x780")
        self.minsize(850, 600)
        self.scheduler = BackgroundTaskScheduler(max_workers=2)
        self.events = queue.Queue()
        self.source = None
        self.levels = None
        self.result = None
        self.batch_paths: list[Path] = []
        self.busy = False
        self.load_id = self.render_id = self.export_id = 0
        self.preview_after = None
        self.candidate_id = 0
        self.candidates = []
        self.candidate_preview = None
        self.pending_point = self.applied_point = None
        self.preview_original = False
        self.finding_candidates = False
        self.neutral = [1, 1, 1]
        self.zoom, self.center, self.fit_mode = 1., (0., 0.), True
        self.drag = None
        self.photo = None
        self.warmth, self.tint = tk.DoubleVar(value=0), tk.DoubleVar(value=0)
        self.strength = tk.DoubleVar(value=100)
        self.raw_baseline = tk.StringVar(value="相机白平衡")
        self.loaded_baseline = "camera"
        self.keep_settings = tk.BooleanVar(value=False)
        self.equipment = {key: tk.StringVar() for key in ("camera", "modification", "filter", "reference")}
        self.original, self.picker = tk.BooleanVar(value=False), tk.BooleanVar(value=False)
        self.destination = tk.StringVar()
        self.status = tk.StringVar(value="")
        self.info = tk.StringVar(value="")
        self.gain_info = tk.StringVar(value="中性点：未取样")
        body = ttk.Frame(self, padding=(16, 6))
        body.pack(fill="both", expand=True)
        header = ttk.Frame(body)
        header.pack(fill="x", pady=(0, 6))
        ttk.Label(header, text="白平衡", style="Title.TLabel").pack(side="left")
        self.open_button = ttk.Button(header, text="打开照片…", command=self.open_image)
        self.open_button.pack(side="right")
        self.folder_button = ttk.Button(header, text="打开结果", state="disabled", command=self.open_result)
        self.folder_button.pack(side="right", padx=(0, 6))
        self.export_button = ttk.Button(header, text="导出 16 位 TIFF", style="Primary.TButton", command=self.export)
        self.export_button.pack(side="right", padx=(0, 6))
        self.batch_button = ttk.Button(header, text="添加整组素材…", command=self.batch_export)
        self.batch_button.pack(side="right", padx=(0, 6))
        panel = ttk.Frame(body)
        panel.pack(fill="both", expand=True)
        sidebar = ttk.Frame(panel, width=300)
        sidebar.pack(side="right", fill="y", padx=(12, 0))
        sidebar.pack_propagate(False)
        self.inspector_tabs = ttk.Notebook(sidebar)
        self.inspector_tabs.pack(fill="both", expand=True)
        adjustment_tab = ttk.Frame(self.inspector_tabs)
        calibration_tab = ttk.Frame(self.inspector_tabs)
        self.inspector_tabs.add(adjustment_tab, text="调整")
        self.inspector_tabs.add(calibration_tab, text="设备预设")
        def scroll_panel(parent):
            canvas = tk.Canvas(parent, width=275, background="#292929", highlightthickness=0)
            scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
            scrollbar.pack(side="right", fill="y")
            canvas.pack(fill="both", expand=True)
            canvas.configure(yscrollcommand=scrollbar.set)
            content = ttk.Frame(canvas, padding=(10, 10))
            item = canvas.create_window(0, 0, window=content, anchor="nw")
            content.bind("<Configure>", lambda e: canvas.configure(scrollregion=(0, 0, e.width, max(e.height, canvas.winfo_height()))))
            canvas.bind("<Configure>", lambda e: canvas.itemconfigure(item, width=e.width))
            canvas.bind("<MouseWheel>", lambda e: canvas.yview_scroll(-3 if e.delta > 0 else 3, "units"))
            canvas.bind("<Button-4>", lambda e: canvas.yview_scroll(-3, "units"))
            canvas.bind("<Button-5>", lambda e: canvas.yview_scroll(3, "units"))
            parent._inspector_canvas = canvas
            parent._inspector_scrolled_widgets = (canvas,)
            return canvas, content
        self.control_canvas, controls = scroll_panel(adjustment_tab)
        self.calibration_canvas, calibration_controls = scroll_panel(calibration_tab)
        self.cancel_button = ttk.Button(body, text="取消导出", state="disabled", command=self.cancel_export)
        self.cancel_button.pack(side="bottom", anchor="e")
        self.progress = ttk.Progressbar(body, maximum=100)
        self.progress.pack(side="bottom", fill="x", pady=(6, 0), before=panel)
        self.status_label = ttk.Label(body, textvariable=self.status, wraplength=850)
        self.status_label.pack(side="bottom", fill="x", pady=(6, 0), before=panel)
        body.bind("<Configure>", lambda e: self.status_label.configure(wraplength=max(400, e.width-32)))
        output = ttk.Frame(sidebar)
        output.pack(side="bottom", fill="x", pady=(8, 0))
        ttk.Label(output, text="输出到").pack(side="left")
        self.output_entry = ttk.Entry(output, textvariable=self.destination)
        self.output_entry.pack(side="left", fill="x", expand=True, padx=8)
        self.output_button = ttk.Button(output, text="选择…", command=self.choose_output)
        self.output_button.pack(side="right")
        batch_panel = ttk.LabelFrame(sidebar, text="本次整组导出", padding=6)
        batch_panel.pack(side="bottom", fill="x", before=self.inspector_tabs, pady=(4, 0))
        self.batch_summary = tk.StringVar(value="未选择整组素材")
        ttk.Label(batch_panel, textvariable=self.batch_summary, wraplength=270).pack(fill="x")
        batch_list = ttk.Frame(batch_panel)
        self.batch_list_panel = batch_list
        batch_list.pack(fill="x", pady=(3, 0))
        self.batch_tree = ttk.Treeview(batch_list, columns=("name",), show="headings", selectmode="extended", height=3)
        self.batch_tree.heading("name", text="待导出照片")
        self.batch_tree.column("name", width=200, stretch=True)
        self.batch_tree.pack(side="left", fill="x", expand=True)
        batch_scroll = ttk.Scrollbar(batch_list, orient="vertical", command=self.batch_tree.yview)
        batch_scroll.pack(side="right", fill="y")
        self.batch_tree.configure(yscrollcommand=batch_scroll.set)
        batch_actions = ttk.Frame(batch_panel)
        self.batch_actions_panel = batch_actions
        batch_actions.pack(fill="x", pady=(4, 0))
        self.batch_remove_button = ttk.Button(batch_actions, text="移除选中", command=self.remove_batch_selection)
        self.batch_remove_button.pack(side="left")
        self.batch_export_button = ttk.Button(batch_actions, text="导出整组 TIFF", command=self.export_batch_selection)
        self.batch_export_button.pack(side="right")
        ttk.Label(controls, text="相对调整", style="Section.TLabel").pack(anchor="w", pady=(0, 8))
        self.sliders = []
        for title, var, lower, colors in (("色温", self.warmth, -100, ("#4c88e8", "#c6c6c6", "#edb94f")), ("色调", self.tint, -100, ("#59ba82", "#c6c6c6", "#cc78c9")), ("校准强度", self.strength, 0, ("#555555", "#dddddd"))):
            from workspace_layout import parameter_slider
            scale = parameter_slider(controls, title, var, lower, 100, colors=colors)
            self.sliders.append(scale)
            var.trace_add("write", lambda *_: self.schedule_render())
        self.reset_button = ttk.Button(controls, text="↺ 重置", command=self.reset)
        self.reset_button.pack(fill="x", pady=(8, 12))
        ttk.Separator(controls).pack(fill="x")
        ttk.Label(controls, text="中性参考", style="Section.TLabel").pack(anchor="w", pady=(12, 6))
        reference_tools = ttk.Frame(controls)
        reference_tools.pack(fill="x")
        self.pick_button = ttk.Checkbutton(reference_tools, text="取样", style="Toolbutton",
                                           variable=self.picker, command=self.pick_mode)
        self.pick_button.pack(side="left", fill="x", expand=True)
        self.suggest_button = ttk.Button(reference_tools, text="✦ 推荐", command=self.suggest_points)
        self.suggest_button.pack(side="left", fill="x", expand=True, padx=(6, 0))
        self.preview_actions = ttk.Frame(controls)
        self.preview_label = ttk.Label(self.preview_actions, text="参考点预览", style="Section.TLabel")
        self.preview_label.pack(anchor="w", pady=(8, 4))
        actions = ttk.Frame(self.preview_actions)
        actions.pack(fill="x")
        self.confirm_point_button = ttk.Button(actions, text="✓ 应用", style="Primary.TButton", command=self.confirm_point)
        self.confirm_point_button.pack(side="left", fill="x", expand=True)
        self.cancel_point_button = ttk.Button(actions, text="× 取消", command=self.cancel_point)
        self.cancel_point_button.pack(side="left", fill="x", expand=True, padx=(6, 0))
        controls = calibration_controls
        ttk.Label(controls, text="改机与滤镜校准", style="Section.TLabel").pack(anchor="w")
        self.equipment_widgets = []
        for key, title in (("camera", "机身"), ("modification", "改机方式"), ("filter", "滤镜 / 光学组合"), ("reference", "参考光源 / 拍摄条件")):
            ttk.Label(controls, text=title).pack(anchor="w", pady=(5, 0))
            if key == "modification":
                entry = ttk.Combobox(controls, textvariable=self.equipment[key], values=("未记录", "Hα 增强", "全光谱", "未改机"), state="readonly")
            else:
                entry = ttk.Entry(controls, textvariable=self.equipment[key], validate="key",
                                  validatecommand=(self.register(lambda value: len(value) <= 300), "%P"))
            entry.pack(fill="x")
            self.equipment_widgets.append(entry)
        ttk.Label(controls, text="RAW 解码基准", style="Muted.TLabel").pack(anchor="w", pady=(8, 0))
        self.baseline_combo = ttk.Combobox(controls, textvariable=self.raw_baseline, values=("相机白平衡", "固定日光（同组）"), state="readonly")
        self.baseline_combo.pack(fill="x")
        self.baseline_combo.bind("<<ComboboxSelected>>", self.baseline_changed)
        self.keep_button = ttk.Checkbutton(controls, text="下一张沿用当前校准", variable=self.keep_settings)
        self.keep_button.pack(anchor="w", pady=8)
        self.save_button = ttk.Button(controls, text="保存校准预设…", command=self.save_settings)
        self.save_button.pack(fill="x", pady=5)
        self.load_button = ttk.Button(controls, text="载入校准预设…", command=self.load_settings)
        self.load_button.pack(fill="x", pady=5)
        ttk.Separator(sidebar).pack(side="bottom", fill="x", before=self.inspector_tabs)
        output.pack_configure(pady=8)
        self.output_entry.pack_configure(padx=5)
        def bind_wheel(widget, canvas):
            if not isinstance(widget, (ttk.Scale, ttk.Combobox, ttk.Entry)):
                for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                    widget.bind(event, lambda e, c=canvas: (c.yview_scroll(-3 if getattr(e, 'num', 0)==4 or getattr(e, 'delta', 0)>0 else 3, "units"), "break")[-1])
            for child in widget.winfo_children():
                bind_wheel(child, canvas)
        bind_wheel(adjustment_tab, self.control_canvas)
        bind_wheel(calibration_tab, self.calibration_canvas)
        viewer = ttk.Frame(panel)
        viewer.pack(fill="both", expand=True)
        tools = ttk.Frame(viewer)
        tools.pack(fill="x", pady=(0, 6))
        self.fit_button = ttk.Button(tools, text="适合窗口", command=self.fit)
        self.fit_button.pack(side="left")
        self.actual_button = ttk.Button(tools, text="1:1", command=self.actual)
        self.actual_button.pack(side="left", padx=5)
        self.compare_button = ttk.Checkbutton(tools, text="查看原图", variable=self.original, command=self.schedule_render)
        self.compare_button.pack(side="left", padx=5)
        ttk.Label(viewer, textvariable=self.info, style="Muted.TLabel").pack(side="bottom", anchor="w", pady=(4, 0))
        self.canvas = tk.Canvas(viewer, background="#181818", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.image_item = self.canvas.create_image(0, 0, anchor="nw")
        self._build_empty_action()
        self.canvas.bind("<Configure>", self.resize)
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.pan)
        self.canvas.bind("<ButtonRelease-1>", lambda _: setattr(self, "drag", None))
        self.canvas.bind("<MouseWheel>", lambda e: self.wheel(e, 1 if e.delta > 0 else -1))
        self.canvas.bind("<Button-4>", lambda e: self.wheel(e, 1))
        self.canvas.bind("<Button-5>", lambda e: self.wheel(e, -1))
        self.destination.trace_add("write", lambda *_: self.controls())
        self.destination.trace_add("write", lambda *_: self._update_batch_summary())
        self.raw_baseline.trace_add("write", lambda *_: self._update_batch_summary())
        self.protocol("WM_DELETE_WINDOW", self._request_close)
        self.controls()
        self._update_batch_summary()
        self.bind('<Escape>', self.cancel_reference)
        from action_icons import iconize_actions
        iconize_actions(self)
        self.after(60, self.poll)

    def _build_empty_action(self):
        self.empty_button = ttk.Button(self.canvas, text="打开一张照片", command=self.open_image,
                                       style="Quiet.TButton", cursor="hand2")
        self.empty_item = self.canvas.create_window(0, 0, window=self.empty_button, anchor="center")

    def settings(self):
        return validate_settings(dict(warmth=self.warmth.get(), tint=self.tint.get(), neutral=self.neutral,
            neutral_strength=self.strength.get(), raw_baseline="daylight" if self.raw_baseline.get().startswith("固定") else "camera",
            equipment={key: value.get() for key, value in self.equipment.items()}))

    def controls(self):
        editable = self.levels is not None and not self.busy
        pending = self.candidate_preview is not None
        for widget in (*self.sliders, self.pick_button, self.reset_button, self.save_button, self.load_button):
            widget.configure(state="normal" if editable else "disabled")
        for widget in (self.open_button, self.empty_button, self.output_entry, self.output_button):
            widget.configure(state="disabled" if self.busy else "normal")
        self.export_button.configure(state="normal" if editable and not pending else "disabled")
        self.batch_button.configure(state="normal" if editable and not pending else "disabled")
        self.batch_remove_button.configure(state="normal" if self.batch_paths and not self.busy else "disabled")
        self.batch_export_button.configure(state="normal" if editable and not pending and self.batch_paths else "disabled")
        reason="请先打开照片" if self.levels is None else "正在处理" if self.busy else "请应用或取消参考点预览" if pending else ""
        self.export_button._disabled_reason=self.batch_button._disabled_reason=reason
        self.batch_export_button._disabled_reason = reason or ("请先添加整组素材" if not self.batch_paths else "")
        self.suggest_button.configure(state="normal" if editable and not self.finding_candidates else "disabled")
        for widget in (self.confirm_point_button, self.cancel_point_button):
            widget.configure(state="normal" if editable and pending else "disabled")
        if pending:
            self.preview_actions.pack(fill="x", pady=(4, 0))
        else:
            self.preview_actions.pack_forget()
        if pending:
            for widget in (*self.sliders, self.pick_button, self.save_button, self.load_button, self.baseline_combo):
                widget.configure(state="disabled")
        self.keep_button.configure(state="disabled" if self.busy else "normal")
        self.baseline_combo.configure(state="disabled" if self.busy else "readonly")
        for widget in self.equipment_widgets:
            widget.configure(state="disabled" if self.busy else "readonly" if isinstance(widget, ttk.Combobox) else "normal")
        if pending:
            self.baseline_combo.configure(state="disabled")

    def open_image(self):
        if self.busy:
            return
        path = filedialog.askopenfilename(parent=self, title="选择白平衡素材", filetypes=[("照片", "*.tif *.tiff *.png *.jpg *.jpeg *.arw *.nef *.nrw *.cr2 *.cr3 *.crw *.dng *.raf *.orf *.rw2")])
        if not path or self.busy:
            return
        data = self.settings()
        if not self.keep_settings.get():
            data = reset_calibration(data)
        self.load_photo(Path(path), data)

    def load_photo(self, path, data, preserve_view=False):
        data = validate_settings(data)
        self.candidate_id += 1
        self.scheduler.cancel("candidates")
        self.candidates, self.candidate_preview, self.finding_candidates = [], None, False
        self.pending_point = self.applied_point = None
        self.draw_candidates()
        self.schedule_render()
        self.busy = True
        self.controls()
        self.status.set("正在读取照片…")
        self.load_id += 1
        identity, events = self.load_id, self.events
        path = Path(path)
        def work(token):
            pixels = read_source(path, data["raw_baseline"], reuse_decode=True)
            token.raise_if_cancelled()
            return path, make_pyramid(pixels, token), data, preserve_view
        self.scheduler.submit("load", work,
            on_result=lambda result: events.put(("loaded", identity, result)),
            on_error=lambda exc, detail: events.put(("load_error", identity, (str(exc), detail))))

    def baseline_changed(self, event=None):
        if self.busy:
            return
        data = self.settings()
        # An old gray-card gain is not valid on a different decode baseline.
        data = reset_calibration(data)
        if self.source and self.source.suffix.lower() in RAW_SUFFIXES:
            self.load_photo(self.source, data, preserve_view=True)
        else:
            self.apply_settings(data)
            self.loaded_baseline = data["raw_baseline"]
        self.status.set("RAW 基准已更改；请在相同基准下重新取灰卡或载入匹配预设")

    def apply_settings(self, settings):
        self.candidate_preview = None
        self.pending_point = self.applied_point = None
        self.draw_candidates()
        data = validate_settings(settings)
        self.neutral = data["neutral"]
        self.warmth.set(data["warmth"])
        self.tint.set(data["tint"])
        self.strength.set(data["neutral_strength"])
        self.raw_baseline.set("固定日光（同组）" if data["raw_baseline"] == "daylight" else "相机白平衡")
        for key, variable in self.equipment.items():
            variable.set(data["equipment"][key])
        self.gain_info.set("中性点 RGB：" + " / ".join(f"{v:.3f}" for v in self.neutral))
        self.schedule_render()
        self.controls()

    def suggest_points(self):
        if self.busy or not self.levels or self.finding_candidates:
            return
        self.cancel_point()
        self.picker.set(False)
        self.pick_mode()
        self.candidates = []
        self.draw_candidates()
        self.candidate_id += 1
        identity, events, pixels = self.candidate_id, self.events, self.levels[0]
        self.finding_candidates = True
        self.controls()
        self.status.set("正在推荐参考点…")
        self.scheduler.submit("candidates", lambda token: suggest_neutral_points(pixels, token),
            on_result=lambda result: events.put(("candidates", identity, result)),
            on_error=lambda exc, detail: events.put(("candidates_error", identity, (str(exc), detail))))

    def point_position(self, point):
        return ((point['x']-self.center[0])*self.zoom+self.canvas.winfo_width()/2,
                (point['y']-self.center[1])*self.zoom+self.canvas.winfo_height()/2)

    def draw_candidates(self):
        self.canvas.delete("reference")
        points = list(enumerate(self.candidates))
        if self.candidate_preview == -1 and self.pending_point:
            points.append((-1, self.pending_point))
        elif self.applied_point and self.applied_point not in self.candidates:
            points.append((-1, self.applied_point))
        for index, point in points:
            x, y = self.point_position(point)
            selected = self.candidate_preview == index
            applied = self.candidate_preview is None and point == self.applied_point
            color = "#ffcf70" if selected else "#90dab0" if applied else "#c2d3e5"
            radius = 18 if selected or applied else 12
            tags = ("reference", "reference-selected") if selected else ("reference",)
            self.canvas.create_oval(x-radius, y-radius, x+radius, y+radius,
                                    outline=color, width=3 if selected else 2, tags=tags)
            if selected:
                self.canvas.create_oval(x-22, y-22, x+22, y+22, outline="#181818", width=2, tags=tags)
            self.canvas.create_rectangle(x+10, y-32, x+36, y-10, fill=color, outline="#181818", tags=tags)
            self.canvas.create_text(x+23, y-21, text="✓" if applied else str(index+1) if index >= 0 else "+",
                                    fill="#181818", font="TkDefaultFont", tags=tags)

    def preview_point(self, point, index):
        if self.candidate_preview is None:
            self.preview_original = self.original.get()
        self.candidate_preview, self.pending_point = index, point
        self.original.set(False)
        self.picker.set(False)
        self.drag = None
        self.pick_mode()
        self.preview_label.configure(text=f"参考点 {index+1} · 预览" if index >= 0 else "手动取样 · 预览")
        self.draw_candidates()
        self.controls()
        self.schedule_render()
        self.status.set("参考点预览")

    def cancel_point(self):
        if self.candidate_preview is None:
            return
        self.candidate_preview = self.pending_point = None
        self.original.set(self.preview_original)
        self.draw_candidates()
        self.controls()
        self.schedule_render()
        self.status.set("已取消预览")

    def cancel_reference(self, event=None):
        if self.candidate_preview is not None:
            self.cancel_point()
            return 'break'
        if self.picker.get():
            self.picker.set(False)
            self.pick_mode()
            self.status.set('')
            return 'break'

    def confirm_point(self):
        if self.pending_point is None or self.busy:
            return
        point = self.pending_point
        self.original.set(False)
        self.apply_settings(calibration_for_reference(self.settings(), point['gains']))
        self.applied_point = point
        self.draw_candidates()
        self.status.set("已应用参考点")

    def reset(self):
        self.apply_settings(reset_calibration(self.settings()))
        self.picker.set(False)
        self.pick_mode()

    def save_settings(self):
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".json", filetypes=[("白平衡设置", "*.json")])
        if path:
            try:
                save_calibration_preset(path, self.settings(), self.source)
            except (OSError, ValueError) as exc:
                show_copyable_error("保存设置", str(exc), parent=self)

    def load_settings(self):
        path = filedialog.askopenfilename(parent=self, filetypes=[("白平衡设置", "*.json")])
        if path:
            try:
                data = load_calibration_preset(path)
                if self.source and self.source.suffix.lower() in RAW_SUFFIXES and data["raw_baseline"] != self.loaded_baseline:
                    self.load_photo(self.source, data, preserve_view=True)
                else:
                    self.apply_settings(data)
                self.keep_settings.set(True)
            except (OSError, ValueError) as exc:
                show_copyable_error("载入设置", str(exc), parent=self)

    def pick_mode(self):
        self.canvas.configure(cursor="crosshair" if self.picker.get() else "")
        if self.picker.get():
            self.status.set("中性点取样")

    def fit(self):
        if self.levels:
            h, w = self.levels[0].shape[:2]
            self.zoom = min(max(1, self.canvas.winfo_width()) / w, max(1, self.canvas.winfo_height()) / h)
            self.center, self.fit_mode = (w / 2, h / 2), True
            self.schedule_render()

    def actual(self):
        self.zoom, self.fit_mode = 1., False
        self.clamp()
        self.schedule_render()

    def clamp(self):
        if self.levels:
            h, w = self.levels[0].shape[:2]
            hx, hy = self.canvas.winfo_width() / (2*self.zoom), self.canvas.winfo_height() / (2*self.zoom)
            self.center = (w/2 if hx >= w/2 else max(hx, min(w-hx, self.center[0])),
                           h/2 if hy >= h/2 else max(hy, min(h-hy, self.center[1])))

    def resize(self, event):
        self.canvas.coords(self.empty_item, event.width/2, event.height/2)
        if self.fit_mode:
            self.fit()
        else:
            self.clamp()
            self.schedule_render()

    def image_position(self, x, y):
        return (self.center[0] + (x-self.canvas.winfo_width()/2) / self.zoom,
                self.center[1] + (y-self.canvas.winfo_height()/2) / self.zoom)

    def press(self, event):
        if not self.levels:
            return
        if not self.busy and not self.picker.get():
            for index, point in enumerate(self.candidates):
                x, y = self.point_position(point)
                if (event.x-x)**2 + (event.y-y)**2 <= 22**2 or (x+10 <= event.x <= x+36 and y-32 <= event.y <= y-10):
                    self.preview_point(point, index)
                    return
        if self.picker.get() and not self.busy:
            x, y = self.image_position(event.x, event.y)
            try:
                if x < 0 or y < 0:
                    raise ValueError("请在照片内取样")
                gains = sample_neutral(self.levels[0], int(x), int(y))
                self.preview_point(dict(x=int(x), y=int(y), gains=gains), -1)
            except ValueError as exc:
                self.status.set(str(exc))
        else:
            self.drag = (event.x, event.y, self.center)

    def pan(self, event):
        if self.drag:
            x, y, center = self.drag
            self.center = (center[0] - (event.x-x)/self.zoom, center[1] - (event.y-y)/self.zoom)
            self.fit_mode = False
            self.clamp()
            self.schedule_render()

    def wheel(self, event, steps):
        if not self.levels:
            return
        anchor = self.image_position(event.x, event.y)
        self.zoom = max(.01, min(8., self.zoom * (1.25 ** steps)))
        self.center = (anchor[0] - (event.x-self.canvas.winfo_width()/2)/self.zoom,
                       anchor[1] - (event.y-self.canvas.winfo_height()/2)/self.zoom)
        self.fit_mode = False
        self.clamp()
        self.schedule_render()

    def schedule_render(self):
        self.render_id += 1
        if self.preview_after is None:
            self.preview_after = self.after(25, self.render)

    def render(self):
        self.preview_after = None
        if not self.levels:
            return
        levels, settings, zoom, center = self.levels, self.settings(), self.zoom, self.center
        if self.candidate_preview is not None:
            settings = calibration_for_reference(settings, self.pending_point['gains'])
        size = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        original, identity, events = self.original.get(), self.render_id, self.events
        from live_preview import submit
        key=(id(levels),zoom,center,size,original,self.candidate_preview)
        submit(self,key,lambda:render_view(levels,settings,zoom,center,size,original),
            lambda result:events.put(("preview",self.render_id,(result,zoom,original))),
            lambda exc:events.put(("preview_error",self.render_id,(str(exc),repr(exc)))))

    def choose_output(self):
        path = filedialog.askdirectory(parent=self)
        if path:
            self.destination.set(path)

    def batch_export(self):
        if self.busy:
            return
        paths = filedialog.askopenfilenames(parent=self, title="选择整组素材 · 使用当前校准，不逐张自动白平衡",
            filetypes=[("照片", "*.tif *.tiff *.png *.jpg *.jpeg *.arw *.nef *.nrw *.cr2 *.cr3 *.crw *.dng *.raf *.orf *.rw2")])
        if paths:
            known = set(self.batch_paths)
            for value in paths:
                path = Path(value)
                if path not in known:
                    self.batch_paths.append(path)
                    known.add(path)
            self._refresh_batch_selection()

    def _refresh_batch_selection(self):
        self.batch_tree.delete(*self.batch_tree.get_children())
        for index, path in enumerate(self.batch_paths):
            self.batch_tree.insert("", "end", iid=str(index), values=(path.name,))
        self._update_batch_summary()
        self.controls()

    def _update_batch_summary(self):
        if not self.batch_paths:
            self.batch_summary.set("未选择整组素材")
            self.batch_list_panel.pack_forget()
            self.batch_actions_panel.pack_forget()
            return
        if not self.batch_list_panel.winfo_manager():
            self.batch_list_panel.pack(fill="x", pady=(3, 0))
            self.batch_actions_panel.pack(fill="x", pady=(4, 0))
        output = self.destination.get().strip() or "导出时选择"
        self.batch_summary.set(f"{len(self.batch_paths)} 张 · {self.raw_baseline.get()} · 输出：{output}")

    def remove_batch_selection(self):
        if self.busy:
            return
        selected = set(self.batch_tree.selection())
        self.batch_paths = [path for index, path in enumerate(self.batch_paths) if str(index) not in selected]
        self._refresh_batch_selection()

    def export_batch_selection(self):
        if self.batch_paths:
            self.export(tuple(self.batch_paths))

    def export(self, batch_paths=None):
        if self.busy or self.candidate_preview is not None or self.source is None:
            return
        if not self.destination.get().strip():
            self.choose_output()
            if not self.destination.get().strip():return
        source, destination, settings = self.source, self.destination.get().strip(), self.settings()
        self.busy = True
        self.controls()
        self.cancel_button.configure(state="normal")
        self.progress.configure(value=0)
        self.status.set("开始导出…")
        self.export_id += 1
        events, identity = self.events, self.export_id
        def work(token):
            completed = False
            try:
                operation, inputs = (export_batch, tuple(batch_paths)) if batch_paths else (export_image, source)
                folder = operation(inputs, destination, settings, token, lambda v, text: events.put(("progress", identity, (v, text))))
                completed = True
                summary = "导出完成"
                if batch_paths:
                    report = json.loads((folder / "batch.json").read_text(encoding="utf-8"))
                    passed = sum(item["status"] == "complete" for item in report["items"])
                    for item in report["items"]:
                        if item["status"] != "complete":
                            append_runtime_log(f"批量改机校准失败：{item['source']}", item.get("error", "未知错误"))
                    summary = f"批量结束 · 成功 {passed} / {len(report['sources'])} · 详情见 batch.json"
                events.put(("exported", identity, (folder, summary)))
            finally:
                if token.cancelled and not completed:
                    events.put(("cancelled", identity, None))
        self.export_token = self.scheduler.submit("export", work,
            on_error=lambda exc, detail: events.put(("export_error", identity, (str(exc), detail))))

    def cancel_export(self):
        self.export_token.cancel()
        self.cancel_button.configure(state="disabled")
        self.status.set("正在取消，等待当前文件读写结束…")

    def poll(self):
        for _ in range(100):
            try:
                kind, identity, data = self.events.get_nowait()
            except queue.Empty:
                break
            current = self.candidate_id if kind.startswith("candidates") else self.load_id if kind in ("loaded", "load_error") else self.render_id if kind.startswith("preview") else self.export_id
            if identity != current:
                continue
            if kind == "candidates":
                self.finding_candidates = False
                self.candidates = data
                self.draw_candidates()
                self.controls()
                self.status.set(f"找到 {len(data)} 个参考候选" if data else "未找到适合推荐的区域；请使用灰卡参考或手动取样")
            elif kind == "loaded":
                self.source, self.levels, parameters, preserve_view = data
                self.loaded_baseline = parameters["raw_baseline"]
                self.busy = False
                self.original.set(False)
                self.apply_settings(parameters)
                self.picker.set(False)
                self.pick_mode()
                if preserve_view:
                    self.clamp()
                    self.schedule_render()
                else:
                    self.fit()
                self.controls()
                self.canvas.itemconfigure(self.empty_item, state="hidden")
                h, w = self.levels[0].shape[:2]
                self.status.set(f"{self.source.name} · {w} × {h}")
            elif kind == "preview" and data[0] is not None:
                (pixels, position, clipped), zoom, original = data
                if self.photo is not None and (self.photo.width(),self.photo.height())==(pixels.shape[1],pixels.shape[0]):
                    self.photo.paste(Image.fromarray(pixels))
                else:self.photo = ImageTk.PhotoImage(Image.fromarray(pixels), master=self.canvas)
                self.canvas.itemconfigure(self.image_item, image=self.photo)
                self.canvas.coords(self.image_item, *position)
                self.draw_candidates()
                self.info.set(f"{'原图' if original else '参考点预览（未应用）' if self.candidate_preview is not None else '白平衡效果'} · {zoom*100:.1f}% · 可见区通道触顶 {clipped:.2%}")
            elif kind == "progress":
                self.progress.configure(value=data[0])
                if not self.export_token.cancelled:
                    self.status.set(data[1])
            elif kind in ("exported", "cancelled"):
                self.busy = False
                self.cancel_button.configure(state="disabled")
                self.controls()
                if kind == "exported":
                    self.result, summary = data
                    self.folder_button.configure(state="normal")
                    self.status.set(f"{summary} · {self.result}")
                else:
                    self.status.set("已取消")
            elif kind.endswith("error"):
                if kind == "candidates_error":
                    self.finding_candidates = False
                if kind == "load_error" and self.source:
                    self.raw_baseline.set("固定日光（同组）" if self.loaded_baseline == "daylight" else "相机白平衡")
                if kind not in ("preview_error", "candidates_error"):
                    self.busy = False
                    self.controls()
                    self.cancel_button.configure(state="disabled")
                self.controls()
                self.status.set("操作未完成；详情见运行日志")
                show_copyable_error("白平衡", data[0], parent=self, details=data[1])
        if self.busy and hasattr(self, "export_token") and self.export_token.cancelled and self.scheduler.active_count("export") == 0 and self.scheduler.active_count("load") == 0:
            self.busy = False
            self.controls()
            self.status.set("已取消")
        if self.winfo_exists():
            self.after(60, self.poll)

    def open_result(self):
        if self.result:
            try:
                open_folder(self.result)
            except OSError as exc:
                show_copyable_error("打开结果", str(exc), parent=self)

    def _request_close(self):
        self.scheduler.shutdown(wait=False)
        cancel_widget_timers(self)
        self.destroy()
