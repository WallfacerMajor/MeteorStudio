"""Product navigation and extensible external-software registry.

Workspace IDs and existing project/storage formats are deliberately independent
of the displayed product name. Adding a tool does not require a new root window.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog

PRODUCT_NAME = "星野工具箱"


@dataclass(frozen=True)
class WorkspaceSpec:
    key: str
    title: str
    description: str
    action: str
    home_lane: str = "photo"
    home_detail: str = ""


WORKSPACES = (
    WorkspaceSpec("screening", "流星批量筛选", "时序分析 · RAW 预览 · 候选确认", "open_screening_workspace",
                  home_detail="整组找候选"),
    WorkspaceSpec("control_points", "Siril + PTGui 控制点", "整组照片匹配 · 已有工程追加 · 有序优先与全局补配", "open_control_points_workspace"),
    WorkspaceSpec("alignment", "星空对齐", "独立镜头参数 · 16 位图层 · 对齐结果回载", "open_alignment_workspace",
                  home_detail="星点配准"),
    WorkspaceSpec("composite", "流星合成功能", "手绘蒙版 · 逐颗融合 · 原始像素导出", "show_composite_workspace",
                  home_detail="逐颗融合"),
    WorkspaceSpec("video", "视频动态", "流星慢放 · 时间曲线 · 高质量视频", "open_video_workspace",
                  home_lane="video", home_detail="慢放与同屏"),
    WorkspaceSpec("video_intervals", "视频流星剪辑", "识别流星 · 起止标记 · 分段变速", "open_video_interval_workspace",
                  home_lane="video", home_detail="审核与变速"),
)


@dataclass(frozen=True)
class ToolGroup:
    key: str
    title: str
    description: str
    children: tuple[WorkspaceSpec | ToolGroup, ...]


TOOL_MENU = (
    ToolGroup("meteor", "流星工具", "批量筛选、星空对齐、蒙版合成与视频动态", tuple(item for item in WORKSPACES if item.key != "control_points")),
    ToolGroup("control_points", "控制点生成", "连接外部软件，为星野照片自动生成控制点", (WORKSPACES[1],)),
    ToolGroup("color", "色彩工具", "白平衡与中性色校正 · 保留完整像素精度", (
        WorkspaceSpec("white_balance", "白平衡与改机校准", "灰卡取样 · 机身／滤镜预设 · 整组 16 位导出", "open_white_balance_workspace"),
        WorkspaceSpec("light_pollution", "光污染渐变校正", "底部渐变 · 地景／星云保护 · 16 位导出", "open_light_pollution_workspace"),
    )),
    ToolGroup("laboratory", "实验室", "星轨叠加、已对齐降噪与画质分析", (
        WorkspaceSpec("star_reduction", "缩星", "本地方案与 Siril · 同步对比 · 16 位 TIFF", "open_star_reduction_workspace"),
        WorkspaceSpec("trails", "星轨叠加", "固定机位 · 取亮叠加 · 16 位 TIFF", "open_lab_trails"),
        WorkspaceSpec("mean", "已对齐降噪", "平均叠加 · 保持原始尺寸 · 16 位 TIFF", "open_lab_mean"),
        WorkspaceSpec("quality", "批量画质体检", "清晰度 · 背景亮度 · 过曝比例 · CSV", "open_lab_quality"),
    )),
)


def menu_level(path=(), nodes=TOOL_MENU):
    """Resolve arbitrary submenu depth from one shared navigation tree."""
    ancestors = []
    for key in path:
        group = next((node for node in nodes if node.key == key and isinstance(node, ToolGroup)), None)
        if group is None:
            raise ValueError(f"未知工具分类：{key}")
        ancestors.append(group)
        nodes = group.children
    return nodes, ancestors


def iter_tools(nodes, path=()):
    for node in nodes:
        if isinstance(node, ToolGroup):
            yield from iter_tools(node.children, (*path, node.key))
        else:
            yield node, path


def tool_menu_button(parent, app):
    button = ttk.Menubutton(parent, text="切换工具")
    menu = tk.Menu(button, tearoff=False)
    for index, group in enumerate(TOOL_MENU):
        if index:
            menu.add_separator()
        menu.add_command(label=group.title, state="disabled")
        for spec, path in iter_tools(group.children, (group.key,)):
            menu.add_command(label=spec.title, command=lambda item=spec, category=path: app.navigate_tool(item, category))
    button.configure(menu=menu)
    from action_icons import iconize_actions
    iconize_actions(button)
    return button


def settings_menu_button(parent):
    button = ttk.Menubutton(parent, text="设置")
    menu = tk.Menu(button, tearoff=False)
    owner = parent.winfo_toplevel()
    from runtime_log import install_log_access, toggle_runtime_log
    button._log_access_button = install_log_access(owner, parent)
    menu.add_command(label="外部软件与路径…", command=lambda: show_software_settings(owner))
    menu.add_command(label="分析缓存…", command=lambda: show_cache_settings(owner))
    from workspace_help import TOPICS, show_help
    help_menu = tk.Menu(menu, tearoff=False)
    for topic in TOPICS:
        help_menu.add_command(label=topic, command=lambda topic=topic: show_help(owner, topic))
    menu.add_cascade(label="使用说明", menu=help_menu)
    menu.add_separator()
    from error_dialog import show_runtime_log
    menu.add_command(label="运行日志 · Ctrl+L", command=lambda: toggle_runtime_log(owner))
    button.configure(menu=menu)
    from action_icons import iconize_actions
    iconize_actions(button)
    return button


def _launcher_art(owner):
    """Generate and cache one small, deterministic star-trail header asset."""
    cached = getattr(owner, "_launcher_art_cache", None)
    if cached is not None:
        return cached
    import random
    from PIL import Image, ImageDraw, ImageFilter, ImageTk

    background = (21, 25, 31)
    width, height = 1700, 126
    field = Image.new("RGB", (width, height), background)
    nebula = Image.new("RGBA", (width, height))
    clouds = ImageDraw.Draw(nebula)
    for x, y, radius, alpha in ((470, 20, 155, 12), (785, 90, 215, 14),
                                (1080, 15, 190, 8), (1310, 89, 245, 8)):
        clouds.ellipse((x-radius, y-radius//3, x+radius, y+radius//3),
                       fill=(84, 115, 140, alpha))
    field = Image.alpha_composite(field.convert("RGBA"),
                                  nebula.filter(ImageFilter.GaussianBlur(29)))
    stars = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(stars)
    randomizer = random.Random(73021)
    for _ in range(118):
        x, y = randomizer.randrange(30, width - 30), randomizer.randrange(8, height - 8)
        strength = randomizer.randrange(14, 65)
        radius = .5 if randomizer.random() < .83 else 1.2
        draw.ellipse((x-radius, y-radius, x+radius, y+radius),
                     fill=(173, 199, 217, strength))
    for x, y in ((434, 32), (1044, 68), (1269, 27), (1470, 100)):
        draw.ellipse((x-1.5, y-1.5, x+1.5, y+1.5), fill=(201, 225, 238, 100))
    for _ in range(95):
        x = randomizer.gauss(1030, 300)
        y = randomizer.gauss(58, 24)
        if 365 < x < width - 25 and 5 < y < height - 5:
            draw.ellipse((x-.35, y-.35, x+.35, y+.35),
                         fill=(172, 197, 218, randomizer.randrange(8, 27)))
    # The cool blue wing surrounds a narrow white core; both fade into the
    # field before reaching the title. All pixels are generated once offline.
    supersample = 3
    trail = Image.new("RGBA", (width*supersample, height*supersample))
    path = ImageDraw.Draw(trail)
    for index in range(128):
        t0, t1 = index / 128, (index + 1) / 128
        x0, y0 = 350 + 505*t0, 112 - 78*t0
        x1, y1 = 350 + 505*t1, 112 - 78*t1
        alpha = round(3 + 126 * t1**2.5)
        path.line(tuple(round(value*supersample) for value in (x0, y0, x1, y1)),
                  fill=(121, 176, 211, alpha),
                  width=supersample*(1 if t1 < .38 else 2 if t1 < .8 else 3))
        if t1 > .62:
            path.line(tuple(round(value*supersample) for value in (x0, y0, x1, y1)),
                      fill=(215, 230, 238, round((t1-.62)*325)), width=supersample)
    trail = trail.resize((width, height), Image.Resampling.LANCZOS)
    field = Image.alpha_composite(field, stars)
    field = Image.alpha_composite(field, trail.filter(ImageFilter.GaussianBlur(8)))
    field = Image.alpha_composite(field, trail)
    head = Image.new("RGBA", (width, height))
    head_draw = ImageDraw.Draw(head)
    head_draw.ellipse((840, 18, 871, 49), fill=(166, 213, 237, 135))
    head = head.filter(ImageFilter.GaussianBlur(9))
    field = Image.alpha_composite(field, head)
    final = ImageDraw.Draw(field)
    final.ellipse((850, 29, 860, 39), fill=(237, 246, 251, 245))
    final.ellipse((853, 32, 857, 36), fill=(255, 255, 255, 255))
    banner = ImageTk.PhotoImage(field.convert("RGB"), master=owner)

    mark = Image.new("RGBA", (128, 128))
    mark_draw = ImageDraw.Draw(mark)
    for index in range(48):
        t0, t1 = index / 48, (index + 1) / 48
        mark_draw.line((5 + 94*t0, 110 - 85*t0, 5 + 94*t1, 110 - 85*t1),
                       fill=(160, 206, 233, round(23 + 208*t1**1.7)), width=5)
    mark = Image.alpha_composite(mark.filter(ImageFilter.GaussianBlur(5)), mark)
    ImageDraw.Draw(mark).ellipse((91, 18, 104, 31), fill=(244, 248, 252, 252))
    icon = ImageTk.PhotoImage(mark.resize((46, 46), Image.Resampling.LANCZOS), master=owner)
    owner._launcher_art_cache = (icon, banner)
    return owner._launcher_art_cache


def show_cache_settings(parent):
    """Manage the same optional cache used by the headless commands."""
    from persistent_cache import configure, get_cache
    from error_dialog import show_copyable_error
    dialog = tk.Toplevel(parent)
    dialog.title("设置 · 分析缓存")
    dialog.transient(parent)
    dialog.resizable(True, False)
    dialog.geometry("700x320")
    dialog.minsize(580, 300)
    body = ttk.Frame(dialog, padding=16)
    body.pack(fill="both", expand=True)
    status = tk.StringVar()
    ttk.Label(body, textvariable=status, wraplength=560, justify="left").pack(anchor="w", fill="x")
    path = tk.StringVar(value=get_cache().stats()["path"])
    row = ttk.Frame(body)
    row.pack(fill="x", pady=(10, 6))
    ttk.Entry(row, textvariable=path).pack(side="left", fill="x", expand=True)
    ttk.Button(row, text="选择…", command=lambda: path.set(
        filedialog.askdirectory(parent=dialog, title="选择缓存目录") or path.get())).pack(side="left", padx=(6, 0))
    options = ttk.Frame(body)
    options.pack(fill="x", pady=5)
    max_mb = tk.StringVar(value=str(get_cache().settings["max_bytes"] // 1024 ** 2))
    ttk.Label(options, text="额度 MiB").pack(side="left")
    ttk.Entry(options, textvariable=max_mb, width=7).pack(side="left", padx=(6, 16))
    disabled = tk.BooleanVar(value=get_cache().settings["disabled"])
    ttk.Checkbutton(options, text="禁用", variable=disabled).pack(side="left")
    note = tk.StringVar()
    ttk.Label(body, textvariable=note, wraplength=560).pack(anchor="w", fill="x")

    def refresh():
        info = get_cache().stats()
        mib = 1024 ** 2
        reasons = {"ready": "可用", "disabled": "已禁用", "low_space": "空间不足，暂停写入",
                   "low_space_readonly": "空间不足，只读（暂停写入）",
                   "unsafe_path": "路径含链接", "foreign_directory": "目录含其他文件",
                   "path_occupied": "路径被占用", "unsafe_database": "数据库路径不安全",
                   "unavailable": "不可用"}
        status.set(f"占用：{info['disk_bytes'] / mib:.1f} MiB / {info['budget_bytes'] / mib:.0f} MiB"
                   f"    可用：{info.get('free_bytes', 0) / 1024 ** 3:.1f} GiB"
                   f"    保留：{info['min_free_bytes'] / 1024 ** 3:.0f} GiB\n"
                   f"条目：{info['entries']}    命中：{info['hits']}    跳过：{info['skips']}"
                   f"    状态：{reasons.get(info['reason'], info['reason'])}\n目录：")

    def save():
        try:
            configure(directory=path.get(), max_mb=int(max_mb.get()), disabled=disabled.get())
            effective = get_cache().settings["max_bytes"] // 1024 ** 2
            note.set(f"已保存，实际额度 {effective} MiB；系统盘最多 192 MiB。环境变量可覆盖此设置。")
            refresh()
        except (OSError, ValueError) as exc:
            show_copyable_error("分析缓存", str(exc), parent=dialog)

    def clear():
        result = get_cache().clear()
        note.set("已清空应用自有分析条目。" if result["cleared"]
                 else "未能清空；请检查目录权限、缓存状态或切回原缓存目录。")
        refresh()

    footer = ttk.Frame(body)
    footer.pack(fill="x", pady=(12, 0))
    ttk.Button(footer, text="清理", command=clear).pack(side="left")
    ttk.Button(footer, text="关闭", command=dialog.destroy).pack(side="right")
    ttk.Button(footer, text="保存", command=save).pack(side="right", padx=6)
    refresh()
    return dialog


def show_software_settings(parent, keys=None, required=False):
    """One modal preferences dialog; closing it never starts a pending operation."""
    registry = SoftwareRegistry()
    keys = tuple(keys or registry.specs)
    dialog = tk.Toplevel(parent)
    dialog.title("设置 · 外部软件")
    dialog.transient(parent)
    dialog.geometry("640x410")
    dialog.minsize(500, 350)
    body = ttk.Frame(dialog, padding=20)
    body.pack(fill="both", expand=True)
    ttk.Label(body, text="外部软件", style="Title.TLabel").pack(anchor="w")
    ttk.Label(body, text="当前操作需要配置以下软件。选择程序后点击继续。" if required else "软件会自动查找；仅在未找到或需要更换版本时指定路径。",
              style="Muted.TLabel", wraplength=550).pack(fill="x", pady=(6, 16))
    dialog.path_values, dialog.choose_buttons = {}, {}
    for key in keys:
        spec = registry.specs[key]
        row = ttk.Frame(body)
        row.pack(fill="x", pady=6)
        ttk.Label(row, text=spec.title, width=10).pack(side="left")
        value = tk.StringVar(value=str(registry.resolve(key) or "未找到程序"))
        dialog.path_values[key] = value
        ttk.Entry(row, textvariable=value, state="readonly").pack(side="left", fill="x", expand=True, padx=8)
        def choose(key=key, value=value):
            path = filedialog.askopenfilename(parent=dialog, title="选择程序文件（macOS 请进入 .app/Contents/MacOS）")
            if path:
                try:
                    registry.save(key, path)
                    value.set(path)
                    message.set("已保存，后续操作自动使用此路径。")
                except (OSError, ValueError) as exc:
                    from error_dialog import show_copyable_error
                    show_copyable_error("软件设置", str(exc), parent=dialog)
        choose_button = ttk.Button(row, text="选择…", command=choose)
        choose_button.pack(side="right")
        dialog.choose_buttons[key] = choose_button
    message = tk.StringVar()
    ttk.Label(body, textvariable=message, style="Muted.TLabel", wraplength=550).pack(fill="x", pady=10)
    footer = ttk.Frame(body)
    footer.pack(side="bottom", fill="x")
    accepted = False
    def finish():
        nonlocal accepted
        if required and any(registry.resolve(key) is None for key in keys):
            message.set("请先为以上软件选择有效的程序文件，或取消当前操作。")
            return
        accepted = True
        dialog.destroy()
    dialog.close_button = ttk.Button(footer, text="取消" if required else "关闭", command=dialog.destroy)
    dialog.close_button.pack(side="left")
    dialog.done_button = ttk.Button(footer, text="继续" if required else "完成", style="Primary.TButton", command=finish)
    dialog.done_button.pack(side="right")
    dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
    dialog.bind("<Escape>", lambda e: dialog.destroy())
    parent._software_settings_dialog = dialog
    from action_icons import iconize_actions
    iconize_actions(dialog)
    dialog.wait_visibility()
    dialog.grab_set()
    parent.wait_window(dialog)
    parent._software_settings_dialog = None
    # Release widget/variable references on Tk's thread before a background
    # worker can collect the closed dialog's Python reference cycles.
    dialog.choose_buttons.clear()
    dialog.path_values.clear()
    return accepted


def require_software(parent, keys):
    registry = SoftwareRegistry()
    missing = tuple(key for key in keys if registry.resolve(key) is None)
    if missing and not show_software_settings(parent, missing, required=True):
        return None
    registry = SoftwareRegistry()
    paths = {key: registry.resolve(key) for key in keys}
    return paths if all(paths.values()) else None


from software_registry import SOFTWARE, SoftwareSpec, SoftwareRegistry, settings_path


def build_home(app, menu_path=()) -> ttk.Frame:
    """Direct, keyboard-friendly launcher for the two meteor workflows."""
    home = ttk.Frame(app, padding=(28, 12), style="LauncherRoot.TFrame")
    icon, banner_image = _launcher_art(app)
    banner = tk.Canvas(home, height=116, background="#15191f", highlightthickness=0)
    banner.pack(fill="x", pady=(0, 12))
    banner_art = banner.create_image(0, 0, image=banner_image, anchor="nw")
    # Keep the luminous head between the title and the menu at narrow widths.
    banner.bind("<Configure>", lambda event: banner.coords(
        banner_art, -max(0, round((1160 - event.width) * .8)), 0))
    mark = ttk.Label(banner, image=icon, style="LauncherHeader.TLabel")
    mark.place(x=13, y=40)
    ttk.Label(banner, text=PRODUCT_NAME, style="LauncherTitle.TLabel").place(x=69, y=43)
    nav_controls = ttk.Frame(banner, style="LauncherHeader.TFrame")
    settings_button = settings_menu_button(nav_controls)
    settings_button.configure(style="Launcher.Icon.TMenubutton")
    settings_button._log_access_button.configure(style="Launcher.Icon.TButton")
    settings_button.pack(side="right")
    nav_controls.place(relx=1, y=42, anchor="ne")
    tk.Frame(home, height=1, background="#2c3540", borderwidth=0).pack(fill="x", pady=(0, 15))

    viewport = tk.Canvas(home, background="#15191f", highlightthickness=0)
    scrollbar = ttk.Scrollbar(home, orient="vertical", command=viewport.yview)
    viewport.pack(fill="both", expand=True)
    viewport.configure(yscrollcommand=scrollbar.set)
    content = ttk.Frame(viewport, style="LauncherRoot.TFrame")
    content_id = viewport.create_window(0, 0, window=content, anchor="nw")
    def extent(_event=None):
        viewport.configure(scrollregion=viewport.bbox("all"))
        if content.winfo_reqheight() > viewport.winfo_height() + 2:
            if not scrollbar.winfo_manager():
                scrollbar.pack(side="right", fill="y", before=viewport)
        elif scrollbar.winfo_manager():
            scrollbar.pack_forget()
            viewport.yview_moveto(0)
    content.bind("<Configure>", extent)
    viewport.bind("<Configure>", lambda e: (viewport.itemconfigure(content_id, width=e.width),
                                             viewport.after_idle(extent)))
    def scroll(event):
        delta = -1 if getattr(event, "delta", 0) > 0 or getattr(event, "num", 0) == 4 else 1
        viewport.yview_scroll(delta * 3, "units")
        return "break"
    for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
        viewport.bind(sequence, scroll)
        content.bind(sequence, scroll)

    columns = ttk.Frame(content, style="LauncherRoot.TFrame")
    columns.pack(fill="x")
    left = ttk.Frame(columns, style="LauncherRoot.TFrame")
    right = ttk.Frame(columns, style="LauncherRoot.TFrame")
    left.grid(row=0, column=0, sticky="nsew", padx=(0, 28))
    right.grid(row=0, column=1, sticky="nsew")
    columns.columnconfigure(0, weight=52, uniform="launcher")
    columns.columnconfigure(1, weight=48, uniform="launcher")
    home.tool_buttons = {}
    home.recent_project_buttons = []
    home._nav_columns = {"left": [], "right": []}
    home._detail_labels = []
    meteor_group = next(group for group in TOOL_MENU if group.key == "meteor")
    meteor_entries = list(iter_tools(meteor_group.children, (meteor_group.key,)))
    photo_entries = [(spec, path) for spec, path in meteor_entries if spec.home_lane != "video"]
    video_entries = [(spec, path) for spec, path in meteor_entries if spec.home_lane == "video"]

    def section(parent, title):
        frame = ttk.Frame(parent, style="LauncherRoot.TFrame")
        frame.pack(fill="x", pady=(0, 14))
        ttk.Label(frame, text=title, style="LauncherSection.TLabel").pack(anchor="w", pady=(0, 7))
        return frame

    def tool(parent, spec, path, number=None, last=False, step=None, steps=None, column="left"):
        detail = spec.home_detail or None
        row = tk.Frame(parent, background="#171d23", borderwidth=0,
                       highlightthickness=1, highlightbackground="#1f252d",
                       highlightcolor="#8fb3ce")
        row.pack(fill="x")
        marker = tk.Canvas(row, width=10, height=1, background="#171d23",
                           highlightthickness=0, borderwidth=0)
        # Keep the numbered workflow without an extra clipped timeline glyph.
        from action_icons import icon_image, TOOLS
        from PIL import ImageTk
        if not hasattr(home, "_tool_glyphs"):
            home._tool_glyphs = {}
        if spec.key not in home._tool_glyphs:
            home._tool_glyphs[spec.key] = ImageTk.PhotoImage(
                icon_image(TOOLS.get(spec.title, "spark"), size=23, color="#9eb9ca"), master=home)
        glyph = ttk.Label(row, image=home._tool_glyphs[spec.key], style="LauncherGlyph.TLabel")
        glyph.pack(side="left", padx=(8, 4))
        if number:
            number_label = ttk.Label(row, text=number, style="LauncherNumber.TLabel", width=4)
            number_label.pack(side="left", padx=(2, 0))
        def launch():
            if getattr(home, "_opening_tool", False):
                return
            home._opening_tool = True
            app._launcher_focus_key = spec.key
            try:
                app.navigate_tool(spec, path)
            finally:
                home._opening_tool = False
        button = ttk.Button(row, text=spec.title, style="LauncherRow.TButton", command=launch)
        button._keep_text_action = True
        button.pack(side="left", fill="x", expand=True)
        indicator = ttk.Label(row, text="›", style="LauncherChevron.TLabel")
        indicator.pack(side="right", padx=(2, 12))
        for target in (row, marker, indicator, *([number_label] if number else [])):
            target.configure(cursor="hand2")
            target.bind("<Button-1>", lambda _event, action=button: action.invoke())
        if detail:
            detail_label = ttk.Label(row, text=detail, style="LauncherDetail.TLabel")
            detail_label.pack(side="right", padx=(0, 8))
            home._detail_labels.append(detail_label)
            detail_label.configure(cursor="hand2")
            detail_label.bind("<Button-1>", lambda _event, action=button: action.invoke())
        def draw_marker(_event=None):
            marker.delete("all")
            mid = max(5, marker.winfo_height() // 2)
            if step is not None:
                marker.create_line(10, 0 if step > 1 else mid,
                                   10, marker.winfo_height() if step < steps else mid,
                                   fill="#47677b", width=1)
                marker.create_oval(7, mid - 3, 13, mid + 3,
                                   fill="#8bb9d2" if step == 1 else "#668ba3", outline="")
            if getattr(row, "_launcher_active", False):
                marker.create_line(1, mid + 3, 11, mid - 1, fill="#80acca", width=1)
                marker.create_oval(9, mid - 3, 13, mid + 1,
                                   fill="#d4e9f2", outline="")
        marker.bind("<Configure>", draw_marker)
        def refresh_active():
            if not row.winfo_exists():
                return
            pointer = row.winfo_containing(row.winfo_pointerx(), row.winfo_pointery())
            hovered = pointer is not None and (pointer is row or str(pointer).startswith(str(row) + "."))
            focused = button.focus_get() is button
            active = hovered or focused
            row._launcher_active = active
            button.configure(style="LauncherRowActive.TButton" if active else "LauncherRow.TButton")
            row.configure(background="#22313c" if active else "#171d23",
                          highlightbackground="#8fb3ce" if focused else "#171d23")
            marker.configure(background="#22313c" if active else "#171d23")
            glyph.configure(style="LauncherGlyphActive.TLabel" if active else "LauncherGlyph.TLabel")
            draw_marker()
            indicator.configure(style="LauncherChevronActive.TLabel" if active else "LauncherChevron.TLabel")
            if number:
                number_label.configure(style="LauncherNumberActive.TLabel" if active else "LauncherNumber.TLabel")
            if detail:
                detail_label.configure(style="LauncherDetailActive.TLabel" if active else "LauncherDetail.TLabel")
        def schedule_active(_event=None):
            row.after(15, refresh_active)
        for target in row.winfo_children():
            target.bind("<Enter>", schedule_active, add=True)
            target.bind("<Leave>", schedule_active, add=True)
        row.bind("<Enter>", schedule_active, add=True)
        row.bind("<Leave>", schedule_active, add=True)
        button.bind("<FocusIn>", schedule_active, add=True)
        button.bind("<FocusOut>", schedule_active, add=True)
        if not last:
            tk.Frame(parent, height=1, background="#303943", borderwidth=0).pack(fill="x")
        home.tool_buttons[spec.key] = button
        home._nav_columns[column].append(button)
        return button

    photo = section(left, "流星工具 · 照片")
    for number, (spec, path) in enumerate(photo_entries, start=1):
        tool(photo, spec, path, number=f"{number:02d}",
             last=number == len(photo_entries), step=number, steps=len(photo_entries), column="left")
    video = section(left, "流星工具 · 视频")
    for index, (spec, path) in enumerate(video_entries):
        tool(video, spec, path, last=index == len(video_entries) - 1, column="left")
    for group in TOOL_MENU:
        if group.key == "meteor":
            continue
        destination = left if group.key == "control_points" else right
        group_section = section(destination, group.title)
        entries = list(iter_tools(group.children, (group.key,)))
        for index, (spec, path) in enumerate(entries):
            tool(group_section, spec, path, last=index == len(entries) - 1,
                 column="left" if destination is left else "right")
    for side, buttons in home._nav_columns.items():
        for index, button in enumerate(buttons):
            def move(_event, side=side, index=index, direction=0, across=False):
                target_side = ("right" if side == "left" else "left") if across else side
                choices = home._nav_columns[target_side]
                if choices:
                    choices[max(0, min(index + direction, len(choices) - 1))].focus_set()
                return "break"
            button.bind("<Up>", lambda e, side=side, index=index: move(e, side, index, -1))
            button.bind("<Down>", lambda e, side=side, index=index: move(e, side, index, 1))
            button.bind("<Left>", lambda e, side=side, index=index: move(e, side, index, 0, side == "right"))
            button.bind("<Right>", lambda e, side=side, index=index: move(e, side, index, 0, side == "left"))
            button.bind("<Return>", lambda _event, action=button: (action.invoke(), "break")[1])
            button.bind("<space>", lambda _event, action=button: (action.invoke(), "break")[1])
    def reveal_focused(widget):
        if not viewport.winfo_ismapped() or not widget.winfo_ismapped():
            return
        top = widget.winfo_rooty() - viewport.winfo_rooty()
        bottom = top + widget.winfo_height()
        visible = viewport.winfo_height()
        current = viewport.canvasy(0)
        if bottom > visible - 8:
            viewport.yview_moveto((current + bottom - visible + 8) /
                                   max(1, content.winfo_height()))
        elif top < 8:
            viewport.yview_moveto(max(0, current + top - 8) /
                                   max(1, content.winfo_height()))
    for button in home.tool_buttons.values():
        button.bind("<FocusIn>", lambda _event, target=button:
                    home.after_idle(lambda: reveal_focused(target)), add=True)
    selected_key = getattr(app, "_launcher_focus_key", None)
    if selected_key in home.tool_buttons:
        home.after(50, lambda: home.tool_buttons[selected_key].focus_force()
                   if home.winfo_exists() and home.winfo_ismapped() else None)
    recent = app._recent_project_paths()[:4]
    if recent:
        recent_section = section(right, "最近项目")
        for index, path in enumerate(recent):
            row = ttk.Frame(recent_section, style="LauncherRow.TFrame")
            row.pack(fill="x")
            display_name = path.name.removesuffix(".project.json").removesuffix(".json")
            if len(display_name) > 24:
                display_name = display_name[:23] + "…"
            button = ttk.Button(row, text=display_name,
                                style="LauncherRow.TButton",
                                command=lambda selected=path: app._load_project_path(selected))
            button._keep_text_action = True
            button.pack(side="left", fill="x", expand=True)
            from action_icons import ActionHint
            button._action_hint_text = str(path)
            button._action_hint = ActionHint(button)
            folder_name = path.parent.name
            if len(folder_name) > 14:
                folder_name = folder_name[:13] + "…"
            ttk.Label(row, text="›", style="LauncherChevron.TLabel").pack(side="right", padx=(0, 12))
            ttk.Label(row, text=folder_name, style="LauncherDetail.TLabel").pack(side="right", padx=(0, 6))
            if index < len(recent) - 1:
                tk.Frame(recent_section, height=1, background="#303943", borderwidth=0).pack(fill="x")
            home.recent_project_buttons.append(button)
            button.bind("<FocusIn>", lambda _event, target=button:
                        home.after_idle(lambda: reveal_focused(target)), add=True)

    def reflow(event):
        if event.widget is not viewport:
            return
        inset = max(0, (event.width - 1120) // 2)
        columns.pack_configure(padx=(inset, inset))
        nav_controls.place_configure(x=-inset)
        compact = event.width < 850
        for detail_label in home._detail_labels:
            if event.width < 1050:
                detail_label.pack_forget()
            elif not detail_label.winfo_manager():
                detail_label.pack(side="right", padx=(0, 8))
        if compact == getattr(home, "_launcher_compact", None):
            return
        home._launcher_compact = compact
        if compact:
            left.grid_configure(row=0, column=0, padx=0)
            right.grid_configure(row=1, column=0, padx=0)
            columns.columnconfigure(1, weight=0)
        else:
            right.grid_configure(row=0, column=1)
            left.grid_configure(row=0, column=0, padx=(0, 28))
            columns.columnconfigure(1, weight=48)
    viewport.bind("<Configure>", reflow, add=True)
    return home
