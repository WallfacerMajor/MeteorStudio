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
    WorkspaceSpec("video", "延时流星同屏", "单条延时视频 · 流星同屏效果", "open_video_workspace",
                  home_lane="video", home_detail="延时照片视频"),
    WorkspaceSpec("video_intervals", "视频流星剪辑", "实拍审核 · 变速剪辑 · 已选流星同屏", "open_video_interval_workspace",
                  home_lane="video", home_detail="实拍视频"),
)


@dataclass(frozen=True)
class ToolGroup:
    key: str
    title: str
    description: str
    children: tuple[WorkspaceSpec | ToolGroup, ...]


TOOL_MENU = (
    ToolGroup("meteor", "流星工具", "批量筛选、星空对齐、蒙版合成与视频处理", tuple(item for item in WORKSPACES if item.key != "control_points")),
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


def settings_menu_button(parent, label="设置", iconize=True):
    button = ttk.Menubutton(parent, text=label)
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
    if iconize:
        from action_icons import iconize_actions
        iconize_actions(button)
    return button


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
    from home_launcher import build_home as build_launcher
    return build_launcher(app, TOOL_MENU, settings_menu_button)
