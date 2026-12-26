"""Multi-photo control points, separate from reference-image meteor alignment."""
from pathlib import Path
import os
import queue
import subprocess
import sys
import threading
import traceback
import tkinter as tk
from tkinter import ttk, filedialog

from starpoint_bridge.bridge import run, project_images
from runtime_log import append_runtime_log


class ControlPointsWindow(tk.Toplevel):
    def __init__(self, master):
        super().__init__(master)
        self.title('星野工具箱 — 星点控制点')
        self.geometry('1120x760')
        self.minsize(900, 600)
        self.images = []
        self.project_path = None
        self.result = None
        self.busy = False
        self.cancel = threading.Event()
        self.events = queue.Queue()
        self.mode = tk.StringVar(self, value='有序优先＋全局补配')
        self.output = tk.StringVar(self, value=str(Path.home()/'Documents'/'StarPointBridge Results'))
        self.status = tk.StringVar(self, value='添加至少两张照片，或载入已有 PTGui 工程')
        self.project_label = tk.StringVar(self, value='')
        self.remove_existing_points = tk.BooleanVar(self, value=False)
        self.ptgui = None
        root = ttk.Frame(self, padding=12)
        root.pack(fill='both', expand=True)
        top = ttk.Frame(root)
        top.pack(fill='x', pady=(0, 10))
        self.add = ttk.Button(top, text='添加照片', command=self.add_images)
        self.add.pack(side='left', padx=4)
        self.load = ttk.Button(top, text='载入项目', command=self.load_project)
        self.load.pack(side='left')
        self.new = ttk.Button(top, text='清空列表', command=self.new_project)
        self.new._keep_text_action = True
        self.new.pack(side='left', padx=4)
        self.folder = ttk.Button(top, text='打开结果文件夹', command=self.open_folder, state='disabled')
        self.folder._disabled_reason = '请先生成控制点工程'
        self.folder.pack(side='right', padx=4)
        self.open_project = ttk.Button(top, text='在 PTGui 打开结果', command=self.open_result, state='disabled')
        self.open_project._disabled_reason = '请先生成控制点工程'
        self.open_project.pack(side='right', padx=4)
        right = ttk.Frame(root, width=310, padding=(12, 0, 0, 0))
        right.pack(side='right', fill='y')
        right.pack_propagate(False)
        ttk.Label(right, text='匹配与输出', style='Section.TLabel').pack(anchor='w', pady=(0, 12))
        ttk.Label(right, text='匹配方式').pack(anchor='w')
        self.combo = ttk.Combobox(right, textvariable=self.mode, state='readonly', values=(
            '有序优先＋全局补配', '全图两两匹配', '第一张作为参考（固定机位）'))
        self.combo.pack(fill='x', pady=(5, 16))
        from action_icons import ActionHint
        ActionHint(self.combo, '优先匹配相邻照片，再补配未连通的分组；已尝试的照片对不重复搜索。')
        ttk.Label(right, text='输出位置').pack(anchor='w')
        row = ttk.Frame(right)
        row.pack(fill='x', pady=(5, 16))
        self.output_entry = ttk.Entry(row, textvariable=self.output)
        self.output_entry.pack(side='left', fill='x', expand=True)
        self.choose_output = ttk.Button(row, text='选择输出目录', command=self.pick_output)
        self.choose_output.pack(side='right', padx=(4, 0))
        ttk.Label(right, textvariable=self.project_label, wraplength=280).pack(anchor='w')
        self.remove_existing_check = ttk.Checkbutton(right, text='移除原有控制点', variable=self.remove_existing_points)
        ActionHint(self.remove_existing_check, '重新匹配全部照片；仅移除输出工程中的原有控制点，原 PTS 文件不变。')
        actions = ttk.Frame(right)
        self.action_frame = actions
        actions.pack(fill='x', pady=12)
        self.start = ttk.Button(actions, text='生成控制点', command=self.start_run, state='disabled')
        self.start.pack(side='left')
        self.stop = ttk.Button(actions, text='取消任务', command=self.cancel_run, state='disabled')
        self.stop.pack(side='left', padx=4)
        left = ttk.Frame(root)
        left.pack(fill='both', expand=True)
        self.tree = ttk.Treeview(left, columns=('name', 'stars', 'state'), show='headings', selectmode='extended')
        for key, title, width in (('name', '照片', 350), ('stars', '星点', 85), ('state', '匹配状态', 170)):
            self.tree.heading(key, text=title)
            self.tree.column(key, width=width, stretch=key=='name')
        scroll = ttk.Scrollbar(left, orient='vertical', command=self.tree.yview)
        scroll.pack(side='right', fill='y')
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(fill='both', expand=True)
        self.remove = ttk.Button(left, text='删除选中', command=self.remove_selected)
        self.remove._keep_text_action = True
        self.remove.pack(anchor='w', pady=6)
        self.progress = ttk.Progressbar(self, mode='indeterminate')
        self.progress.pack(fill='x', padx=12)
        ttk.Label(self, textvariable=self.status, padding=8).pack(fill='x')
        self.inputs = (self.add, self.load, self.new, self.remove, self.combo, self.output_entry, self.choose_output, self.remove_existing_check)
        from action_icons import iconize_actions
        iconize_actions(self)
        self.protocol('WM_DELETE_WINDOW', self._request_close)
        self.poll_id = self.after(100, self.poll)

    def refresh(self):
        self.tree.delete(*self.tree.get_children())
        for i, path in enumerate(self.images):
            self.tree.insert('', 'end', iid=str(i), values=(Path(path).name, '', '待检测'))
        self.start.configure(state='normal' if len(self.images)>=2 and not self.busy else 'disabled')
        self.start._disabled_reason = '正在生成控制点' if self.busy else '请至少添加两张照片' if len(self.images)<2 else ''
        self.add.configure(state='disabled' if self.project_path else 'normal')
        self.remove.configure(state='disabled' if self.project_path else 'normal')

    def _sync_result_actions(self):
        ready = self.result is not None and not self.busy
        self.folder.configure(state='normal' if ready else 'disabled')
        self.folder._disabled_reason = ('' if ready else
                                        '正在生成控制点' if self.busy else '请先生成控制点工程')
        can_open = ready and bool(self.ptgui)
        self.open_project.configure(state='normal' if can_open else 'disabled')
        self.open_project._disabled_reason = ('' if can_open else
                                              '正在生成控制点' if self.busy else
                                              '未设置 PTGui；可打开结果文件夹' if ready else
                                              '请先生成控制点工程')

    def _invalidate_result(self):
        self.result = None
        self.ptgui = None
        self._sync_result_actions()

    def add_images(self):
        paths = filedialog.askopenfilenames(parent=self, title='添加星野照片', filetypes=[('照片', '*.arw *.ARW *.jpg *.jpeg *.png *.tif *.tiff')])
        added = []
        for path in paths:
            if path not in self.images and path not in added:
                added.append(path)
        if not added:
            return
        self.images.extend(added)
        self._invalidate_result()
        self.refresh()
        self.status.set(f'已选择 {len(self.images)} 张照片；可调整匹配方式后生成控制点')

    def load_project(self):
        path = filedialog.askopenfilename(parent=self, title='选择已有 PTGui 工程', filetypes=[('PTGui 工程', '*.pts')])
        if not path:
            return
        try:
            import json
            project = Path(path)
            data = json.loads(project.read_text(encoding='utf-8-sig'))
            images = project_images(data, project.parent)
            if len(images)<2:
                raise ValueError('工程至少需要两张照片')
            self._invalidate_result()
            self.project_path = project
            self.images = list(map(str, images))
            self.project_label.set(project.name)
            self.remove_existing_points.set(False)
            self.remove_existing_check.pack(before=self.action_frame, anchor='w', pady=(8, 0))
            self.status.set('已载入工程：'+project.name)
            self.refresh()
        except Exception as exc:
            from error_dialog import show_copyable_error
            show_copyable_error('载入控制点工程', str(exc), parent=self)

    def new_project(self):
        if not self.images and self.project_path is None:
            return
        self._invalidate_result()
        self.project_path = None
        self.project_label.set('')
        self.remove_existing_points.set(False)
        self.remove_existing_check.pack_forget()
        self.images.clear()
        self.refresh()
        self.status.set('列表已清空；添加至少两张照片，或载入已有 PTGui 工程')

    def remove_selected(self):
        selected = set(self.tree.selection())
        remaining = [p for i, p in enumerate(self.images) if str(i) not in selected]
        if len(remaining)==len(self.images):
            return
        self._invalidate_result()
        self.images = remaining
        self.refresh()
        self.status.set(f'已选择 {len(self.images)} 张照片')

    def pick_output(self):
        path = filedialog.askdirectory(parent=self, title='选择控制点工程输出位置')
        if path:
            self.output.set(path)

    def start_run(self):
        if self.busy or len(self.images)<2:
            return
        from toolbox import require_software, SoftwareRegistry
        software = require_software(self, ('siril',) if self.project_path else ('siril', 'ptgui'))
        if software is None:
            return
        ptgui = software.get('ptgui') or SoftwareRegistry().resolve('ptgui')
        modes = {'有序优先＋全局补配': 'adjacent', '全图两两匹配': 'all', '第一张作为参考（固定机位）': 'reference'}
        args = (self.images.copy(), self.project_path, self.output.get().strip(), software['siril'], ptgui, modes[self.mode.get()])
        remove_existing = bool(self.project_path and self.remove_existing_points.get())
        if not args[2]:
            self.status.set('请选择输出位置')
            return
        self.busy = True
        self.cancel.clear()
        self.result = None
        self.ptgui = ptgui
        for widget in (*self.inputs, self.start, self.folder, self.open_project):
            widget.configure(state='disabled')
        self._sync_result_actions()
        self.stop.configure(state='normal')
        self.progress.start()
        self.status.set('正在检测星点…')
        def check():
            if self.cancel.is_set():
                raise InterruptedError('已取消')
        def work():
            try:
                result = run(*args, notify=lambda s: self.events.put(('status', s)), check=check,
                             remove_existing_points=remove_existing)
                self.events.put(('done', result))
            except Exception as exc:
                self.events.put(('error', (str(exc), traceback.format_exc())))
        threading.Thread(target=work, daemon=True, name='starpoint-bridge').start()

    def cancel_run(self):
        if not self.busy:
            return
        self.cancel.set()
        self.stop.configure(state='disabled')
        self.status.set('正在取消；等待当前照片匹配停止…')

    def poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind=='status':
                    self.status.set(value)
                    append_runtime_log('控制点 · '+value)
                    continue
                self.busy = False
                self.progress.stop()
                self.stop.configure(state='disabled')
                for widget in self.inputs:
                    widget.configure(state='readonly' if widget is self.combo else 'normal')
                self.refresh()
                if kind=='done':
                    self.result, report = value
                    self._sync_result_actions()
                    components = report['matched_components']
                    for item in report['images']:
                        i = item['index']
                        group = next(j+1 for j, c in enumerate(components) if i in c)
                        state = item.get('error') or ('未连接' if i+1 in report['isolated_images'] else f'分组 {group}')
                        self.tree.item(str(i), values=(Path(item['path']).name, item.get('stars', ''), state))
                    self.status.set(f"连接 {report['connected_images']}/{report['total_images']} 张 · {len(components)} 个分组 · 新增 {report['added_points']} 组控制点")
                    append_runtime_log('控制点完成 · '+str(self.result))
                else:
                    self._sync_result_actions()
                    self.status.set(value[0])
                    append_runtime_log('控制点失败', value[1])
                    if not self.cancel.is_set():
                        from error_dialog import show_copyable_error
                        show_copyable_error('控制点生成', value[0], details=value[1], parent=self)
        except queue.Empty:
            pass
        self.poll_id = self.after(100, self.poll)

    def open_result(self):
        if self.result and self.ptgui:
            try:
                subprocess.Popen([str(self.ptgui), str(self.result)])
            except OSError as exc:
                from error_dialog import show_copyable_error
                show_copyable_error('打开控制点工程', str(exc), parent=self)

    def open_folder(self):
        if not self.result:
            return
        folder = self.result.parent
        if os.name=='nt':
            os.startfile(folder)
        else:
            subprocess.Popen(['open' if sys.platform=='darwin' else 'xdg-open', str(folder)])

    def go_home(self):
        if self._request_close():
            self.master.show_toolbox()

    def _request_close(self):
        if self.busy:
            self.cancel.set()
            self.status.set('正在取消，请等待处理停止')
            return False
        self.destroy()
        return True

    def destroy(self):
        from ui_navigation import cancel_widget_timers
        cancel_widget_timers(self)
        super().destroy()
