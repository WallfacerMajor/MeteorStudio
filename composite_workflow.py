"""Lightweight workflow guidance. Never reads pixels or invalidates previews."""
import tkinter as tk
from tkinter import ttk
from meteor_composite_workflow_core import usable_mark, meteor_object_count


class FileActions(ttk.Frame):
    """Common location for workspace document and output actions."""
    def add(self, text, command):
        button = ttk.Button(self, text=text, command=command)
        button.pack(side='left', padx=(0, 5))
        return button

    def add_menu(self, text, populate):
        button = ttk.Menubutton(self, text=text)
        menu = tk.Menu(button, tearoff=False, postcommand=populate)
        button.configure(menu=menu)
        button.pack(side='left', padx=(0, 5))
        return button, menu


class CompositeWorkflow(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=(0, 6))
        self.app = app
        self.signature = None
        self.stage = 0
        steps = ttk.Frame(self)
        steps.pack(fill='x')
        self.steps = []
        for text in ('1 素材', '2 流星', '3 融合', '4 导出'):
            label = ttk.Label(steps, text=text, style='Muted.TLabel')
            label.pack(side='left', expand=True)
            self.steps.append(label)
        # Fixed allocation keeps state changes from resizing the image canvas.
        body = ttk.Frame(self, height=44)
        body.pack(fill='x', pady=(3, 0))
        body.pack_propagate(False)
        self.next_button = ttk.Button(body, text='选择素材', command=self.advance)
        self.next_button._keep_text_action = True
        from action_icons import ActionHint
        self.next_hint = ActionHint(self.next_button)
        self.next_button.pack(side='right', padx=(5, 0))
        self.message = ttk.Label(body, text='', wraplength=190, justify='left', anchor='w')
        self.message.pack(side='left', fill='x', expand=True)

    def refresh(self):
        app = self.app
        ready = bool(app.files and app.pairs and app.pairing_signature == app._base_selection_signature())
        count = meteor_object_count(app.strokes, app.pairs)
        busy = bool(app.export_running)
        detection = any(button.instate(['disabled']) and not getattr(button, '_workflow_disabled', False)
                        for button in (app.auto_detect_button, app.detect_current_button))
        for button in (app.auto_detect_button, app.detect_current_button):
            if not ready:
                button._workflow_disabled = True
                button._disabled_reason = '请先选择素材并扫描'
                button.configure(state='disabled')
            elif getattr(button, '_workflow_disabled', False):
                button._workflow_disabled = False
                button._disabled_reason = ''
                button.configure(state='normal')
        stage = 0 if not ready else 1 if not count or app.view_mode.get() not in ('blend', 'labeled') else 2
        if busy:
            stage = 3
        pending = len(getattr(app, "screening_source_paths", [])) if not ready else 0
        signature = (ready, count, busy, detection, stage, bool(app.last_export_path), pending)
        if signature == self.signature:
            return
        self.signature, self.stage = signature, stage
        if hasattr(app, 'empty_canvas_button'):
            if ready:
                app.empty_canvas_button.place_forget()
            else:
                app.empty_canvas_button.place(relx=.5, rely=.5, anchor='center')
        for index, label in enumerate(self.steps):
            label.configure(style='Section.TLabel' if index == stage else 'Muted.TLabel')
        if not ready and pending:
            message, action = f'已带入 {pending} 张 · 选择底图', '选择底图'
        elif not ready:
            message, action = '选择素材与底图', '选择素材'
        elif not count:
            message, action = '无流星标记 · 可检测或手绘', '自动检测全部'
        elif stage == 1:
            message, action = f'{count} 条流星 · 检查蒙版', '查看融合'
        else:
            message, action = f'{count} 条流星 · 融合就绪', '导出'
        if busy:
            message = '正在导出，请等待完成。'
        self.message.configure(text=message)
        next_disabled = busy or (ready and not count and detection)
        self.next_button._disabled_reason = '正在导出' if busy else '检测任务进行中，请等待结果' if next_disabled else ''
        self.next_button.configure(text=action, state='disabled' if next_disabled else 'normal')
        reason = '正在导出' if busy else '请先选择素材并扫描' if not ready else '请先检测或画出流星蒙版' if not count else ''
        app.load_project_button.configure(state='disabled' if busy else 'normal')
        app.load_project_button._disabled_reason = '导出完成后再载入其他项目' if busy else ''
        app.recent_projects_button.configure(state='disabled' if busy else 'normal')
        app.recent_projects_button._disabled_reason = '导出完成后再切换项目' if busy else ''
        app.export_button._disabled_reason = reason
        app.export_button.configure(state='disabled' if reason else 'normal')
        app.open_output_button.configure(state='normal' if app.last_export_path else 'disabled')
        app.open_output_button._disabled_reason = '尚未导出结果' if not app.last_export_path else ''

    def advance(self):
        app = self.app
        if self.stage == 0:
            app._set_paths_panel_visible(True)
            if app.source_dir.get().strip() and app.base_dir.get().strip():
                app.scan_inputs()
        elif not any(usable_mark(mark) for key, marks in app.strokes.items() if key in app.pairs for mark in marks):
            app.control_notebook.select(app.mask_tools_tab)
            app._set_view_mode('source')
            app.auto_detect_all()
        elif self.stage == 2:
            app.export()
        else:
            app._set_view_mode('blend')
            app.control_notebook.select(app.blend_tools_tab)
        self.refresh()
