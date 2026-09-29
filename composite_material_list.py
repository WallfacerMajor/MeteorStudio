"""Presentation-only filtering; hidden materials still participate in export."""
import tkinter as tk
import time
from tkinter import ttk
from action_icons import ActionHint


class MaterialList:
    def __init__(self, parent, app):
        self.app = app
        self.source_filter = tk.StringVar(value='全部图像')
        self.status_filter = tk.StringVar(value='全部状态')
        filters = ttk.Frame(parent)
        filters.pack(fill='x')
        for variable, values in (
            (self.source_filter, ('全部图像', '对齐图', '原始图')),
            (self.status_filter, ('全部状态', '有蒙版', '无蒙版', '混合来源', '需复查')),
        ):
            combo = ttk.Combobox(filters, textvariable=variable, values=values, state='readonly', width=10)
            combo.pack(side='left', fill='x', expand=True, padx=(0, 3))
            combo.bind('<<ComboboxSelected>>', lambda e: self.refresh())
        self.tree = ttk.Treeview(parent, columns=('source', 'switch', 'status'), show='tree headings', selectmode='browse')
        for column, title, width in (('#0','文件',160),('source','图像来源',72),('switch','',34),('status','流星',90)):
            self.tree.heading(column,text=title)
            self.tree.column(column,width=width,minwidth=30 if column=='switch' else 50,
                             stretch=column!='switch',anchor='w' if column=='#0' else 'center')
        self.tree.pack(fill='both',expand=True,pady=4)
        self.tree.bind('<ButtonRelease-1>',self.switch_source,add=True)
        self.tree.bind('<Motion>',self.source_hover,add=True)
        self.available_sources = {}
        self.hover_source_iid = None
        self.source_hint = ActionHint(self.tree, '切换本图全部流星的实际合成来源')

    def source_label(self, key):
        app=self.app
        if key in app.use_original_sources or key not in app.original_sources:
            return '原始图'
        return '对齐图'

    def reset(self):
        self.available_sources.clear()
        self.hover_source_iid = None
        self.source_hint.hide()
        self.source_filter.set('全部图像')
        self.status_filter.set('全部状态')
        # Detached rows must be deleted too, before reusing numeric row ids.
        for index in range(len(self.app.files)):
            if self.tree.exists(str(index)):
                self.tree.move(str(index),'','end')
        for iid in getattr(self,'known_rows',()):
            if self.tree.exists(iid):
                self.tree.move(iid,'','end')

    def refresh(self, only_key=None):
        app=self.app
        app.tree_selection_suppress_until = time.monotonic()+.2
        self.known_rows = [str(i) for i in range(len(app.files))]
        attached=set(self.tree.get_children())
        wanted=attached.copy()
        for index,path in enumerate(app.files):
            iid,key=str(index),str(path)
            if only_key is not None and key != only_key:
                continue
            if not self.tree.exists(iid):
                continue
            marks=[s for s in app.strokes.get(key,[]) if not s.erase and s.points]
            meteor_count=len({s.group_id or f'stroke:{position}' for position,s in
                              enumerate(app.strokes.get(key,[])) if not s.erase and s.points})
            modes={s.source_mode for s in marks}
            source=self.source_label(key)
            review='需复查' in app.alignment_statuses.get(key,'')
            detail=str(meteor_count) if marks else '—'
            if marks:
                detail+=' · '+('混合' if len(modes)>1 else ('原始' if 'original' in modes or key not in app.original_sources else '对齐'))
            available=key in app.original_sources and app.original_sources[key].is_file()
            self.available_sources[key]=available
            pending=getattr(app,'pending_batch_source',None)
            action='…' if pending is not None and pending[1]==key else ('⇄' if available else '')
            self.tree.item(iid,text=path.name,values=(source,action,detail),tags=('review',) if review else ())
            condition=self.status_filter.get()
            visible=(self.source_filter.get() in ('全部图像',source) and
                (condition=='全部状态' or condition=='有蒙版' and bool(marks) or
                 condition=='无蒙版' and not marks or condition=='混合来源' and len(modes)>1 or
                 condition=='需复查' and review))
            if visible:
                wanted.add(iid)
            else:
                if iid in self.tree.selection():
                    self.tree.selection_remove(iid)
                wanted.discard(iid)
        if wanted != attached:
            self.tree.set_children('',*sorted(wanted,key=int))
        self.tree.tag_configure('review',foreground='#e2b46c')

    def source_hover(self,event):
        iid=self.tree.identify_row(event.y)
        key=str(self.app.files[int(iid)]) if iid else None
        pending=getattr(self.app,'pending_batch_source',None)
        active=bool(key and self.tree.identify_column(event.x)=='#2' and
                    self.available_sources.get(key,False) and
                    not (pending is not None and pending[1]==key))
        hovered=iid if active else None
        if hovered == self.hover_source_iid:
            return
        self.hover_source_iid=hovered
        self.tree.configure(cursor='hand2' if active else '')
        self.source_hint.hide()
        if active:
            self.source_hint.show((event.x,event.y))

    def switch_source(self,event):
        iid=self.tree.identify_row(event.y)
        if not iid or self.tree.identify_column(event.x) != '#2':
            return
        key=str(self.app.files[int(iid)])
        available=self.available_sources.get(key,False)
        if not available:
            return 'break'
        self.source_hint.hide()
        self.hover_source_iid=None
        self.app.switch_photo_source(iid)
        return 'break'
