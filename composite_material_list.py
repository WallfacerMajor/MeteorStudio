"""Material navigation, colour tags and presentation-only multi-filtering."""
from __future__ import annotations
import tkinter as tk
import time
from tkinter import ttk
from tkinter import font as tkfont
from pathlib import Path
from action_icons import ActionHint

MATERIAL_COLORS = ("none", "red", "orange", "yellow", "green", "blue", "purple")
COLOR_LABELS = {"none":"无颜色","red":"红","orange":"橙","yellow":"黄","green":"绿","blue":"蓝","purple":"紫"}
# Emoji colour glyphs are rendered as monochrome/striped symbols by the
# Windows Tk font used by the app.  Use a real PhotoImage dot in the file
# column so it stays independent from review/status text colour.
COLOR_DOTS = {name: "" for name in MATERIAL_COLORS}
COLOR_HEX = {"red": "#e85d5d", "orange": "#e99b45", "yellow": "#d9b84a",
             "green": "#58b875", "blue": "#64a4e8", "purple": "#ba82e8"}
SOURCE_FILTERS = ("对齐图", "原始图")
STATUS_FILTERS = ("有蒙版", "无蒙版", "混合来源", "需复查")


def middle_elide(name, budget, font):
    """Keep a file's identifying suffix visible in a narrow material list."""
    if font.measure(name) <= budget:
        return name
    tail = name[-min(6, len(name)):]
    while tail and font.measure("…" + tail) > budget:
        tail = tail[1:]
    head = ""
    for character in name[:len(name) - len(tail)]:
        if font.measure(head + character + "…" + tail) > budget:
            break
        head += character
    return head + "…" + tail

class MaterialList:
    """The one filter authority; it never changes composition/export data."""
    def __init__(self, parent, app):
        self.app=app; self.source_filters=set(); self.status_filters=set(); self.color_filters=set()
        # Keep the Tk variables as well as the sets.  ``reset`` is called when
        # opening a different batch and must not leave a checked menu item that
        # no longer affects the list.
        self.filter_variables = {}
        self.filter_buttons = {}
        self.filter_menus = {}
        self.active_color_menu = None
        self.match_all=tk.BooleanVar(value=False); self.search=tk.StringVar()
        filters=ttk.Frame(parent); filters.pack(fill="x")
        menu_row=ttk.Frame(filters); menu_row.pack(fill="x")
        self._filter_menu(menu_row,"来源",self.source_filters,SOURCE_FILTERS)
        self._filter_menu(menu_row,"状态",self.status_filters,STATUS_FILTERS)
        search_row=ttk.Frame(filters); search_row.pack(fill="x",pady=(3,0))
        self._filter_menu(search_row,"颜色",self.color_filters,MATERIAL_COLORS[1:],COLOR_LABELS)
        ttk.Label(search_row,text="搜索").pack(side="left",padx=(3,2))
        ttk.Entry(search_row,textvariable=self.search,width=6).pack(side="left",fill="x",expand=True)
        self.search.trace_add("write",lambda *_:self.refresh(visibility_only=True)); self.summary=tk.StringVar(value="0 张 / 0 颗")
        summary_row=ttk.Frame(filters); summary_row.pack(fill="x",pady=(3,0))
        ttk.Checkbutton(summary_row,text="全匹配",variable=self.match_all,
                        command=lambda:self.refresh(visibility_only=True)).pack(side="left")
        ttk.Label(summary_row,textvariable=self.summary,style="Muted.TLabel").pack(side="right")
        self.tree=ttk.Treeview(parent,columns=("source","color","switch","status"),show="tree headings",selectmode="browse")
        for col,title,width in (("#0","文件",58),("source","源",30),("color","",14),("switch","切换",40),("status","颗",32)):
            self.tree.heading(col,text=title); self.tree.column(col,width=width,minwidth=18 if col in {"color","switch"} else 30,stretch=col=="#0",anchor="w" if col=="#0" else "center")
        self.tree.pack(fill="both",expand=True,pady=4); self.tree.bind("<ButtonRelease-1>",self._tree_click,add=True); self.tree.bind("<ButtonPress-3>",self._color_context,add=True); self.tree.bind("<Motion>",self.source_hover,add=True)
        self._filename_font = tkfont.nametofont("TkDefaultFont", root=parent)
        self._filename_cache = {}
        self._filename_after = None
        self.tree.bind("<Configure>", self._schedule_filename_refresh, add=True)
        self.tree.bind("<Configure>", self._fit_visible_columns, add=True)
        horizontal = ttk.Scrollbar(parent, orient="horizontal", command=self.tree.xview)
        self.horizontal_scrollbar = horizontal
        horizontal.pack(side="bottom", fill="x", before=self.tree)
        def update_horizontal(first, last):
            horizontal.set(first, last)
            if float(first) <= 0 and float(last) >= 1:
                horizontal.pack_forget()
            elif not horizontal.winfo_manager():
                horizontal.pack(side="bottom", fill="x", before=self.tree)
        self.tree.configure(xscrollcommand=update_horizontal)
        self.color_images = self._make_color_images()
        self.available_sources={}; self.hover_source_iid=None; self.source_hint=ActionHint(self.tree,"切换本图全部流星的实际合成来源")
        self.row_hint=ActionHint(self.tree, "")
        self.hover_row=None
        self.remove_hint=ActionHint(self.tree,"从项目移除素材（Delete）；不会删除原始或对齐文件")
        self.tree.bind("<Delete>",lambda _event:(self.remove_hint.show(),None)[1],add=True)

    def _fit_visible_columns(self, event=None):
        width = int(getattr(event, 'width', self.tree.winfo_width()))
        fixed = sum(int(self.tree.column(column, 'width')) for column in ('source', 'color', 'switch', 'status'))
        # Leave breathing room after the final count header at high DPI.
        name_width = max(35, width - fixed - 16)
        if int(self.tree.column('#0', 'width')) != name_width:
            self.tree.column('#0', width=name_width, stretch=False)

    def _make_color_images(self):
        """Use real dots, independent from status/row foreground colours."""
        result = {}
        for name, colour in COLOR_HEX.items():
            image = tk.PhotoImage(master=self.tree, width=12, height=12)
            image.put("#292929", to=(0, 0, 12, 12))
            for y in range(12):
                for x in range(12):
                    if (x - 5.5) ** 2 + (y - 5.5) ** 2 <= 19:
                        image.put(colour, to=(x, y))
            result[name] = image
        return result

    def _filter_menu(self,parent,title,target,choices,labels=None):
        # Filters are navigation conditions, not toolbar actions.  Keep their
        # short labels visible instead of letting the global action-icon pass
        # turn all three into the same sliders glyph.
        visible_title = "色标" if title == "颜色" else title
        button=ttk.Menubutton(parent,text=visible_title,width=5)
        button._keep_text_action = True
        menu=tk.Menu(button,tearoff=0)
        self.filter_buttons[title] = button
        self.filter_menus[title] = menu
        for value in choices:
            var=tk.BooleanVar(value=False)
            def toggle(v=value,variable=var):
                (target.add if variable.get() else target.discard)(v); self.refresh(visibility_only=True)
            menu.add_checkbutton(label=(labels or {}).get(value,value),variable=var,command=toggle)
            self.filter_variables[(title, value)] = var
        button.configure(menu=menu); button.pack(side="left",padx=(0,2))
        hint = ActionHint(button, f"筛选{title}（可多选；默认满足任一条件）")
        button.bind("<Enter>", lambda _event, h=hint: h.delay(), add=True)
        button.bind("<Leave>", lambda _event, h=hint: h.hide(), add=True)

    def source_label(self,key):
        app=self.app
        return "原始图" if app._alignment_requires_original(key) or key in app.use_original_sources or key not in app.original_sources else "对齐图"

    def metadata(self,key):
        strokes=self.app.strokes.get(key,[]); marks=[s for s in strokes if not s.erase and s.points]
        count=len({s.group_id or f"stroke:{i}" for i,s in enumerate(strokes) if not s.erase and s.points}); modes={s.source_mode for s in marks}
        return {"source":self.source_label(key),"has_mask":bool(marks),"mixed":len(modes)>1,"review":"需复查" in self.app.alignment_statuses.get(key,""),"color":self.app.material_color_tags.get(key,"none"),"meteors":count}

    def _row_signature(self,key):
        """Fields that can change a row's metadata without a file-list change."""
        app=self.app
        original=app.original_sources.get(key)
        return (tuple((stroke.erase,bool(stroke.points),stroke.group_id,stroke.source_mode)
                      for stroke in app.strokes.get(key,())),
                app.alignment_statuses.get(key,""),app.material_color_tags.get(key,"none"),
                key in app.use_original_sources,str(original) if original is not None else None)

    def _filename_text(self, name):
        budget = max(28, int(self.tree.column("#0", "width")) - 30)
        key = (name, budget)
        cached = self._filename_cache.get(key)
        if cached is not None:
            return cached
        label = middle_elide(name, budget, self._filename_font)
        if len(self._filename_cache) > 4096:
            self._filename_cache.clear()
        self._filename_cache[key] = label
        return label

    def _schedule_filename_refresh(self, _event=None):
        if self._filename_after is not None:
            self.tree.after_cancel(self._filename_after)
        self._filename_after = self.tree.after(50, self._refresh_filename_text)

    def _refresh_filename_text(self):
        self._filename_after = None
        for iid in self.tree.get_children():
            index = int(iid)
            if index < len(self.app.files):
                self.tree.item(iid, text=self._filename_text(self.app.files[index].name))

    def _filter_state(self):
        return (self.search.get().strip().casefold(), frozenset(self.source_filters),
                frozenset(self.status_filters), frozenset(self.color_filters), self.match_all.get())

    def _matches(self,path,metadata,filter_state):
        query,sources,statuses,colors,match_all=filter_state
        if query and query not in path.name.casefold(): return False
        categories=[]
        if sources: categories.append(metadata["source"] in sources)
        if statuses: categories.append(any(("有蒙版" in statuses and metadata["has_mask"],
                                           "无蒙版" in statuses and not metadata["has_mask"],
                                           "混合来源" in statuses and metadata["mixed"],
                                           "需复查" in statuses and metadata["review"])))
        if colors: categories.append(metadata["color"] in colors)
        return not categories or (all(categories) if match_all else any(categories))

    def filtered_keys(self):
        filter_state=self._filter_state(); result=[]
        for path in self.app.files:
            key=str(path); m=self.metadata(key)
            if self._matches(path,m,filter_state): result.append(key)
        return result

    def _write_row(self,index,path,key,metadata):
        app=self.app; iid=str(index)
        detail=str(metadata["meteors"]) if metadata["has_mask"] else "—"
        available=key in app.original_sources and app.original_sources[key].is_file()
        self.available_sources[key]=available
        pending=getattr(app,"pending_batch_source",None)
        action="…" if pending and pending[1]==key else ("换源" if available else "")
        self.tree.item(iid,text=self._filename_text(path.name),image=self.color_images.get(metadata["color"],""),
                       values=("原始" if metadata["source"]=="原始图" else "对齐",
                               COLOR_DOTS.get(metadata["color"],"·"),action,detail),
                       tags=("review",) if metadata["review"] else ())

    def _sync_pending_after_navigation(self,previous,filter_state):
        pending=getattr(self.app,"pending_batch_source",None)
        latest=pending[1] if pending else None
        if latest!=previous:
            for key in dict.fromkeys((previous,latest)):
                if key is not None and key in self._key_index:
                    self._refresh_one(key,filter_state)
        self._pending_key=latest

    def reset(self):
        self.available_sources.clear(); self.hover_source_iid=None; self.source_hint.hide(); self.row_hint.hide(); self.hover_row=None
        self._known_paths=None
        self.source_filters.clear(); self.status_filters.clear(); self.color_filters.clear()
        for variable in self.filter_variables.values():
            variable.set(False)
        self.match_all.set(False); self.search.set("")

    def refresh(self,only_key=None,visibility_only=False):
        app=self.app; paths=tuple(str(path) for path in app.files); filter_state=self._filter_state()
        if (only_key is not None and getattr(self,"_known_paths",None)==paths
                and getattr(self,"_filter_snapshot",None)==filter_state
                and only_key in getattr(self,"_key_index",{})):
            pending=getattr(app,"pending_batch_source",None)
            pending_key=pending[1] if pending else None
            previous_pending=getattr(self,"_pending_key",None)
            if previous_pending!=pending_key:
                for affected in dict.fromkeys((previous_pending,pending_key)):
                    if affected is not None and affected!=only_key and affected in self._key_index:
                        self._refresh_one(affected,filter_state)
            self._refresh_one(only_key,filter_state)
            self._sync_pending_after_navigation(pending_key,filter_state)
            return
        if (only_key is None and getattr(self,"_known_paths",None)==paths
                and (visibility_only or getattr(self,"_filter_snapshot",None)!=filter_state)
                and len(getattr(self,"_row_signatures",{}))==len(paths)
                and all(self._row_signatures[key]==self._row_signature(key) for key in paths)):
            # Search and filter controls change only visibility. Keep the
            # freshly maintained row metadata and source buttons intact.
            app.tree_selection_suppress_until=time.monotonic()+.2
            wanted=[]; visible_keys=[]; meteors=0
            for index,path in enumerate(app.files):
                key=str(path); metadata=self._row_metadata[key]
                if self._matches(path,metadata,filter_state):
                    wanted.append(str(index));visible_keys.append(key)
                    meteors+=metadata["meteors"]
            self._filter_snapshot=filter_state
            self._publish_visibility(wanted,visible_keys,meteors,filter_state)
            return
        app.tree_selection_suppress_until=time.monotonic()+.2
        wanted=[]; meteors=0; self.known_rows=[str(i) for i in range(len(app.files))]
        metadata_by_key={}; signatures={}; visible_keys=[]
        for i,path in enumerate(app.files):
            iid,key=str(i),str(path)
            if not self.tree.exists(iid): self.tree.insert("","end",iid=iid)
            m=self.metadata(key)
            metadata_by_key[key]=m;signatures[key]=self._row_signature(key)
            self._write_row(i,path,key,m)
            if self._matches(path,m,filter_state): wanted.append(iid); visible_keys.append(key); meteors+=m["meteors"]
        self.tree.tag_configure("review",foreground="#e2b46c")
        self._known_paths=paths; self._filter_snapshot=filter_state
        self._key_index={key:index for index,key in enumerate(paths)}
        self._row_metadata=metadata_by_key;self._row_signatures=signatures
        pending=getattr(app,"pending_batch_source",None)
        self._pending_key=pending[1] if pending else None
        self._publish_visibility(wanted,visible_keys,meteors,filter_state)

    def _publish_visibility(self,wanted,visible_keys,meteors,filter_state):
        app=self.app
        visible_ids=set(wanted)
        for iid in self.tree.selection():
            if iid not in visible_ids:self.tree.selection_remove(iid)
        if tuple(wanted)!=self.tree.get_children():
            self.tree.set_children("",*wanted)
        self._visible_keys=visible_keys;self._visible_meteors=meteors
        pending = getattr(app, "screening_source_paths", []) if not wanted else []
        self.summary.set(
            f"已带入 {len(pending)} 张 · 待配底图" if pending
            else f"{len(wanted)} 张 / {meteors} 颗"
        )
        update_scope = getattr(app, "_refresh_batch_scope_summary", None)
        if update_scope is not None:
            update_scope(len(wanted), meteors)
        update_navigation = getattr(app, "_refresh_canvas_navigation", None)
        if update_navigation is not None:
            # Filtering only changes this browser and its batch scope.  When
            # it hides the current row, navigation moves to the nearest visible
            # material; export/composition collections are never touched.
            update_navigation(ensure_visible=getattr(app, "current_path", None) is not None,
                              visible_keys=visible_keys)
        self._sync_pending_after_navigation(self._pending_key,filter_state)

    def _refresh_one(self,key,filter_state):
        app=self.app; index=self._key_index[key]; path=app.files[index]; iid=str(index)
        if not self.tree.exists(iid):
            self.refresh()
            return
        old=self._row_metadata[key]; was_visible=key in self._visible_keys
        m=self.metadata(key); now_visible=self._matches(path,m,filter_state)
        self._write_row(index,path,key,m)
        self._row_metadata[key]=m;self._row_signatures[key]=self._row_signature(key)
        self._visible_meteors+=(m["meteors"] if now_visible else 0)-(old["meteors"] if was_visible else 0)
        if was_visible!=now_visible:
            if was_visible:
                self._visible_keys.remove(key)
                if iid in self.tree.selection(): self.tree.selection_remove(iid)
            else:
                position=sum(self._key_index[visible]<index for visible in self._visible_keys)
                self._visible_keys.insert(position,key)
            self.tree.set_children("",*(str(self._key_index[visible]) for visible in self._visible_keys))
        visible_count=len(self._visible_keys)
        self.summary.set(f"{visible_count} 张 / {self._visible_meteors} 颗")
        update_scope=getattr(app,"_refresh_batch_scope_summary",None)
        if update_scope is not None: update_scope(visible_count,self._visible_meteors)
        if was_visible!=now_visible:
            update_navigation=getattr(app,"_refresh_canvas_navigation",None)
            if update_navigation is not None:
                update_navigation(ensure_visible=getattr(app,"current_path",None) is not None)

    def _key(self,event):
        iid=self.tree.identify_row(event.y); return str(self.app.files[int(iid)]) if iid else None
    def _color_menu(self,event,key):
        menu=tk.Menu(self.tree,tearoff=0)
        for color in MATERIAL_COLORS: menu.add_command(label=COLOR_LABELS[color],command=lambda c=color:self.app.set_material_color_tag(key,c))
        self.active_color_menu = menu
        menu.tk_popup(event.x_root,event.y_root)
    def _color_context(self,event):
        key=self._key(event)
        if key:
            if self.tree.identify_column(event.x) == "#2":
                self._color_menu(event,key)
            else:
                menu=tk.Menu(self.tree,tearoff=0)
                colours=tk.Menu(menu,tearoff=0)
                for color in MATERIAL_COLORS:
                    colours.add_command(label=COLOR_LABELS[color],command=lambda c=color:self.app.set_material_color_tag(key,c))
                menu.add_cascade(label="颜色标记",menu=colours)
                menu.add_separator()
                menu.add_command(label="从项目移除素材\tDelete",command=lambda selected=key:self.app.remove_material_from_project(selected))
                self.active_color_menu=menu
                menu.tk_popup(event.x_root,event.y_root)
        return "break"
    def _tree_click(self,event):
        key=self._key(event)
        if not key:return
        col=self.tree.identify_column(event.x)
        if col=="#2": self._color_menu(event,key); return "break"
        if col=="#3" and self.available_sources.get(key,False): self.source_hint.hide(); self.hover_source_iid=None; self.app.switch_photo_source(str(self.app.files.index(Path(key)))); return "break"
    def source_hover(self,event):
        iid=self.tree.identify_row(event.y)
        key=str(self.app.files[int(iid)]) if iid else None
        column=self.tree.identify_column(event.x)
        pending=getattr(self.app,"pending_batch_source",None)
        active=bool(key and column=="#3" and self.available_sources.get(key,False) and not(pending and pending[1]==key))
        hovered=iid if active else None
        if hovered != self.hover_source_iid:
            self.hover_source_iid=hovered
            self.tree.configure(cursor="hand2" if active else "")
            self.source_hint.hide()
            if active:self.source_hint.show((event.x,event.y))
        row=(iid,column) if key and not active else None
        if row != self.hover_row:
            self.hover_row=row
            self.row_hint.hide()
            if row:
                m=self.metadata(key)
                modes={stroke.source_mode for stroke in self.app.strokes.get(key, [])
                       if not stroke.erase and stroke.points}
                mask_source=("混合" if len(modes)>1 else
                             "原始" if "original" in modes or key not in self.app.original_sources else "对齐")
                detail=f" · 蒙版来源：{mask_source}" if m['has_mask'] else ""
                self.row_hint.text=(f"{Path(key).name} · 来源：{m['source']} · {m['meteors']} 颗流星"
                                    f"{detail} · 颜色：{COLOR_LABELS.get(m['color'], '无颜色')}")
                self.row_hint.timer=self.tree.after(450,lambda x=event.x,y=event.y:self.row_hint.show((x,y)))
