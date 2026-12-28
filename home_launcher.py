"""Task-first launcher. All image surfaces are local, cached Tk assets."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk, font as tkfont
from functools import lru_cache

from PIL import Image, ImageDraw, ImageTk

BG = "#0f1318"
INK = "#e9f0f5"
MUTED = "#a7b5c2"
BLUE = (122, 184, 232)
AMBER = (221, 176, 120)
TEAL = (117, 196, 190)
SILVER = (155, 176, 196)
PALETTE = {"star": BLUE, "video": AMBER, "color": TEAL, "silver": SILVER}


def ui_font(widget, pixels, *, bold=False):
    """Bound launcher type to the available physical canvas, independent of Tk points."""
    dpi = widget.winfo_fpixels("1i")
    factor = min(1.15, max(.90, dpi / 144.0))
    family = tkfont.nametofont("TkDefaultFont", root=widget).actual("family")
    return tkfont.Font(root=widget, family=family, size=-round(pixels * factor),
                       weight="bold" if bold else "normal")


def _rgb(value):
    return tuple(bytes.fromhex(value.lstrip("#")))


@lru_cache(maxsize=128)
def surface(width, height, kind, state, final=False):
    primary = kind == "primary"
    fill = ("#171e27" if primary else "#141a22") if state == "normal" else ("#1d2734" if primary else "#1a232e")
    stroke = ("#7cb7e4" if state == "focus" else ("#568cb8" if primary else "#4a7396") if state == "hover" else "#344a5e" if final else "#263241" if primary else "#212b37")
    scale = 3
    w, h = width * scale, height * scale
    image = Image.new("RGB", (w, h), _rgb(BG))
    layer = Image.new("RGBA", (w, h))
    d = ImageDraw.Draw(layer)
    radius = 14 * scale
    d.rounded_rectangle((2, 2, w-3, h-3), radius=radius, fill=_rgb(fill)+(255,), outline=_rgb(stroke)+(255,), width=scale)
    # A restrained, one-pixel highlight gives the rounded surface definition.
    overlay = Image.new("RGBA", (w, h))
    detail = ImageDraw.Draw(overlay)
    detail.line((radius+5, 4, w-radius-5, 4), fill=(184, 210, 225, 25), width=scale)
    for y in range(6*scale, h-6*scale, scale):
        alpha = max(0, 15 - y * 12 // max(1, h))
        detail.line((5*scale, y, w-5*scale, y), fill=(64, 91, 116, alpha), width=scale)
    image = Image.alpha_composite(image.convert("RGBA"), layer)
    image = Image.alpha_composite(image, overlay)
    out = image.resize((width, height), Image.Resampling.LANCZOS)
    return out


def icon_image(name, color, size=30):
    s = 3
    im = Image.new("RGBA", (30*s, 30*s))
    d = ImageDraw.Draw(im)
    c = (*color, 255)
    def line(points, width=2):
        d.line([(int(x*s), int(y*s)) for x,y in points], fill=c, width=width*s, joint="curve")
    def ring(box, width=2):
        d.ellipse(tuple(int(v*s) for v in box), outline=c, width=width*s)
    if name == "logo":
        line([(14,2),(17,13),(28,16),(17,19),(14,30),(11,19),(0,16),(11,13),(14,2)],1)
        ring((12,14,16,18),1)
        line([(24,2),(24,8)],1)
        line([(21,5),(27,5)],1)
    elif name == "screening":
        ring((5,4,21,20),2)
        line([(19,19),(27,27)],2)
        line([(13,8),(13,16)],1)
        line([(9,12),(17,12)],1)
    elif name == "alignment":
        for x,y,sx,sy in ((4,4,1,1),(26,4,-1,1),(4,26,1,-1),(26,26,-1,-1)):
            line([(x,y+sy*6),(x,y),(x+sx*6,y)],2)
        ring((11,11,19,19),1)
        line([(15,7),(15,23)],1)
        line([(7,15),(23,15)],1)
    elif name == "composite":
        d.rounded_rectangle((4*s,8*s,19*s,23*s),radius=2*s,outline=c,width=2*s)
        d.rounded_rectangle((10*s,4*s,26*s,19*s),radius=2*s,outline=c,width=2*s)
        line([(14,12),(18,15),(23,9)],2)
    elif name in ("video", "video_intervals"):
        d.rounded_rectangle((3*s,7*s,27*s,23*s),radius=3*s,outline=c,width=2*s)
        for x in (7,13,19,25):
            d.ellipse((x*s,9*s,(x+1)*s,10*s),fill=c)
        if name == "video_intervals": line([(12,12),(20,15),(12,19),(12,12)], 2)
        else: line([(9,16),(13,12),(16,18),(22,11)], 2)
    elif name == "white_balance":
        ring((5,5,25,25),2)
        line([(15,7),(15,23)],1)
        line([(7,15),(23,15)],1)
        ring((12,12,18,18),1)
    elif name == "light_pollution":
        line([(3,24),(8,18),(13,21),(19,13),(27,18)],2)
        d.arc((3*s,2*s,27*s,28*s),190,350,fill=c,width=2*s)
    elif name == "control_points":
        for x,y in ((6,7),(24,8),(11,23)):
            ring((x-2,y-2,x+2,y+2),1)
        line([(6,7),(24,8),(11,23),(6,7)],1)
    elif name == "star_reduction":
        ring((10,10,20,20),2)
        ring((3,3,27,27),1)
    elif name == "trails":
        for offset in (0,5,10):
            d.arc((3*s,(4+offset)*s,27*s,(26+offset)*s),200,305,fill=c,width=2*s)
    elif name == "mean":
        for x in (7,13,19): ring((x-3,9,x+4,16),1)
        line([(5,22),(25,22)],2)
    elif name == "quality":
        d.rounded_rectangle((5*s,5*s,25*s,25*s),radius=3*s,outline=c,width=2*s)
        line([(9,17),(13,21),(21,10)],2)
    elif name == "open":
        d.rounded_rectangle((4*s,8*s,26*s,23*s),radius=2*s,outline=c,width=2*s)
        line([(5,8),(12,8),(15,11),(25,11)],1)
    elif name == "settings":
        ring((7,7,23,23),2)
        ring((12,12,18,18),2)
        for x0,y0,x1,y1 in ((15,2,15,7),(15,23,15,28),(2,15,7,15),(23,15,28,15),
                             (5,5,9,9),(21,21,25,25),(5,25,9,21),(21,9,25,5)):
            line([(x0,y0),(x1,y1)],2)
    elif name == "log":
        d.rounded_rectangle((5*s,4*s,25*s,26*s),radius=2*s,outline=c,width=2*s)
        for y in (10,15,20): line([(9,y),(21,y)],1)
    else:
        ring((6,6,24,24),2)
    return im.resize((size,size),Image.Resampling.LANCZOS)


@lru_cache(maxsize=128)
def chip(width, height, fill, radius=None):
    scale = 3
    image = Image.new("RGBA", (width*scale,height*scale))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0,0,width*scale-1,height*scale-1),
                           radius=(height//2 if radius is None else radius)*scale,
                           fill=_rgb(fill)+(255,))
    return image.resize((width,height),Image.Resampling.LANCZOS)


def release_images_on_destroy(widget, *names):
    """Drop Tk image wrappers on Tk's thread before cyclic widgets reach GC."""
    def release(event):
        for name in names:
            value = getattr(event.widget, name, None)
            if isinstance(value, list):
                value.clear()
            setattr(event.widget, name, None)
    widget.bind("<Destroy>", release, add=True)


class Card(tk.Canvas):
    def __init__(self, parent, *, title, description, key, command, kind="medium", tone="star", badge="", final=False, height=102):
        super().__init__(parent, width=1, height=height, background=BG, highlightthickness=0, borderwidth=0, takefocus=True, cursor="hand2")
        self.title, self.description, self.key = title, description, key
        self._action_key = "star_reduce" if key == "star_reduction" else key
        self.command, self.kind, self.tone, self.badge, self.final = command, kind, tone, badge, final
        self._state = "normal"
        self._photo = None
        self._icon = None
        self._surface_item = None
        self.bind("<Configure>", self._render)
        self.bind("<Enter>", lambda e: self._set("focus" if self.focus_get() is self else "hover"))
        self.bind("<Leave>", lambda e: self._set("focus" if self.focus_get() is self else "normal"))
        self.bind("<FocusIn>", lambda e: self._set("focus"))
        self.bind("<FocusOut>", lambda e: self._set("normal"))
        self._pressed = False
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<Return>", lambda e: self.invoke())
        self.bind("<space>", lambda e: self.invoke())
        release_images_on_destroy(self, "_assets", "_photo", "_icon")
        self.bind("<Destroy>", lambda event: setattr(event.widget, "command", None), add=True)

    def invoke(self):
        self.command()

    def _press(self, event):
        self.focus_set()
        self._pressed = True

    def _release(self, event):
        pressed = self._pressed
        self._pressed = False
        if pressed and 0 <= event.x < self.winfo_width() and 0 <= event.y < self.winfo_height():
            self.invoke()

    def cget(self, key):
        if key == "text": return self.title
        if key == "image": return ""
        return super().cget(key)

    def _set(self, state):
        if state != self._state:
            self._state = state
            width, height = self.winfo_width(), self.winfo_height()
            if self._surface_item is not None and width >= 60:
                self._photo = ImageTk.PhotoImage(surface(width,height,"primary" if self.kind=="primary" else "secondary",state,self.final),master=self)
                self.itemconfigure(self._surface_item,image=self._photo)

    def _render(self, _event=None):
        width, height = self.winfo_width(), self.winfo_height()
        if width < 60 or height < 35: return
        self.delete("all")
        self._assets = []
        self._photo = ImageTk.PhotoImage(surface(width,height,"primary" if self.kind=="primary" else "secondary",self._state,self.final), master=self)
        self._surface_item=self.create_image(0,0,image=self._photo,anchor="nw")
        color = PALETTE[self.tone]
        self._icon = ImageTk.PhotoImage(icon_image(self.key,color,29 if self.kind=="primary" else 25),master=self)
        compact = self.kind == "micro"
        tile_size = 32 if compact and height < 55 else 38
        tile_y = (height-tile_size)//2 if compact else 30 if height>=150 and self.kind!="primary" else 20
        tile_x = 22 if self.kind == "primary" else 13
        tile_fill = {"star":"#1e3144","video":"#33291e","color":"#1b2f30","silver":"#232c36"}[self.tone]
        tile = ImageTk.PhotoImage(chip(tile_size,tile_size,tile_fill,10),master=self)
        self._assets.append(tile)
        self.create_image(tile_x,tile_y,image=tile,anchor="nw")
        self.create_image(tile_x+4,tile_y+4,image=self._icon,anchor="nw")
        font = tkfont.nametofont("TkDefaultFont", root=self).actual("family")
        if self.kind == "primary":
            badge = ImageTk.PhotoImage(chip(25,23,"#1e3144",8),master=self)
            self._assets.append(badge)
            self.create_image(67,25,image=badge,anchor="nw")
            self.create_text(78,36,text=self.badge,fill="#a9cfeb",anchor="center",font=ui_font(self,15,bold=True))
            narrow_card=width<345
            title_font=ui_font(self,20 if narrow_card else 22,bold=True)
            body_font=ui_font(self,14 if narrow_card else 16)
            title_y=57 if narrow_card else 61
            self.create_text(22,title_y,text=self.title,fill=INK,anchor="nw",font=title_font)
            body_y=title_y+title_font.metrics("linespace")+4
            description_text=self.description
            if narrow_card and self.key=="screening":
                description_text="从整夜连续原片中\n自动筛出含流星的照片"
            elif narrow_card and self.key=="composite":
                description_text="手绘蒙版、逐颗精调融合\n并导出成品"
            description=self.create_text(22,body_y,text=description_text,fill=MUTED,anchor="nw",width=max(50,width-42),font=body_font)
            bounds=self.bbox(description)
            pill_y=max(0,(bounds[3]+6) if bounds else body_y+24)
            if self.key == "screening":
                self._pill(22,pill_y,"RAW",color)
                self._pill(80,pill_y,"时序分析",color)
            elif self.key == "alignment": self._pill(22,pill_y,"Siril + PTGui",color)
            else: self._pill(22,pill_y,"16 位无损合成",color)
        elif compact:
            self.create_text(58,height/2,text=self.title,fill=INK,anchor="w",font=ui_font(self,18,bold=True))
            if self.description and width>320:
                self.create_text(width-30,height/2,text=self.description,fill=MUTED,anchor="e",font=ui_font(self,14))
        else:
            title_y=49 if height>=150 else 39
            self.create_text(58,title_y,text=self.title,fill=INK,anchor="w",font=ui_font(self,18,bold=True))
            body_font=ui_font(self,14 if height<140 else 16)
            description=self.description
            if width<300 and self.key=="video_intervals":
                description=description.replace("自动识别、空档快进与流星慢放","自动识别、空档快进\n流星慢放")
            self.create_text(20,61 if height<140 else 75,text=description,fill=MUTED,anchor="nw",width=max(40,width-40),font=body_font)
        if self.kind != "primary":
            self.create_text(width-19, (49 if height>=150 else 39) if not compact else height/2,text="›",fill="#809bad",anchor="e",font=ui_font(self,24))

    def _pill(self,x,y,label,color):
        label_font=ui_font(self,14)
        width=label_font.measure(label)+18
        bg=ImageTk.PhotoImage(chip(width,21,"#1e3144"),master=self)
        self._assets.append(bg)
        self.create_image(x,y,image=bg,anchor="nw")
        self.create_text(x+width/2,y+10,text=label,fill="#a9cfeb",anchor="center",font=label_font)


def build_home(app, menu, settings_factory):
    home = ttk.Frame(app, style="LauncherRoot.TFrame")
    home.tool_buttons = {}
    home.recent_project_buttons = []
    home._nav_columns = {"left": [], "right": []}
    frame = tk.Frame(home, bg=BG)
    frame.pack(fill="both", expand=True)
    header = tk.Frame(frame, bg=BG, height=74)
    header.pack(fill="x")
    header.pack_propagate(False)
    header_inner = tk.Frame(header,bg=BG)
    header_inner.place(x=0,y=0,height=74)
    mark = tk.Canvas(header_inner,width=40,height=43,bg=BG,highlightthickness=0)
    mark.pack(side="left",padx=(0,8),pady=10)
    mark.image = ImageTk.PhotoImage(icon_image("logo", BLUE, 36), master=mark)
    release_images_on_destroy(mark, "image")
    mark.create_image(2, 3, image=mark.image, anchor="nw")
    titlebox = tk.Frame(header_inner, bg=BG)
    titlebox.pack(side="left", pady=2)
    family=tkfont.nametofont("TkDefaultFont",root=home).actual("family")
    tk.Label(titlebox,text="星野工具箱",bg=BG,fg=INK,font=ui_font(home,24,bold=True)).pack(anchor="w")
    subtitle=tk.Label(titlebox,text="流星筛选 · 星空对齐 · 16 位融合与视频剪辑",bg=BG,fg="#8ea1b1",font=ui_font(home,15))
    subtitle.pack(anchor="w")
    actions=tk.Frame(header_inner,bg=BG)
    actions.pack(side="right")
    def load_project():
        app.load_project()
    for label, action in (("载入项目",load_project),):
        btn=ttk.Button(actions,text=label,command=action,style="Launcher.Icon.TButton",cursor="hand2")
        btn._icon=ImageTk.PhotoImage(icon_image("open",SILVER,19),master=btn)
        release_images_on_destroy(btn, "_icon")
        btn.configure(image=btn._icon,compound="left")
        btn.pack(side="left")
    settings=settings_factory(actions, label="软件设置", iconize=False)
    settings._icon=ImageTk.PhotoImage(icon_image("settings",SILVER,19),master=settings)
    release_images_on_destroy(settings, "_icon")
    settings.configure(image=settings._icon,compound="left",width=0,style="Launcher.Icon.TMenubutton")
    log_button=settings._log_access_button
    log_button._launcher_icon=ImageTk.PhotoImage(icon_image("log",SILVER,19),master=log_button)
    release_images_on_destroy(log_button, "_launcher_icon", "_log_icon")
    log_button.configure(text="运行日志",image=log_button._launcher_icon,compound="left",width=0,style="Launcher.Icon.TButton")
    settings.pack(side="right")
    canvas=tk.Canvas(frame,bg=BG,highlightthickness=0)
    home.launcher_viewport=canvas
    bar=ttk.Scrollbar(frame,orient="vertical",command=canvas.yview)
    canvas.configure(yscrollcommand=bar.set)
    canvas.pack(side="left",fill="both",expand=True)
    body=tk.Frame(canvas,bg=BG)
    body_id=canvas.create_window(0,0,window=body,anchor="nw")
    def extent(_=None):
        canvas.configure(scrollregion=canvas.bbox("all"))
        if body.winfo_reqheight()>canvas.winfo_height()+2:
            if not bar.winfo_manager():bar.pack(side="right",fill="y")
        elif bar.winfo_manager():
            bar.pack_forget()
            canvas.yview_moveto(0)
    body.bind("<Configure>",extent)
    canvas.bind("<Configure>",lambda e:(canvas.itemconfigure(body_id,width=e.width),canvas.after_idle(extent)))
    def scroll(e):
        canvas.yview_scroll(-3 if getattr(e,"delta",0)>0 or getattr(e,"num",0)==4 else 3,"units")
        return "break"
    for seq in ("<MouseWheel>","<Button-4>","<Button-5>"):
        canvas.bind(seq,scroll)
        body.bind(seq,scroll)
    shell=tk.Frame(body,bg=BG)
    shell.pack(fill="x",padx=24,pady=(7,24))
    heading_rows=[]
    def heading(parent,label,note=""):
        row=tk.Frame(parent,bg=BG)
        row.pack(fill="x",pady=(7,8))
        heading_rows.append(row)
        tk.Label(row,text=label,bg=BG,fg="#dce8ef",font=ui_font(home,18,bold=True)).pack(side="left")
        if note:tk.Label(row,text=note,bg=BG,fg="#748a9a",font=ui_font(home,15)).pack(side="right")
    heading(shell,"照片流星主流程","按顺序一步步完成，也可任选一步直接进入")
    main=tk.Frame(shell,bg=BG)
    main.pack(fill="x",pady=(0,11))
    for c in (0,2,4):main.columnconfigure(c,weight=1,uniform="main")
    for c in (1,3):main.columnconfigure(c,minsize=26)
    from toolbox import iter_tools
    lookup={spec.key:(spec,path) for spec,path in iter_tools(menu)}
    def add(parent,key,kind,tone,desc,badge="",final=False,height=102,row=0,col=0,span=1):
        spec,path=lookup[key]
        def launch():
            if getattr(home,"_opening_tool",False):return
            home._opening_tool=True
            app._launcher_focus_key=key
            try:
                app.navigate_tool(spec,path)
            finally:
                home._opening_tool=False
        card=Card(parent,title="流星合成" if key=="composite" else spec.title,description=desc,key=key,command=launch,kind=kind,tone=tone,badge=badge,final=final,height=height)
        card.grid(row=row,column=col,columnspan=span,sticky="nsew",padx=4,pady=4)
        for seq in ("<MouseWheel>","<Button-4>","<Button-5>"):
            card.bind(seq,scroll)
        home.tool_buttons[key]=card
        return card
    add(main,"screening","primary","star","从整夜连续原片中自动筛出含流星的照片","01",height=163,col=0)
    add(main,"alignment","primary","star","自动匹配星点并生成 16 位对齐图层","02",height=163,col=2)
    add(main,"composite","primary","star","手绘蒙版、逐颗精调融合并导出成品","03",True,height=163,col=4)
    arrows=[]
    for column in (1,3):
        arrow=tk.Label(main,text="→",bg=BG,fg="#476a84",font=ui_font(home,19))
        arrow.grid(row=0,column=column,sticky="nsew")
        arrows.append(arrow)
    bottom=tk.Frame(shell,bg=BG)
    bottom.pack(fill="x")
    bottom.columnconfigure(0,weight=56,uniform="lower")
    bottom.columnconfigure(1,weight=44,uniform="lower")
    left=tk.Frame(bottom,bg=BG)
    right=tk.Frame(bottom,bg=BG)
    left.grid(row=0,column=0,sticky="nsew",padx=(0,8))
    right.grid(row=0,column=1,sticky="nsew",padx=(8,0))
    def pair(parent):
        grid=tk.Frame(parent,bg=BG)
        grid.pack(fill="x")
        for c in range(2):grid.columnconfigure(c,weight=1,uniform="pair")
        return grid
    heading(left,"视频流星处理")
    video=pair(left)
    add(video,"video_intervals","medium","video","实拍长视频\n自动识别、空档快进与流星慢放",height=166,col=0)
    add(video,"video","medium","video","延时照片视频\n流星停留、拖尾与同屏叠影",height=166,col=1)
    heading(left,"色彩与画质")
    colors=pair(left)
    add(colors,"white_balance","medium","color","中性取样 · 机身预设\n整组 16 位导出",height=166,col=0)
    add(colors,"light_pollution","medium","color","平滑去除底部光害\n保护地景与星云",height=166,col=1)
    heading(right,"实验室与接片辅助")
    lab=pair(right)
    for key,row,col,desc in (("star_reduction",0,0,""),("trails",0,1,""),("mean",1,0,""),("quality",1,1,""),("control_points",2,0,"整组接片打点")):
        add(lab,key,"micro","silver",desc,height=70 if desc else 58,row=row,col=col,span=2 if key=="control_points" else 1)
    heading(right,"最近项目")
    recent=app._recent_project_paths()[:3]
    home._recent_labels=[]
    recent_box=tk.Canvas(right,height=144,bg=BG,highlightthickness=0)
    release_images_on_destroy(recent_box, "_photo")
    recent_box.pack(fill="x",padx=4,pady=(0,4))
    recent_inner=tk.Frame(recent_box,bg="#141a22")
    recent_window=recent_box.create_window(9,8,window=recent_inner,anchor="nw")
    def draw_recent(event):
        recent_box.delete("surface")
        recent_box._photo=ImageTk.PhotoImage(surface(event.width,event.height,"secondary","normal"),master=recent_box)
        recent_box.create_image(0,0,image=recent_box._photo,anchor="nw",tags="surface")
        recent_box.tag_lower("surface")
        recent_box.itemconfigure(recent_window,width=max(1,event.width-18))
    recent_box.bind("<Configure>",draw_recent)
    if recent:
        for path in recent:
            name=path.name.removesuffix(".project.json") if path.name.endswith(".project.json") else path.name
            row=tk.Frame(recent_inner,bg="#141a22",height=24)
            row.pack(fill="x")
            btn=ttk.Button(row,text=name,command=lambda p=path:app._load_project_path(p),style="Launcher.Recent.TButton",cursor="hand2")
            btn.pack(side="left",fill="x",expand=True)
            folder=tk.Label(row,text=path.parent.name,bg="#141a22",fg="#8298a9",font=ui_font(home,15))
            arrow=tk.Label(row,text="›",bg="#141a22",fg="#8298a9",font=ui_font(home,22))
            arrow.pack(side="right",padx=(5,9))
            folder.pack(side="right")
            for target in (row,folder,arrow):
                target.bind("<Button-1>",lambda e,b=btn:b.invoke())
            home.recent_project_buttons.append(btn)
            home._recent_labels.append((btn,name,folder,path.parent.name))
            from action_icons import ActionHint
            btn._action_hint_text=str(path)
            btn._action_hint=ActionHint(btn)
    else:
        row=tk.Frame(recent_inner,bg="#141a22")
        row.pack(fill="x",pady=50)
        home._empty_recent_row=row
        tk.Label(row,text="暂无最近项目",bg="#141a22",fg="#8b9eac",font=ui_font(home,15)).pack(side="left",padx=10)
        open_project=tk.Canvas(row,width=146,height=27,bg="#141a22",highlightthickness=0,cursor="hand2",takefocus=True)
        release_images_on_destroy(open_project, "_bg")
        def paint_open(focused=False):
            open_project.delete("all")
            fill="#2a4860" if focused else "#1e3144"
            open_project._bg=ImageTk.PhotoImage(chip(146,27,fill,9),master=open_project)
            open_project.create_image(0,0,image=open_project._bg,anchor="nw")
            open_project.create_text(73,13,text="打开项目文件…",fill="#c5e1f4" if focused else "#a8cae2",font=ui_font(home,15))
        paint_open()
        open_project.pack(side="right",padx=8)
        home._empty_project_button=open_project
        open_project.bind("<Button-1>",lambda event:(open_project.focus_set(),load_project()))
        open_project.bind("<Return>",lambda event:load_project())
        open_project.bind("<space>",lambda event:load_project())
        open_project.bind("<FocusIn>",lambda event:paint_open(True))
        open_project.bind("<FocusOut>",lambda event:paint_open(False))
        for seq in ("<MouseWheel>","<Button-4>","<Button-5>"):
            open_project.bind(seq,scroll)
    order=["screening","alignment","composite","video_intervals","video","white_balance","light_pollution","star_reduction","trails","mean","quality","control_points"]
    positions={"screening":(0,0),"alignment":(0,1),"composite":(0,2),
               "video_intervals":(1,0),"video":(1,1),"white_balance":(2,0),"light_pollution":(2,1),
               "star_reduction":(1,2),"trails":(1,3),"mean":(2,2),"quality":(2,3),"control_points":(3,2)}
    def move_focus(key, direction):
        if getattr(home,"_narrow",False):
            target=order[max(0,min(len(order)-1,order.index(key)+(-1 if direction in ("Up","Left") else 1)))]
        else:
            row,col=positions[key]
            if direction=="Up": choices=[k for k,(r,c) in positions.items() if r<row]
            elif direction=="Down": choices=[k for k,(r,c) in positions.items() if r>row]
            elif direction=="Left": choices=[k for k,(r,c) in positions.items() if c<col]
            else: choices=[k for k,(r,c) in positions.items() if c>col]
            target=min(choices,key=lambda k:abs(positions[k][0]-row)*5+abs(positions[k][1]-col)) if choices else key
        home.tool_buttons[target].focus_set()
        return "break"
    for key in order:
        widget=home.tool_buttons[key]
        for direction in ("Up","Left","Down","Right"):
            widget.bind(f"<{direction}>",lambda e,k=key,d=direction:move_focus(k,d))
        def reveal(e,w=widget):
            top=w.winfo_rooty()-canvas.winfo_rooty()
            bottom=top+w.winfo_height()
            current=canvas.canvasy(0)
            total=max(1,body.winfo_height())
            if bottom>canvas.winfo_height()-5:
                canvas.yview_moveto((current+bottom-canvas.winfo_height()+5)/total)
            elif top<5:
                canvas.yview_moveto(max(0,current+top-5)/total)
        widget.bind("<FocusIn>",reveal,add=True)
    for button in home.recent_project_buttons:
        button.bind("<FocusIn>",lambda event,w=button: reveal(event,w),add=True)
        for seq in ("<MouseWheel>","<Button-4>","<Button-5>"):
            button.bind(seq,scroll)
    if hasattr(home,"_empty_project_button"):
        empty_button=home._empty_project_button
        empty_button.bind("<FocusIn>",lambda event: reveal(event,empty_button),add=True)
    def reflow(e):
        width=e.width
        inset=max(16,(width-1160)//2)
        shell.pack_configure(padx=(inset,inset))
        compact_height=800<=width<1100
        shell.pack_configure(pady=(7,12 if compact_height else 24))
        recent_box.configure(height=120 if compact_height else 144)
        if hasattr(home,"_empty_recent_row"):
            home._empty_recent_row.pack_configure(pady=38 if compact_height else 50)
        for key in ("screening","alignment","composite"):
            home.tool_buttons[key].configure(height=172 if compact_height else 163)
        for row in heading_rows:
            row.pack_configure(pady=(4,5) if compact_height else (7,8))
        for key in ("star_reduction","trails","mean","quality"):
            home.tool_buttons[key].configure(height=49 if compact_height else 58)
        home.tool_buttons["control_points"].configure(height=58 if compact_height else 70)
        for key in ("video_intervals","video","white_balance","light_pollution"):
            home.tool_buttons[key].configure(height=128 if compact_height else 166)
        header_inner.place_configure(x=inset,width=max(0,width-2*inset))
        if width<850:
            subtitle.pack_forget()
        elif not subtitle.winfo_manager():
            subtitle.pack(anchor="w")
        text_font=ui_font(home,15)
        name_limit=220 if width>=1100 else 160 if width>=800 else max(110,width-340)
        for button,name,folder,folder_name in home._recent_labels:
            def fit(value,limit):
                if text_font.measure(value)<=limit:
                    return value
                shortened=value
                while shortened and text_font.measure(shortened+"…")>limit:
                    shortened=shortened[:-1]
                return shortened+"…"
            button.configure(text=fit(name,name_limit))
            folder.configure(text=fit(folder_name,115 if width>=1100 else 80))
        narrow=width<800
        if narrow==getattr(home,"_narrow",None):return
        home._narrow=narrow
        if narrow:
            main.columnconfigure(1,minsize=0)
            main.columnconfigure(3,minsize=0)
            for arrow in arrows:
                arrow.grid_remove()
            for i,key in enumerate(("screening","alignment","composite")):
                home.tool_buttons[key].grid_configure(row=i,column=0,columnspan=5)
            for grid,keys in ((video,("video_intervals","video")),(colors,("white_balance","light_pollution")),(lab,("star_reduction","trails","mean","quality","control_points"))):
                for i,key in enumerate(keys):
                    home.tool_buttons[key].grid_configure(row=i,column=0,columnspan=2)
            left.grid_configure(row=0,column=0,columnspan=2,padx=0)
            right.grid_configure(row=1,column=0,columnspan=2,padx=0)
        else:
            main.columnconfigure(1,minsize=26)
            main.columnconfigure(3,minsize=26)
            for arrow in arrows:
                arrow.grid()
            for i,key in enumerate(("screening","alignment","composite")):
                home.tool_buttons[key].grid_configure(row=0,column=i*2,columnspan=1)
            for grid,keys in ((video,("video_intervals","video")),(colors,("white_balance","light_pollution"))):
                for i,key in enumerate(keys):
                    home.tool_buttons[key].grid_configure(row=0,column=i,columnspan=1)
            for i,key in enumerate(("star_reduction","trails","mean","quality")):
                home.tool_buttons[key].grid_configure(row=i//2,column=i%2,columnspan=1)
            home.tool_buttons["control_points"].grid_configure(row=2,column=0,columnspan=2)
            left.grid_configure(row=0,column=0,columnspan=1,padx=(0,8))
            right.grid_configure(row=0,column=1,columnspan=1,padx=(8,0))
    canvas.bind("<Configure>",reflow,add=True)
    selected=getattr(app,"_launcher_focus_key",None)
    if selected in home.tool_buttons:
        home.after(50,lambda:home.tool_buttons[selected].focus_force() if home.winfo_exists() and home.winfo_ismapped() else None)
    def release_home(event):
        owner = event.widget
        for card in owner.tool_buttons.values():
            card.command = None
        owner.tool_buttons.clear()
        owner.recent_project_buttons.clear()
        owner._recent_labels.clear()
    home.bind("<Destroy>", release_home, add=True)
    return home
