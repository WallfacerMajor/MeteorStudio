"""Shared night-sky palette for all Tk workspaces, without changing image pixels."""
from tkinter import ttk
from tkinter import font as tkfont
import tkinter as tk
import sys


def apply_theme(root):
    from app_icon import install_icon
    install_icon(root)
    families = set(tkfont.families(root))
    family = next((name for name in ("Noto Sans SC", "Noto Sans CJK SC", "PingFang SC", "Microsoft YaHei UI", "Segoe UI") if name in families), tkfont.nametofont('TkDefaultFont', root=root).actual('family'))
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
        tkfont.nametofont(name, root=root).configure(family=family, size=10)
    style = ttk.Style(root)
    style.theme_use("clam")
    bg, panel, field = "#25292d", "#30363b", "#1e2428"
    text, muted, accent = "#e8ecef", "#aebbc3", "#92bfd9"
    root.configure(background=bg)
    root.option_add("*Background", bg)
    root.option_add("*Foreground", text)
    root.option_add("*selectBackground", "#38566a")
    root.option_add("*selectForeground", "#ffffff")
    root.option_add("*Text.background", field)
    root.option_add("*Text.insertBackground", text)
    root.option_add("*Listbox.background", field)
    root.option_add("*TCombobox*Listbox.background", field)
    root.option_add("*Menu.font", 'TkMenuFont')
    # Windows draws native popup menus outside ttk's theme. A global light
    # foreground on its system light background makes their entries invisible.
    if sys.platform == 'win32':
        menu_colors = dict(background='SystemMenu', foreground='SystemMenuText',
                           activeBackground='SystemHighlight', activeForeground='SystemHighlightText',
                           disabledForeground='SystemGrayText', selectColor='SystemMenuText')
    else:
        menu_colors = dict(background=panel, foreground=text,
                           activeBackground='#405b7a', activeForeground='#ffffff',
                           disabledForeground=muted, selectColor=text)
    for option, value in menu_colors.items():
        root.option_add(f'*Menu.{option}', value)
    style.configure(".", background=bg, foreground=text, bordercolor="#3b3e42", lightcolor=panel, darkcolor=panel, troughcolor=field, selectbackground="#38566a", selectforeground="#ffffff")
    style.configure("TButton", background=panel, borderwidth=1, relief="flat", lightcolor=panel, darkcolor=panel, padding=(8, 4), focusthickness=1, focuscolor=accent)
    style.map("TButton", background=[("disabled", bg), ("pressed", "#38566a"), ("active", "#3b4045")], foreground=[("disabled", "#78818a")], bordercolor=[("focus", accent), ("active", "#5a6873")])
    style.configure("Accent.TButton", foreground=accent)
    style.configure("Primary.TButton", background="#405f75", foreground="#ffffff", borderwidth=1, bordercolor="#5a7e96", padding=(10, 5))
    style.map("Primary.TButton", background=[("disabled", panel), ("pressed", "#365368"), ("active", "#4b718d")], foreground=[("disabled", "#858585"), ("!disabled", "#ffffff")])
    style.configure("Quiet.TButton", background=bg, borderwidth=0, padding=(8, 4))
    style.configure("Icon.TButton", padding=(4, 3))
    style.configure("Primary.Icon.TButton", background="#496c96", padding=(4, 3))
    style.map("Primary.Icon.TButton", background=[("disabled", bg), ("pressed", "#3e5c80"), ("active", "#587ead")])
    style.configure("Icon.TMenubutton", padding=(4, 3))
    style.configure("Icon.Toolbutton", padding=(4, 3))
    style.configure("Toolbutton", background=panel, foreground=text, padding=(8, 4), borderwidth=0)
    style.map("Toolbutton", background=[("disabled", bg), ("selected", "#38566a"), ("active", "#3b4045")],
              foreground=[("disabled", "#858585"), ("!disabled", text)])
    style.configure("Section.TLabel", foreground=text, font=(family, 10, "bold"))
    style.configure("LauncherRoot.TFrame", background="#15191f")
    style.configure("LauncherHeader.TFrame", background="#15191f")
    style.configure("LauncherHeader.TLabel", background="#15191f")
    style.configure("LauncherTitle.TLabel", background="#15191f", foreground="#e8edf2", font=(family, 18, "bold"))
    style.configure("LauncherSection.TLabel", background="#15191f", foreground="#b5c9d7", font=(family, 9, "bold"))
    style.configure("LauncherRow.TFrame", background="#171d23")
    style.configure("LauncherRowHover.TFrame", background="#22313c")
    style.configure("LauncherGlyph.TLabel", background="#171d23")
    style.configure("LauncherGlyphActive.TLabel", background="#22313c")
    style.configure("LauncherNumber.TLabel", background="#171d23", foreground="#7192a8",
                    font=(family, 9))
    style.configure("LauncherNumberActive.TLabel", background="#22313c", foreground="#abd2e8",
                    font=(family, 9))
    style.configure("LauncherDetail.TLabel", background="#171d23", foreground="#91a6b4",
                    font=(family, 9))
    style.configure("LauncherDetailActive.TLabel", background="#22313c", foreground="#c7d9e5",
                    font=(family, 9))
    style.configure("LauncherChevron.TLabel", background="#171d23", foreground="#64839a",
                    font=(family, 15))
    style.configure("LauncherChevronActive.TLabel", background="#22313c", foreground="#bed9e9",
                    font=(family, 15))
    style.configure("LauncherRow.TButton", background="#171d23", foreground="#e5ecf2",
                    borderwidth=0, relief="flat", anchor="w", padding=(7, 9),
                    font=(family, 10, "bold"), focuscolor="#171d23", focusthickness=0)
    # The row owns the focus outline; clam's nested Button.focus would only
    # frame the text button and leave the detail/chevron outside it.
    style.layout("LauncherRow.TButton", [
        ("Button.padding", {"sticky": "nswe", "children": [
            ("Button.label", {"sticky": "nswe"})]})])
    style.map("LauncherRow.TButton", background=[("pressed", "#304656"), ("active", "#22313c"),
                                                  ("focus", "#22313c")],
              foreground=[("active", "#ffffff"), ("focus", "#ffffff")],
              bordercolor=[("focus", "#22313c")])
    style.configure("LauncherRowActive.TButton", background="#22313c", foreground="#ffffff",
                    borderwidth=0, relief="flat", anchor="w", padding=(7, 9),
                    font=(family, 10, "bold"), focuscolor="#22313c", focusthickness=0)
    style.layout("LauncherRowActive.TButton", style.layout("LauncherRow.TButton"))
    style.configure("Launcher.Icon.TButton", background="#15191f", borderwidth=0, padding=(7, 5))
    style.map("Launcher.Icon.TButton", background=[("active", "#283540"), ("pressed", "#304656")])
    style.configure("Launcher.Icon.TMenubutton", background="#15191f", borderwidth=0, padding=(7, 5))
    style.map("Launcher.Icon.TMenubutton", background=[("active", "#283540"), ("pressed", "#304656")])
    style.configure("Value.TLabel", foreground=text, anchor="e")
    style.configure("Editor.Horizontal.TScale", borderwidth=0, troughcolor="#485259", background=bg, sliderlength=14, sliderthickness=12)
    style.configure("Thin.Horizontal.TProgressbar", thickness=3, borderwidth=0)
    style.configure("TMenubutton", background=bg, borderwidth=0, padding=(7, 3), arrowcolor=muted)
    style.map("TMenubutton", background=[("disabled", bg), ("pressed", "#344a59"), ("active", "#3b4045")],
              foreground=[("disabled", "#858585"), ("!disabled", text)],
              arrowcolor=[("disabled", "#858585"), ("!disabled", muted)])
    style.configure("Horizontal.TSeparator", background="#3b3e42", borderwidth=0)
    style.configure("Vertical.TSeparator", background="#3b3e42", borderwidth=0)
    style.configure("TEntry", fieldbackground=field, insertcolor=text, padding=5, borderwidth=1)
    style.configure("TSpinbox", fieldbackground=field, insertcolor=text, arrowsize=14, padding=4)
    style.configure("TCombobox", fieldbackground=field, arrowcolor=text, padding=4)
    for name in ("TEntry", "TCombobox", "TSpinbox"):
        style.map(name, fieldbackground=[("readonly", panel), ("disabled", bg)],
                  foreground=[("disabled", "#82909a"), ("readonly", text)],
                  bordercolor=[("focus", accent), ("active", "#6d8594")])
    for name in ("TCheckbutton", "TRadiobutton"):
        style.map(name, background=[("active", panel)], indicatorbackground=[("selected", accent), ("!selected", field)], foreground=[("disabled", "#64778c")])
    style.configure("TLabelframe", borderwidth=1, relief="flat", bordercolor="#3b3e42", lightcolor=bg, darkcolor=bg)
    style.configure("TLabelframe.Label", foreground=muted, font=(family, 10, "bold"))
    style.configure("Muted.TLabel", foreground=muted)
    style.configure("Hero.TLabel", font=(family, 19, "bold"))
    style.configure("Title.TLabel", font=(family, 12, "bold"))
    style.configure("Treeview", background=field, fieldbackground=field, rowheight=max(29, tkfont.nametofont('TkDefaultFont', root=root).metrics('linespace')+8))
    style.configure("Treeview.Heading", background=panel, foreground=muted, padding=(7, 5), relief="flat")
    style.map("Treeview", background=[("selected", "#38566a")], foreground=[("selected", "#ffffff")])
    style.configure("TNotebook", borderwidth=0, background=field, tabmargins=(0, 0, 0, 0))
    style.configure("TNotebook.Tab", padding=(12, 5), background=field, foreground=muted)
    style.map("TNotebook.Tab", background=[("selected", bg), ("active", "#353535")],
              foreground=[("disabled", "#777777"), ("selected", "#ffffff"), ("active", text), ("!selected", muted)],
              padding=[], expand=[("selected", (0, 0, 0, 0))])
    _notebook_surface(root, style, bg, field, accent)
    style.configure("Horizontal.TProgressbar", background=accent, borderwidth=0)
    for name in ("Vertical.TScrollbar", "Horizontal.TScrollbar"):
        style.configure(name, background=panel, arrowcolor=muted, borderwidth=0, width=12)
        style.map(name, background=[("active", "#345977"), ("pressed", "#315574")])
    from dpi_support import scale_theme
    scale_theme(root, style)
    # A quiet track and distinct thumb replace clam's bulky, ridged slider.
    if 'Editor.Scale.trough' in style.element_names():
        return
    dpi = max(1., float(root.tk.call('tk', 'scaling')) / (96 / 72))
    size = max(12, round(14*dpi))
    track = tk.PhotoImage(master=root, width=3, height=size)
    track.put('#555555', to=(0, size//2-1, 3, size//2+1))
    thumb = tk.PhotoImage(master=root, width=size, height=size)
    for y in range(size):
        for x in range(size):
            if (x-(size-1)/2)**2+(y-(size-1)/2)**2 < (size*.34)**2:
                thumb.put('#d7d7d7', (x, y))
    root._editor_scale_images = (track, thumb)
    for name, image in (('Editor.Scale.trough', track), ('Editor.Scale.slider', thumb)):
        if name not in style.element_names():
            style.element_create(name, 'image', image, border=0, sticky='we')
    layout = [('Editor.Scale.trough', {'sticky': 'we', 'children': [('Editor.Scale.slider', {'side': 'left', 'sticky': ''})]})]
    style.layout('Horizontal.TScale', layout)
    style.layout('Editor.Horizontal.TScale', layout)
    progress_track = tk.PhotoImage(master=root, width=3, height=3)
    progress_track.put(field, to=(0, 0, 3, 3))
    progress_fill = tk.PhotoImage(master=root, width=3, height=3)
    progress_fill.put(accent, to=(0, 0, 3, 3))
    root._editor_progress_images = (progress_track, progress_fill)
    style.element_create('Editor.Progress.trough', 'image', progress_track, sticky='we')
    style.element_create('Editor.Progress.pbar', 'image', progress_fill, sticky='nswe')
    progress_layout = [('Editor.Progress.trough', {'sticky': 'nswe', 'children': [('Editor.Progress.pbar', {'side': 'left', 'sticky': 'ns'})]})]
    style.layout('Horizontal.TProgressbar', progress_layout)
    style.layout('Thin.Horizontal.TProgressbar', progress_layout)


def _notebook_surface(root, style, panel, recessed, accent):
    """Flat tabs use one fine active rule instead of a raised frame."""
    if 'Nightscape.tab' in style.element_names():
        return
    from dpi_support import pixels
    edge = max(1, pixels(root, 1))
    size = edge * 12
    def surface(fill, selected=False):
        image = tk.PhotoImage(master=root, width=size, height=size)
        image.put(fill, to=(0, 0, size, size))
        if selected:
            image.put(accent, to=(0, 0, size, edge*2))
        else:
            image.put('#3b3e42', to=(0, size-edge, size, size))
        return image
    normal, hover, selected = surface(recessed), surface('#35383c'), surface(panel, True)
    root._notebook_surface_images = (normal, hover, selected)
    style.element_create('Nightscape.tab', 'image', normal,
                         ('selected', selected), ('active', hover), border=edge*3, sticky='nswe')
    style.layout('TNotebook.Tab', [('Nightscape.tab', {'sticky':'nswe', 'children':[
        ('Notebook.padding', {'side':'top', 'sticky':'nswe', 'children':[
            ('Notebook.focus', {'side':'top', 'sticky':'nswe', 'children':[
                ('Notebook.label', {'side':'top', 'sticky':''})]})]})]})])
