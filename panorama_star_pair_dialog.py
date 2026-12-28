"""Two-image star pairing dialog for relative panorama alignment."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from meteor_raw_io import read_rgb


class _View:
    def __init__(self, parent, image: np.ndarray, full_size: tuple[int, int],
                 callback, label: str):
        self.image = image
        self.full_size = full_size
        self.callback = callback
        self.center = np.array([image.shape[1]/2, image.shape[0]/2], float)
        self.zoom = 1.0
        self.markers = []
        self.drag = None
        self.photo = None
        frame = ttk.Frame(parent)
        frame.pack(side="left", fill="both", expand=True, padx=4)
        ttk.Label(frame, text=label).pack(anchor="w")
        self.canvas = tk.Canvas(frame, width=590, height=460, background="#333333")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _e: self.draw())
        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<MouseWheel>", self.wheel)
        self.canvas.bind("<Button-4>", lambda e: self.change_zoom(1.25, e))
        self.canvas.bind("<Button-5>", lambda e: self.change_zoom(.8, e))
        self.canvas.bind("<ButtonPress-3>", lambda e: setattr(self, "drag", (e.x, e.y, self.center.copy())))
        self.canvas.bind("<B3-Motion>", self.pan)

    def _geometry(self):
        width = max(1, self.canvas.winfo_width())
        height = max(1, self.canvas.winfo_height())
        native = min(width/self.image.shape[1], height/self.image.shape[0])
        display_scale = native*self.zoom
        x0 = self.center[0]-width/(2*display_scale)
        y0 = self.center[1]-height/(2*display_scale)
        return width, height, display_scale, x0, y0

    def draw(self):
        width, height, scale, x0, y0 = self._geometry()
        x1, y1 = x0+width/scale, y0+height/scale
        h, w = self.image.shape[:2]
        xx0, yy0 = max(0,int(np.floor(x0))), max(0,int(np.floor(y0)))
        xx1, yy1 = min(w,int(np.ceil(x1))), min(h,int(np.ceil(y1)))
        display = np.zeros((height,width,3),np.uint8)
        if xx1>xx0 and yy1>yy0:
            crop = self.image[yy0:yy1,xx0:xx1]
            px0, py0 = int(round((xx0-x0)*scale)),int(round((yy0-y0)*scale))
            px1, py1 = int(round((xx1-x0)*scale)),int(round((yy1-y0)*scale))
            px0, py0 = max(0,px0),max(0,py0)
            px1, py1 = min(width,px1),min(height,py1)
            if px1>px0 and py1>py0:
                display[py0:py1,px0:px1] = cv2.resize(crop,(px1-px0,py1-py0))
        self.photo = ImageTk.PhotoImage(Image.fromarray(display))
        self.canvas.delete("all")
        self.canvas.create_image(0,0,image=self.photo,anchor="nw")
        for i,point in enumerate(self.markers):
            px, py = (point[0]-x0)*scale,(point[1]-y0)*scale
            self.canvas.create_oval(px-5,py-5,px+5,py+5,outline="yellow",width=2)
            self.canvas.create_text(px+9,py-9,text=str(i+1),fill="yellow",anchor="sw")

    def click(self, event):
        width,height,scale,x0,y0 = self._geometry()
        point = (x0+event.x/scale,y0+event.y/scale)
        if not (0<=point[0]<self.image.shape[1] and 0<=point[1]<self.image.shape[0]):
            return
        self.callback(point)

    def wheel(self, event):
        self.change_zoom(1.25 if event.delta>0 else .8,event)

    def change_zoom(self,factor,event):
        self.zoom = float(np.clip(self.zoom*factor,1,16))
        self.draw()

    def pan(self,event):
        if self.drag is None:return
        sx,sy,old = self.drag
        scale = self._geometry()[2]
        self.center = old-np.array([(event.x-sx)/scale,(event.y-sy)/scale])
        self.center[0]=np.clip(self.center[0],0,self.image.shape[1])
        self.center[1]=np.clip(self.center[1],0,self.image.shape[0])
        self.draw()

    def full_point(self,point):
        return [float(point[0]*self.full_size[0]/self.image.shape[1]),
                float(point[1]*self.full_size[1]/self.image.shape[0])]


def select_star_pairs(parent, source_raw: str, base_preview: np.ndarray,
                      base_size: tuple[int,int]) -> list[dict] | None:
    rgb = read_rgb(source_raw,output_bps=8)
    raw_size=(rgb.shape[1],rgb.shape[0])
    width=min(2200,raw_size[0])
    source=cv2.resize(rgb,(width,round(raw_size[1]*width/raw_size[0])),interpolation=cv2.INTER_AREA)
    dialog=tk.Toplevel(parent)
    dialog.title("同星点引导 · 原 RAW 对银拱底图")
    dialog.geometry("1260x620")
    dialog.transient(parent)
    dialog.grab_set()
    ttk.Label(dialog,text="先点左侧原片星，再点右侧同一颗底图星；至少两对。滚轮放大，右键拖动平移。",
              padding=7).pack(anchor="w")
    status=tk.StringVar(value="等待原片星点")
    body=ttk.Frame(dialog)
    body.pack(fill="both",expand=True)
    pairs=[]
    pending=[None]
    def choose_source(point):
        pending[0]=point
        status.set("请点右侧底图中同一颗星")
    def choose_base(point):
        if pending[0] is None:
            status.set("请先点左侧原片星")
            return
        pairs.append({"source_xy":source_view.full_point(pending[0]),
                      "base_xy":base_view.full_point(point)})
        source_view.markers.append(pending[0]);base_view.markers.append(point)
        source_view.draw();base_view.draw()
        pending[0]=None
        status.set(f"已点 {len(pairs)} 对；可继续点星或开始实星验证")
    source_view=_View(body,source,raw_size,choose_source,"原片 RAW")
    base_view=_View(body,base_preview,base_size,choose_base,"已有底图 TIFF")
    buttons=ttk.Frame(dialog,padding=6)
    buttons.pack(fill="x")
    ttk.Label(buttons,textvariable=status).pack(side="left")
    result=[None]
    def undo():
        if pairs:
            pairs.pop();source_view.markers.pop();base_view.markers.pop()
            source_view.draw();base_view.draw()
            status.set(f"已点 {len(pairs)} 对")
    def accept():
        if len(pairs)<2:
            status.set("至少需要两对同星点")
            return
        result[0]=list(pairs)
        dialog.destroy()
    ttk.Button(buttons,text="撤销上一对",command=undo).pack(side="right",padx=4)
    ttk.Button(buttons,text="用实星验证",command=accept).pack(side="right",padx=4)
    ttk.Button(buttons,text="取消",command=dialog.destroy).pack(side="right",padx=4)
    dialog.wait_window()
    return result[0]
