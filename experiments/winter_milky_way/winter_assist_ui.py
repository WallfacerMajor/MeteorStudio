"""Optional Tk review panel for local plate solving and source-bound masks."""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

from region_masks import new_mask, set_raster
from winter_astrometry import solve


def _candidate_raster(app, target):
    """Limit a catalogue envelope to signal already measured in this photo."""
    h, w = app.levels[0].shape[:2]
    if target["layer"] == "emission":
        core = app.model.emission_core
        weak = app.model.emission_weak
        signal = np.maximum(np.asarray(core, np.float32), np.asarray(weak, np.float32)*.45)
    else:
        signal = np.asarray(app.model.galaxy, np.float32)
    if signal.shape != (h, w):
        signal = cv2.resize(signal, (w, h), interpolation=cv2.INTER_LINEAR)
    x, y, radius = target["x"], target["y"], target["radius"]
    y0, y1 = max(0, int(y-radius*1.3)), min(h, int(y+radius*1.3)+1)
    x0, x1 = max(0, int(x-radius*1.3)), min(w, int(x+radius*1.3)+1)
    raster = np.zeros((h, w), np.float32)
    if y0 >= y1 or x0 >= x1:
        return raster
    yy, xx = np.mgrid[y0:y1, x0:x1]
    # A broad review envelope follows measured structure; no uniform disc boost.
    envelope = np.clip((1.22-np.sqrt(((xx-x)/radius)**2+((yy-y)/radius)**2))/.24, 0, 1)
    local = np.maximum(signal[y0:y1, x0:x1], 0)
    inside = local[envelope > .1]
    if inside.size == 0 or np.percentile(inside, 97) <= 1e-6:
        return raster
    floor = max(float(np.percentile(inside, 55))*.5, float(np.percentile(inside, 97))*.035)
    support = np.clip((local-floor)/max(float(np.percentile(inside, 95))-floor, 1e-6), 0, 1)
    raster[y0:y1, x0:x1] = (envelope * support).astype(np.float32)
    return raster


def _select(app, target):
    result = getattr(app, "_assist_result", None)
    if not result or not result.get("ok") or not app.source or result["source"] != str(app.source.resolve()):
        app._assist_feedback.set("照片已改变；请重新定位")
        return
    if tuple(result["size"]) != app._region_size():
        app._assist_feedback.set("照片尺寸已改变；请重新定位")
        return
    raster = _candidate_raster(app, target)
    if np.count_nonzero(raster > .05) < 12:
        app._assist_feedback.set(f"{target['name']} 此处实测信号不足；请手绘或使用 AI 蒙版")
        return
    layer = target["layer"]
    values = {field: float(app.vars[layer if field == "strength" else f"{layer}_{field}"].get())
              for field in ("strength", "hue", "saturation", "transition")}
    if layer == "galaxy":
        values.update(broad=float(app.vars["galaxy_broad"].get()), detail=float(app.vars["galaxy_detail"].get()))
    mask = set_raster(new_mask(target["name"] + " · 定位候选", layer, (raster.shape[1], raster.shape[0]), values), raster)
    app.masks.append(mask)
    app.selected_mask_id = mask["id"]
    app._region_select_after_tab = mask["id"]
    app.layer_tabs.select(0 if layer == "galaxy" else 1)
    app._sync_mask_lists()
    app._region_changed()
    app._assist_feedback.set(f"已建立 {target['name']} 可编辑候选；范围仅含照片实测信号")


def _use_centerline(app):
    result = getattr(app, "_assist_result", None)
    if not result or not result.get("ok") or not app.source or result["source"] != str(app.source.resolve()):
        app._assist_feedback.set("请先重新定位当前照片")
        return
    if app.points:
        app._assist_feedback.set("已有手绘中心线；请先用原有控件清除，避免覆盖")
        return
    points = result.get("galactic_centerline", [])
    if len(points) < 2:
        app._assist_feedback.set("星系赤道未穿过画面；请手绘中心线")
        return
    app.points = [tuple(point) for point in points]
    app.point_mode.set(False)
    app.schedule_preview()
    app._assist_feedback.set("已加入可编辑银河中心线；请按照片实际银带检查带宽与位置")


def _poll(app):
    try:
        while True:
            generation, result = app._assist_queue.get_nowait()
            if generation != app._assist_generation or not app.source:
                continue
            if result.get("source") != str(app.source.resolve()):
                continue
            app._assist_result = result
            for child in app._assist_targets.winfo_children():
                child.destroy()
            if result.get("ok"):
                app._assist_feedback.set(f"已核验 {result['star_matches']} 颗星；点击目标建立可编辑候选")
                if result.get("galactic_centerline"):
                    ttk.Button(app._assist_targets, text="采用银河中心线建议",
                               command=lambda: _use_centerline(app)).pack(anchor="w", pady=2)
                for target in result["targets"]:
                    ttk.Button(app._assist_targets, text=target["name"],
                               command=lambda item=target: _select(app, item)).pack(side="left", padx=2, pady=2)
                if not result["targets"]:
                    app._assist_feedback.set("星图已解算；本目录目标不在画幅中")
            else:
                app._assist_feedback.set(result.get("message", "自动定位失败；请手动或使用 AI"))
            app._assist_button.configure(state="normal")
    except queue.Empty:
        pass
    if app.winfo_exists():
        app._assist_after = app.after(120, lambda: _poll(app))


def _solve_clicked(app):
    if not app.source or not app.levels:
        app._assist_feedback.set("请先打开照片")
        return
    if getattr(app, "_assist_cancel", None):
        app._assist_cancel.set()
    app._assist_generation += 1
    generation = app._assist_generation
    source = app.source
    cancel = threading.Event()
    app._assist_cancel = cancel
    app._assist_button.configure(state="disabled")
    app._assist_feedback.set("本机 ASTAP 正在解算临时裁切图…")

    def worker():
        try:
            result = solve(source, cancel=cancel)
        except Exception as exc:
            result = dict(ok=False, source=str(source.resolve()), targets=[],
                          message=f"定位失败：{exc}；请手动绘制或使用 AI 蒙版")
        app._assist_queue.put((generation, result))

    threading.Thread(target=worker, name="winter-astrometry", daemon=True).start()


def build_assist_controls(app, parent):
    app._assist_generation = 0
    app._assist_cancel = None
    app._assist_queue = queue.Queue()
    app._assist_result = None
    box = ttk.Frame(parent)
    box.pack(fill="x", pady=5)
    ttk.Label(box, text="天体定位 · 本机星图", style="Section.TLabel").pack(anchor="w")
    app._assist_button = ttk.Button(box, text="解算当前照片", command=lambda: _solve_clicked(app))
    app._assist_button.pack(anchor="w")
    app._assist_feedback = tk.StringVar(value="星表仅用于定位；候选范围取自当前照片实测信号")
    ttk.Label(box, textvariable=app._assist_feedback, wraplength=270, style="Muted.TLabel").pack(anchor="w")
    app._assist_targets = ttk.Frame(box)
    app._assist_targets.pack(fill="x")
    app._assist_after = app.after(120, lambda: _poll(app))

    def source_changed():
        app._assist_generation += 1
        if app._assist_cancel:
            app._assist_cancel.set()
        app._assist_result = None
        app._assist_button.configure(state="normal")
        for child in app._assist_targets.winfo_children():
            child.destroy()
        app._assist_feedback.set("照片已载入；可重新解算当前构图")

    def close():
        if app._assist_cancel:
            app._assist_cancel.set()
        if app._assist_after is not None:
            app.after_cancel(app._assist_after)
            app._assist_after = None

    app._assist_source_changed = source_changed
    app._assist_close = close
