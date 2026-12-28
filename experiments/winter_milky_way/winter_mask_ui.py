"""Tk controls for named, independent galaxy and emission region masks."""
from __future__ import annotations

import copy
import hashlib
import json
import tkinter as tk
from pathlib import Path
from tkinter import colorchooser, simpledialog, ttk

import numpy as np

from region_masks import add_brush, add_polygon, new_mask, rasterize, set_raster, transform_mask
from region_handoff import create_region_task, check_region_task, apply_region_result


FIELDS = ("strength", "hue", "saturation", "transition")
CAPTIONS = ("强度", "色相", "饱和度", "过渡")


class RegionMaskUI:
    def _build_region_controls(self, parent, layer):
        title = "银河" if layer == "galaxy" else "发射星云"
        box = ttk.Frame(parent)
        box.pack(fill="x", pady=(6, 4))
        ttk.Label(box, text=title, style="Section.TLabel").pack(anchor="w")
        ttk.Label(box, text="整层调整", style="Muted.TLabel").pack(anchor="w")
        keys = (layer, f"{layer}_hue", f"{layer}_saturation", f"{layer}_transition")
        for key in keys:
            self._add_parameter_slider(box, key)
        if layer == "galaxy":
            for key in ("galaxy_broad", "galaxy_detail"):
                self._add_parameter_slider(box, key)
        else:
            self._build_target_color(box, local=False)
        range_check = ttk.Checkbutton(box, text="查看整层实际信号范围", variable=(self.show_galaxy if layer == "galaxy" else self.show_emission),
                                      command=self.schedule_preview)
        range_check.pack(anchor="w", pady=(3, 5))
        if layer == "emission":
            self.emission_range_check = range_check
        ttk.Label(box, text="当前蒙版 · 局部覆盖整层参数", style="Section.TLabel").pack(anchor="w")
        listing = tk.Listbox(box, height=3, exportselection=False, background="#303030", foreground="#eeeeee",
                             selectbackground="#586b82", relief="flat", activestyle="none")
        listing.pack(fill="x", pady=3)
        listing.bind("<<ListboxSelect>>", lambda event, group=layer: self._select_mask_from_list(group))
        self.mask_listboxes[layer] = listing
        row = ttk.Frame(box)
        row.pack(fill="x")
        for caption, command in (("＋", lambda group=layer: self.add_region_mask(group)),
                                 ("命名", self.rename_region_mask), ("开/关", self.toggle_region_mask),
                                 ("删除", self.delete_region_mask)):
            button = ttk.Button(row, text=caption, command=command, width=5)
            button.pack(side="left", padx=(0, 3))
            if caption == "＋":
                self.mask_add_buttons[layer] = button
            self.mask_action_buttons[(layer, caption)] = button
        self.mask_value_vars[layer] = {}
        fields = list(zip(FIELDS, CAPTIONS)) + ([("broad", "宽带云气（50 中性）"), ("detail", "暗纹细节（50 中性）")] if layer == "galaxy" else [])
        for field, caption in fields:
            var = tk.DoubleVar(value=50)
            self.mask_value_vars[layer][field] = var
            scale = self._parameter_slider(box, caption, var, 0, 100)
            var.trace_add("write", lambda *_args, group=layer, key=field: self._mask_value_changed(group, key))
            scale.state(["disabled"])
            self.mask_value_scales[(layer, field)] = scale
        if layer == "emission":
            self._build_target_color(box, local=True)
        ttk.Label(box, text="局部数值为绝对覆盖；最后绘制的蒙版优先。强度 0 可排除区域。",
                  wraplength=270, style="Muted.TLabel").pack(anchor="w")

    def _build_region_tools(self, parent):
        ttk.Separator(parent).pack(fill="x", pady=(8, 5))
        ttk.Label(parent, text="蒙版编辑", style="Section.TLabel").pack(anchor="w")
        ttk.Label(parent, text="先选银河或星云蒙版，再在画布绘制。每笔累加，可逐笔撤回。",
                  wraplength=270, style="Muted.TLabel").pack(anchor="w")
        modes = ttk.Frame(parent)
        modes.pack(fill="x", pady=3)
        for caption, mode in (("平移", "pan"), ("画笔", "brush"), ("橡皮", "erase"),
                              ("多边形补", "polygon_add"), ("多边形擦", "polygon_erase")):
            ttk.Radiobutton(modes, text=caption, value=mode, variable=self.mask_mode, style="Toolbutton",
                            command=self._mask_mode_changed).pack(side="left", padx=1)
        self._parameter_slider(parent, "画笔半径（短边 %）", self.mask_radius, .1, 20)
        ttk.Label(parent, text="预览范围", style="Section.TLabel").pack(anchor="w")
        self.mask_preview_buttons = {}
        for label, mode in (("关闭", "off"), ("手绘/AI 范围", "selection"), ("照片有效蒙版", "effective")):
            button = ttk.Radiobutton(parent, text=label, value=mode, variable=self.mask_preview_mode,
                                     command=self._mask_preview_changed)
            button.pack(anchor="w")
            self.mask_preview_buttons[mode] = button
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=3)
        ttk.Button(row, text="完成多边形", command=self.finish_region_polygon).pack(side="left")
        ttk.Button(row, text="撤回一笔/点", command=self.undo_region_mask).pack(side="left", padx=3)
        ttk.Label(parent, text="选中蒙版的几何与软边", style="Section.TLabel").pack(anchor="w", pady=(5, 0))
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=3)
        self.mask_transform_buttons = {}
        for caption, operation in (("反选", "invert"), ("相交", "intersect"), ("相减", "subtract")):
            button = ttk.Button(row, text=caption, command=lambda op=operation: self._transform_region(op))
            button.pack(side="left", padx=(0, 3))
            self.mask_transform_buttons[operation] = button
        self.mask_other = ttk.Combobox(parent, state="readonly")
        self.mask_other.pack(fill="x")
        ttk.Label(parent, text="相交/相减用同层另一张蒙版；先选择目标再操作。", wraplength=270,
                  style="Muted.TLabel").pack(anchor="w")
        self.mask_edit_amount = tk.DoubleVar(value=5)
        self._parameter_slider(parent, "像素半径 / 中间调 (%)", self.mask_edit_amount, 1, 99)
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=3)
        for caption, operation in (("扩张", "expand"), ("收缩", "contract"), ("羽化", "feather"), ("中间调", "midtone")):
            button = ttk.Button(row, text=caption, command=lambda op=operation: self._transform_region(op))
            button.pack(side="left", padx=(0, 3))
            self.mask_transform_buttons[operation] = button
        ttk.Label(parent, text="AI 仅用于困难边界：选中目标蒙版后主动复制任务。回传先预览，可确认或撤回。",
                  wraplength=270, style="Muted.TLabel").pack(anchor="w")
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=3)
        self.region_ai_copy_button = ttk.Button(row, text="复制蒙版任务给 AI", command=self.create_region_ai_request)
        self.region_ai_copy_button.pack(side="left")
        ttk.Button(row, text="检查回传", command=self.check_region_ai_result).pack(side="left", padx=3)
        row = ttk.Frame(parent)
        row.pack(fill="x")
        self.region_ai_confirm_button = ttk.Button(row, text="确认 AI 蒙版", command=self.confirm_region_ai, state="disabled")
        self.region_ai_confirm_button.pack(side="left")
        self.region_ai_undo_button = ttk.Button(row, text="撤回 AI 蒙版", command=self.undo_region_ai, state="disabled")
        self.region_ai_undo_button.pack(side="left", padx=3)
        self.region_ai_feedback = ttk.Label(parent, text="", wraplength=270, style="Muted.TLabel")
        self.region_ai_feedback.pack(anchor="w")

    def _region_size(self):
        if not self.levels:
            return None
        h, w = self.levels[0].shape[:2]
        return w, h

    def _selected_region_mask(self):
        layer = self._active_region_layer()
        return next((mask for mask in self.masks if mask["id"] == self.selected_mask_id and mask["layer"] == layer), None)

    def _active_region_layer(self):
        return "galaxy" if self.layer_tabs.index("current") == 0 else "emission"

    def _region_tab_changed(self, _event=None):
        requested = getattr(self, "_region_select_after_tab", None)
        self._region_select_after_tab = None
        layer = self._active_region_layer()
        self.selected_mask_id = requested if any(m["id"] == requested and m["layer"] == layer for m in self.masks) else None
        self.mask_draft.clear()
        self.mask_stroke.clear()
        self.mask_mode.set("pan")
        self.drag = None
        self.canvas.configure(cursor="")
        self._sync_mask_lists()
        self.schedule_preview()

    def _region_index(self):
        layer = self._active_region_layer()
        return next((i for i, mask in enumerate(self.masks) if mask["id"] == self.selected_mask_id and mask["layer"] == layer), -1)

    def _sync_mask_lists(self):
        self._mask_syncing = True
        for layer, widget in self.mask_listboxes.items():
            widget.delete(0, tk.END)
            belonging = [m for m in self.masks if m["layer"] == layer]
            for mask in belonging:
                widget.insert(tk.END, ("● " if mask["enabled"] else "○ ") + mask["name"])
            for i, mask in enumerate(belonging):
                if mask["id"] == self.selected_mask_id:
                    widget.selection_set(i)
                    widget.activate(i)
        selected = self._selected_region_mask()
        try:
            for layer, values in self.mask_value_vars.items():
                active = selected is not None and selected["layer"] == layer
                for field, var in values.items():
                    self.mask_value_scales[(layer, field)].state(["!disabled"] if active else ["disabled"])
                    if active:
                        var.set(selected["values"].get(field, 50))
            choices = [(m["id"], m["name"]) for m in self.masks
                       if selected is not None and m["layer"] == selected["layer"] and m["id"] != selected["id"]]
            self._mask_other_ids = [item[0] for item in choices]
            self.mask_other.configure(values=[item[1] for item in choices])
            self.mask_other.current(0) if choices else self.mask_other.set("")
            self._sync_target_color(selected)
        finally:
            self._mask_syncing = False
        pending = self.mask_ai_previous is not None
        active_pending = pending and selected is not None and selected["id"] == self.mask_ai_previous["id"]
        self.region_ai_confirm_button.configure(state="normal" if active_pending else "disabled")
        self.region_ai_undo_button.configure(state="normal" if active_pending else "disabled")

    def _select_mask_from_list(self, layer):
        if self._mask_syncing:
            return
        if layer != self._active_region_layer():
            return
        widget = self.mask_listboxes[layer]
        selection = widget.curselection()
        if not selection:
            return
        belonging = [m for m in self.masks if m["layer"] == layer]
        self.selected_mask_id = belonging[selection[0]]["id"]
        self.mask_draft.clear()
        self._sync_mask_lists()
        self.schedule_preview()

    def add_region_mask(self, layer):
        if layer != self._active_region_layer():
            return
        size = self._region_size()
        if size is None:
            self.status.set("请先打开照片")
            return
        name = simpledialog.askstring("新增蒙版", "蒙版名称", parent=self,
                                      initialvalue=f"{'银河' if layer == 'galaxy' else '星云'}蒙版 {sum(m['layer']==layer for m in self.masks)+1}")
        if not name:
            return
        values = {field: float(self.vars[layer if field == "strength" else f"{layer}_{field}"].get()) for field in FIELDS}
        if layer == "galaxy":
            values.update(broad=float(self.vars["galaxy_broad"].get()), detail=float(self.vars["galaxy_detail"].get()))
        mask = new_mask(name.strip(), layer, size, values=values)
        if layer == "emission":
            mask["target_color"] = self.emission_target.get()
            mask["target_mix"] = float(self.emission_target_mix.get())
        self.masks.append(mask)
        self.selected_mask_id = mask["id"]
        self._sync_mask_lists()
        self._region_changed()

    def rename_region_mask(self):
        mask = self._selected_region_mask()
        if mask is None:
            return
        if not self._region_editable(mask):
            return
        name = simpledialog.askstring("命名蒙版", "蒙版名称", parent=self, initialvalue=mask["name"])
        if name and name.strip():
            mask["name"] = name.strip()
            self._sync_mask_lists()
            self._region_changed()

    def toggle_region_mask(self):
        mask = self._selected_region_mask()
        if mask is not None:
            if not self._region_editable(mask):
                return
            mask["enabled"] = not mask["enabled"]
            self._sync_mask_lists()
            self._region_changed()

    def delete_region_mask(self):
        index = self._region_index()
        if index >= 0:
            if not self._region_editable(self.masks[index]):
                return
            self.masks.pop(index)
            self.selected_mask_id = None
            self._sync_mask_lists()
            self._region_changed()

    def _mask_value_changed(self, layer, field):
        if self._mask_syncing:
            return
        mask = self._selected_region_mask()
        if mask is None or mask["layer"] != layer:
            return
        if not self._region_editable(mask):
            return
        mask["values"][field] = float(self.mask_value_vars[layer][field].get())
        self._region_changed()

    def _region_changed(self):
        self.mask_ai_revision += 1
        self.preset.set("自定")
        self.schedule_preview()

    def _mask_preview_changed(self):
        self.mask_show.set(self.mask_preview_mode.get() != "off")
        self.schedule_preview()

    def _transform_region(self, operation):
        mask = self._selected_region_mask()
        if mask is None or not self._region_editable(mask):
            self.status.set("请先选中可编辑蒙版")
            return
        other = None
        if operation in ("intersect", "subtract"):
            index = self.mask_other.current()
            if index < 0 or index >= len(self._mask_other_ids):
                self.status.set("请先选择同层的另一张蒙版")
                return
            other = next((m for m in self.masks if m["id"] == self._mask_other_ids[index]), None)
        try:
            replacement = transform_mask(mask, operation, other=other, amount=self.mask_edit_amount.get())
        except ValueError as exc:
            self.status.set(str(exc))
            return
        self._remember_mask(mask)
        self.masks[self._region_index()] = replacement
        self._sync_mask_lists()
        self._region_changed()
        self.status.set("蒙版已更新；可撤回")

    def _build_target_color(self, parent, *, local):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=(4, 0))
        ttk.Label(row, text="选中蒙版目标色" if local else "整层星云目标色").pack(side="left")
        button = ttk.Button(row, text="选色…", command=lambda: self._choose_target_color(local))
        button.pack(side="right")
        var = self.local_target_mix if local else self.emission_target_mix
        scale = self._parameter_slider(parent, "混合量（0 保留原色）", var, 0, 100)
        if local:
            self.local_target_button = button
            self.local_target_scale = scale
            var.trace_add("write", lambda *_: self._local_target_changed())
        else:
            var.trace_add("write", lambda *_: self.changed())

    def _sync_target_color(self, selected):
        active = selected is not None and selected["layer"] == "emission"
        self.local_target_button.configure(state="normal" if active else "disabled")
        self.local_target_scale.state(["!disabled"] if active else ["disabled"])
        if active:
            self.local_target_mix.set(selected.get("target_mix", 0))

    def _choose_target_color(self, local):
        mask = self._selected_region_mask() if local else None
        if local and (mask is None or mask["layer"] != "emission" or not self._region_editable(mask)):
            return
        initial = mask.get("target_color", self.emission_target.get()) if local else self.emission_target.get()
        _rgb, value = colorchooser.askcolor(color=initial, parent=self, title="选择发射星云目标色")
        if not value:
            return
        if local:
            mask["target_color"] = value.upper()
            self._region_changed()
        else:
            self.emission_target.set(value.upper())
            self.changed()

    def _local_target_changed(self):
        if self._mask_syncing:
            return
        mask = self._selected_region_mask()
        if mask is not None and mask["layer"] == "emission" and self._region_editable(mask):
            mask["target_mix"] = float(self.local_target_mix.get())
            self._region_changed()

    def _mask_mode_changed(self):
        mode = self.mask_mode.get()
        if mode != "pan":
            self.ground_mode.set("pan")
            self.point_mode.set(False)
        self.mask_draft.clear()
        self.canvas.configure(cursor="crosshair" if mode != "pan" else "")
        self.draw_points()

    def _region_point(self, event):
        size = self._region_size()
        if size is None:
            return None
        x, y = self.image_position(event.x, event.y)
        w, h = size
        return (x/w, y/h) if 0 <= x < w and 0 <= y < h else None

    def _region_press(self, event):
        mask = self._selected_region_mask()
        if mask is None:
            self.status.set("请先选中一个蒙版")
            return True
        if not self._region_editable(mask):
            return True
        point = self._region_point(event)
        if point is None:
            return True
        if self.mask_mode.get().startswith("polygon"):
            self.mask_draft.append(point)
            self.draw_points()
        else:
            self.mask_stroke = [point]
        return True

    def _region_drag(self, event):
        point = self._region_point(event)
        if point is not None and self.mask_stroke and point != self.mask_stroke[-1]:
            self.mask_stroke.append(point)
            self.draw_points()

    def _region_release(self, _event=None):
        mask = self._selected_region_mask()
        if mask is None or not self.mask_stroke:
            self.mask_stroke.clear()
            return
        if not self._region_editable(mask):
            self.mask_stroke.clear()
            return
        self._remember_mask(mask)
        radius = float(self.mask_radius.get()) / 100
        replacement = add_brush(mask, self.mask_stroke, radius,
                                mode="erase" if self.mask_mode.get() == "erase" else "add")
        self.masks[self._region_index()] = replacement
        self.mask_stroke = []
        self._region_changed()

    def finish_region_polygon(self):
        mask = self._selected_region_mask()
        if mask is None or len(self.mask_draft) < 3:
            self.status.set("请选中蒙版并点出至少三个角点")
            return
        if not self._region_editable(mask):
            return
        self._remember_mask(mask)
        replacement = add_polygon(mask, self.mask_draft,
                                  mode="erase" if self.mask_mode.get() == "polygon_erase" else "add")
        self.masks[self._region_index()] = replacement
        self.mask_draft = []
        self._region_changed()

    def _remember_mask(self, mask):
        self.mask_undo.setdefault(mask["id"], []).append(copy.deepcopy(mask))

    def undo_region_mask(self):
        if self.mask_draft:
            self.mask_draft.pop()
            self.draw_points()
            return
        mask = self._selected_region_mask()
        if mask is None:
            return
        if not self._region_editable(mask):
            return
        history = self.mask_undo.get(mask["id"], [])
        if history:
            self.masks[self._region_index()] = history.pop()
            self._sync_mask_lists()
            self._region_changed()

    def _draw_region_points(self):
        self.canvas.delete("region_points")
        if not self.levels:
            return
        size = self._region_size()
        w, h = size
        for points, color in ((self.mask_draft, "#ffa951"), (self.mask_stroke, "#e2a8fe")):
            coords = []
            for nx, ny in points:
                x = self.canvas.winfo_width()/2 + (nx*w-self.center[0])*self.zoom
                y = self.canvas.winfo_height()/2 + (ny*h-self.center[1])*self.zoom
                coords.extend((x, y))
                self.canvas.create_oval(x-2, y-2, x+2, y+2, fill=color, outline="", tags="region_points")
            if len(coords) >= 4:
                self.canvas.create_line(*coords, fill=color, width=2, tags="region_points")

    def _region_overlay(self, shape, origin, step):
        mask = self._selected_region_mask()
        if not self.mask_show.get() or mask is None:
            return None
        return rasterize(mask, shape, origin=origin, step=step)

    def _restore_region_settings(self, data):
        self.masks = copy.deepcopy(data.get("masks", []))
        self.selected_mask_id = None
        self.mask_undo.clear()
        self.mask_draft.clear()
        self.mask_stroke.clear()
        self.mask_ai_previous = None
        self.mask_ai_task = None
        self.region_ai_confirm_button.configure(state="disabled")
        self._sync_mask_lists()
        self.mask_ai_revision += 1

    def _region_fingerprint(self, mask):
        try:
            stat = self.source.stat()
            identity = [stat.st_size, stat.st_mtime_ns]
        except (AttributeError, OSError):
            identity = None
        payload = json.dumps({"source": str(self.source), "source_stat": identity, "mask": mask},
                             sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _region_editable(self, mask):
        if self.mask_ai_previous is not None and self.mask_ai_previous["id"] == mask["id"]:
            self.status.set("请先确认或撤回 AI 蒙版预览")
            return False
        return True

    def create_region_ai_request(self):
        mask = self._selected_region_mask()
        if mask is None or self.levels is None:
            self.status.set("请先打开照片并选中目标蒙版")
            return
        target = simpledialog.askstring("AI 定位目标", "请输入需要定位或修边的具体目标", parent=self)
        if not target or not target.strip():
            return
        root = Path(self.destination.get().strip() or (self.source.parent / "winter-output")) / "ai-tasks"
        revision, fingerprint = self.mask_ai_revision, self._region_fingerprint(mask)
        load_id = self.load_id
        self.region_ai_copy_button.configure(state="disabled")
        self.region_ai_feedback.configure(text="正在生成本地任务…")
        self.scheduler.submit("region_ai_create", lambda token: create_region_task(root, self.levels[0], mask,
                              revision, fingerprint, target.strip()),
            on_result=lambda task: self.events.put(("region_ai_created", load_id,
                                                       (task, mask["id"], revision, fingerprint))),
            on_error=lambda exc, detail: self.events.put(("region_ai_error", load_id, (str(exc), detail))))

    def check_region_ai_result(self):
        task = self.mask_ai_task
        if task is None:
            self._resume_region_ai_task()
            task = self.mask_ai_task
        if task is None:
            self.status.set("当前没有等待中的局部蒙版任务")
            return
        folder, mask_id, revision, fingerprint = task
        mask = next((m for m in self.masks if m["id"] == mask_id), None)
        if mask is None or self._region_fingerprint(mask) != fingerprint:
            self.region_ai_feedback.configure(text="目标蒙版或原图已变化，旧结果不可覆盖")
            return
        load_id = self.load_id
        self.scheduler.submit("region_ai_check", lambda token: check_region_task(folder, revision, fingerprint, mask),
            on_result=lambda result: self.events.put(("region_ai_checked", load_id, (result, mask_id, fingerprint))),
            on_error=lambda exc, detail: self.events.put(("region_ai_error", load_id, (str(exc), detail))))

    def _poll_region_ai_file(self):
        self.mask_ai_poll_after = None
        if self.mask_ai_task is None:
            return
        if (self.mask_ai_task[0] / "result.json").is_file():
            self.check_region_ai_result()
        else:
            self._schedule_region_ai_poll()

    def _schedule_region_ai_poll(self):
        if self.mask_ai_task is not None and self.mask_ai_poll_after is None:
            self.mask_ai_poll_after = self.after(1800, self._poll_region_ai_file)

    def _resume_region_ai_task(self):
        self.mask_ai_task = None
        if self.mask_ai_poll_after is not None:
            self.after_cancel(self.mask_ai_poll_after)
            self.mask_ai_poll_after = None
        root = Path(self.destination.get().strip() or (self.source.parent / "winter-output")) / "ai-tasks"
        if not root.exists():
            return
        for folder in sorted(root.glob("ai-refine_region_mask-*"), reverse=True):
            try:
                request = json.loads((folder / "request.json").read_text(encoding="utf-8"))
                mask_id = request["context"]["mask_id"]
                mask = next(m for m in self.masks if m["id"] == mask_id)
                revision = int(request["revision"])
                fingerprint = self._region_fingerprint(mask)
                result = check_region_task(folder, revision, fingerprint, mask)
            except (OSError, ValueError, KeyError, StopIteration):
                continue
            if result.status == "stale":
                continue
            self.mask_ai_task = (folder, mask_id, revision, fingerprint)
            if result.status == "complete":
                self._receive_region_ai_result(result, mask_id, fingerprint)
            elif result.status == "pending":
                self.region_ai_feedback.configure(text="已恢复等待中的局部蒙版任务")
                self._schedule_region_ai_poll()
            return

    def _receive_region_ai_result(self, result, mask_id, fingerprint):
        mask = next((m for m in self.masks if m["id"] == mask_id), None)
        if mask is None or self._region_fingerprint(mask) != fingerprint:
            self.region_ai_feedback.configure(text="目标蒙版或原图已变化，回传未应用")
            return
        if result.status == "pending":
            self.region_ai_feedback.configure(text="等待 AI 回传")
            self._schedule_region_ai_poll()
        elif result.status == "complete":
            self.mask_ai_previous = copy.deepcopy(mask)
            candidate = apply_region_result(mask, result)
            self.masks[self.masks.index(mask)] = candidate
            self._region_select_after_tab = mask_id
            self.layer_tabs.select(0 if candidate["layer"] == "galaxy" else 1)
            self.selected_mask_id = mask_id
            self.mask_show.set(True)
            self.mask_preview_mode.set("selection")
            self._sync_mask_lists()
            self.mask_ai_task = None
            self.region_ai_feedback.configure(text="AI 蒙版预览中；请确认或撤回")
            self.schedule_preview()
        else:
            self.region_ai_feedback.configure(text=result.message)

    def confirm_region_ai(self):
        mask = self._selected_region_mask()
        if self.mask_ai_previous is None or mask is None or mask["id"] != self.mask_ai_previous["id"]:
            return
        self.mask_ai_previous = None
        self.region_ai_confirm_button.configure(state="disabled")
        self.region_ai_undo_button.configure(state="disabled")
        self.region_ai_feedback.configure(text="已确认 AI 蒙版")
        self._region_changed()

    def undo_region_ai(self):
        previous = self.mask_ai_previous
        selected = self._selected_region_mask()
        if previous is not None and selected is not None and selected["id"] == previous["id"]:
            for index, mask in enumerate(self.masks):
                if mask["id"] == previous["id"]:
                    self.masks[index] = previous
                    break
            self.mask_ai_previous = None
            self.region_ai_confirm_button.configure(state="disabled")
            self.region_ai_undo_button.configure(state="disabled")
            self.region_ai_feedback.configure(text="已撤回 AI 蒙版")
            self._sync_mask_lists()
            self._region_changed()
