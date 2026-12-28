"""Opt-in, file based review of a small current preview and parameter suggestions."""
from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from tkinter import simpledialog, ttk

import numpy as np
from PIL import Image

try:
    from .engine import apply, validate
except ImportError:
    from engine import apply, validate
from white_balance import render_view


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _digest(value):
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _file_identity(path):
    if path is None:
        return None
    path = Path(path)
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def _snapshot(app):
    return {"source": _file_identity(app.source), "starless": _file_identity(app.starless_source),
            "settings": app.settings(), "ground_revision": app.ground_revision}


def _changes(request, receipt):
    if not isinstance(receipt, dict) or set(receipt) != {"task_id", "fingerprint", "request_digest", "changes"}:
        raise ValueError("回传仅允许任务身份与 changes")
    for key in ("task_id", "fingerprint", "request_digest"):
        if receipt[key] != request[key]:
            raise ValueError("回传任务或参数身份不匹配")
    changes = receipt["changes"]
    if not isinstance(changes, dict) or not changes:
        raise ValueError("须返回非空参数差异")
    allowed = set(request["editable"])
    if not set(changes) <= allowed:
        raise ValueError("回传包含非白名单参数")
    proposed = dict(request["settings"])
    proposed.update(changes)
    validate(proposed)
    for key, value in changes.items():
        if key == "emission_target":
            if not isinstance(value, str):
                raise ValueError("目标色格式无效")
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError("参数须为有限数值")
    return changes


class ParameterReviewUI:
    def _build_parameter_review_controls(self, parent):
        box = ttk.LabelFrame(parent, text="AI 审片参数建议")
        box.pack(fill="x", pady=(8, 4))
        ttk.Label(box, text="主动复制小尺寸当前成片与想法；仅接收参数差异，先预览再确认。",
                  wraplength=270).pack(anchor="w")
        row = ttk.Frame(box)
        row.pack(fill="x", pady=3)
        self.review_create_button = ttk.Button(row, text="复制审片任务", command=self.create_parameter_review)
        self.review_create_button.pack(side="left")
        ttk.Button(row, text="检查回传", command=self.check_parameter_review).pack(side="left", padx=3)
        self.review_cancel_button = ttk.Button(row, text="取消待办", command=self.cancel_parameter_review)
        self.review_cancel_button.pack(side="left")
        row = ttk.Frame(box)
        row.pack(fill="x")
        self.review_confirm_button = ttk.Button(row, text="确认建议", command=self.confirm_parameter_review, state="disabled")
        self.review_confirm_button.pack(side="left")
        self.review_undo_button = ttk.Button(row, text="撤回建议", command=self.undo_parameter_review, state="disabled")
        self.review_undo_button.pack(side="left", padx=3)
        self.review_feedback = ttk.Label(box, text="", wraplength=270, style="Muted.TLabel")
        self.review_feedback.pack(anchor="w")
        self.review_task = None
        self.review_previous = None
        self.review_proposed = None
        self.review_preview_identity = None

    def _review_task_root(self):
        return Path(self.destination.get().strip() or self.source.parent / "winter-output") / "ai-tasks"

    def _review_current_identity(self):
        return _digest(_snapshot(self))

    def _review_clean_preview(self):
        width, height = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        scale = min(1., 1024 / max(width, height))
        size = (max(1, round(width*scale)), max(1, round(height*scale)))
        model, settings = self.model, self.settings()
        ground = self.ground_mask if self.ground_dirty else self.ground_enhancement_mask
        pixels, _position, _meta = render_view(self.levels, {}, self.zoom*scale, self.center, size, False,
            lambda view, x, y, z: apply(view, model, settings, origin=(x, y), step=1/z, ground_mask=ground))
        return np.asarray(pixels, np.uint8)

    def create_parameter_review(self):
        if self.source is None or self.starless_source is None or self.model is None or self.busy:
            self.status.set("请先载入照片及明确配对的去星图")
            return
        if self.review_previous is not None or self.mask_ai_previous is not None:
            self.status.set("请先确认或撤回当前 AI 预览")
            return
        if self.review_task is not None:
            self.status.set("当前照片已有待办审片任务；请先检查回传")
            return
        thought = simpledialog.askstring("AI 审片建议", "希望重点检查什么？", parent=self)
        if not thought or not thought.strip():
            return
        if len(thought) > 1000:
            self.status.set("审片想法不能超过 1000 字")
            return
        try:
            folder = self._review_task_root() / f"ai-review-parameters-{uuid.uuid4().hex}"
            folder.mkdir(parents=True, exist_ok=False)
            preview = self._review_clean_preview()
            Image.fromarray(preview, "RGB").save(folder / "preview.png")
            editable = sorted([*self.vars, "emission_target", "emission_target_mix"])
            settings = self.settings()
            request = {"version": 1, "task_id": folder.name, "fingerprint": self._review_current_identity(),
                       "settings": {key: settings[key] for key in editable}, "editable": editable, "thought": thought.strip(),
                       "preview_sha256": hashlib.sha256((folder / "preview.png").read_bytes()).hexdigest()}
            request["request_digest"] = _digest(request)
            (folder / "request.json").write_text(_canonical(request), encoding="utf-8")
            prompt = ("只审视 preview.png 中的当前成片，参考 request.json 的当前参数与用户想法。"
                      "不要执行代码或改动原图。请将 JSON 回传保存为 result.json："
                      "{\"task_id\":任务ID,\"fingerprint\":原指纹,\"request_digest\":原请求摘要,"
                      "\"changes\":{白名单参数名:新值}}。只给出建议修改项。\n"
                      f"本地任务：{folder}\n用户想法：{thought.strip()}")
            (folder / "prompt.txt").write_text(prompt, encoding="utf-8")
            self.clipboard_clear()
            self.clipboard_append(prompt)
            self.review_task = folder
            self.review_feedback.configure(text="任务已写入本地并复制说明；等待手动回传 result.json")
        except Exception as exc:
            self.status.set(f"无法创建审片任务：{exc}")

    def check_parameter_review(self):
        if self.review_task is None:
            self._review_resume()
        folder = self.review_task
        if folder is None:
            self.status.set("没有当前照片的待办审片任务")
            return
        try:
            request = json.loads((folder / "request.json").read_text(encoding="utf-8"))
            digest = request.pop("request_digest")
            if digest != _digest(request) or request["task_id"] != folder.name:
                raise ValueError("请求签名无效")
            request["request_digest"] = digest
            if request["fingerprint"] != self._review_current_identity():
                raise ValueError("照片或参数已变化，旧建议不可应用")
            if not (folder / "result.json").is_file():
                self.review_feedback.configure(text="仍在等待回传 result.json")
                return
            receipt = json.loads((folder / "result.json").read_text(encoding="utf-8"))
            changes = _changes(request, receipt)
            self.review_previous = {key: self.settings()[key] for key in changes}
            self.review_proposed = dict(changes)
            for key, value in changes.items():
                self._review_set_value(key, value)
            self.review_preview_identity = self._review_current_identity()
            self.review_confirm_button.configure(state="normal")
            self.review_undo_button.configure(state="normal")
            self.review_feedback.configure(text="建议预览中；确认或撤回后才能导出")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.review_feedback.configure(text=f"回传未应用：{exc}")

    def _review_set_value(self, key, value):
        if key in self.vars:
            self.vars[key].set(value)
        elif key == "emission_target":
            self.emission_target.set(value)
        elif key == "emission_target_mix":
            self.emission_target_mix.set(value)

    def _review_export_allowed(self):
        if self.review_previous is None:
            return True
        self.status.set("请先确认或撤回 AI 审片建议，再导出")
        return False

    def confirm_parameter_review(self):
        if self.review_previous is None:
            return
        if self._review_current_identity() != self.review_preview_identity:
            self.status.set("建议预览后参数又变化；请撤回并重新请求")
            return
        self._review_finish("已确认审片参数建议")

    def undo_parameter_review(self):
        if self.review_previous is None:
            return
        for key, value in self.review_previous.items():
            self._review_set_value(key, value)
        self._review_finish("已撤回审片参数建议")

    def _review_finish(self, message):
        if self.review_task is not None:
            (self.review_task / "confirmed.json").write_text(
                _canonical({"status": "confirmed" if message.startswith("已确认") else "withdrawn"}), encoding="utf-8")
        self.review_task = self.review_previous = self.review_proposed = self.review_preview_identity = None
        self.review_confirm_button.configure(state="disabled")
        self.review_undo_button.configure(state="disabled")
        self.review_feedback.configure(text=message)
        self.schedule_preview()

    def cancel_parameter_review(self):
        if self.review_previous is not None:
            self.undo_parameter_review()
        elif self.review_task is not None:
            (self.review_task / "confirmed.json").write_text(_canonical({"status": "cancelled"}), encoding="utf-8")
            self.review_task = None
            self.review_feedback.configure(text="待办已取消，可重新发起审片")

    def _review_source_changed(self):
        self.review_task = self.review_previous = self.review_proposed = self.review_preview_identity = None
        self.review_confirm_button.configure(state="disabled")
        self.review_undo_button.configure(state="disabled")
        self._review_resume()

    def _review_resume(self):
        if self.source is None or self.review_previous is not None:
            return
        root = self._review_task_root()
        if not root.exists():
            return
        current = self._review_current_identity()
        for folder in sorted(root.glob("ai-review-parameters-*") , reverse=True):
            try:
                request = json.loads((folder / "request.json").read_text(encoding="utf-8"))
                if request.get("fingerprint") == current and not (folder / "confirmed.json").exists():
                    self.review_task = folder
                    self.review_feedback.configure(text="已找到当前照片的待办审片任务；可检查回传")
                    return
            except (OSError, ValueError):
                continue
