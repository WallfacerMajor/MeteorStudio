"""Single-region AI handoff, isolated from the ground mask task semantics."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

try:
    from .ai_handoff import HandoffTask, HandoffResult, create_task, check_task, restore_mask
    from .region_masks import validate_mask, full_raster, set_raster
except ImportError:
    from ai_handoff import HandoffTask, HandoffResult, create_task, check_task, restore_mask
    from region_masks import validate_mask, full_raster, set_raster


@dataclass(frozen=True)
class RegionResult:
    status: str
    message: str
    task_id: str
    mask_id: str
    mask_digest: str
    handoff: HandoffResult


def _digest(mask):
    validate_mask(mask)
    return sha256(json.dumps(mask, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":")).encode("utf-8")).hexdigest()


def _context(mask, target):
    return {"mask_id": mask["id"], "layer": mask["layer"],
            "mask_digest": _digest(mask), "target": target}


def create_region_task(root, reference_rgb16, mask, revision, fingerprint, target="", *, max_side=2048) -> HandoffTask:
    """Prepare files only; the user explicitly copies prompt/files to an AI."""
    validate_mask(mask)
    if not isinstance(target, str) or len(target) > 500:
        raise ValueError("目标说明过长")
    if np.asarray(reference_rgb16).shape[:2] != tuple(reversed(mask["geometry"]["size"])):
        raise ValueError("参考图与局部蒙版尺寸不一致")
    layer = "银河" if mask["layer"] == "galaxy" else "发射星云"
    instructions = f"目标图层：{layer}。蒙版：{mask['name']}。用户指定目标：{target or '按现有选区与参考信号定位'}。\n"
    return create_task(root, "refine_region_mask", reference_rgb16, full_raster(mask, effective=False),
                       revision, fingerprint, max_side=max_side, instructions=instructions,
                       context=_context(mask, target))


def check_region_task(folder, revision, fingerprint, mask) -> RegionResult:
    """Verify task, receipt, identity and current mask after restart or editing."""
    validate_mask(mask)
    from pathlib import Path
    request_path = Path(folder) / "request.json"
    try:
        request = json.loads(request_path.read_text(encoding="utf-8"))
        target = request["context"]["target"]
        if request.get("task_type") != "refine_region_mask":
            raise ValueError("不是局部蒙版交接任务")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return RegionResult("failed", f"局部任务无效：{exc}", "", mask["id"], _digest(mask),
                            HandoffResult("failed", str(exc), ""))
    context = _context(mask, target)
    result = check_task(folder, revision, fingerprint, expected_context=context)
    return RegionResult(result.status, result.message, result.task_id, mask["id"], _digest(mask), result)


def apply_region_result(mask, result: RegionResult):
    """Apply a checked gray mask only to the exact unchanged region selection."""
    if (result.status != "complete" or result.mask_id != mask.get("id") or
            result.mask_digest != _digest(mask)):
        raise ValueError("局部蒙版已修改，旧 AI 回传不能覆盖")
    return set_raster(mask, restore_mask(result.handoff, full_raster(mask, effective=False)))
