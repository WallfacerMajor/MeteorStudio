"""Local, file-based AI handoff.  No network calls or returned code execution."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import re
import uuid

import cv2
import numpy as np
from PIL import Image


VERSION = 1
TASK_TYPES = {"refine_ground_mask", "refine_region_mask"}
RESULT_NAME = "result-mask.png"
RECEIPT_NAME = "result.json"


@dataclass(frozen=True)
class HandoffTask:
    folder: Path
    task_id: str
    request_path: Path
    prompt_path: Path
    status_path: Path
    work_shape: tuple[int, int]


@dataclass(frozen=True)
class HandoffResult:
    status: str  # pending, failed, stale, complete
    message: str
    task_id: str
    mask: np.ndarray | None = None
    source_shape: tuple[int, int] | None = None
    input_mask: np.ndarray | None = None


def _digest_bytes(*parts):
    digest = sha256()
    for part in parts:
        digest.update(part)
    return digest.hexdigest()


def _identity(value):
    return _digest_bytes(str(value).encode("utf-8"))


def _revision(value):
    value = str(value)
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", value):
        raise ValueError("编辑版本须为简短标识符")
    return value


def _png_bytes(array, mode):
    from io import BytesIO
    buffer = BytesIO()
    Image.fromarray(array, mode=mode).save(buffer, format="PNG")
    return buffer.getvalue()


def create_task(root, task_type, reference_rgb, mask, revision, fingerprint, *, max_side=2048, instructions="", context=None) -> HandoffTask:
    """Create a self-contained task; images contain no source path or metadata."""
    if task_type not in TASK_TYPES:
        raise ValueError("未知的 AI 交接任务类型")
    image = np.asarray(reference_rgb)
    ground = np.asarray(mask)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint16:
        raise ValueError("参考图须为 RGB16")
    if ground.shape != image.shape[:2] or ground.dtype not in (np.uint8, np.uint16):
        raise ValueError("输入蒙版须为同尺寸单通道 8/16 位")
    revision = _revision(revision)
    if max_side is not None and not 512 <= int(max_side) <= 12000:
        raise ValueError("工作画幅长边须在 512–12000")
    if not isinstance(instructions, str) or len(instructions) > 4000:
        raise ValueError("处理说明过长")
    h, w = image.shape[:2]
    scale = 1 if max_side is None else min(1, max_side/max(h, w))
    size = (max(1, round(w*scale)), max(1, round(h*scale)))
    if size[0]*size[1] > 80_000_000:
        raise ValueError("AI 工作画幅过大")
    preview = cv2.resize(image, size, interpolation=cv2.INTER_AREA) if scale < 1 else image
    work_mask = cv2.resize(ground, size, interpolation=cv2.INTER_AREA) if scale < 1 else ground
    reference_bytes = _png_bytes(((preview.astype(np.uint32)+128)//257).astype(np.uint8), "RGB")
    mask_bytes = _png_bytes(((work_mask.astype(np.uint32)+128)//257).astype(np.uint8), "L") if ground.dtype == np.uint16 else _png_bytes(work_mask.astype(np.uint8), "L")
    task_id = uuid.uuid4().hex
    root = Path(root).expanduser().resolve()
    folder = root / f"ai-{task_type}-{task_id}"
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "reference.png").write_bytes(reference_bytes)
    (folder / "input-mask.png").write_bytes(mask_bytes)
    request = {
        "version": VERSION, "task_type": task_type, "task_id": task_id,
        "revision": revision, "fingerprint": _identity(fingerprint),
        "source_size": [w, h], "work_size": list(size),
        "input_digest": _digest_bytes(reference_bytes, mask_bytes),
        "reference_file": "reference.png", "mask_file": "input-mask.png",
        "result_file": RESULT_NAME, "receipt_file": RECEIPT_NAME,
        "mapping": "delta_over_original",
        "mask_convention": "white=protected ground; black=sky; gray=feather",
    }
    if context:
        request["context"] = context
    if task_type == "refine_region_mask":
        request["mask_convention"] = "white=selected existing signal; black=outside selection; gray=soft edge"
        task_prompt = ("请只修本任务的单个局部选区。参考 reference.png 和 input-mask.png；白色选中、黑色排除、灰色柔和过渡。"
                       "仅沿原图已有的银河或星云信号精修边缘与覆盖范围，不制造新的星体、星云或图像信号。"
                       "只回传单通道软蒙版，不修改参考图。\n")
    else:
        task_prompt = ("请只精修本任务文件夹里的 input-mask.png。参考 reference.png；白色为冻结地景，黑色为天空，灰色为羽化。"
                       "保留树枝、地平线、灯光轮廓及平滑过渡，不改变图像本身。\n")
    prompt = (
        task_prompt +
        f"工作坐标尺寸：{size[0]}×{size[1]}。输出同尺寸单通道 8 位 PNG，固定文件名 {RESULT_NAME}。"
        "先写完 PNG，最后写 result.json；不要返回脚本或其他文件路径。\n"
        "result.json 必须复制 request.json 的 version、task_type、task_id、revision、fingerprint，"
        f"再写 status='complete'、result_file='{RESULT_NAME}'。失败请写 status='failed' 与简短 message。\n"
        + ("result.json 还须原样复制 request.json 的 context。\n" if context else "")
        + instructions
    )
    (folder / "prompt.txt").write_text(prompt, encoding="utf-8")
    (folder / "request.json").write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8")
    return HandoffTask(folder, task_id, folder / "request.json", folder / "prompt.txt",
                       folder / RECEIPT_NAME, size[::-1])


def _load_json(path):
    if path.stat().st_size > 65536:
        raise ValueError("回执过大")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("回执结构无效")
    return data


def check_task(folder, current_revision, current_fingerprint, *, expected_context=None) -> HandoffResult:
    """Poll or resume a task.  Only a complete fixed-name receipt can publish."""
    folder = Path(folder).resolve()
    task_id = folder.name.rsplit("-", 1)[-1]
    try:
        request = _load_json(folder / "request.json")
        if (request.get("version") != VERSION or request.get("task_type") not in TASK_TYPES
                or request.get("task_id") != task_id or not re.fullmatch(r"[0-9a-f]{32}", task_id)
                or request.get("result_file") != RESULT_NAME or request.get("receipt_file") != RECEIPT_NAME):
            raise ValueError("任务说明无效")
        w, h = request["work_size"]
        source_w, source_h = request["source_size"]
        if not all(isinstance(v, int) and 1 <= v <= 100000 for v in (w, h, source_w, source_h)) or max(w, h) > 12000 or w*h > 80_000_000:
            raise ValueError("任务尺寸无效")
        reference_bytes = (folder / "reference.png").read_bytes()
        mask_bytes = (folder / "input-mask.png").read_bytes()
        if _digest_bytes(reference_bytes, mask_bytes) != request.get("input_digest"):
            raise ValueError("任务输入已改变")
        if request.get("revision") != _revision(current_revision) or request.get("fingerprint") != _identity(current_fingerprint):
            return HandoffResult("stale", "原图或蒙版已变化，请重新发起任务", task_id)
        if expected_context is not None and request.get("context") != expected_context:
            return HandoffResult("stale", "局部图层或蒙版已变化，请重新发起任务", task_id)
        receipt_path = folder / RECEIPT_NAME
        if not receipt_path.is_file():
            return HandoffResult("pending", "等待结果文件", task_id)
        receipt = _load_json(receipt_path)
        for key in ("version", "task_type", "task_id", "revision", "fingerprint"):
            if receipt.get(key) != request.get(key):
                raise ValueError(f"回执 {key} 与任务不一致")
        if "context" in request and receipt.get("context") != request["context"]:
            raise ValueError("回执局部蒙版身份与任务不一致")
        if receipt.get("status") == "failed":
            return HandoffResult("failed", str(receipt.get("message", "AI 处理失败"))[:200], task_id)
        if receipt.get("status") != "complete" or receipt.get("result_file") != RESULT_NAME:
            raise ValueError("回执状态或结果文件名无效")
        result_path = folder / RESULT_NAME
        if result_path.is_symlink() or result_path.resolve().parent != folder:
            raise ValueError("结果文件位置无效")
        with Image.open(result_path) as image:
            if image.format != "PNG" or image.mode != "L" or image.size != (w, h):
                raise ValueError("结果须为指定尺寸单通道 8 位 PNG")
            result = np.asarray(image).copy()
        with Image.open(folder / "input-mask.png") as image:
            if image.format != "PNG" or image.mode != "L" or image.size != (w, h):
                raise ValueError("输入蒙版文件无效")
            input_mask = np.asarray(image).copy()
        return HandoffResult("complete", "结果已校验，可接续", task_id, result, (source_h, source_w), input_mask)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        return HandoffResult("failed", f"交接结果未通过校验：{exc}", task_id)


def restore_mask(result: HandoffResult, original_mask) -> np.ndarray:
    """Map only AI edits; unchanged work pixels preserve original fine branches."""
    if result.status != "complete" or result.mask is None or result.source_shape is None or result.input_mask is None:
        raise ValueError("没有已校验的蒙版")
    original = np.asarray(original_mask)
    h, w = result.source_shape
    if original.shape != (h, w) or original.dtype not in (np.uint8, np.uint16):
        raise ValueError("当前原尺寸蒙版无效")
    changed = result.mask != result.input_mask
    if not np.any(changed):
        return original.copy()
    delta = result.mask.astype(np.float32)-result.input_mask.astype(np.float32)
    if delta.shape != original.shape:
        delta = cv2.resize(delta, (w, h), interpolation=cv2.INTER_LINEAR)
        changed = cv2.resize(changed.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    scale = np.iinfo(original.dtype).max/255
    output = original.copy()
    output[changed] = np.rint(np.clip(original[changed].astype(np.float32)+delta[changed]*scale, 0, np.iinfo(original.dtype).max)).astype(original.dtype)
    return output
