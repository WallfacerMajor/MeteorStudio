"""Noninteractive local star-reduction job for the separately licensed companion."""
from __future__ import annotations

import json
import math
from pathlib import Path

from engine import read_rgb, write_reduced_tiff


def run_local_job(job_file: Path) -> Path:
    job = json.loads(Path(job_file).read_text(encoding="utf-8"))
    if not isinstance(job, dict) or set(job) not in (
            {"original_path", "starless_path", "output_path", "amount"},
            {"original_path", "starless_path", "output_path", "amount", "method"}):
        raise ValueError("缩星任务字段无效")
    original = Path(job["original_path"]).expanduser().resolve()
    starless = Path(job["starless_path"]).expanduser().resolve()
    target = Path(job["output_path"]).expanduser().resolve()
    amount = job["amount"]
    method = job.get("method", "local")
    if method not in {"local", "strong"}:
        raise ValueError("缩星方法必须是 local 或 strong")
    if original == starless or not original.is_file() or not starless.is_file():
        raise ValueError("请提供两张不同且存在的原图、无星图")
    if target.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError("缩星结果必须为 16 位 TIFF")
    if target.exists() or not target.parent.is_dir():
        raise ValueError("输出文件必须位于已建立的独立目录，且不能覆盖已有文件")
    if any(target.parent == source.parent for source in (original, starless)):
        raise ValueError("输出目录必须与输入目录分开")
    if isinstance(amount, bool) or not isinstance(amount, (float, int)) or not math.isfinite(amount) or not 0 <= amount <= 1:
        raise ValueError("缩星强度必须为 0–1")
    original_pixels, profile = read_rgb(original)
    starless_pixels, _ = read_rgb(starless)
    try:
        write_reduced_tiff(target, original_pixels, starless_pixels, float(amount), method, profile)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return target
